
import os
import pickle as pkl
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F  # [FIX] 补充
from torchvision import transforms as T # [FIX] 补充
from tqdm import tqdm
from baku.agent.networks.vggt.utils.load_fn import preprocess_images

# 假设你的项目结构如下，请根据实际情况调整 import 路径
from baku.agent.networks.vggt_encoder import VGGTEncoder, GeometryEncoderConfig
# --- 引入 VGGT 依赖 ---
# 确保你的 python path 能找到这些模块
from baku.agent.networks.vggt.models.vggt import VGGT
from baku.agent.networks.vggt.utils.load_fn import preprocess_images # 注意：这里用 vggt 原生的预处理
from baku.agent.networks.vggt.utils.geometry import unproject_depth_map_to_point_map
from baku.agent.networks.vggt.utils.pose_enc import pose_encoding_to_extri_intri
# --- 辅助函数：调整 Map 尺寸 --- 

# --- 辅助函数：调整 Map 尺寸 ---
def resize_map(data, size, mode='bilinear'):
    """将 numpy array (S, H, W, C) 或 (S, H, W) 调整为目标尺寸"""
    is_numpy = isinstance(data, np.ndarray)
    if is_numpy:
        tensor = torch.from_numpy(data)
    else:
        tensor = data
        
    # 记录原始维度
    is_channel_last = False
    if tensor.dim() == 4: # (S, H, W, C)
        tensor = tensor.permute(0, 3, 1, 2) # -> (S, C, H, W)
        is_channel_last = True
    elif tensor.dim() == 3: # (S, H, W)
        tensor = tensor.unsqueeze(1) # -> (S, 1, H, W)

    # 插值
    # 深度图和图像用 bilinear，mask/conf 也可以用 bilinear
    tensor_resized = F.interpolate(tensor.float(), size=size, mode=mode, align_corners=False)

    # 还原
    if is_channel_last:
        tensor_resized = tensor_resized.permute(0, 2, 3, 1)
    else:
        tensor_resized = tensor_resized.squeeze(1)

    if is_numpy:
        return tensor_resized.numpy()
    return tensor_resized


def ensure_text(task):
    if isinstance(task, (list, tuple)):
        return task[0]
    return task


def split_round_robin(items, n):
    """把 items 按 round-robin 分成 n 份，保证负载更均匀。"""
    chunks = [[] for _ in range(n)]
    for i, it in enumerate(items):
        chunks[i % n].append(it)
    return chunks

def scan_steps_for_paths(pkl_paths):
    total_frames = 0
    for p in pkl_paths:
        data = pkl.load(open(p, "rb"))
        for obs in data["observations"]:
            total_frames += obs["pixels"].shape[0]
    return total_frames  # two views

def process_pkl_list(
    rank: int,
    gpu_id: int,
    pkl_paths: list,
    in_dir: str,
    out_dir: str,
   
    
):
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    torch.set_num_threads(1)
# -------------------------------------------------------------------------
    # 1. 初始化 VGGT 模型 (使用完整模型，而非 Encoder)
    # -------------------------------------------------------------------------
    print(f"[GPU {gpu_id}] Loading VGGT model (Full) ...")
        # --- 1. Load Model ---

    model = VGGT()
    # 使用国内镜像加速下载，或者换回 facebook/VGGT-1B 链接
    _URL = "https://hf-mirror.com/facebook/VGGT-1B/resolve/main/model.pt"
    # _URL = "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt"
    
    state_dict = torch.hub.load_state_dict_from_url(_URL, progress=True)
    model.load_state_dict(state_dict)
    model.eval()
    model = model.to(device) 
  

    in_dir = Path(in_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 定义目标几何尺寸 (降采样以节省空间，建议 128)
    TARGET_SIZE = (128, 128)

    # 需要删除的旧 Key 列表
    KEYS_TO_DELETE = [
        "depths", "depths2m", 
        "depths_egocentric", "depths_egocentric2m",
        "agentview_intrinsic", "agentview_extrinsic", 
        "eye_in_hand_intrinsic", "eye_in_hand_extrinsic",
        "agentview_projection_mat", "eye_in_hand_projection_mat"
    ]




    total_steps = scan_steps_for_paths(pkl_paths)
    pbar = tqdm(
        total=total_steps,
        desc=f"[GPU {gpu_id}] steps",
        position=rank,
        dynamic_ncols=True,
        leave=True,
    )


    for pkl_path in pkl_paths:
        rel = Path(pkl_path).relative_to(in_dir)
        out_path = out_dir / rel
        
        # 如果文件已存在且完整，可以选择跳过
        # if out_path.exists(): continue
        
        out_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            with open(pkl_path, "rb") as f:
                data = pkl.load(f)
        except Exception as e:
            print(f"Error loading {pkl_path}: {e}")
            continue

        observations = data["observations"]

        for demo_i, obs in enumerate(observations):
            # 获取两个视角的图像数据 [T, H, W, 3] (numpy uint8)
            pixels = obs["pixels"]
            pixels_ego = obs["pixels_egocentric"]
            T_frames = pixels.shape[0]
            # -----------------------------------------------------------------
            # 3. 准备 Batch 数据 [T*2, 3, 518, 518]
            # -----------------------------------------------------------------
            batch_imgs = []
            
            # 为了效率，我们把两个视角的图拼在一起处理
            # 顺序: [Frame0_View1, Frame0_View2, Frame1_View1, Frame1_View2, ...]
            # 这样方便后续 reshape T_frames 272
            for t in range(T_frames):
                # View 1 (Third person)
                batch_imgs.append(preprocess_images([pixels[t], pixels_ego[t]]))
                
            
            # 堆叠成 Tensor
            full_batch = torch.stack(batch_imgs) # [T,2, 3, 518, 518]
            
            # -----------------------------------------------------------------
            # 4. 批量推理与几何提取
            # -----------------------------------------------------------------
            # 存储列表
          
            res_depths = []     # Depth Maps
            res_extrinsic = []  # Extrinsics
            res_intrinsic = []  # Intrinsics
            res_depth_conf = []  
            
            with torch.no_grad():
                with torch.cuda.amp.autocast(enabled=True, dtype=torch.bfloat16):
                    num_samples = full_batch.shape[0]
                    mini_batch_size = 1 # 根据显存调整，几张图一起跑
                    
                    for i in range(0, num_samples, mini_batch_size):
                        # A. 模型推理
                        sub_batch = full_batch[i : i + mini_batch_size].to(device) #shape:torch.Size([1, 2, 3, 518, 518])
                        preds = model(sub_batch[0]) # preds 包含 'depth', 'pose_enc' 等
                  


                          # --- 4. Post Processing ---
                        # print("Converting pose encodings...")
                        extrinsic, intrinsic = pose_encoding_to_extri_intri(preds["pose_enc"], sub_batch[0].shape[-2:])
                        preds["extrinsic"] = extrinsic
                        preds["intrinsic"] = intrinsic



                        # Convert all tensors to numpy
                        # print("Moving results to CPU...")
                        for key in preds.keys():
                            if isinstance(preds[key], torch.Tensor):
                                preds[key] = preds[key].cpu().numpy().squeeze(0) # remove batch dim



                    
                        # 获取原始尺寸
                        raw_h, raw_w = preds["depth"].shape[1], preds["depth"].shape[2]
    
                        # # 提取数据 (假设 pred_dict 里是 numpy，如果是 tensor 会被 resize_map 自动处理)
                        # images = pred_dict["images"].transpose(0, 2, 3, 1) # (S, H, W, 3)


                        depth_map = preds["depth"]                     # (S, H, W, 1)
                        depth_conf = preds["depth_conf"]               # (S, H, W)
                        intrinsics_cam = preds["intrinsic"].copy()     # (S, 3, 3) 务必 copy，防止修改原数据
                        extrinsics_cam = preds["extrinsic"]            # (S, 3, 4)


                        # images = sub_batch[0].transpose(0, 2, 3, 1) # (S, H, W, 3)
                        # ====================================================================



                        # --- 2. 核心修改：缩放数据与内参 ---
                        if TARGET_SIZE is not None and (raw_h != TARGET_SIZE[0] or raw_w != TARGET_SIZE[1]):
                            # print(f"检测到尺寸不匹配: 原图({raw_h}x{raw_w}) -> 目标({TARGET_SIZE})，正在执行降采样...")

                            # A. 计算缩放比例
                            scale_h = TARGET_SIZE[0] / raw_h
                            scale_w = TARGET_SIZE[1] / raw_w

                        # B. 缩放 Map 数据 (Image, Depth, Conf)
                        # 注意：images 是 (S, H, W, 3)，depth_map 是 (S, H, W, 1)
                        # images = resize_map(images, target_size, mode='bilinear')
                        # ==================== 【插入代码开始】 ====================
      
                        # ==================== 【插入代码结束】 ====================
                        depth_map = resize_map(depth_map, TARGET_SIZE, mode='bilinear') # 深度图线性插值即可
                        depth_conf = resize_map(depth_conf, TARGET_SIZE, mode='bilinear')

                        # C. 【重要】缩放相机内参 (Intrinsics)
                        # K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
                        # x轴方向乘 scale_w, y轴方向乘 scale_h
                        intrinsics_cam[:, 0, 0] *= scale_w # fx
                        intrinsics_cam[:, 0, 2] *= scale_w # cx
                        intrinsics_cam[:, 1, 1] *= scale_h # fy
                        intrinsics_cam[:, 1, 2] *= scale_h # cy
        
                        res_depths.append(depth_map.astype(np.float32)) # (2, 128, 128, 1)
                        res_extrinsic.append(extrinsics_cam.astype(np.float32))
                        res_intrinsic.append(intrinsics_cam.astype(np.float32))
                        res_depth_conf.append(depth_conf.astype(np.float32))




            # -----------------------------------------------------------------
            # 5. 拼接与重组 (Reshape)
            # -----------------------------------------------------------------
            # 拼接所有 mini-batch
         
            all_depths = np.concatenate(res_depths, axis=0) # (T,2，128, 128,1)
            all_ext = np.concatenate(res_extrinsic, axis=0) # (T,2， 3, 4)
            all_int = np.concatenate(res_intrinsic, axis=0) # (T,2， 3, 3)
            all_depth_conf = np.concatenate(res_depth_conf, axis=0)
            # [2*T, ...] -> [T, 2, ...]
            all_depths = all_depths.reshape(T_frames, 2, 128, 128, 1)
            all_ext = all_ext.reshape(T_frames, 2, 3, 4)
            all_int = all_int.reshape(T_frames, 2, 3, 3)
            all_depth_conf = all_depth_conf.reshape(T_frames, 2, 128, 128)
     
            # View 1 (Third Person)
            # -----------------------------------------------------------------
            # 6. 删除旧Key 并 写入新数据
            # -----------------------------------------------------------------
            for k in KEYS_TO_DELETE:
                if k in obs: del obs[k]

            # View 1 (Index 0)
            obs["vggt_depth"] = all_depths[:, 0]
            obs["vggt_extrinsic"] = all_ext[:, 0]
            obs["vggt_intrinsic"] = all_int[:, 0]
            obs["vggt_depth_conf"] = all_depth_conf[:, 0]

            # View 2 (Index 1)
            obs["vggt_depth_egocentric"] = all_depths[:, 1]
            obs["vggt_extrinsic_egocentric"] = all_ext[:, 1]
            obs["vggt_intrinsic_egocentric"] = all_int[:, 1]
            obs["vggt_depth_conf_egocentric"] = all_depth_conf[:, 1]

            
            pbar.update(T_frames)
        # ---------------------------------------------------------------------
        # 7. 保存新的 PKL
        # ---------------------------------------------------------------------
        with open(out_path, "wb") as f:
            pkl.dump(data, f)
            
        

    pbar.close()


def worker_entry(rank, gpu_id, pkl_paths, args):
    process_pkl_list(
        rank=rank,
        gpu_id=gpu_id,
        pkl_paths=pkl_paths,
        in_dir=args["in_dir"],
        out_dir=args["out_dir"],
    )

def main_multi_gpu(
    in_dir,
    out_dir,
 
  

    gpus=None,
):
    in_dir = Path(in_dir)
    out_dir = Path(out_dir)

    pkl_paths = sorted(in_dir.glob("**/*.pkl"))
    
    if not pkl_paths:
        raise RuntimeError(f"No pkls found under {in_dir}")

    if gpus is None:
        ngpu = torch.cuda.device_count()
        gpus = list(range(ngpu))
    else:
        gpus = list(gpus)

    if len(gpus) == 0:
        raise RuntimeError("No GPUs available. Set CUDA_VISIBLE_DEVICES or pass gpus=[...].")

    chunks = split_round_robin([str(p) for p in pkl_paths], len(gpus))

# [FIX] 更新 args 字典，移除 clip 相关，加入 vggt 相关
    args = dict(
        in_dir=str(in_dir),
        out_dir=str(out_dir),
     
   
    )

    # CUDA + 多进程推荐 spawn
    mp.set_start_method("spawn", force=True)

    procs = []
    for rank, gpu_id in enumerate(gpus):
        plist = chunks[rank]
        if not plist:
            continue
        p = mp.Process(target=worker_entry, args=(rank, gpu_id, plist, args))
        p.start()
        procs.append(p)

    for p in procs:
        p.join()


if __name__ == "__main__":
    
    
    main_multi_gpu(
        in_dir="/workplace/BAKU-main/expert_demos/libero10_rgbdcam_CLIPSEG/libero_10",
        out_dir="/workplace/BAKU-main/expert_demos/libero10_vggt_CLIPSEG/libero_10",
        gpus=[0,0,2,4,4,5,5,6,6,7]  # 指定 GPU
        # gpus=[0]  # 指定 GPU
        # gpus=[1]
    )
