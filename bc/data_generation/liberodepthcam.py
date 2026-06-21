import os
import h5py
import pickle as pkl
import numpy as np
from pathlib import Path

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import torch
from sentence_transformers import SentenceTransformer
# import debugpy
# try:
#     # debugpy.connect(("127.0.0.1", 9509))
#     # 5678 is the default attach port in the VS Code debug configurations. Unless a host and port are specified, host defaults to 127.0.0.1
#     debugpy.listen(("localhost", 9505))
#     print("Waiting for debugger attach")
#     debugpy.wait_for_client()
# except Exception as e:
#     pass

DATASET_PATH = Path("/workplace/BC-main/LIBERO-master/dataset/datasets")
BENCHMARKS = ["libero_10"]
SAVE_DATA_PATH = Path("/workplace/BC-main/expert_demos/libero10_rgbdcamtest")



# # BENCHMARKS = ["libero_10", "libero_90"]
# BENCHMARKS = ["libero_10"]

img_size = (128, 128)

# create save directory
SAVE_DATA_PATH.mkdir(parents=True, exist_ok=True)

# benchmark for suite
benchmark_dict = benchmark.get_benchmark_dict()

from transformers import AutoTokenizer, AutoModel





# load sentence transformer
lang_model = SentenceTransformer("/workplace/BC-main/sentence-transformers/all-MiniLM-L6-v2")

# Total number of tasks
num_tasks = 0
for benchmark in BENCHMARKS:
    benchmark_path = DATASET_PATH / benchmark
    num_tasks += len(list(benchmark_path.glob("*.hdf5")))

tasks_stored = 0

def depthimg2Meters(sim, depth):
    extent = sim.model.stat.extent
    near = sim.model.vis.map.znear * extent
    far = sim.model.vis.map.zfar * extent
    image = near / (1 - depth * (1 - near / far))
    return image

for benchmark in BENCHMARKS:
    print(f"############################# {benchmark} #############################")
    # import ipdb; ipdb.set_trace()
    benchmark_instance = benchmark_dict["libero_10"]()
    num_tasks = benchmark_instance.get_num_tasks()
    datasets_default_path = '/workplace/BC-main/LIBERO-master/dataset/datasets'
    all_demo_files = [os.path.join(datasets_default_path, benchmark_instance.get_task_demonstration(i)) for i in range(num_tasks)]
    # idxs = [65,66,67,68,69,70,71,72]
    # ## demo to be extracted to images from hdf5
    # demo_files = [all_demo_files[idx] for idx in idxs]

    save_benchmark_path = SAVE_DATA_PATH / benchmark
    save_benchmark_path.mkdir(parents=True, exist_ok=True)

    # Init env benchmark suite
    task_suite = benchmark_dict[benchmark]()

    for task_file in benchmark_path.glob("*.hdf5"):
    # for task_file in demo_files:
        print(f"Processing {tasks_stored+1}/{num_tasks}: {task_file}")
        data = h5py.File(task_file, "r")["data"]

        # Init env
        task_name = str(task_file).split("/")[-1][:-10]
        # get task id from list of task names
        task_id = task_suite.get_task_names().index(task_name)
        # create environment
        task = task_suite.get_task(task_id)
        task_name = task.name
        task_bddl_file = os.path.join(
            get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
        )
        env_args = {
            "bddl_file_name": task_bddl_file,
            "camera_heights": img_size[0],
            "camera_widths": img_size[1],
            "camera_depths": True,
        }
        env = OffScreenRenderEnv(**env_args)
        obs = env.reset()
        render_image = obs["agentview_image"][::-1, :]

        observations = []
        states = []
        actions = []
        rewards = []
        # import ipdb; ipdb.set_trace()
        for demo in data.keys():
        # for demo in list(data.keys())[:20]:
            print(f"Processing {demo}")

            demo_data = data[demo]

            observation = {}
            observation["robot_states"] = np.array(
                demo_data["robot_states"], dtype=np.float32
            )

            # render image offscreen
            pixels, depths, depths2m = [], [], []
            pixels_ego, depths_ego, depths_ego2m = [], [], []
            joint_states, eef_states, gripper_states = [], [], []
            agentview_intrinsic_list,  agentview_extrinsic_list,  eye_in_hand_intrinsic_list, eye_in_hand_extrinsic_list = [], [],[], []
            agentview_projection_mat_list, eye_in_hand_projection_mat_list = [], []
            agentview_image_wh_list, eye_in_hand_image_wh_list = [], []
            for i in range(len(demo_data["states"])):
                obs = env.regenerate_obs_from_state(demo_data["states"][i])
                img = obs["agentview_image"][::-1]
                img_ego = obs["robot0_eye_in_hand_image"][::-1]

                # import ipdb; ipdb.set_trace()
                joint_state = obs["robot0_joint_pos"]
                eef_state = np.concatenate(
                    [obs["robot0_eef_pos"], obs["robot0_eef_quat"]]
                )
                gripper_state = obs["robot0_gripper_qpos"]
                depth = env.sim.render(width=img_size[1], height=img_size[0], camera_name = "agentview", depth=True)[1][::-1]
                #test
                rgb = env.sim.render(width=img_size[1], height=img_size[0], camera_name = "agentview", depth=True)[0][::-1]
                depth_normalized = (depth - np.min(depth)) / (np.max(depth) - np.min(depth))  # Normalize to [0, 1]
                depth2m = depthimg2Meters(env.sim, depth)

                depth_ego = env.sim.render(width=img_size[1], height=img_size[0], camera_name = "robot0_eye_in_hand", depth=True)[1][::-1]
                depdepth_ego2m = depthimg2Meters(env.sim, depth_ego)
                
                # append
                pixels.append(img)
                # depths.append(depth_normalized)
                depths.append(depth)
                depths2m.append(depth2m)

                pixels_ego.append(img_ego)

                depths_ego.append(depth_ego)
                depths_ego2m.append(depdepth_ego2m)

                joint_states.append(joint_state)
                eef_states.append(eef_state)
                gripper_states.append(gripper_state)

                # ===== 获取 agentview 相机的 intrinsic/extrinsic =====
                cam_name = "agentview"
                cam_id = env.sim.model.camera_name2id(cam_name)
                width, height = img_size[1], img_size[0]
                fovy = env.sim.model.cam_fovy[cam_id]
                fovy_rad = np.deg2rad(fovy)
                f_y = height / (2 * np.tan(fovy_rad / 2))
                f_x = f_y
                c_x = width / 2.0
                c_y = height / 2.0
                agentview_intrinsic = np.array([
                    [f_x, 0, c_x],
                    [0, f_y, c_y],
                    [0,   0,   1],
                ], dtype=np.float32)

                # 获取 robot0_eye_in_hand 相机的 pose（extrinsic）
                cam_name = "agentview"
                cam_id = env.sim.model.camera_name2id(cam_name)

                # MuJoCo中，相机的位置和方向在 sim.data.cam_xpos 和 sim.data.cam_xmat
                cam_pos = env.sim.data.cam_xpos[cam_id]      # 相机在world下的位置
                cam_rotmat = env.sim.data.cam_xmat[cam_id].reshape(3, 3)  # 相机在world下的旋转

                # 可能需要额外的旋转补偿，见前文讨论（如x轴180°，需根据你的坐标定义决定加不加）
                # 如果你不确定，先不加，后续发现深度/点云不对再调

                
                agentview_extrinsic = np.eye(4)
                agentview_extrinsic[:3, :3] = cam_rotmat
                agentview_extrinsic[:3, 3] = cam_pos
                camera_axis_correction = np.array(
                    [[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
                )
                agentview_extrinsic = agentview_extrinsic @ camera_axis_correction
                
                agentview_intrinsic_4x4 = np.eye(4, dtype=np.float32)
                agentview_intrinsic_4x4[:3, :3] = agentview_intrinsic
                agentview_projection_mat = agentview_intrinsic_4x4 @ agentview_extrinsic

                # ===== 获取 robot0_eye_in_hand 动态 extrinsic =====
                cam_name = "robot0_eye_in_hand"
                cam_id = env.sim.model.camera_name2id(cam_name)
                # intrinsic 和 agentview 的算法类似（一般只算一次即可）
                fovy = env.sim.model.cam_fovy[cam_id]
                fovy_rad = np.deg2rad(fovy)
                f_y = height / (2 * np.tan(fovy_rad / 2))
                f_x = f_y
                c_x = width / 2.0
                c_y = height / 2.0
                eye_in_hand_intrinsic = np.array([
                    [f_x, 0, c_x],
                    [0, f_y, c_y],
                    [0,   0,   1],
                ], dtype=np.float32)
                # 动态 extrinsic: 必须每次都从 sim.data 取！
                # 获取当前step的pose
                # 这一步依赖于 LIBERO / robosuite 环境，通常可用 site 或 body 变换
                # 这里以最通用的方式举例（请结合你实际环境确认 get_site_xpos/get_site_xmat 的用法）

                # 1. 获取 camera mount 在 base/world 下的变换（位置/朝向）：
                # 2. 或直接通过 sim.data.get_site_xpos + get_site_xmat


                # 获取 robot0_eye_in_hand 相机的 pose（extrinsic）
                cam_name = "robot0_eye_in_hand"
                cam_id = env.sim.model.camera_name2id(cam_name)

                # MuJoCo中，相机的位置和方向在 sim.data.cam_xpos 和 sim.data.cam_xmat
                cam_pos = env.sim.data.cam_xpos[cam_id]      # 相机在world下的位置
                cam_rotmat = env.sim.data.cam_xmat[cam_id].reshape(3, 3)  # 相机在world下的旋转

                # 可能需要额外的旋转补偿，见前文讨论（如x轴180°，需根据你的坐标定义决定加不加）
                # 如果你不确定，先不加，后续发现深度/点云不对再调

                
                eye_in_hand_extrinsic = np.eye(4)
                eye_in_hand_extrinsic[:3, :3] = cam_rotmat
                eye_in_hand_extrinsic[:3, 3] = cam_pos
                camera_axis_correction = np.array(
                                    [[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
                                )
                eye_in_hand_extrinsic = eye_in_hand_extrinsic @ camera_axis_correction
                
                eye_in_hand_intrinsic_4x4 = np.eye(4, dtype=np.float32)
                eye_in_hand_intrinsic_4x4[:3, :3] = eye_in_hand_intrinsic
                eye_in_hand_projection_mat = eye_in_hand_intrinsic_4x4 @ eye_in_hand_extrinsic

                # --- 存下来，方法1：所有step打包到列表（推荐，和pixels同步） ---
                agentview_intrinsic_list.append(agentview_intrinsic_4x4)        # 其实静态可只存一份
                agentview_extrinsic_list.append(agentview_extrinsic)        # 静态可只存一份
                
                eye_in_hand_intrinsic_list.append(eye_in_hand_intrinsic_4x4)    # 一般只算一次
                eye_in_hand_extrinsic_list.append(eye_in_hand_extrinsic)    # 动态每步都要

                agentview_projection_mat_list.append(agentview_projection_mat)
                eye_in_hand_projection_mat_list.append(eye_in_hand_projection_mat)
                agentview_image_wh_list.append([height, width]) 
                eye_in_hand_image_wh_list.append([height, width])

            observation["pixels"] = np.array(pixels, dtype=np.uint8)
            observation["depths"] = np.array(depths, dtype=np.float32)
            observation["depths2m"] = np.array(depths2m, dtype=np.float32)

            observation["pixels_egocentric"] = np.array(pixels_ego, dtype=np.uint8)
            observation["depths_egocentric"] = np.array(depths_ego, dtype=np.float32)
            observation["depths_egocentric2m"] = np.array(depths_ego2m, dtype=np.float32)


            observation["joint_states"] = np.array(joint_states, dtype=np.float32)
            observation["eef_states"] = np.array(eef_states, dtype=np.float32)
            observation["gripper_states"] = np.array(gripper_states, dtype=np.float32)
            ###########
            observation["agentview_intrinsic"] = np.array(agentview_intrinsic_list, dtype=np.float32)
            observation["agentview_extrinsic"] = np.array(agentview_extrinsic_list, dtype=np.float32)
            
            observation["eye_in_hand_intrinsic"] = np.array(eye_in_hand_intrinsic_list, dtype=np.float32)
            observation["eye_in_hand_extrinsic"] = np.array(eye_in_hand_extrinsic_list, dtype=np.float32)
            
            observation["agentview_projection_mat"] = np.array(agentview_projection_mat_list, dtype=np.float32)  # (T, 4, 4)
            observation["agentview_image_wh"] = np.array(agentview_image_wh_list, dtype=np.float32)              # (T, 2)
            observation["eye_in_hand_projection_mat"] = np.array(eye_in_hand_projection_mat_list, dtype=np.float32)  # (T, 4, 4)
            observation["eye_in_hand_image_wh"] = np.array(eye_in_hand_image_wh_list, dtype=np.float32)              # (T, 2)
          
            observations.append(observation)

            states.append(np.array(demo_data["states"], dtype=np.float32))
            actions.append(np.array(demo_data["actions"], dtype=np.float32))
            rewards.append(np.array(demo_data["rewards"], dtype=np.float32))
            
        # inputs = tokenizer(env.language_instruction, return_tensors='pt', padding=True, truncation=True)
        # outputs = lang_model(**inputs)
        # last_hidden_state = outputs.last_hidden_state
        # task_emb = last_hidden_state[:, 0, :]  # 选取 [CLS] token 的隐藏状态作为文本的表示

        # save data
        save_data_path = save_benchmark_path / (
            str(task_file).split("/")[-1][:-10] + ".pkl"
        )
        with open(save_data_path, "wb") as f:
            pkl.dump(
                {
                    "observations": observations,
                    "states": states,
                    "actions": actions,
                    "rewards": rewards,
                    "task_emb": lang_model.encode(env.language_instruction),
                    # "task_emb": task_emb,
                },
                f,
            )
        print(f"Saved to {str(save_data_path)}")
        
        tasks_stored += 1
