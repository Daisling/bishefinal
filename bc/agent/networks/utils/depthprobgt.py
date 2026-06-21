import numpy as np
import torch

class DepthProbLabelGenerator():
    def __init__(
        self,
        max_depth=5,
        min_depth=0.01,
        num_depth=64,
        stride=[8],
        origin_stride=1,
    ):
        self.max_depth = max_depth
        self.min_depth = min_depth
        self.num_depth = num_depth
        self.stride = [x//origin_stride for x in stride]
        self.origin_stride = origin_stride

    def transform(self, input_dict):
        depth = input_dict.cpu().numpy() #读取原始深度图像，shape 通常为 (B, 1, H, W)。
       
        depth = np.clip(
            depth,
            a_min=self.min_depth,
            a_max=self.max_depth,
        )#保证深度数值落在[min, max]区间，避免极值。
        depth_anchor = np.linspace(
            self.min_depth, self.max_depth, self.num_depth)[:, None, None] #生成一组“深度锚点/bin中心”，shape为(num_depth, 1, 1)。
        distance = np.abs(depth - depth_anchor) # 比如 num_depth=64，就生成64个均匀分布的深度中心。
        #- 计算每个像素与每个bin的距离。mask形状和distance一样，表示是否距离在一个bin宽度内。
        mask = distance < (depth_anchor[1] - depth_anchor[0]) #找出每个像素“属于”哪个bin（最近的那个bin）
        depth_gt = np.where(mask, depth_anchor, 0) #把距离小于bin宽度的anchor填入，其余填0。也就是每个像素只有一个（或少数）bin被激活
        y = depth_gt.sum(axis=1, keepdims=True) - depth_gt #这里 y 其实等价于“当前像素除了自身之外其它bin的锚点和”。
        #用于后面计算soft label的归一化。
        # 去除无效深度点（如空白/无回波/传感器未测到的地方）。
        depth_valid_mask = depth > 0
#         - 对于刚好落在bin上的像素，就是one-hot；
# - 落在两个bin中间的像素，在左右两个bin之间线性插值，近似连续。
# - 这也是 DORN（深度顺序回归网络）/LeReS等“ordinal regression”思想。
        depth_prob_gt = np.where( #对每个像素，计算soft label。对于激活bin（mask为True），
            (depth_gt != 0) & depth_valid_mask,
            (depth - y) / (depth_gt - y),
            0,
        )#shape:(2, 64, 128, 128)
        views, _, H, W = depth.shape
        gt = []
        gt_map = []
        for s in self.stride:
    # - 变为 `B, num_depth, H//s, s, W//s, s`
    # - （每 `s x s` 个像素变成一个“块”）
            gt_tmp = np.reshape(
                depth_prob_gt, (views, self.num_depth, H//s, s, W//s, s))
            gt_tmp = gt_tmp.sum(axis=-1).sum(axis=3)
#同理，把有效像素的mask也降采样，对应位置求和。
            mask_tmp = depth_valid_mask.reshape(views, 1, H//s, s, W//s, s)
            mask_tmp = mask_tmp.sum(axis=-1).sum(axis=3)
            #对每个block做归一化，避免block内无效像素导致均值异常。
            # 至少除以1，防止除0。
            gt_tmp /= np.clip(mask_tmp, a_min=1, a_max=None)
            # gt_map.append(np.transpose(gt_tmp, (0, 2, 3, 1)))
            # 展平成一维特征点序列，和Transformer/FPN等“flatten patch”对齐。
            # 保证每个位置的标签能和特征 map 直接对齐监督。
            gt_tmp = gt_tmp.reshape(views, self.num_depth, -1)
            gt_tmp = np.transpose(gt_tmp, (0, 2, 1))
            gt.append(gt_tmp)

        gt = np.concatenate(gt, axis=1)
        gt = np.clip(gt, a_min=0.0, a_max=1.0)
        input_dict= torch.from_numpy(gt).to(
            input_dict)
        return input_dict
    

    def transformts(self, input_tensor):
        device = input_tensor.device
        dtype = input_tensor.dtype
        # 1. 裁剪深度值
        depth = torch.clamp(input_tensor, self.min_depth, self.max_depth)  # (B, 1, H, W)

        # 2. 生成深度anchor
        depth_anchor = torch.linspace(
            self.min_depth, self.max_depth, self.num_depth, device=device, dtype=dtype
        ).view(1, self.num_depth, 1, 1)  # (1, num_depth, 1, 1)

        # 3. 计算距离和mask
        depth_bin = depth.expand(-1, self.num_depth, -1, -1)  # (B, num_depth, H, W)
        distance = torch.abs(depth_bin - depth_anchor)         # (B, num_depth, H, W)
        bin_width = (self.max_depth - self.min_depth) / (self.num_depth - 1)
        mask = distance < bin_width                        # (B, num_depth, H, W)

        # 4. 深度bin映射
        depth_gt = torch.where(mask, depth_anchor, torch.zeros_like(depth_bin))  # (B, num_depth, H, W)
        y = depth_gt.sum(dim=1, keepdim=True) - depth_gt  # (B, num_depth, H, W)

        # 5. 有效深度mask（只有一层，不要 expand）
        depth_valid_mask_1 = (input_tensor > 0).float()  # (B, 1, H, W)
        depth_valid_mask = depth_valid_mask_1.expand(-1, self.num_depth, -1, -1)

        # 6. soft label
        numerator = (depth_bin - y)
        denominator = (depth_gt - y)
        denominator = torch.where(denominator == 0, torch.ones_like(denominator), denominator)
        depth_prob_gt = torch.where(
            (depth_gt != 0) & depth_valid_mask.bool(),
            numerator / denominator,
            torch.zeros_like(depth_bin)
        )  # (B, num_depth, H, W)

        gt = []
        B, C, H, W = depth_prob_gt.shape
        for s in self.stride:
            gt_tmp = depth_prob_gt.view(B, C, H // s, s, W // s, s)
            gt_tmp = gt_tmp.sum(-1).sum(3)
            # 用单通道mask降采样
            mask_tmp = depth_valid_mask_1.view(B, 1, H // s, s, W // s, s)
            mask_tmp = mask_tmp.sum(-1).sum(3)
            gt_tmp = gt_tmp / torch.clamp(mask_tmp, min=1.0)
            gt_tmp = gt_tmp.permute(0, 2, 3, 1).reshape(B, -1, C)
            gt.append(gt_tmp)

        gt = torch.cat(gt, dim=1)  # (B, N_patch, num_depth)
        gt = torch.clamp(gt, 0.0, 1.0)
        return gt

# # ====== 示例测试 ======
# if __name__ == "__main__":
#     # 假设 (B, 1, H, W) 输入
#     B, H, W = 2, 128, 128
#     np.random.seed(0)
#     depth = np.random.uniform(0.01, 5.0, size=(B, 1, H, W))
#     input_dict = torch.from_numpy(depth).float()
#     gen = DepthProbLabelGenerator(
#         max_depth=5.0, min_depth=0.01, num_depth=64, stride=[8]
#     )
#     out = gen.transform(input_dict)
#     print(out.shape)  # (2, 16384, 64)，16384=128*128
import numpy as np
import torch

# ============ 你的 DepthProbLabelGenerator 略... ==============

# 已经写好你的类：DepthProbLabelGenerator

if __name__ == "__main__":
    # 随机生成输入 (B, 1, H, W)
    B, H, W = 2, 128, 128
    np.random.seed(42)
    depth_np = np.random.uniform(0.01, 5.0, size=(B, 1, H, W)).astype(np.float32)
    input_dict = torch.from_numpy(depth_np).float()

    gen = DepthProbLabelGenerator(
        max_depth=5.0, min_depth=0.01, num_depth=64, stride=[8]
    )

    # numpy 版本输出
    out_np = gen.transform(input_dict)           # (B, N_patch, num_depth)
    # torch 版本输出
    out_torch = gen.transformts(input_dict)      # (B, N_patch, num_depth)

    # 转成 numpy，比较
    arr_np = out_np.cpu().numpy()
    arr_torch = out_torch.cpu().numpy()

    print("Shape一致？", arr_np.shape, arr_torch.shape, np.all(arr_np.shape == arr_torch.shape))
    # 误差分析
    abs_diff = np.abs(arr_np - arr_torch)
    print("最大绝对误差：", abs_diff.max())
    print("均方误差：", np.mean((arr_np - arr_torch)**2))
    print("所有值都极近似？", np.allclose(arr_np, arr_torch, atol=1e-6))

    # 可以挑一个像素看一下
    print("样例对比: arr_np[0,0,:3] =", arr_np[0,0,:3], " arr_torch[0,0,:3] =", arr_torch[0,0,:3])
