import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from pointnet2_ops import pointnet2_utils


def project_topk_idx_to_world_3d(
    topk_idx,           # (Bt, Nq)
    depth,              # (Bt, 1, H_d, W_d) or (Bt, H_d, W_d)
    intrinsic,          # (Bt, 4, 4)
    extrinsic,          # (Bt, 4, 4)
    image_wh,           # (Bt, 2)
    feature_hw,         # (H_f, W_f)
    device=None
):
    """
    与 uniform_sample_and_project_to_world_3d_tensor 完全一致的反投影方式，
    区别是 pixel 坐标来自 topk_idx，而不是 uniform grid。

    返回:
        centers_3d_world (Bt, Nq, 3)
    """

    if device is None:
        device = depth.device


    # ----- depth shape -----
    if depth.ndim == 4:
        depth = depth.squeeze(1)   # (Bt, H_d, W_d)

   # ----- 相机 / 分辨率 shape 统一 -----
    # image_wh: (Bt, 2) or (Bt, 1, 2)
    if image_wh.ndim == 3:
        image_wh = image_wh[:, 0]         # -> (Bt, 2)

    if intrinsic.ndim == 4:
        intrinsic = intrinsic[:, 0]       # -> (Bt, 4, 4)
    if extrinsic.ndim == 4:
        extrinsic = extrinsic[:, 0]       # -> (Bt, 4, 4)


    # ----- unpack -----
    Bt, Nq = topk_idx.shape
    H_f, W_f = feature_hw
    _, H_d, W_d = depth.shape




    # ----- feature idx → feature 2D coords -----
    # 不加 0.5，保持 pixel-corner 语义
    u_f = torch.remainder(topk_idx, W_f)                                # (Bt, Nq)
    v_f = torch.div(topk_idx, W_f, rounding_mode='floor')               # (Bt, Nq)

    # ----- feature coords → original image coords -----
    img_w = image_wh[:, 0:1]    # (Bt, 1)
    img_h = image_wh[:, 1:2]    # (Bt, 1)

    # corner-based 映射
    u_px = u_f.float() / W_f * img_w                                   # (Bt, Nq)
    v_px = v_f.float() / H_f * img_h                                   # (Bt, Nq)

    # ----- sample depth -----
    u_int = u_px.long().clamp(0, W_d - 1)                              # (Bt, Nq)
    v_int = v_px.long().clamp(0, H_d - 1)                              # (Bt, Nq)

    batch_idx = torch.arange(Bt, device=device)[:, None]               # (Bt, 1)
    d = depth[batch_idx, v_int, u_int]                                 # (Bt, Nq)

    # ----- camera intrinsics -----
    fx = intrinsic[:, 0, 0].unsqueeze(1)                                # (Bt, 1)
    fy = intrinsic[:, 1, 1].unsqueeze(1)
    cx = intrinsic[:, 0, 2].unsqueeze(1)
    cy = intrinsic[:, 1, 2].unsqueeze(1)

    # ----- Backproject: pixel → camera coords -----
    x = (u_px - cx) * d / fx
    y = (v_px - cy) * d / fy
    z = d                                                              # (Bt, Nq)
    centers_3d_cam = torch.stack([x, y, z], dim=-1)                   # (Bt, Nq, 3)

    # ----- camera → world coords -----
    ones = torch.ones_like(z)
    homo = torch.cat([centers_3d_cam, ones.unsqueeze(-1)], dim=-1)    # (Bt, Nq, 4)
    centers_3d_world = torch.bmm(homo, extrinsic.transpose(1, 2))     # (Bt, Nq, 4)
    centers_3d_world = centers_3d_world[:, :, :3]                     # (Bt, Nq, 3)

    return centers_3d_world


def uniform_sample_and_project_to_world_3d(depth, intrinsic, extrinsic, rgb, device='cpu', spatial_shape=(16, 16)):
    """
    输入：depth(H, W), intrinsic(3, 3), extrinsic(4, 4), rgb(H, W, 3)
    输出：均匀采样后的像素反投影到世界坐标下的3D点
    """
    image_wh = [rgb.shape[1], rgb.shape[0]]
    spatial_shapes = [torch.tensor(spatial_shape, device=device)]

    pixels = []
    for shape in spatial_shapes:
        stride_x = image_wh[0] / shape[1]
        stride_y = image_wh[1] / shape[0]
        u = torch.linspace(0, image_wh[0] - stride_x, shape[1], device=device)
        v = torch.linspace(0, image_wh[1] - stride_y, shape[0], device=device)
        u = u[None].expand(shape[0], -1)
        v = v[:, None].expand(-1, shape[1])
        uv = torch.stack([u, v], dim=-1).reshape(-1, 2)
        pixels.append(uv)
    pixels = torch.cat(pixels, dim=0)  # [N, 2]

    depth_map = torch.from_numpy(depth).float().to(device)
    u_int = pixels[:, 0].long().clamp(0, depth_map.shape[1] - 1)
    v_int = pixels[:, 1].long().clamp(0, depth_map.shape[0] - 1)
    d = depth_map[v_int, u_int]

    intrinsic_torch = torch.from_numpy(intrinsic).float().to(device)
    fx, fy = intrinsic_torch[0, 0], intrinsic_torch[1, 1]
    cx, cy = intrinsic_torch[0, 2], intrinsic_torch[1, 2]

    x = (pixels[:, 0] - cx) * d / fx
    y = (pixels[:, 1] - cy) * d / fy
    z = d
    centers_3d = torch.stack([x, y, z], dim=-1)  # [N, 3]

    # === 世界坐标变换 ===
    extrinsic_torch = torch.from_numpy(extrinsic).float().to(device)
    homo_3d = torch.cat([centers_3d, torch.ones_like(centers_3d[:, :1])], dim=1)  # [N, 4]
    centers_3d_world = (extrinsic_torch @ homo_3d.T).T[:, :3]  # [N, 3]

    return centers_3d_world


def uniform_sample_and_project_to_world_3d_tensor(
    depth, intrinsic, extrinsic, image_wh, spatial_shape=(16, 16), device=None, dtype=None
):
    """
    depth: (B, H, W) or (B, 1, H, W)
    intrinsic: (B, 4, 4) or (B, 1, 4, 4)
    extrinsic: (B, 4, 4) or (B, 1, 4, 4)
    image_wh: (B, 2) or (B, 1, 2)
    返回: (B, N, 3)
    """
    if depth.ndim == 4:
        depth = depth.squeeze(1)  # (B, H, W)
    B, H, W = depth.shape
    if image_wh.ndim == 3:
        image_wh = image_wh[:, 0]  # (B, 2)
    if intrinsic.ndim == 4:
        intrinsic = intrinsic[:, 0]  # (B, 4, 4)
    if extrinsic.ndim == 4:
        extrinsic = extrinsic[:, 0]  # (B, 4, 4)

    pixels = []
    # ---- 采样与 get_pts 一致，只用第0个view的wh ----
    w = float(image_wh[0, 0])  # 宽
    h = float(image_wh[0, 1])  # 高
    for shape in [torch.tensor(spatial_shape, device=device)]: #这里先写死得了
        stride_x = w / shape[1]
        stride_y = h / shape[0]
        u = torch.linspace(0, w - stride_x, shape[1], device=device, dtype=dtype)
        v = torch.linspace(0, h - stride_y, shape[0], device=device, dtype=dtype)
        u = u[None].expand(shape[0], -1)
        v = v[:, None].expand(-1, shape[1])
        uv = torch.stack([u, v], dim=-1).reshape(-1, 2)
        pixels.append(uv)
    pixels = torch.cat(pixels, dim=0)  # (N, 2)

    N = pixels.shape[0]
    pixels = pixels.unsqueeze(0).expand(B, N, 2)  # (B, N, 2)

    # 从深度图采样
    u_int = pixels[:, :, 0].long().clamp(0, W - 1)
    v_int = pixels[:, :, 1].long().clamp(0, H - 1)
    d = depth[torch.arange(B)[:, None], v_int, u_int]  # (B, N)

    # 相机参数
    fx, fy = intrinsic[:, 0, 0], intrinsic[:, 1, 1]
    cx, cy = intrinsic[:, 0, 2], intrinsic[:, 1, 2]
    fx = fx[:, None]
    fy = fy[:, None]
    cx = cx[:, None]
    cy = cy[:, None]

    x = (pixels[:, :, 0] - cx) * d / fx
    y = (pixels[:, :, 1] - cy) * d / fy
    z = d
    centers_3d = torch.stack([x, y, z], dim=-1)  # (B, N, 3)

    # === 世界坐标变换 ===
    ones = torch.ones_like(z)
    homo_3d = torch.cat([centers_3d, ones.unsqueeze(-1)], dim=-1)  # (B, N, 4)
    centers_3d_world = torch.bmm(homo_3d, extrinsic.transpose(1, 2))  # (B, N, 4)
    centers_3d_world = centers_3d_world[:, :, :3]  # (B, N, 3)

    return centers_3d_world

#感觉主要是这个
class PCGroupEncoder(nn.Module):  # Embedding module
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

        self.first_conv = nn.Sequential(
            nn.Conv1d(self.input_size, 128, 1),
            # nn.BatchNorm1d(128),
            nn.GroupNorm(16, 128),   # 128/16=8 每组8通道
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, 1)
        )
        self.second_conv = nn.Sequential(
            nn.Conv1d(512, 512, 1),
            # nn.BatchNorm1d(512),
            nn.GroupNorm(32, 512),   # 512/32=16 每组16通道
            nn.ReLU(inplace=True),
            nn.Conv1d(512, self.output_size, 1)
        )

    def forward(self, point_groups):
        '''
            point_groups : B G N 3
            -----------------
            feature_global : B G C
        '''
        bs, g, n, dim = point_groups.shape
        point_groups = point_groups.reshape(bs * g, n, dim)
        # encoder
        feature = self.first_conv(point_groups.transpose(2, 1))  # (b*g, 256, n)
        feature_global = torch.max(feature, dim=2, keepdim=True)[0]  # (b*g, 256, 1)
        feature = torch.cat([feature_global.expand(-1, -1, n), feature], dim=1)  # (b*g, 512, n)
        feature = self.second_conv(feature)  # (b*g, output_size, n)
        feature_global = torch.max(feature, dim=2, keepdim=False)[0]  # (b*g, output_size)
        return feature_global.reshape(bs, g, self.output_size)


class WeightedPCGroupEncoder(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        # input_size 变为 7 (XYZ(3) + RGB(3) + Score(1))
        # 或者 input_size=6, score 单独传进来
        self.input_size = input_size 
        self.output_size = output_size

        # 第一层卷积提取几何+颜色特征
        # 输入通道我们假设是 6 (XYZ+RGB)，Score 单独处理
        self.first_conv = nn.Sequential(
            nn.Conv1d(6, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, 1)
        )
        
        self.second_conv = nn.Sequential(
            nn.Conv1d(512, 512, 1), # 256(global) + 256(local)
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, self.output_size, 1)
        )

    def forward(self, point_groups, group_scores):
        '''
        point_groups : (B, G, K, 6)  [XYZ, RGB]
        group_scores : (B, G, K, 1)  [Semantic Score]
        '''
        bs, g, k, dim = point_groups.shape
        
        # Reshape for Conv1d
        # (B*G, 6, K)
        pg_flat = point_groups.reshape(bs * g, k, dim).transpose(2, 1) 
        # (B*G, 1, K)
        scores_flat = group_scores.reshape(bs * g, k, 1).transpose(2, 1)

        # 1. 提取基础特征
        feature = self.first_conv(pg_flat)  # (B*G, 256, K)

        # 2. 【关键步骤】语义加权 (Semantic Gating)
        # 将分数乘到特征上。如果 score 是 0~1，低分点特征变小，Max Pooling 时不容易被选中
        # 也可以加一个小的 residual 避免梯度消失: feature = feature * (0.1 + 0.9 * scores_flat)
        feature = feature * scores_flat  # (B*G, 256, K)

        # 3. Global Pooling
        feature_global = torch.max(feature, dim=2, keepdim=True)[0]  # (B*G, 256, 1)

        # 4. Concatenate Global + Local
        feature = torch.cat([feature_global.expand(-1, -1, k), feature], dim=1)  # (B*G, 512, K)
        
        # 5. Second Conv
        feature = self.second_conv(feature)  # (B*G, Output, K)
        
        # 6. Final Pooling (再次加权或者直接Max)
        # 这里最后一次池化前，通常特征已经融合了，直接Max即可
        feature_final = torch.max(feature, dim=2, keepdim=False)[0] # (B*G, Output)
        
        return feature_final.reshape(bs, g, self.output_size)
    


class WeightedPCGroupEncoder2(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        # input_size 变为 7 (XYZ(3) + RGB(3) + Score(1))
        # 或者 input_size=6, score 单独传进来
        self.input_size = input_size 
        self.output_size = output_size

        # 第一层卷积提取几何+颜色特征
        # 输入通道我们假设是 6 (XYZ+RGB)，Score 单独处理
        self.first_conv = nn.Sequential(
            nn.Conv1d(6, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, 1)
        )
        
        self.second_conv = nn.Sequential(
            nn.Conv1d(512, 512, 1), # 256(global) + 256(local)
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, self.output_size, 1)
        )

    def forward(self, point_groups, group_scores):
        '''
        point_groups : (B, G, K, 6)  [XYZ, RGB]
        group_scores : (B, G, K, 1)  [Semantic Score]
        '''
        bs, g, k, dim = point_groups.shape
        
        # Reshape for Conv1d
        # (B*G, 6, K)
        pg_flat = point_groups.reshape(bs * g, k, dim).transpose(2, 1) 
        # (B*G, 1, K)
        scores_flat = group_scores.reshape(bs * g, k, 1).transpose(2, 1)

        # 1. 提取基础特征
        feature = self.first_conv(pg_flat)  # (B*G, 256, K)

        # 2. 【关键步骤】语义加权 (Semantic Gating)
        # 将分数乘到特征上。如果 score 是 0~1，低分点特征变小，Max Pooling 时不容易被选中
        # 也可以加一个小的 residual 避免梯度消失: feature = feature * (0.1 + 0.9 * scores_flat)
        feature = feature + feature * scores_flat  # (B*G, 256, K)

        # 3. Global Pooling
        feature_global = torch.max(feature, dim=2, keepdim=True)[0]  # (B*G, 256, 1)

        # 4. Concatenate Global + Local
        feature = torch.cat([feature_global.expand(-1, -1, k), feature], dim=1)  # (B*G, 512, K)
        
        # 5. Second Conv
        feature = self.second_conv(feature)  # (B*G, Output, K)
        
        # 6. Final Pooling (再次加权或者直接Max)
        # 这里最后一次池化前，通常特征已经融合了，直接Max即可
        feature_final = torch.max(feature, dim=2, keepdim=False)[0] # (B*G, Output)
        
        return feature_final.reshape(bs, g, self.output_size)
 


# --- 基础工具 ---
def depth_to_pointcloud_colored(depth, rgb, intrinsic, extrinsic=None):
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    u = u.flatten()
    v = v.flatten()
    d = depth.flatten()
    x = (u - intrinsic[0,2]) * d / intrinsic[0,0]
    y = (v - intrinsic[1,2]) * d / intrinsic[1,1]
    z = d
    xyz_cam = np.vstack((x, y, z))
    if extrinsic is not None:
        xyz_cam_homo = np.vstack((xyz_cam, np.ones_like(z)))
        xyz_world = extrinsic @ xyz_cam_homo
        xyz = xyz_world[:3, :]
    else:
        xyz = xyz_cam
    rgb_flat = rgb.reshape(-1, 3) / 255.0
    return xyz.T, rgb_flat


def depth_to_pointcloud_colored_batch(depth, rgb, intrinsic, extrinsic=None, flatten=True):
    """
    全批量，无 for 循环点云投影
    depth: (B, H, W)
    rgb: (B, 3, H, W) or (B, H, W, 3)
    intrinsic: (B, 3, 3)
    extrinsic: (B, 4, 4) or None
    返回:
        xyz_world: (B, H*W, 3)
        rgb_flat: (B, H*W, 3)
    """
    if depth.ndim == 4:
        depth = depth.squeeze(1)  # (B, H, W)
    B, H, W = depth.shape

    if rgb.ndim == 4 and rgb.shape[1] == 3:
        rgb = rgb.permute(0, 2, 3, 1)  # (B, H, W, 3)
        
    if intrinsic.ndim == 4:
        intrinsic = intrinsic[:, 0]  # (B, 4, 4)
    if extrinsic.ndim == 4:
        extrinsic = extrinsic[:, 0]  # (B, 4, 4)

    # (H, W) -> (H*W,)
    u, v = torch.meshgrid(
        torch.arange(W, device=depth.device),
        torch.arange(H, device=depth.device),
        indexing='xy'
    )
    u = u.flatten()   # (H*W,)
    v = v.flatten()   # (H*W,)

    # 展开为每个像素的坐标 (B, H*W)
    u_expand = u.unsqueeze(0).expand(B, -1)   # (B, H*W)
    v_expand = v.unsqueeze(0).expand(B, -1)

    d = depth.reshape(B, -1)      # (B, H*W)

    # 相机内参 (B, 3, 3)
    fx = intrinsic[:, 0, 0].unsqueeze(-1)     # (B, 1)
    fy = intrinsic[:, 1, 1].unsqueeze(-1)
    cx = intrinsic[:, 0, 2].unsqueeze(-1)
    cy = intrinsic[:, 1, 2].unsqueeze(-1)

    # (B, H*W)
    x = (u_expand - cx) * d / fx
    y = (v_expand - cy) * d / fy
    z = d
    xyz_cam = torch.stack([x, y, z], dim=-1)  # (B, H*W, 3)

    if extrinsic is not None:
        # (B, H*W, 4)
        ones = torch.ones((B, xyz_cam.shape[1], 1), device=depth.device, dtype=depth.dtype)
        xyz_cam_homo = torch.cat([xyz_cam, ones], dim=-1)  # (B, H*W, 4)
        # 世界坐标 (B, H*W, 3)
        xyz_world = torch.bmm(xyz_cam_homo, extrinsic.transpose(1, 2))[:, :, :3]
    else:
        xyz_world = xyz_cam

    rgb_flat = rgb.reshape(B, -1, 3) / 255.0

    if not flatten:
        xyz_world = xyz_world.view(B, H, W, 3)
        rgb_flat = rgb_flat.view(B, H, W, 3)
    return xyz_world, rgb_flat



# --- KNN工具 ---
def square_distance(src, dst):
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist 

def knn_point(nsample, xyz, new_xyz):
    sqrdists = square_distance(new_xyz, xyz)
    _, group_idx = torch.topk(sqrdists, nsample, dim = -1, largest=False, sorted=False)
    return group_idx

# --- PointGroup 支持自定义中心点 ---
class PointGroup(nn.Module):
    def __init__(self, num_groups, group_size, knn=True, radius=None):
        super().__init__()
        self.num_groups = num_groups
        self.group_size = group_size
        self.knn = knn
        self.radius = radius

    def forward(self, pc_fts, custom_centers=None):
        batch_size, num_points, _ = pc_fts.shape
        xyz = pc_fts[..., :3].contiguous()
        if custom_centers is not None:
            centers = custom_centers
        else:
            centers = fps(xyz, self.num_groups)
        if self.knn:
            idx = knn_point(self.group_size, xyz, centers)
        else:
            idx = pointnet2_utils.ball_query(self.radius, self.group_size, xyz, centers)
        assert idx.size(1) == self.num_groups
        assert idx.size(2) == self.group_size
        idx_base = torch.arange(0, batch_size, device=xyz.device).view(-1, 1, 1) * num_points
        idx = idx + idx_base
        idx = idx.view(-1)
        neighborhoods = pc_fts.view(batch_size * num_points, -1)[idx, :]
        neighborhoods = neighborhoods.view(batch_size, self.num_groups, self.group_size, -1).contiguous()
        neighborhoods[..., :3] = neighborhoods[..., :3] - centers.unsqueeze(2)
        return neighborhoods, centers


