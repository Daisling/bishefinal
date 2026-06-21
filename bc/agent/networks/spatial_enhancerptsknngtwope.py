import torch
from torch import nn

from mmengine.model import BaseModel
from .utils.mlp import MLP
from mmcv.cnn.bricks.transformer import FFN

from .utils.deformable import deformable_format

class DepthFusionSpatialEnhancer(BaseModel):
    def __init__(
        self,
        embed_dims=256,    # 2D特征维度
        feature_3d_dim=32, # 3D特征的维度
        num_depth_layers=2, # 深度分布预测 MLP 层数 bip设的是2
        min_depth=0.01,
        max_depth=5,
        num_depth=64, # 深度采样区间和数量
        with_feature_3d=True, # 是否融合输入的3D特征（如果有额外3D流分支）
        loss_depth_weight=-1, # 深度损失的权重（<=0则不计算深度监督）
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.embed_dims = embed_dims
        self.feature_3d_dim = feature_3d_dim
        self.num_depth_layers = num_depth_layers
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.num_depth = num_depth
        self.with_feature_3d = with_feature_3d
        self.loss_depth_weight = loss_depth_weight

        fusion_dim = self.embed_dims + self.feature_3d_dim
        if self.with_feature_3d:
            self.pts_prob_pre_fc = nn.Linear(
                self.embed_dims, self.feature_3d_dim
            ) #把2D特征先映射到与3D特征同维度，然后和3D特征cat后用于预测深度概率分布
            dim = self.feature_3d_dim * 2
            fusion_dim += self.feature_3d_dim
        else:
            dim = self.embed_dims
        self.pts_prob_fc = MLP(
            dim,
            dim,
            self.num_depth,
            self.num_depth_layers,
        ) # 多层感知机，用于预测每个点的深度概率分布（输出num_depth维）
        self.pts_fc = nn.Linear(3, self.feature_3d_dim) # 把空间3D点(x,y,z)编码为3D特征（feature_3d_dim）
        self.fusion_fc = nn.Sequential(
            FFN(embed_dims=fusion_dim, feedforward_channels=1024),
            nn.Linear(fusion_dim, self.embed_dims),
        ) # 最终特征融合（带一个transformer-style FFN和线性投影）
        self.fusion_norm = nn.LayerNorm(self.embed_dims) # 融合后归一化

    def forward(
        self,
        feature_maps,
        feature_3d=None,
        batch_inputs=None,
        **kwargs,
    ):
        with_cams = feature_maps[0].dim() == 5 #判断输入是否是多相机模式
        if with_cams:
            bs, num_cams = feature_maps[0].shape[:2]
        else:
            bs = feature_maps[0].shape[0]
            num_cams = 1
        # shape:torch.Size([64, 256, 128]) spatial_shapes：16 16
        feature_2d, spatial_shapes, _ = deformable_format(feature_maps) 
        #deformable_format：将所有FPN等多层2D特征flatten拼接，feature_2d shape: 
        # (B * Cam, N, C)，spatial_shapes 记录各层高宽
        
        # # 调用get_pts：对所有特征点、所有采样深度、所有相机，用投影矩阵反投影生成一堆3D空间点（伪点云）
        # pts = self.get_pts(#shape:torch.Size([64, 256, 64, 3])
        #     spatial_shapes,
        #     batch_inputs["image_wh"][0, 0],
        #     batch_inputs["intrinsic"],
        #     batch_inputs["extrinsic"],
        #     feature_2d.device,
        #     feature_2d.dtype,
        # )

        if self.with_feature_3d:
            feature_3d = deformable_format(feature_3d)[0] #先把feature_2d线性映射到3D空间 与feature_3d拼接后做深度分布预测
            depth_prob_feat = self.pts_prob_pre_fc(feature_2d)
            depth_prob_feat = torch.cat([depth_prob_feat, feature_3d], dim=-1)
            # depth_prob = batch_inputs["depth_prob_gt"]
            depth_prob = None
            # depth_prob = self.pts_prob_fc(depth_prob_feat).softmax(dim=-1) #得到各假设深度的概率分布（softmax归一化）shape:torch.Size([64, 256, 64])
            feature_fused = [feature_2d, feature_3d]
        else:
            depth_prob = self.pts_prob_fc(feature_2d).softmax(dim=-1)
            feature_fused = [feature_2d]

        # pts_feature = self.pts_fc(pts) #pts_fc：每个采样点(x,y,z)编码成特征 torch.Size([64, 256, 64, 128])
        # # 用depth_prob做加权平均，对同一位置的各假设深度采样点，用softmax出来的概率加权，得到该点融合后的空间特征（即空间位置编码有多种可能深度，用概率聚合）
        # pts_feature = (depth_prob.unsqueeze(dim=-1) * pts_feature).sum(dim=-2)#shape:torch.Size([64, 256, 128])
        # # 256 + 128#shape:torch.Size([64, 256, 128])

        # pts_featurenew = batch_inputs["pcgroupft"] + pts_feature
        centers_feature = self.pts_fc(batch_inputs["centers_3d"])  # (B, N, feature_3d_dim)
        
        # pts_featurenew = batch_inputs["pcgroupft"] + centers_feature
   
        pts_featurenew = batch_inputs["pcgroupft"]
   
        
        feature_fused.append(pts_featurenew)

        feature_fused = torch.cat(feature_fused, dim=-1) # 把所有特征拼接融合shape:torch.Size([64, 256, 384])
        
        feature_fused = self.fusion_fc(feature_fused) + feature_2d #送入FFN和线性层再加残差+归一化shape:torch.Size([64, 256, 128])
        
        
        feature_fused = self.fusion_norm(feature_fused)


        
        feature_fused = deformable_format(feature_fused, spatial_shapes) # 还原为分层格式，便于后续模块继续处理
        
        if self.loss_depth_weight > 0 and self.training: # 训练时且权重大于0：才计算深度概率监督loss
            loss_depth = self.depth_prob_loss(depth_prob, batch_inputs)
        else:
            loss_depth = None
            
        return feature_fused, depth_prob, loss_depth #最终输出：融合特征、深度概率、损失
 
    def get_pts(self, spatial_shapes, image_wh, intrinsic, extrinsic, device=None, dtype=None):
        # image_wh: (B, 1, 2) or (B, 2)
        # intrinsic: (B, 1, 4, 4) or (B, 4, 4)
        # extrinsic: (B, 1, 4, 4) or (B, 4, 4)
        # 支持 B > 1

        B = intrinsic.shape[0]
        if image_wh.ndim == 3:
            image_wh = image_wh[:, 0]  # (B, 2)
        if intrinsic.ndim == 4:
            intrinsic = intrinsic[:, 0]  # (B, 4, 4)
        if extrinsic.ndim == 4:
            extrinsic = extrinsic[:, 0]  # (B, 4, 4)

        pixels = []
        for i, shape in enumerate(spatial_shapes):
            stride_x = image_wh[0] / shape[1]
            stride_y = image_wh[1] / shape[0]
            u = torch.linspace(0, image_wh[0] - stride_x, shape[1], device=device, dtype=dtype)
            v = torch.linspace(0, image_wh[1] - stride_y, shape[0], device=device, dtype=dtype)
            u = u[None].expand(shape[0], -1)
            v = v[:, None].expand(-1, shape[1])
            uv = torch.stack([u, v], dim=-1).reshape(-1, 2)
            pixels.append(uv)
        pixels = torch.cat(pixels, dim=0)  # (N, 2)

        N = pixels.shape[0]
        # batch expand
        pixels = pixels.unsqueeze(0).expand(B, N, 2)  # (B, N, 2)

        # 深度采样
        depths = torch.linspace(self.min_depth, self.max_depth, self.num_depth, device=device, dtype=dtype)  # (num_depth,)
        depths = depths[None, None, :].expand(B, N, self.num_depth)  # (B, N, num_depth)

        # 像素位置重复
        u = pixels[:, :, 0:1].expand(-1, -1, self.num_depth)  # (B, N, num_depth)
        v = pixels[:, :, 1:2].expand(-1, -1, self.num_depth)
        
        # 相机参数 (fx,fy,cx,cy)：(B,)
        fx, fy = intrinsic[:, 0, 0], intrinsic[:, 1, 1]
        cx, cy = intrinsic[:, 0, 2], intrinsic[:, 1, 2]

        # 扩展到 (B, N, num_depth)
        fx = fx[:, None, None]
        fy = fy[:, None, None]
        cx = cx[:, None, None]
        cy = cy[:, None, None]

        x = (u - cx) * depths / fx
        y = (v - cy) * depths / fy
        z = depths
        xyz_cam = torch.stack([x, y, z], dim=-1)  # (B, N, num_depth, 3)

        # 转为齐次坐标
        ones = torch.ones_like(z)
        xyz_cam_homo = torch.cat([xyz_cam, ones.unsqueeze(-1)], dim=-1)  # (B, N, num_depth, 4)
        xyz_cam_homo = xyz_cam_homo.view(B, -1, 4)  # (B, N*num_depth, 4)

        # batch matmul: extrinsic @ xyz_cam_homo^T
        # extrinsic: (B, 4, 4)
        xyz_world = torch.bmm(xyz_cam_homo, extrinsic.transpose(1, 2))  # (B, N*num_depth, 4)
        xyz_world = xyz_world[:, :, :3]  # (B, N*num_depth, 3)
        xyz_world = xyz_world.view(B, N, self.num_depth, 3)  # (B, N, num_depth, 3)
        return xyz_world


    def depth_prob_loss(self, depth_prob, batch_inputs):
        mask = batch_inputs["depth_prob_gt"][..., 0] != 1 #mask：选择有效的ground truth位置
        loss_depth = ( #loss：对每个点的深度概率分布做二值交叉熵损失
            torch.nn.functional.binary_cross_entropy(
                depth_prob[mask], batch_inputs["depth_prob_gt"][mask]
            )
            * self.loss_depth_weight
        )
        return loss_depth
