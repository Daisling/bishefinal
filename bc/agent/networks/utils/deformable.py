
import torch
from torch import nn
#这个就是一个flatten先不管

def deformable_format(
    feature_maps, # list of tensor，常见每个 tensor shape 为 (B, C, H, W)
    spatial_shapes=None,
    level_start_index=None,
    flat_batch=False,
    batch_size=None,
):
    if spatial_shapes is None: # 默认走这个 若为 None，则是展平（flatten）；否则，是还原（unflatten）
        if flat_batch and feature_maps[0].dim() > 4:
            feature_maps = [x.flatten(end_dim=-4) for x in feature_maps]
        feat_flatten = []
        spatial_shapes = []
        for lvl, feat in enumerate(feature_maps):
            spatial_shape = torch._shape_as_tensor(feat)[-2:].to(feat.device)
            feat = feat.flatten(start_dim=-2).transpose(-1, -2) #，交换特征维和点数，得到 shape: (B, N, C)
            feat_flatten.append(feat)
            spatial_shapes.append(spatial_shape)
        # 把所有层的展平结果拼接到一起（在N上），这样多层就合成一个大序列
        # (bs, num_feat_points, dim)
        feat_flatten = torch.cat(feat_flatten, -2)
        spatial_shapes = torch.cat(spatial_shapes).view(-1, 2)
        # 计算 spatial_shapes（每层的 H,W ），和 level_start_index（每层序列的起始点索引）
        level_start_index = torch.cat(
            (
                spatial_shapes.new_zeros((1,)),  # (num_level)
                spatial_shapes.prod(1).cumsum(0)[:-1],
            )
        )
        return feat_flatten, spatial_shapes, level_start_index #拼起来的展平特征 (B, N_total, C)
    else:
        split_size = (spatial_shapes[:, 0] * spatial_shapes[:, 1]).tolist()
        feature_maps = feature_maps.transpose(-1, -2)
        feature_maps = list(torch.split(feature_maps, split_size, dim=-1))
        for i, feat in enumerate(feature_maps):
            feature_maps[i] = feature_maps[i].unflatten(
                -1, (spatial_shapes[i, 0], spatial_shapes[i, 1])
            )
            if batch_size is not None:
                if isinstance(batch_size, int):
                    feature_maps[i] = feature_maps[i].unflatten(
                        0, (batch_size, -1)
                    )
                else:
                    feature_maps[i] = feature_maps[i].unflatten(
                        0, batch_size + (-1,)
                    )
        return feature_maps
    


# ========== 测试脚本 ==========

if __name__ == "__main__":
    # 模拟2层多尺度特征 (B, C, H, W)
    B, C = 2, 4
    H1, W1 = 8, 8
    H2, W2 = 4, 4
    feat1 = torch.randn(B, C, H1, W1)
    feat2 = torch.randn(B, C, H2, W2)
    feature_maps = [feat1]
    print("原始feature_maps shapes:", [f.shape for f in feature_maps])

    # flatten 展平
    feat_flatten, spatial_shapes, level_start_index = deformable_format(feature_maps)
    print("flatten后 feat_flatten:", feat_flatten.shape)
    print("spatial_shapes:", spatial_shapes)
    print("level_start_index:", level_start_index)

    # unflatten 还原
    restored = deformable_format(feat_flatten, spatial_shapes)
    print("还原后feature_maps shapes:", [r.shape for r in restored])