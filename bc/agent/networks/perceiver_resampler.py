import torch
from einops import rearrange, repeat
from einops_exts import rearrange_many
from torch import einsum, nn
# import matplotlib.pyplot as plt
# import seaborn as sns


def exists(val):
    return val is not None


def FeedForward(dim, mult=4):
    inner_dim = int(dim * mult) #mult=4 表示中间维度扩张 4 倍，这是 Transformer 常见配置。
    return nn.Sequential(
        nn.LayerNorm(dim),
        nn.Linear(dim, inner_dim, bias=False),
        nn.GELU(),
        nn.Linear(inner_dim, dim, bias=False),
    )


class PerceiverAttention(nn.Module):
    def __init__(self, *, dim, dim_head=64, heads=8): #多头注意力：heads=8，每个头的维度 dim_head=64，所以 inner_dim=512。
        super().__init__()
        self.scale = dim_head**-0.5 #注意力经典缩放，避免点积太大导致 softmax 饱和
        self.heads = heads
        inner_dim = dim_head * heads

        self.norm_media = nn.LayerNorm(dim)
        self.norm_latents = nn.LayerNorm(dim)

        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)

    def forward(self, x, latents, mask=None):
        """
        Args:
            x (torch.Tensor): image features
                shape (b, T, n1, D)
            latent (torch.Tensor): latent features
                shape (b, T, n2, D)
        """
        x = self.norm_media(x)
        latents = self.norm_latents(latents)
      #LayerNorm 不改变形状，只是对最后一维 D 做标准化
        h = self.heads

        q = self.to_q(latents)
        kv_input = torch.cat((x, latents), dim=-2) #torch.Size([2, 1, 136, 128])
        k, v = self.to_kv(kv_input).chunk(2, dim=-1) #(x 和 latents 拼在一起) -> K 和 V（一次线性后 .chunk(2) 分开）
        q, k, v = rearrange_many((q, k, v), "b t n (h d) -> b h t n d", h=h)
        q = q * self.scale
        # attention
        sim = einsum("... i d, ... j d  -> ... i j", q, k)
#         sim: (b, h, t, i, j)
# 也就是：每个 latent（i）对所有 key（j）的相似度分数。
        sim = sim - sim.amax(dim=-1, keepdim=True).detach() #对最后一维（j）做“减最大值”数值稳定（softmax 常用技巧）
        
        if mask is not None:
            d = mask.shape[-1]
            perceiver_num = sim.shape[-2] // 3
            mask1 = mask[:, 0].unsqueeze(1).unsqueeze(1).unsqueeze(1)
            mask2 = mask[:, 1].unsqueeze(1).unsqueeze(1).unsqueeze(1)
            # sim[..., perceiver_num:perceiver_num*2, :d].masked_fill_(mask1, 0)
            # sim[..., perceiver_num*2:, :d].masked_fill_(mask2, 0)
            
            # sim[..., perceiver_num:perceiver_num*2, :d] += mask1
            # sim[..., perceiver_num*2:, :d] += mask2
            
        
        # tmp_sim = sim[0, :, 0, perceiver_num:perceiver_num*2, :196].mean(dim=0)
        # for i in range(tmp_sim.shape[0]):
        #     t_sim = tmp_sim[i].softmax(dim=-1)
        #     tmp_attn = t_sim.reshape(14, 14).detach().cpu().numpy()
        #     plt.figure(figsize=(8, 8))
        #     sns.heatmap(tmp_attn, cmap="viridis", square=True, cbar=False, xticklabels=False, yticklabels=False)
        #     plt.title("14x14 Attention Heatmap")
        #     plt.savefig(f"object_query_{i}.png", dpi=300, bbox_inches="tight")
        #     plt.clf()
        # tmp_sim = sim[0, :, 0, :perceiver_num, :196].mean(dim=0)
        # for i in range(tmp_sim.shape[0]):
        #     t_sim = tmp_sim[i].softmax(dim=-1)
        #     tmp_attn = t_sim.reshape(14, 14).detach().cpu().numpy()
        #     plt.figure(figsize=(8, 8))
        #     sns.heatmap(tmp_attn, cmap="viridis", square=True, cbar=False, xticklabels=False, yticklabels=False)
        #     plt.title("14x14 Attention Heatmap")
        #     plt.savefig(f"global_query_{i}.png", dpi=300, bbox_inches="tight")
        #     plt.clf()
        # tmp_sim = sim[0, :, 0, perceiver_num*2:, :196].mean(dim=0)
        # for i in range(tmp_sim.shape[0]):
        #     t_sim = tmp_sim[i].softmax(dim=-1)
        #     tmp_attn = t_sim.reshape(14, 14).detach().cpu().numpy()
        #     plt.figure(figsize=(8, 8))
        #     sns.heatmap(tmp_attn, cmap="viridis", square=True, cbar=False, xticklabels=False, yticklabels=False)
        #     plt.title("14x14 Attention Heatmap")
        #     plt.savefig(f"place_query_{i}.png", dpi=300, bbox_inches="tight")
        #     plt.clf()
        # breakpoint() # torch.Size([10, 8, 1, 27, 223])
        
        
        attn = sim.softmax(dim=-1) #shape:torch.Size([2, 8, 1, 8, 136])
        out = einsum("... i j, ... j d -> ... i d", attn, v) #softmax 在 j 维度：每个 latent 对所有 key 的注意力分布
        out = rearrange(out, "b h t n d -> b t n (h d)", h=h)
        return self.to_out(out)


class PerceiverResampler(nn.Module):
    def __init__(
        self,
        *,
        dim,
        depth=6,
        dim_head=64,
        heads=8,
        num_latents=64,
        max_num_media=None,
        max_num_frames=None,
        ff_mult=4,
    ):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(num_latents, dim)) #torch.Size([8, 128])
        self.frame_embs = (
            nn.Parameter(torch.randn(max_num_frames, dim))
            if exists(max_num_frames)
            else None
        )
        self.media_time_embs = (
            nn.Parameter(torch.randn(max_num_media, 1, dim))
            if exists(max_num_media)
            else None
        )

        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        PerceiverAttention(dim=dim, dim_head=dim_head, heads=heads),
                        FeedForward(dim=dim, mult=ff_mult),
                    ]
                )
            )

        self.norm = nn.LayerNorm(dim)

    def forward(self, x, mask=None):
        """
        Args:
            x (torch.Tensor): image features
                shape (b, T, F, v, D)
        Returns:
            shape (b, T, n, D) where n is self.num_latents
        """
        b, T, F, v = x.shape[:4]
        # frame and media time embeddings
        if exists(self.frame_embs):
            frame_embs = repeat(self.frame_embs[:F], "F d -> b T F v d", b=b, T=T, v=v)
            x = x + frame_embs
        x = rearrange(
            x, "b T F v d -> b T (F v) d"
        )  # flatten the frame and spatial dimensions
        if exists(self.media_time_embs):
            x = x + self.media_time_embs[:T]

        # blocks
        latents = repeat(self.latents, "n d -> b T n d", b=b, T=T)
        for attn, ff in self.layers:
            latents = attn(x, latents, mask) + latents
            latents = ff(latents) + latents
        return self.norm(latents)
    

# def main():
#     torch.manual_seed(0)
#     device = "cuda" if torch.cuda.is_available() else "cpu"

#     # ----------------------------
#     # 2) 构造假输入
#     # ----------------------------
#     b, T, F, v, D = 2, 1, 1, 128, 128

#     num_latents = 8  # 方便你那句 perceiver_num = n2//3 -> 9

#     x = torch.randn(b, T, F, v, D, device=device, requires_grad=True)

  
#     # ----------------------------
#     # 3) 用“mask 生效版”跑一遍
#     # ----------------------------
#     model = PerceiverResampler(
#         dim=D,
#         depth=2,
#         dim_head=64,
#         heads=8,
#         num_latents=num_latents,
#         max_num_media=8
#     ).to(device)

#     out = model(x)  # (b,T,num_latents,D) shape:torch.Size([2, 1, 1, 128, 128])
#     print("out shape:", out.shape)
#     print("out mean/std:", out.mean().item(), out.std().item())

#     # 反传测试
#     loss = out.square().mean()
#     loss.backward()
#     print("x.grad mean/std:", x.grad.mean().item(), x.grad.std().item())
#     print("latents grad norm:", model.latents.grad.norm().item())


# if __name__ == "__main__":
#     main()