import einops
import numpy as np
from collections import deque
import torch
from torch import nn
from torchvision import transforms as T
import utils
from agent.networks.rgb_modulescam import BaseEncoder, ResnetEncoder
from agent.networks.policy_head import (
    DeterministicHead,
    GMMHead,
    BeTHead,
    VQBeTHead,
    DiffusionHead,
)
from agent.networks.gpt import GPT, GPTConfig
from agent.networks.mlp import MLP
from agent.networks.kmeans_discretizer import KMeansDiscretizer
from agent.networks.spatial_enhancerptsknngtwope import DepthFusionSpatialEnhancer
from .networks.utils.depthprobgt import DepthProbLabelGenerator
from agent.networks.rgb_modules import SpatialProjection
from .networks.utils.pointgp import project_topk_idx_to_world_3d, uniform_sample_and_project_to_world_3d, depth_to_pointcloud_colored, uniform_sample_and_project_to_world_3d_tensor, PCGroupEncoder, PointGroup, depth_to_pointcloud_colored_batch
        # self.rgbd_fuser = LinearFuser(input_dim=512, output_dim=512).to(device)
# from agent.networks.Transformer_MM_Explainability_main.CLIP import clip
# from .networks.utils.clip import compute_relevance_map, clip_sim_to_topk_idx,clip_rollout_topk_chunk1
import torch.nn.functional as F
class MinimalContrastiveEmbed(nn.Module):
    """
    最小版图文对比打分模块：
    - x: (B, N, D)
    - text:
        - dict: {"text_tokens": (B, L, D)}
        - 或直接 Tensor: (B, L, D)
    返回: (B, N, L) = x @ y^T
    不做mask与padding，适配当前已对齐维度的 text_tokens。
    """
    def forward(self, x, text):
        if isinstance(text, dict):
            y = text.get("text_tokens", None)
            if y is None:
                raise ValueError("text_dict 必须包含 'text_tokens'")
        else:
            y = text
        # x: (B, N, D), y: (B, L, D) -> (B, N, L)
        return x @ y.transpose(-1, -2)


class Actor(nn.Module):
    def __init__(
        self,
        repr_dim,
        act_dim,
        hidden_dim,
        policy_type="gpt",
        policy_head="deterministic",
        num_feat_per_step=1,
        device="cuda",
    ):
        super().__init__()

        self._policy_type = policy_type
        self._policy_head = policy_head
        self._repr_dim = repr_dim
        self._act_dim = act_dim
        self._num_feat_per_step = num_feat_per_step

        self._action_token = nn.Parameter(torch.randn(1, 1, 1, repr_dim))

        # GPT model
        if policy_type == "gpt":
            self._policy = GPT(
                GPTConfig(
                    block_size=65,
                    #block_size=51,
                    input_dim=repr_dim,
                    output_dim=hidden_dim,
                    n_layer=8,
                    n_head=4,
                    n_embd=hidden_dim,
                    dropout=0.1,
                )
            )
        elif policy_type == "mlp":
            self._policy = nn.Sequential(
                nn.Linear(repr_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(inplace=True),
            )

        if policy_head == "deterministic":
            self._action_head = DeterministicHead(
                hidden_dim, self._act_dim, hidden_size=hidden_dim, num_layers=2
            )
        elif policy_head == "gmm":
            self._action_head = GMMHead(
                hidden_dim, self._act_dim, hidden_size=hidden_dim, num_layers=2
            )
        elif policy_head == "bet":
            self._action_head = BeTHead(
                hidden_dim,
                self._act_dim,
                hidden_size=hidden_dim,
                num_layers=2,
            )
        elif policy_head == "vqbet":
            self._action_head = VQBeTHead(
                hidden_dim,
                self._act_dim,
                hidden_size=hidden_dim,
                device=device,
            )
        elif policy_head == "diffusion":
            self._action_head = DiffusionHead(
                input_size=hidden_dim,
                output_size=self._act_dim,
                obs_horizon=10,  # 3 (dmc - diffusion)
                pred_horizon=10,  # 3 (dmc - diffusion)
                hidden_size=hidden_dim,
                num_layers=2,
                device=device,
            )

        self.apply(utils.weight_init)

    def forward(self, obs, num_prompt_feats, stddev, action=None, cluster_centers=None):
        B, T, D = obs.shape
        if self._policy_type == "mlp":
            if T * D < self._repr_dim:
                gt_num_time_steps = (
                    self._repr_dim // D - num_prompt_feats
                ) // self._num_feat_per_step
                num_repeat = (
                    gt_num_time_steps
                    - (T - num_prompt_feats) // self._num_feat_per_step
                )
                initial_obs = obs[
                    :, num_prompt_feats : num_prompt_feats + self._num_feat_per_step
                ]
                initial_obs = initial_obs.repeat(1, num_repeat, 1)
                obs = torch.cat(
                    [obs[:, :num_prompt_feats], initial_obs, obs[:, num_prompt_feats:]],
                    dim=1,
                )
                B, T, D = obs.shape
            obs = obs.view(B, 1, T * D)
            features = self._policy(obs)
        elif self._policy_type == "gpt":
            # insert action token at each self._num_feat_per_step interval
            prompt = obs[:, :num_prompt_feats]
            obs = obs[:, num_prompt_feats:]
            obs = obs.view(B, -1, self._num_feat_per_step, obs.shape[-1])
            action_token = self._action_token.repeat(B, obs.shape[1], 1, 1)
            obs = torch.cat([obs, action_token], dim=-2).view(B, -1, D)
            obs = torch.cat([prompt, obs], dim=1)

            # get action features
            features = self._policy(obs)
            features = features[:, num_prompt_feats:]
            num_feat_per_step = self._num_feat_per_step + 1  # +1 for action token
            features = features[:, num_feat_per_step - 1 :: num_feat_per_step]

        # action head
        pred_action = self._action_head(
            features,
            stddev,
            **{"cluster_centers": cluster_centers, "action_seq": action},
        )

        if action is None:
            return pred_action
        else:
            loss = self._action_head.loss_fn(
                pred_action,
                action,
                reduction="mean",
                **{"cluster_centers": cluster_centers},
            )
            return pred_action, loss[0] if isinstance(loss, tuple) else loss


class LinearFuser(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim * 2, output_dim)
        self.norm = nn.LayerNorm(output_dim)

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor):
        fused = torch.cat([rgb, depth], dim=-1)  # (B*T, 2D)
        fused = self.linear(fused)
        return self.norm(fused)



class BCAgent:
    def __init__(
        self,
        obs_shape,
        action_shape,
        device,
        lr,
        hidden_dim,
        stddev_schedule,
        stddev_clip,
        use_tb,
        augment,
        obs_type,
        encoder_type,
        policy_type,
        policy_head,
        pixel_keys,
        depth_keys,


        proprio_key,
        feature_key,
        intrinsic_keys,
        extrinsic_keys,


        use_proprio,
        train_encoder,
        norm,
        history,
        history_len,
        eval_history_len,
        separate_encoders,
        separate_encoders_depth,

        temporal_agg,
        max_episode_len,
        num_queries,
        prompt,
        use_language,
        film,
        with_feature_3d,
    ):
        self.device = device
        self.lr = lr
        self.hidden_dim = hidden_dim
        self.stddev_schedule = stddev_schedule
        self.stddev_clip = stddev_clip
        self.use_tb = use_tb
        self.augment = augment
        self.obs_type = obs_type
        self.encoder_type = encoder_type
        self.policy_head = policy_head
        self.use_proprio = use_proprio if obs_type == "pixels" else False
        self.norm = norm
        self.train_encoder = train_encoder
        self.history_len = history_len if history else 1
        self.eval_history_len = eval_history_len if history else 1
        self.separate_encoders = separate_encoders

        self.separate_encoders_depth = separate_encoders_depth

        self.use_language = use_language
        self.language_proj_type = "mlp"  # mlp or identity
        self.prompt = prompt
        self.film = film


        # self.clip_device = self.device
        # self.clip_model, self.clip_preprocess = clip.load(
        #     "ViT-L/14", device=self.clip_device, jit=False
        # )
        # self.clip_model.eval()

        self.with_feature_3d = with_feature_3d   
        # 假设 self.repr_dim 已设为 encoder 输出维度
        self.depth_fusion = DepthFusionSpatialEnhancer(
            embed_dims=128,      # 与 encoder 输出维度匹配
            feature_3d_dim=128,             # 或你 3d 特征的维度
            num_depth_layers=2,
            min_depth=0.1,
            max_depth=5,
            num_depth=64,
            with_feature_3d=self.with_feature_3d,          # 如有3d特征
            loss_depth_weight=0,         # 如果要用深度概率loss
        ).to(self.device)

        self.PCGroup_encoder = PCGroupEncoder(input_size=6, output_size=128).to(self.device)

        # 假设 fusion 输出的是 (128, 128, 16, 16)
        self.spatial_projection = SpatialProjection(
            input_shape=(128, 16, 16), out_dim=512
        ).to(self.device)





        # language
        self.language_fusion = "none" if not self.use_language else "film"
        self.language_dim = 384
        self.lang_repr_dim = 512

        # actor parameters
        self._act_dim = action_shape[0]

        # keys
        if obs_type == "pixels":

            self.pixel_keys = pixel_keys
            self.depth_keys = depth_keys
            self.proprio_key = proprio_key
            self.intrinsic_keys = intrinsic_keys
            self.extrinsic_keys = extrinsic_keys


        else:
            self.feature_key = feature_key

        # action chunking params
        self.temporal_agg = temporal_agg
        self.max_episode_len = max_episode_len
        self.num_queries = num_queries if self.temporal_agg else 1

        # number of inputs per time step
        if obs_type == "features":
            num_feat_per_step = 1
        elif obs_type == "pixels":
            num_feat_per_step = len(self.pixel_keys)
            if use_proprio:
                num_feat_per_step += 1

        # observation params
        if obs_type == "pixels":
            if use_proprio:
                proprio_shape = obs_shape[self.proprio_key]
            obs_shape = obs_shape[self.pixel_keys[0]]
        else:
            obs_shape = obs_shape[self.feature_key]

        # Track model size
        model_size = 0

        # encoder
        if obs_type == "pixels":
            if self.separate_encoders:
                self.encoder = {}
            
            if self.separate_encoders_depth:
                self.depth_encoder = {}  # for depth keys



            if self.encoder_type == "base":
                if self.separate_encoders:
                    for key in self.pixel_keys:
                        self.encoder[key] = BaseEncoder(obs_shape).to(device)
                        self.repr_dim = self.encoder[key].repr_dim
                        model_size += sum(
                            p.numel()
                            for p in self.encoder[key].parameters()
                            if p.requires_grad
                        )
                else:
                    self.encoder = BaseEncoder(obs_shape).to(device)
                    self.repr_dim = self.encoder.repr_dim
                    model_size += sum(
                        p.numel() for p in self.encoder.parameters() if p.requires_grad
                    )
            elif self.encoder_type == "resnet":



                if self.separate_encoders:#当前设定的是false


                    for key in self.pixel_keys:
                        self.encoder[key] = ResnetEncoder(
                            obs_shape,
                            512,
                            language_dim=self.lang_repr_dim,
                            language_fusion=self.language_fusion,
                        ).to(device)

                        model_size += sum(
                            p.numel()
                            for p in self.encoder[key].parameters()
                            if p.requires_grad
                        )


                        
                else:
                    self.encoder = ResnetEncoder(
                        obs_shape,
                        512,
                        language_dim=self.lang_repr_dim,
                        language_fusion=self.language_fusion,
                    ).to(device)
                    model_size += sum(
                        p.numel() for p in self.encoder.parameters() if p.requires_grad
                    )

                obs_shape_depth = obs_shape
                obs_shape_depth[0] = 1

                if self.separate_encoders_depth:#当前设定的是false


                    for key in self.pixel_keys:
                        self.depth_encoder[key] = ResnetEncoder(
                            obs_shape_depth,
                            512,
                            language_dim=self.lang_repr_dim,
                            language_fusion=self.language_fusion,
                        ).to(device)

                        model_size += sum(
                            p.numel()
                            for p in self.depth_encoder[key].parameters()
                            if p.requires_grad
                        )


                        
                else:
                    self.depth_encoder = ResnetEncoder(
                        obs_shape_depth,
                        512,
                        language_dim=self.lang_repr_dim,
                        language_fusion=self.language_fusion,
                    ).to(device)
                    model_size += sum(
                        p.numel() for p in self.depth_encoder.parameters() if p.requires_grad
                    )




                self.repr_dim = 512


        else:
            self.encoder = MLP(obs_shape[0], hidden_channels=[512, 512]).to(device)
            model_size += sum(
                p.numel() for p in self.encoder.parameters() if p.requires_grad
            )
            self.repr_dim = 512

        # language encoder
        if self.use_language:
            # projector
            if self.language_proj_type == "mlp":
                self.language_projector = MLP(
                    self.language_dim,
                    hidden_channels=[self.lang_repr_dim, self.lang_repr_dim],
                ).to(device)

                self.img_token_dim = 128
                


            else:

                self.language_projector = nn.Identity()

            self.language_projector.apply(utils.weight_init)

            model_size += sum(
                p.numel()
                for p in self.language_projector.parameters()
                if p.requires_grad
            )


            # 最小版图文对比打分模块（用于 top-k 选择）
            self.enc_out_class_embed = MinimalContrastiveEmbed()


        # projector for proprioceptive features
        if use_proprio:
            self.proprio_projector = MLP(
                proprio_shape[0], hidden_channels=[self.repr_dim, self.repr_dim]
            ).to(device)
            self.proprio_projector.apply(utils.weight_init)
            model_size += sum(
                p.numel()
                for p in self.proprio_projector.parameters()
                if p.requires_grad
            )

        if policy_type == "mlp":
            repr_mult_factor = len(self.pixel_keys) if obs_type == "pixels" else 1
            if use_proprio:
                repr_mult_factor += 1
            if history:
                repr_mult_factor *= self.history_len
            if self.use_language:
                repr_mult_factor += 1
        else:
            repr_mult_factor = 1

        # discretizer (for BeT)
        if self.policy_head == "bet":
            nbins = 64
            niters = 200
            self.discretizer = KMeansDiscretizer(num_bins=nbins, kmeans_iters=niters)
        else:
            self.discretizer = None

        # actor
        action_dim = (
            self._act_dim * self.num_queries if self.temporal_agg else self._act_dim
        )
        self.actor = Actor(
            self.repr_dim * repr_mult_factor,
            action_dim,
            hidden_dim,
            policy_type,
            self.policy_head,
            num_feat_per_step,
            device,
        ).to(device)
        model_size += sum(p.numel() for p in self.actor.parameters() if p.requires_grad)


        # __init__ 里做一次
        self.use_vggt= True  # 或者从 config 读
        if self.use_vggt:
            from .networks.vggt.models.vggt import VGGT
            from .networks.vggt.utils.pose_enc import pose_encoding_to_extri_intri
            from .networks.vggt.utils.load_fn import preprocess_images

            self._vggt_pose_to_extri_intri = pose_encoding_to_extri_intri
            self._vggt_preprocess_images = preprocess_images

            self.vggt_model = VGGT().to(self.device).eval()
            # load weights 自己照你离线脚本 load_state_dict_from_url 那套

        # # 使用国内镜像加速下载，或者换回 facebook/VGGT-1B 链接
        #     _URL = "https://hf-mirror.com/facebook/VGGT-1B/resolve/main/model.pt"
        #     # _URL = "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt"
            
        #     state_dict = torch.hub.load_state_dict_from_url(_URL, progress=True)
        #     self.vggt_model.load_state_dict(state_dict)
  


        # optimizers
        # encoder
        if self.train_encoder:
            if self.separate_encoders:
                params = []
                for key in self.pixel_keys:
                    params += list(self.encoder[key].parameters())
            else:
                params = list(self.encoder.parameters())

             # Depth encoder
            if self.separate_encoders_depth:
                for key in self.depth_keys:
                    params += list(self.depth_encoder[key].parameters())
            else:
                params += list(self.depth_encoder.parameters())


            self.encoder_opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)






        # proprio
        if self.use_proprio:
            self.proprio_opt = torch.optim.AdamW(
                self.proprio_projector.parameters(), lr=lr, weight_decay=1e-4
            )
        # language
        if self.use_language:
            # self.language_opt = torch.optim.AdamW(
            #     self.language_projector.parameters(), lr=lr, weight_decay=1e-4
            # )
            lang_params = list(self.language_projector.parameters())
       
            self.language_opt = torch.optim.AdamW(
                lang_params, lr=lr, weight_decay=1e-4
            )
        # actor
        self.actor_opt = torch.optim.AdamW(
            self.actor.parameters(), lr=lr, weight_decay=1e-4
        )

        #这些之前都没加 白跑了
        self.depth_fusion_opt = torch.optim.AdamW(self.depth_fusion.parameters(), lr=lr, weight_decay=1e-4)
        self.pcgroup_opt = torch.optim.AdamW(self.PCGroup_encoder.parameters(), lr=lr, weight_decay=1e-4)
        self.spatial_projection_opt = torch.optim.AdamW(self.spatial_projection.parameters(), lr=lr, weight_decay=1e-4)


        # augmentations
        if obs_type == "pixels" and self.norm:
            if self.encoder_type == "small":
                MEAN = torch.tensor([0.0, 0.0, 0.0])
                STD = torch.tensor([1.0, 1.0, 1.0])
            elif self.encoder_type == "resnet" or self.norm:
                MEAN = torch.tensor([0.485, 0.456, 0.406])
                STD = torch.tensor([0.229, 0.224, 0.225])
            self.customAug = T.Compose([T.Normalize(mean=MEAN, std=STD)])

        # data augmentation
        if obs_type == "pixels" and self.augment:
            self.test_aug = T.Compose([T.ToPILImage(), T.ToTensor()])

        self.train()
        self.buffer_reset()



        

    def __repr__(self):
        return "bc"

    def train(self, training=True):
        self.training = training
        if training:
            if self.separate_encoders:
                for key in self.pixel_keys:
                    if self.train_encoder:
                        self.encoder[key].train(training)
                    else:
                        self.encoder[key].eval()
            else:
                if self.train_encoder:
                    self.encoder.train(training)
                else:
                    self.encoder.eval()


            # 处理 Depth encoder
            if self.separate_encoders_depth:
                for key in self.depth_keys:
                    if self.train_encoder:
                        self.depth_encoder[key].train(training)
                    else:
                        self.depth_encoder[key].eval()
            else:
                if self.train_encoder:
                    self.depth_encoder.train(training)
                else:
                    self.depth_encoder.eval()
 


            if self.use_language:
                self.language_projector.train(training)

            if self.obs_type == "pixels" and self.use_proprio:
                self.proprio_projector.train(training)
            self.actor.train(training)
            self.depth_fusion.train(training)
            self.PCGroup_encoder.train(training)
            self.spatial_projection.train(training)




        else:
            if self.separate_encoders:
                for key in self.pixel_keys:
                    self.encoder[key].eval()       
            else:
                self.encoder.eval()

            # Depth encoder
            if self.separate_encoders_depth:
                for key in self.depth_keys:
                    self.depth_encoder[key].eval()
            else:
                self.depth_encoder.eval()



            if self.use_language:
                self.language_projector.eval()


            if self.obs_type == "pixels" and self.use_proprio:
                self.proprio_projector.eval()


            self.actor.eval()
            self.depth_fusion.eval()
            self.PCGroup_encoder.eval()
            self.spatial_projection.eval()





    def buffer_reset(self):
        if self.obs_type == "pixels":
            self.observation_buffer = {}
            for key in self.pixel_keys:
                self.observation_buffer[key] = deque(maxlen=self.eval_history_len)

            for key in self.depth_keys:
                self.observation_buffer[key] = deque(maxlen=self.eval_history_len)

            if self.use_proprio:
                self.proprio_buffer = deque(maxlen=self.eval_history_len)

                # buffer_reset 时加上：
            for key in self.intrinsic_keys:
                self.observation_buffer[key] = deque(maxlen=self.eval_history_len)
            for key in self.extrinsic_keys:
                self.observation_buffer[key] = deque(maxlen=self.eval_history_len)
            
        else:
            self.observation_buffer = deque(maxlen=self.eval_history_len)

        # temporal aggregation
        if self.temporal_agg:
            self.all_time_actions = torch.zeros(
                [
                    self.max_episode_len,
                    self.max_episode_len + self.num_queries,
                    self._act_dim,
                ]
            ).to(self.device)





    def clear_buffers(self):
        del self.observation_buffer
        if self.obs_type == "pixels" and self.use_proprio:
            del self.proprio_buffer
        if self.temporal_agg:
            del self.all_time_actions




    def discretize(self, actions, preprocess):
        print("Discretizing actions ...")
        # organize actions into shape (N, A * num_queries)
        reshaped_actions = []
        for action in actions:
            action = preprocess["actions"](action)
            action = np.lib.stride_tricks.sliding_window_view(
                action,
                (self.num_queries, action.shape[-1]),
            )[:, 0]
            action = einops.rearrange(action, "n t a -> n (t a)")
            reshaped_actions.extend(action)
        reshaped_actions = np.array(reshaped_actions)

        if self.policy_head == "bet":
            actions = torch.as_tensor(reshaped_actions, device="cpu").float()
            self.discretizer.fit(actions)
            self._cluster_centers = self.discretizer.bin_centers.float().to(self.device)


        elif self.policy_head == "vqbet":
            config = {
                "epochs": 2001,
                "batch_size": 2048,
                "save_every": 50,
            }
            self.actor._action_head.discretize(config, reshaped_actions)

        print("Discretization complete.")



    def reinit_optimizers(self):
        if self.train_encoder:
            if self.separate_encoders:
                params = []
                for key in self.pixel_keys:
                    params += list(self.encoder[key].parameters())
            else:
                params = list(self.encoder.parameters())

            if self.separate_encoders_depth:
                for key in self.depth_keys:
                    params += list(self.depth_encoder[key].parameters())
            else:
                params += list(self.depth_encoder.parameters())

            self.encoder_opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=1e-4)


        if self.use_proprio:
            self.proprio_opt = torch.optim.AdamW(
                self.proprio_projector.parameters(), lr=self.lr, weight_decay=1e-4
            )
        if self.use_language:
            self.language_opt = torch.optim.AdamW(
                self.language_projector.parameters(), lr=self.lr, weight_decay=1e-4
            )


        params = list(self.actor.parameters())
        self.actor_opt = torch.optim.AdamW(
            self.actor.parameters(), lr=self.lr, weight_decay=1e-4
        )

        # === 新增的三个优化器 ===
        self.depth_fusion_opt = torch.optim.AdamW(
            self.depth_fusion.parameters(), lr=self.lr, weight_decay=1e-4
        )
        self.pcgroup_opt = torch.optim.AdamW(
            self.PCGroup_encoder.parameters(), lr=self.lr, weight_decay=1e-4
        )
        self.spatial_projection_opt = torch.optim.AdamW(
            self.spatial_projection.parameters(), lr=self.lr, weight_decay=1e-4
        )

    def _get_topk_from_batch(self, data, rgb_key, H_f, W_f, topk=128):
        """
        data: utils.to_torch(batch) 之后的 dict
        rgb_key: 'pixels' or 'pixels_egocentric'
        返回 topk_idx: (B*T, topk)  (int64)
        """

        # 假设 data[rgb_key] 形状是 (B, T, C, H, W)
        B, T = data[rgb_key].shape[:2]

        # feature map 的总点数，比如 16x16=256
        N = H_f * W_f

        # 在 feature map 上全选所有点：0, 1, ..., N-1
        device = data[rgb_key].device
        full_idx = torch.arange(N, device=device, dtype=torch.long)  # (N,)

        # 扩展到每个 (B, T) 样本一份：(B, T, N)
        full_idx = full_idx.view(1, 1, N).expand(B, T, N)

        # (B,T,N) -> (B*T,N)
        topk_idx = einops.rearrange(full_idx, "b t k -> (b t) k")

        return topk_idx

        # key_map = {
        #     "pixels": "topk_pixels",
        #     "pixels_egocentric": "topk_pixels_egocentric",
        # }
        # topk_key = key_map.get(rgb_key, None)


        # topk_idx = data[topk_key]  # 期望 shape: (B, T, topk)
        # # 兼容：万一存成 numpy，被 to_torch 转了也行
        # topk_idx = topk_idx.long()

        # # (B,T,K)->(B*T,K)
        # topk_idx = einops.rearrange(topk_idx, "b t k -> (b t) k")

        # # # 可选：如果你保存的 topk 是基于 feature_hw=(16,16)，但当前 H_f/W_f 变了，要重算/报错
        # # # 这里给一个 sanity check：idx 最大值不能超过 H_f*W_f-1
        # # if topk_idx.max().item() >= H_f * W_f:
        # #     raise ValueError(
        # #         f"[topk idx mismatch] {rgb_key}: topk_idx max={topk_idx.max().item()} "
        # #         f"but feature map is {H_f}x{W_f} => N={H_f*W_f}. "
        # #         f"请确认离线 topk 用的 feature_hw 和当前 encoder 输出一致。"
        # #     )

        # # # 裁剪到 topk
        # # if topk_idx.shape[1] > topk:
        # #     topk_idx = topk_idx[:, :topk]
        # return topk_idx



    def _vggt_infer_two_views(self, obs, target_size=(128, 128)):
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


        imgs = []
        for k in self.pixel_keys:
            imgs.append(obs[k].transpose(1, 2, 0))  # (H,W,3)

        vggt_batch = self._vggt_preprocess_images(imgs, mode="crop").to(self.device)

        with torch.no_grad(), torch.cuda.amp.autocast(enabled=True, dtype=torch.bfloat16):
            preds = self.vggt_model(vggt_batch)




        extr, intr = self._vggt_pose_to_extri_intri(preds["pose_enc"], vggt_batch.shape[-2:])
    

        preds["extrinsic"] = extr
        preds["intrinsic"] = intr



        # Convert all tensors to numpy
        # print("Moving results to CPU...")
        for key in preds.keys():
            if isinstance(preds[key], torch.Tensor):
                preds[key] = preds[key].squeeze(0) # remove batch dim




    
        # 获取原始尺寸
        raw_h, raw_w = preds["depth"].shape[1], preds["depth"].shape[2]

        # # 提取数据 (假设 pred_dict 里是 numpy，如果是 tensor 会被 resize_map 自动处理)
        # images = pred_dict["images"].transpose(0, 2, 3, 1) # (S, H, W, 3)


        depth_map = preds["depth"]                     # (S, H, W, 1)
        depth_conf = preds["depth_conf"]               # (S, H, W)
        intrinsics_cam = preds["intrinsic"]     # (S, 3, 3) 务必 copy，防止修改原数据
        extrinsics_cam = preds["extrinsic"]            # (S, 3, 4)


        # --- 2. 核心修改：缩放数据与内参 ---
        if target_size is not None and (raw_h != target_size[0] or raw_w != target_size[1]):
            # print(f"检测到尺寸不匹配: 原图({raw_h}x{raw_w}) -> 目标({TARGET_SIZE})，正在执行降采样...")

            # A. 计算缩放比例
            scale_h = target_size[0] / raw_h
            scale_w = target_size[1] / raw_w



        # ==================== 【插入代码结束】 ====================
        depth_map = resize_map(depth_map, target_size, mode='bilinear') # 深度图线性插值即可
        depth_conf = resize_map(depth_conf, target_size, mode='bilinear')

        # C. 【重要】缩放相机内参 (Intrinsics)
        # K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
        # x轴方向乘 scale_w, y轴方向乘 scale_h
        intrinsics_cam[:, 0, 0] *= scale_w # fx
        intrinsics_cam[:, 0, 2] *= scale_w # cx
        intrinsics_cam[:, 1, 1] *= scale_h # fy
        intrinsics_cam[:, 1, 2] *= scale_h # cy


        S = depth_map.shape[0]
        K4 = torch.eye(4, device=self.device, dtype=torch.float32).unsqueeze(0).repeat(S, 1, 1)
        K4[:, :3, :3] = intrinsics_cam.float()

        Twc4 = torch.eye(4, device=self.device, dtype=torch.float32).unsqueeze(0).repeat(S, 1, 1)
        Twc4[:, :3, :4] = extrinsics_cam.float()  # w2c

        image_wh = torch.tensor(target_size, device=self.device, dtype=torch.float32).view(1, 2).repeat(S, 1)

        out = {}
        for i, k in enumerate(self.pixel_keys):
            out[k] = {
                "depth": depth_map[i:i+1],         # (1,1,H,W)
                "conf": depth_conf[i:i+1],     # (1,H,W)
                "K4": K4[i:i+1],               # (1,4,4)
                "Twc4": Twc4[i:i+1],           # (1,4,4) w2c
                "image_wh": image_wh[i:i+1],   # (1,2)
            }
        return out


    
    def act(self, obs, prompt, norm_stats, step, global_step, eval_mode=False):

        if norm_stats is not None:
            pre_process = lambda s_qpos: (
                s_qpos - norm_stats[self.proprio_key]["min"]
            ) / (
                norm_stats[self.proprio_key]["max"]
                - norm_stats[self.proprio_key]["min"]
                + 1e-5
            )
            post_process = (
                lambda a: a
                * (norm_stats["actions"]["max"] - norm_stats["actions"]["min"])
                + norm_stats["actions"]["min"]
            )

        # lang projection
        if self.use_language:
            key = self.pixel_keys[0] if self.obs_type == "pixels" else self.feature_key
            repeat_len = (
                min(len(self.observation_buffer[key]) + 1, self.eval_history_len)
                if self.obs_type == "pixels"
                else min(len(self.observation_buffer) + 1, self.eval_history_len)
            )
            lang_features = (
                torch.as_tensor(prompt["task_emb"], device=self.device)
                .float()[None].repeat(repeat_len, 1)
            )
            lang_features = self.language_projector(lang_features)
    

        else:
            lang_features = None
        
        if self.obs_type == "pixels":

            # add to buffer
            features = []
            pc_xyz_list = []
            pc_rgb_list = []
            centers_list = []

            topk_idx_list = []     # 每个视角的 topk 索引 (T, topk)
            hw_feat_list = []      # 每个视角的特征图大小 (H_f, W_f)

            use_vggt = getattr(self, "use_vggt", False)
            if use_vggt:
                vggt_now = self._vggt_infer_two_views(obs, target_size=(128,128))  # dict per view

            # 你原先 depth_img / intrinsic / extrinsic / image_wh 是从 obs+buffer 来的
            # 改成：在线直接用 vggt_now[rgb_key]

            for rgb_key, depth_key, intrinsic_key, extrinsic_key in zip(
                self.pixel_keys, self.depth_keys, self.intrinsic_keys, self.extrinsic_keys
            ):  
                self.observation_buffer[rgb_key].append(
                    self.test_aug(obs[rgb_key].transpose(1, 2, 0)).numpy()
                )

                rgb_img = torch.as_tensor(
                    np.array(self.observation_buffer[rgb_key]), device=self.device
                ).float() #shape:torch.Size([1, 3, 128, 128])
                rgb_img = self.customAug(rgb_img / 255.0) if self.norm else rgb_img

                if use_vggt:
                    depth_img = vggt_now[rgb_key]["depth"][0].permute(2, 0, 1)  # (1,128,128)
                    K_bt = vggt_now[rgb_key]["K4"] # (1,4,4)
                    Twc_bt = vggt_now[rgb_key]["Twc4"] # (1,4,4) w2c
                    image_wh = vggt_now[rgb_key]["image_wh"] # (1,2)

                    # ✅ w2c -> c2w
                    Tcw_bt = torch.inverse(Twc_bt)

                    # ✅ image_wh 直接用 depth 尺寸（你函数里也建议这么做）
                    _, H_d, W_d = depth_img.shape
                    image_wh_bt = torch.tensor([W_d, H_d], device=self.device, dtype=K_bt.dtype).view(1,2).repeat(depth_img.shape[0], 1)


                # --- 2. Depth 图像 ---
                self.observation_buffer[depth_key].append(
                    depth_img.cpu().numpy()
                )

                depth_img = torch.as_tensor(
                    np.array(self.observation_buffer[depth_key]), device=self.device
                ).float()#shape: torch.Size([1, 1, 128, 128])


                # --- 相机参数 ---
                # --- 3. 相机参数 ---
                self.observation_buffer[intrinsic_key].append(K_bt.cpu().numpy())
                self.observation_buffer[extrinsic_key].append(Tcw_bt.cpu().numpy())
               

                intrinsic = torch.as_tensor(
                    np.array(self.observation_buffer[intrinsic_key]), device=self.device
                ).float()        # shape: (T, 4, 4) 或 (1, 4, 4)
                extrinsic = torch.as_tensor(
                    np.array(self.observation_buffer[extrinsic_key]), device=self.device
                ).float()        # shape: (T, 4, 4) 或 (1, 4, 4) shape:torch.Size([1, 1, 4, 4])
             

                # ========= 2) encoder 得到 rgb_feat =========
                # eval 模式相当于 B=1, T = 序列长度，所以 Bt = T


                lang = lang_features if self.film else None
                rgb_feat = (
                    self.encoder[rgb_key](rgb_img, lang=lang)
                    if self.separate_encoders
                    else self.encoder(rgb_img, lang=lang)
                )  # (B*T, D)

                # rgb_feat: (Bt=T, C_f, H_f, W_f)
                Bt, C_f, H_f, W_f = rgb_feat.shape
                N = H_f * W_f
                hw_feat_list.append((H_f, W_f))

                # clip_rgb = torch.nn.functional.interpolate(
                # rgb_img, size=(224, 224), mode="bilinear", align_corners=False)

                # clip_text_tokens = clip.tokenize(prompt["task"]).to(self.device)

                # topk = 256
                # with torch.enable_grad():
                #     topk_idx = clip_rollout_topk_chunk1(
                #         clip_model=self.clip_model,
                #         images=clip_rgb,
                #         text_tokens=clip_text_tokens,
                #         topk=topk,
                #         device=self.device,
                #         feature_hw=(H_f, W_f),
                #     )

                # topk_idx_list.append(topk_idx)

                topk = 256
                topk_idx = self._get_topk_from_batch(
                    data={rgb_key: rgb_img.unsqueeze(0)},   # rgb_img: (T,C,H,W) -> (1,T,C,H,W)
                    rgb_key=rgb_key,
                    H_f=H_f,
                    W_f=W_f,
                    topk=topk,
                )

                topk_idx_list.append(topk_idx)


                # ========= 4) 根据 topk 反投影到 3D =========
                centers_3d_world = project_topk_idx_to_world_3d(
                    topk_idx=topk_idx,
                    depth=depth_img,       # (Bt,1,H,W)
                    intrinsic=intrinsic,   # (Bt,4,4)
                    extrinsic=extrinsic,   # (Bt,4,4)
                    image_wh=image_wh_bt,     # (Bt,2)
                    feature_hw=(H_f, W_f),
                    device=self.device,
                )


                 
                xyz, rgb_flat = depth_to_pointcloud_colored_batch(depth_img, rgb_img, intrinsic, extrinsic)

                pc_xyz_list.append(xyz)
                pc_rgb_list.append(rgb_flat)
                centers_list.append(centers_3d_world)





             # 视角数 V，每个 pc_xyz_list[i] 形状为 [B, N, 3]
            xyz_all = torch.cat(pc_xyz_list, dim=1)   # [B, V*N, 3]
            rgb_all = torch.cat(pc_rgb_list, dim=1)   # [B, V*N, 3]
            centers_3d = torch.cat(centers_list, dim=1).to(self.device)  # [B, V*N_center, 3]

            # --- 转为 torch，送入 PointGroup ---
            pc_fts = torch.cat([xyz_all, rgb_all], dim=2) # [64, N_total, 6]


            V = len(self.pixel_keys)
            topk = topk_idx_list[0].shape[1]          # 每视角的 topk
            required_groups = V * topk                   # 全部视角的 group 数

            model = PointGroup(
                num_groups=required_groups, group_size=32, knn=True
            ).to(self.device)


          
            neighborhoods, centers = model(pc_fts, custom_centers=centers_3d)

            # print("Neighborhoods:", neighborhoods.shape)
            # print("Centers:", centers.shape)

            # --- 编码 neighborhood
            # encoder = PCGroupEncoder(input_size=6, output_size=128).to(self.device)
            PCGroup_features = self.PCGroup_encoder(neighborhoods)
            Dg = PCGroup_features.size(-1)


            PCGroup_features_dict = {}
            Centers_dict = {}
            start = 0
            view_keys = list(self.pixel_keys)   # 或 ['pixels','pixels_egocentric']，跟训练时保持一致

            for v, rgb_key in enumerate(view_keys):
                H_f, W_f = hw_feat_list[v]
                N = H_f * W_f
                topk_idx_view = topk_idx_list[v]                  # (Bt, topk)

                # 该视角对应的局部 group 特征和中心
                features_sel = PCGroup_features[:, start:start+topk, :]   # (Bt, topk, Dg)
                centers_sel = centers[:, start:start+topk, :]             # (Bt, topk, 3)
                start += topk

                # scatter 回 full grid: (Bt, N, Dg)，没选中的位置为 0
                pcgroup_full = features_sel.new_zeros(PCGroup_features.size(0), N, Dg)
                pcgroup_full.scatter_(
                    1,
                    topk_idx_view.unsqueeze(-1).expand(-1, -1, Dg),  # (Bt, topk, Dg)
                    features_sel                                     # (Bt, topk, Dg)
                )

                PCGroup_features_dict[rgb_key] = pcgroup_full   # (Bt, N, Dg)
                Centers_dict[rgb_key] = centers_sel             # (Bt, topk, 3)
                    
        
            for rgb_key, depth_key, intrinsic_key, extrinsic_key in zip(
                            self.pixel_keys, self.depth_keys, self.intrinsic_keys, self.extrinsic_keys
                        ):
                
                # self.observation_buffer[rgb_key].append(
                #     self.test_aug(obs[rgb_key].transpose(1, 2, 0)).numpy()
                # )

                rgb_img = torch.as_tensor(
                    np.array(self.observation_buffer[rgb_key]), device=self.device
                ).float() #shape:torch.Size([1, 3, 128, 128])
                rgb_img = self.customAug(rgb_img / 255.0) if self.norm else rgb_img

                lang = lang_features if self.film else None
                rgb_feat = (
                    self.encoder[rgb_key](rgb_img, lang=lang)
                    if self.separate_encoders
                    else self.encoder(rgb_img, lang=lang)
                )  # (B*T, D)

         

                depth_img = torch.as_tensor(
                    np.array(self.observation_buffer[depth_key]), device=self.device
                ).float()#shape: torch.Size([1, 1, 128, 128])




                # depth_img = self.customAug(depth_img) if self.norm else depth_img
                # lang = None #深度图这里先别加吧
                lang = lang_features if self.film else None
                depth_feat = (
                    self.depth_encoder[depth_key](depth_img, lang=lang)
                    if self.separate_encoders_depth
                    else self.depth_encoder(depth_img, lang=lang)
                )  # (B*T, D)

                gen = DepthProbLabelGenerator(
                    max_depth=5.0, min_depth=0.01, num_depth=64, stride=[8]
                )
                depth_prob_gt = gen.transformts(depth_img)
                # print(depth_prob_gt.shape)  # (2, 256, 64)，16384=128*128


                intrinsic = torch.as_tensor(
                    np.array(self.observation_buffer[intrinsic_key]), device=self.device
                ).float()        # shape: (T, 4, 4) 或 (1, 4, 4)
                extrinsic = torch.as_tensor(
                    np.array(self.observation_buffer[extrinsic_key]), device=self.device
                ).float()        # shape: (T, 4, 4) 或 (1, 4, 4) shape:torch.Size([1, 1, 4, 4])
          

                # image_wh 如果不确定一致性，也可以用 depth 的 H/W 重建
                # depth 是 (Bt,1,H,W)，这里用原始 rgb/depth 的 H/W 构成 (B,1,2)
                B, H_d, W_d = depth_img.shape[0], depth_img.shape[-2], depth_img.shape[-1]
                image_wh = torch.tensor([W_d, H_d], device=self.device).view(1,1,2).repeat(B,1,1)


 
                fused_feat, _, _ = self.depth_fusion(
                    feature_maps=[rgb_feat],
                    feature_3d=[depth_feat],
                    batch_inputs={
                        "image_wh": image_wh,
                        "intrinsic": intrinsic,
                        "extrinsic": extrinsic,
                        "depth_prob_gt": depth_prob_gt,
                        "pcgroupft":PCGroup_features_dict[rgb_key],
                        "centers_3d": Centers_dict[rgb_key]# 对应的中心点 3D 坐标 
                    }
                )

                fused_feat = fused_feat[0]  # 如果是列表
                fused_feat = self.spatial_projection(fused_feat)
                features.append(fused_feat)








            if self.use_proprio:
                obs[self.proprio_key] = pre_process(obs[self.proprio_key])
                self.proprio_buffer.append(obs[self.proprio_key])
                proprio = torch.as_tensor(
                    np.array(self.proprio_buffer), device=self.device
                ).float()
                proprio = self.proprio_projector(proprio)
                features.append(proprio)

            features = torch.cat(features, dim=-1).view(-1, self.repr_dim)

        else:
            self.observation_buffer.append(obs[self.feature_key])
            features = torch.as_tensor(
                np.array(self.observation_buffer), device=self.device
            ).float()
            features = self.encoder(features)

        # prompt
        prompt_features = []
        if self.use_language:
            prompt_features.append(lang_features[-1:])
        if self.prompt not in [None, "text", "one_hot"]:
            if self.use_language:
                prompt_lang_features = lang_features[-1:]
                reshape_lang = True
            else:
                prompt_lang_features = None

            if self.obs_type == "pixels":
                for key in self.pixel_keys:
                    pixel = torch.as_tensor(
                        prompt[f"prompt_{key}"], device=self.device
                    ).float()
                    shape = pixel.shape
                    # reshape lang features
                    if self.use_language and reshape_lang:
                        prompt_lang_features = prompt_lang_features.repeat(shape[0], 1)
                        reshape_lang = False
                    # augment
                    pixel = self.customAug(pixel / 255.0) if self.norm else pixel
                    # encode
                    pixel = (
                        self.encoder[key](pixel, lang=prompt_lang_features)
                        if self.separate_encoders
                        else self.encoder(pixel, lang=prompt_lang_features)
                    )
                    prompt_features.append(pixel)
                if self.use_proprio:
                    proprio = torch.as_tensor(
                        prompt[f"prompt_{self.proprio_key}"], device=self.device
                    ).float()
                    proprio = self.proprio_projector(proprio)
                    prompt_features.append(proprio)
            else:
                prompt_feat = torch.as_tensor(
                    prompt[f"prompt_{self.feature_key}"], device=self.device
                ).float()
                prompt_feat = self.encoder(prompt_feat)
                prompt_features.append(prompt_feat)
        num_prompt_feats = len(prompt_features)
        if num_prompt_feats > 0:
            prompt_features = torch.cat(prompt_features, dim=-1).view(-1, self.repr_dim)
            features = torch.cat([prompt_features, features], dim=0)

        # Pass cluster center to actor for bet
        kwargs = {}
        if self.policy_head == "bet":
            kwargs["cluster_centers"] = self._cluster_centers

        stddev = utils.schedule(self.stddev_schedule, global_step)
        action = self.actor(features.unsqueeze(0), num_prompt_feats, stddev, **kwargs)

        if self.policy_head == "bet":
            _, offset, base_action = action
            action = base_action + offset
        elif self.policy_head == "vqbet":
            action = action["predicted_action"]
        elif self.policy_head == "diffusion":
            action = action[0]
        else:
            if eval_mode:
                action = action.mean
            else:
                action = action.sample()

        if self.temporal_agg:
            action = action.view(-1, self.num_queries, self._act_dim)
            self.all_time_actions[[step], step : step + self.num_queries] = action[-1:]
            actions_for_curr_step = self.all_time_actions[:, step]
            actions_populated = torch.all(actions_for_curr_step != 0, axis=1)
            actions_for_curr_step = actions_for_curr_step[actions_populated]
            k = 0.01
            exp_weights = np.exp(-k * np.arange(len(actions_for_curr_step)))
            exp_weights = exp_weights / exp_weights.sum()
            exp_weights = torch.from_numpy(exp_weights).to(self.device).unsqueeze(dim=1)
            action = (actions_for_curr_step * exp_weights).sum(dim=0, keepdim=True)
            if norm_stats is not None:
                return post_process(action.cpu().numpy()[0])
            return action.cpu().numpy()[0]
        else:
            if norm_stats is not None:
                return post_process(action.cpu().numpy()[0, -1])
            return action.cpu().numpy()[0, -1, :]
        


    def update(self, expert_replay_iter, step, update=True):

        def to_4x4_intrinsic(K):
            """
            K: (Bt,3,3) or (Bt,4,4)
            return: (Bt,4,4)
            """
            if K.shape[-2:] == (4, 4):
                return K
            Bt = K.shape[0]
            K4 = torch.eye(4, device=K.device, dtype=K.dtype).unsqueeze(0).repeat(Bt, 1, 1)
            K4[:, :3, :3] = K
            return K4

        def to_4x4_extrinsic(ext):
            """
            ext: (Bt,3,4) or (Bt,4,4)
            return: (Bt,4,4)
            """
            if ext.shape[-2:] == (4, 4):
                return ext
            Bt = ext.shape[0]
            E4 = torch.eye(4, device=ext.device, dtype=ext.dtype).unsqueeze(0).repeat(Bt, 1, 1)
            E4[:, :3, :4] = ext
            return E4
        metrics = dict()

        batch = next(expert_replay_iter)
        data = utils.to_torch(batch, self.device)
        action = data["actions"].float()


        # lang projection
        if self.use_language:
            lang_features = (
                data["task_emb"].float()[:, None].repeat(1, self.history_len, 1)
            )
            lang_features = self.language_projector(lang_features)
            lang_features = einops.rearrange(lang_features, "b t d -> (b t) d")



        else:
            lang_features = None
            lang_tokens = None

        # features
        if self.obs_type == "pixels":
            features = []

            pc_xyz_list = []
            pc_rgb_list = []
            centers_list = []

            topk_idx_list = []      # 每视角的 topk 索引 (Bt, topk)
            hw_feat_list = []       # 每视角的特征图大小 (H_f, W_f)
            # 先改这一个for循环
            view_keys = list(self.pixel_keys)

            # 这两个 dict 是给后面的 DepthFusionSpatialEnhancer 用的
            PCGroup_features_dict = {}
            Centers_dict = {}




            for rgb_key, depth_key, intrinsic_key, extrinsic_key in zip(
                self.pixel_keys, self.depth_keys, self.intrinsic_keys, self.extrinsic_keys
            ):  # RGB
                rgb = data[rgb_key].float()
                shape = rgb.shape  # (B, T, C, H, W) shape:torch.Size([64, 1, 3, 128, 128])
                rgb = einops.rearrange(rgb, "b t c h w -> (b t) c h w") 
                rgb = self.customAug(rgb / 255.0) if self.norm else rgb


                depth = data[depth_key].float()
                depth = einops.rearrange(depth, "b t h w c -> (b t) c h w")

                lang = lang_features if self.film else None
                if self.train_encoder:
                    rgb_feat = self.encoder[rgb_key](rgb, lang=lang) if self.separate_encoders else self.encoder(rgb, lang=lang)
                else:
                    with torch.no_grad():
                        rgb_feat = self.encoder[rgb_key](rgb, lang=lang) if self.separate_encoders else self.encoder(rgb, lang=lang)
                # rgb_feat: (B*T, C_f, H_f, W_f)
        

                # rgb_feat: (Bt, C_f, H_f, W_f)
                Bt, C_f, H_f, W_f = rgb_feat.shape
                N = H_f * W_f
                hw_feat_list.append((H_f, W_f))

  
                topk = 256

                # ✅ 直接从离线数据取
                topk_idx = self._get_topk_from_batch(data, rgb_key, H_f, W_f, topk=topk)


                topk_idx_list.append(topk_idx)


                B, T = shape[0], shape[1] # shape 是 (B,T,C,H,W)

                K = data[intrinsic_key].to(self.device)
                E = data[extrinsic_key].to(self.device)

                # 1) squeeze 掉多余的 1 维
                # 可能是 (B,1,3,3)/(B,1,4,4) 或 (B,1,3,4)/(B,1,4,4)
                if K.ndim == 4: # (B,1,*,*)
                    K = K[:, 0]
                if E.ndim == 4:
                    E = E[:, 0]

                # 2) 扩成 Bt
                # 如果你的 K/E 是 (B,*,*)（每个 episode 一份），就 repeat_interleave；
                # 如果你已经存的是 per-frame (B,T,*,*)，那就改成 einops.rearrange。
                K_bt = K.repeat_interleave(T, dim=0) # (Bt,*,*)
                E_bt = E.repeat_interleave(T, dim=0) # (Bt,*,*)

                # 3) 转 4x4（兼容 3x3 / 3x4）
                K_bt = to_4x4_intrinsic(K_bt) # (Bt,4,4)
                E_bt = to_4x4_extrinsic(E_bt) # (Bt,4,4) 这里仍然是 w2c (Twc)

                # 4) 关键：w2c -> c2w
                Tcw_bt = torch.inverse(E_bt) # (Bt,4,4) cam2world

                # 5) image_wh：直接用 depth 的分辨率最稳（避免你传的 hw_key 跟 depth 不一致）
                _, _, H_d, W_d = depth.shape
                image_wh_bt = torch.tensor([W_d, H_d], device=self.device, dtype=K_bt.dtype).view(1, 2).repeat(B*T, 1)




                # 使用工具函数：从 topk 索引直接反投影到 3D（按 feature_hw→image 的映射）
                centers_3d_world = project_topk_idx_to_world_3d(
                    topk_idx=topk_idx,
                    depth=depth,
                    intrinsic=K_bt,
                    extrinsic=Tcw_bt,
                    image_wh=image_wh_bt,
                    feature_hw=(H_f, W_f),
                    device=self.device,
                )
                
                xyz, rgb_flat = depth_to_pointcloud_colored_batch(depth, rgb, K_bt, Tcw_bt)

                pc_xyz_list.append(xyz)
                pc_rgb_list.append(rgb_flat)
                centers_list.append(centers_3d_world)



            # 视角数 V，每个 pc_xyz_list[i] 形状为 [B, N, 3]
            xyz_all = torch.cat(pc_xyz_list, dim=1)   # [B, V*N, 3] shape:torch.Size([64, 32768, 3])
            rgb_all = torch.cat(pc_rgb_list, dim=1)   # [B, V*N, 3]
            centers_3d = torch.cat(centers_list, dim=1).to(self.device)  # [B, V*N_center, 3]

            # --- 转为 torch，送入 PointGroup ---
            pc_fts = torch.cat([xyz_all, rgb_all], dim=2) # [64, N_total, 6]

            V = len(self.pixel_keys)
            topk = topk_idx_list[0].shape[1]  # 每视角的 topk
            total_groups = V * topk

            required_groups = total_groups #256 #128+128

            model = PointGroup(num_groups=required_groups, group_size=32, knn=True).to(self.device)
            
            neighborhoods, centers = model(pc_fts, custom_centers=centers_3d)

            # print("Neighborhoods:", neighborhoods.shape)
            # print("Centers:", centers.shape)

            # --- 编码 neighborhood
            # encoder = PCGroupEncoder(input_size=6, output_size=128).to(self.device)
            PCGroup_features = self.PCGroup_encoder(neighborhoods)

            Dg = PCGroup_features.size(-1) 


            # ----------------------
            # 2.3 按视角切回去，用 scatter_ 回填 full grid (H_f*W_f)
            # ----------------------
            start = 0
            # view_keys = ['pixels', 'pixels_egocentric']
            view_keys = list(self.pixel_keys)
            for v, rgb_key in enumerate(view_keys):
                H_f, W_f = hw_feat_list[v]
                N = H_f * W_f
                topk_idx_view = topk_idx_list[v]              # (Bt, topk)

                # 该视角对应的那段 group 特征和中心
                features_sel = PCGroup_features[:, start:start+topk, :]  # (Bt, topk, Dg)
                centers_sel = centers[:, start:start+topk, :]            # (Bt, topk, 3)
                start += topk

                # scatter 回 full grid: (Bt, N, Dg)，没选中的位置为 0
                pcgroup_full = features_sel.new_zeros(PCGroup_features.size(0), N, Dg)
                pcgroup_full.scatter_(
                    1,
                    topk_idx_view.unsqueeze(-1).expand(-1, -1, Dg),  # (Bt, topk, Dg)
                    features_sel                                     # (Bt, topk, Dg)
                )

                PCGroup_features_dict[rgb_key] = pcgroup_full   # (Bt, N, Dg)
                Centers_dict[rgb_key] = centers_sel             # (Bt, topk, 3)


            # 先改这一个for循环

            for rgb_key, depth_key, intrinsic_key, extrinsic_key in zip(
                self.pixel_keys, self.depth_keys, self.intrinsic_keys, self.extrinsic_keys
            ):  # RGB
                rgb = data[rgb_key].float()
                shape = rgb.shape  # (B, T, C, H, W)
                rgb = einops.rearrange(rgb, "b t c h w -> (b t) c h w")
                rgb = self.customAug(rgb / 255.0) if self.norm else rgb


                lang = lang_features if self.film else None

                
                if self.train_encoder:
                    rgb_feat = self.encoder[rgb_key](rgb, lang=lang) if self.separate_encoders else self.encoder(rgb, lang=lang)
                else:
                    with torch.no_grad():
                        rgb_feat = self.encoder[rgb_key](rgb, lang=lang) if self.separate_encoders else self.encoder(rgb, lang=lang)
                
                #shape:torch.Size([64, 128, 16, 16])ß
                # Depth
                depth = data[depth_key].float()
                depth = einops.rearrange(depth, "b t h w c -> (b t) c h w")
                #shape:torch.Size([64, 1, 128, 128])
                # lang = None #深度图这里先别加吧
                lang = lang_features if self.film else None

               
               
                if self.train_encoder: #shape: torch.Size([64, 128, 16, 16])
                    depth_feat = self.depth_encoder[depth_key](depth, lang=lang) if self.separate_encoders_depth else self.depth_encoder(depth, lang=lang)
                else:
                    with torch.no_grad():
                        depth_feat = self.depth_encoder[depth_key](depth, lang=lang) if self.separate_encoders_depth else self.depth_encoder(depth, lang=lang)
                #(b 256 16 16)
                # 融合 RGB 和 Depth
                        
                gen = DepthProbLabelGenerator(
                    max_depth=5.0, min_depth=0.01, num_depth=64, stride=[8]
                )
                depth_prob_gt = gen.transformts(depth)
                # print(depth_prob_gt.shape)  # (2, 256, 64)，16384=128*128

                # fused_feat = self.rgbd_fuser(rgb_feat, depth_feat) 
               
                # --- 相机参数 ---
                # intrinsic = data[intrinsic_key].to(self.device)    # (B, 1, 4, 4)
                # extrinsic = data[extrinsic_key].to(self.device)    # (B, 1, 4, 4)
                # image_wh  = data[hw_key].to(self.device)           # (B, 1, 2)

                intrinsic = data[intrinsic_key].to(self.device)
                extrinsic = data[extrinsic_key].to(self.device)
                # image_wh  = data[hw_key].to(self.device)

                # squeeze (B,1,*,*) -> (B,*,*) 再处理更清晰
                K_b = intrinsic[:, 0] if intrinsic.ndim == 4 else intrinsic
                E_b = extrinsic[:, 0] if extrinsic.ndim == 4 else extrinsic

                K_b = to_4x4_intrinsic(K_b)
                E_b = to_4x4_extrinsic(E_b)      # 仍是 Twc
                Tcw_b = torch.inverse(E_b)       # ✅ c2w

                # 再 pack 回 (B,1,4,4)，保持你后面模块输入形状不变
                intrinsic = K_b[:, None]         # (B,1,4,4)
                extrinsic = Tcw_b[:, None]       # ✅ (B,1,4,4)

                # image_wh 如果不确定一致性，也可以用 depth 的 H/W 重建
                # depth 是 (Bt,1,H,W)，这里用原始 rgb/depth 的 H/W 构成 (B,1,2)
                H_d, W_d = depth.shape[-2], depth.shape[-1]
                image_wh = torch.tensor([W_d, H_d], device=self.device).view(1,1,2).repeat(B,1,1)

                # --- 空间增强融合 ---
                batch_inputs = {
                    "image_wh": image_wh,         # (B, 1, 2) shape:torch.Size([64, 1, 2])
                    "intrinsic": intrinsic,       # (B, 1, 4, 4)
                    "extrinsic": extrinsic,       # (B, 1, 4, 4)
                    "depth_prob_gt": depth_prob_gt,         # 有监督可加
                    "pcgroupft":PCGroup_features_dict[rgb_key],
                    "centers_3d": Centers_dict[rgb_key] #centers_feature这个可以不管，后面都没用
                }


                # 2. 空间融合
                fused_feat, depth_prob, depth_loss = self.depth_fusion(
                    feature_maps=[rgb_feat],       # [B*T, C, H, W] 或 [1, C, H, W]
                    feature_3d=[depth_feat],         # [B*T, C, H, W]
                    batch_inputs=batch_inputs
                )#shape:torch.Size([64, 128, 16, 16])
                fused_feat = fused_feat[0]
                
                fused_feat = self.spatial_projection(fused_feat)  # [B*T, repr_dim]

                ###这个输出还是[B*T, C, H, W]

                fused_feat = einops.rearrange(fused_feat, "(b t) d -> b t d", t=shape[1])
                features.append(fused_feat)


            if self.use_proprio:
                proprio = data[self.proprio_key].float()
                proprio = self.proprio_projector(proprio)
                features.append(proprio)
            # concatenate
            features = torch.cat(features, dim=-1).view(
                action.shape[0], -1, self.repr_dim
            )  # (B, T * num_feat_per_step, D)
        else:
            features = data[self.feature_key].float()
            shape = features.shape
            if self.train_encoder:
                features = self.encoder(features)
            else:
                with torch.no_grad():
                    features = self.encoder(features)

        # prompt
        prompt_features = []
        if self.use_language:
            lang_features = einops.rearrange(
                lang_features, "(b t) d -> b t d", t=shape[1]
            )
            prompt_features.append(lang_features[:, -1:])
        if self.prompt not in [None, "text", "one_hot"]:
            if self.use_language:
                prompt_lang_features = lang_features[:, -1:]
                reshape_lang = True
            else:
                prompt_lang_features = None

            if self.obs_type == "pixels":
                for key in self.pixel_keys:
                    pixel = data[f"prompt_{key}"].float()
                    shape = pixel.shape
                    # reshape lang features
                    if self.use_language and reshape_lang:
                        prompt_lang_features = prompt_lang_features.repeat(
                            1, shape[1], 1
                        )
                        prompt_lang_features = einops.rearrange(
                            prompt_lang_features, "b t d -> (b t) d"
                        )
                        reshape_lang = False
                    # rearrange
                    pixel = einops.rearrange(pixel, "b t c h w -> (b t) c h w")
                    # augment
                    pixel = self.customAug(pixel / 255.0) if self.norm else pixel
                    # encode
                    if self.train_encoder:
                        pixel = (
                            self.encoder[key](pixel, lang=prompt_lang_features)
                            if self.separate_encoders
                            else self.encoder(pixel, lang=prompt_lang_features)
                        )
                    else:
                        with torch.no_grad():
                            pixel = (
                                self.encoder[key](pixel, lang=prompt_lang_features)
                                if self.separate_encoders
                                else self.encoder(pixel, lang=prompt_lang_features)
                            )
                    pixel = einops.rearrange(pixel, "(b t) d -> b t d", t=shape[1])
                    prompt_features.append(pixel)
                if self.use_proprio:
                    proprio = data[f"prompt_{self.proprio_key}"].float()
                    proprio = self.proprio_projector(proprio)
                    prompt_features.append(proprio)
            else:
                prompt_feat = data[f"prompt_{self.feature_key}"].float()
                if self.train_encoder:
                    prompt_feat = self.encoder(prompt_feat)
                else:
                    with torch.no_grad():
                        prompt_feat = self.encoder(prompt_feat)
                prompt_features.append(prompt_feat)


        num_prompt_feats = len(prompt_features) if len(prompt_features) > 0 else 0
        if num_prompt_feats > 0:
            prompt_features = torch.cat(prompt_features, dim=-1).view(
                action.shape[0], -1, self.repr_dim
            )
            # prepend prompt features
            features = torch.cat([prompt_features, features], dim=1)

        # rearrange action
        if self.temporal_agg:
            action = einops.rearrange(action, "b t1 t2 d -> b t1 (t2 d)")

        # Pass cluster center to actor for bet
        kwargs = {}
        if self.policy_head == "bet":
            kwargs["cluster_centers"] = self._cluster_centers

        if update:
            # actor loss
            stddev = utils.schedule(self.stddev_schedule, step)
            _, actor_loss = self.actor(
                features, num_prompt_feats, stddev, action, **kwargs
            )

            if self.train_encoder:
                self.encoder_opt.zero_grad(set_to_none=True)
            if self.obs_type == "pixels" and self.use_proprio:
                self.proprio_opt.zero_grad(set_to_none=True)
            if self.use_language:
                self.language_opt.zero_grad(set_to_none=True)
            self.actor_opt.zero_grad(set_to_none=True)

            self.depth_fusion_opt.zero_grad(set_to_none=True)
            self.pcgroup_opt.zero_grad(set_to_none=True)
            self.spatial_projection_opt.zero_grad(set_to_none=True)

            lambda_depth = self.depth_fusion.loss_depth_weight
            # total_loss = actor_loss["actor_loss"] + lambda_depth * depth_loss
            total_loss = actor_loss["actor_loss"]
            total_loss.backward()

            # actor_loss["actor_loss"].backward()
            if self.train_encoder:
                self.encoder_opt.step()
            if self.obs_type == "pixels" and self.use_proprio:
                self.proprio_opt.step()
            if self.use_language:
                self.language_opt.step()
            self.actor_opt.step()

            self.depth_fusion_opt.step()
            self.pcgroup_opt.step()
            self.spatial_projection_opt.step()

            if self.policy_head == "diffusion" and step % 10 == 0:
                self.actor._action_head.net.ema_step()

            if self.use_tb:
                for key, value in actor_loss.items():
                    metrics[key] = value.item()
                # metrics["depth_loss"] = depth_loss.item()

            return metrics

        else:
            stddev = utils.schedule(self.stddev_schedule, step)
            pred_action, actor_loss = self.actor(
                features, num_prompt_feats, stddev, action, **kwargs
            )

            if self.use_tb:
                for key, value in actor_loss.items():
                    metrics[key] = value.item()
            metrics["gt_action"] = action.cpu().numpy()
            # predicted action
            if self.policy_head == "bet":
                _, offset, base_action = pred_action
                pred_action = base_action + offset
            elif self.policy_head == "vqbet":
                pred_action = pred_action["predicted_action"]
            elif self.policy_head == "diffusion":
                pred_action = pred_action[0]
            else:
                pred_action = pred_action.mean
            metrics["pred_action"] = pred_action.cpu().numpy()

            return metrics



    def save_snapshot(self):
        model_keys = ["actor", "encoder", "depth_fusion", "PCGroup_encoder", "spatial_projection"]
        opt_keys = ["actor_opt", "depth_fusion_opt", "pcgroup_opt", "spatial_projection_opt"]
        if self.train_encoder:
            opt_keys += ["encoder_opt"]
        if self.obs_type == "pixels" and self.use_proprio:
            model_keys += ["proprio_projector"]
            opt_keys += ["proprio_opt"]
        if self.use_language:
            model_keys += ["language_projector"]
            
            opt_keys += ["language_opt"]
        # models
            

        payload = {
            k: self.__dict__[k].state_dict() for k in model_keys if k != "encoder"
        }

        if "encoder" in model_keys:
            if self.separate_encoders:
                for key in self.pixel_keys:
                    payload[f"encoder_{key}"] = self.encoder[key].state_dict()
            else:
                payload["encoder"] = self.encoder.state_dict()


                # --- Depth encoder ---
            if self.separate_encoders_depth:
                for key in self.depth_keys:
                    payload[f"depth_encoder_{key}"] = self.depth_encoder[key].state_dict()
            else:
                payload["depth_encoder"] = self.depth_encoder.state_dict()


        # optimizers
        payload.update({k: self.__dict__[k] for k in opt_keys})

        if self.policy_head == "bet":
            payload["cluster_centers"] = self._cluster_centers
        elif self.policy_head == "vqbet":
            payload["vqvae"] = self.actor._action_head._vqvae_model.state_dict()

        others = [
            "use_proprio",
            "use_language",
            "max_episode_len",
        ]
        payload.update({k: self.__dict__[k] for k in others})
        return payload
    

    def load_snapshot(self, payload, eval=False, load_opt=False):
        # models
        # model_keys = ["actor", "encoder"]
        model_keys = ["actor", "encoder", "depth_fusion", "PCGroup_encoder", "spatial_projection"]
        if self.obs_type == "pixels" and self.use_proprio:
            model_keys += ["proprio_projector"]
        if self.use_language:
            model_keys += ["language_projector"]
          


        for k in model_keys:
            if k == "encoder":    
            # if k == "encoder" and self.separate_encoders:
                # for key in self.pixel_keys:
                #     self.encoder[key].load_state_dict(payload[f"encoder_{key}"])
                            # --- RGB encoder ---
                if self.separate_encoders:
                    for key in self.pixel_keys:
                        self.encoder[key].load_state_dict(payload[f"encoder_{key}"])
                else:
                    self.encoder.load_state_dict(payload["encoder"])
                # --- Depth encoder ---
                if self.separate_encoders_depth:
                    for key in self.depth_keys:
                        self.depth_encoder[key].load_state_dict(payload[f"depth_encoder_{key}"])
                else:
                    self.depth_encoder.load_state_dict(payload["depth_encoder"])
            else:
                self.__dict__[k].load_state_dict(payload[k])



        if self.policy_head == "bet":
            assert "cluster_centers" in payload
            "Cluster centers must be provided for BeT"
            self._cluster_centers = payload["cluster_centers"]
        elif self.policy_head == "vqbet":
            assert "vqvae" in payload
            "VQ-VAE model must be provided for VQ-BET"
            self.actor._action_head._vqvae_model.load_state_dict(payload["vqvae"])

        if eval:
            self.train(False)
            return

        # if not eval
        if not load_opt:
            self.reinit_optimizers()
        else:
            #opt_keys = ["actor_opt"]
            opt_keys = ["actor_opt", "depth_fusion_opt", "pcgroup_opt", "spatial_projection_opt"]
    
            if self.train_encoder:
                opt_keys += ["encoder_opt"]


            if self.obs_type == "pixels" and self.use_proprio:
                opt_keys += ["proprio_opt"]
            if self.use_language:
                opt_keys += ["language_opt"]

            for k in opt_keys:
                self.__dict__[k] = payload[k]


        self.train(True)
