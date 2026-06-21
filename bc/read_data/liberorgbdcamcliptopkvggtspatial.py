import random
import numpy as np
import pickle as pkl
from pathlib import Path

import torch
import torchvision.transforms as transforms
from torch.utils.data import IterableDataset


class BCDataset(IterableDataset): #IterableDataset 天然就是每个 DataLoader worker / 每个进程各自独立读取数据流。
    def __init__(
        self,
        path,
        suite,
        scenes,
        tasks,
        num_demos_per_task,
        obs_type,
        history,
        history_len,
        prompt,
        temporal_agg,
        num_queries,
        img_size,
        intermediate_goal_step=50,
        store_actions=False,
    ):
        self._obs_type = obs_type
        self._prompt = prompt
        self._history = history
        self._history_len = history_len if history else 1
        self.img_size = img_size
        self.intermediate_goal_step = intermediate_goal_step

        # temporal_aggregation
        self._temporal_agg = temporal_agg
        self._num_queries = num_queries

        # Convert task_names, which is a list, to a dictionary
        tasks = {task_name: scene[task_name] for scene in tasks for task_name in scene}

        # Get relevant task names
        task_name = []
        for scene in scenes:
            task_name.extend([task_name for task_name in tasks[scene]])

        # get data paths
        self._paths = []
        # for suite in suites:
        self._paths.extend(list((Path(path) / suite).glob("*")))

        if task_name is not None:
            paths = {}
            idx2name = {}
            for path in self._paths:
                task = str(path).split(".")[0].split("/")[-1]
                if task in task_name:
                    # get idx of task in task_name
                    idx = task_name.index(task)
                    paths[idx] = path
                    idx2name[idx] = task
            del self._paths
            self._paths = paths

        # store actions
        if store_actions:
            self.actions = []

        # read data
        self._episodes = {}
        self._max_episode_len = 0
        self._max_state_dim = 0
        self._num_samples = 0
        for _path_idx in self._paths:
            print(f"Loading {str(self._paths[_path_idx])}")
            # read
            data = pkl.load(open(str(self._paths[_path_idx]), "rb"))
            observations = (
                data["observations"] if self._obs_type == "pixels" else data["states"]
            )
            actions = data["actions"]
            task_emb = data["task_emb"]
            # task = data["task"]
            # store
            self._episodes[_path_idx] = []
            for i in range(min(num_demos_per_task, len(observations))):
                episode = dict(
                    observation=observations[i],
                    action=actions[i],
                    task_emb=task_emb,
                    # task = task,
                )
                self._episodes[_path_idx].append(episode)
                self._max_episode_len = max(
                    self._max_episode_len,
                    (
                        len(observations[i])
                        if not isinstance(observations[i], dict)
                        else len(observations[i]["pixels"])
                    ),
                )
                # if obs_type == 'features':
                self._max_state_dim = max(
                    self._max_state_dim, data["states"][i].shape[-1]
                )
                self._num_samples += (
                    len(observations[i])
                    if self._obs_type == "features"
                    else len(observations[i]["pixels"])
                )

                # store actions
                if store_actions:
                    self.actions.append(actions[i])

        self.stats = {
            "actions": {
                "min": 0,
                "max": 1,
            },
            "proprioceptive": {
                "min": 0,
                "max": 1,
            },
        }
        self.preprocess = {
            "actions": lambda x: (x - self.stats["actions"]["min"])
            / (self.stats["actions"]["max"] - self.stats["actions"]["min"] + 1e-5),
            "proprioceptive": lambda x: (x - self.stats["proprioceptive"]["min"])
            / (
                self.stats["proprioceptive"]["max"]
                - self.stats["proprioceptive"]["min"]
                + 1e-5
            ),
        }

        # augmentation
        self.aug = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.ToTensor(),
            ]
        )

        # Samples from envs
        self.envs_till_idx = len(self._episodes)

    def _sample_episode(self, env_idx=None):
        idx = random.randint(0, self.envs_till_idx - 1) if env_idx is None else env_idx
        episode = random.choice(self._episodes[idx])
        return (episode, idx) if env_idx is None else episode

    def _sample(self):
        episodes, env_idx = self._sample_episode()
        observations = episodes["observation"]
        actions = episodes["action"]
        task_emb = episodes["task_emb"]
        # task = episodes["task"]

        if self._obs_type == "pixels":
            # Sample obs, action
            sample_idx = np.random.randint(
                0, len(observations["pixels"]) - self._history_len
            )
            sampled_pixel = observations["pixels"][
                sample_idx : sample_idx + self._history_len
            ]
            sampled_pixel_egocentric = observations["pixels_egocentric"][
                sample_idx : sample_idx + self._history_len
            ]

            # # ====== Top-k patch index 采样（可选字段，向后兼容） ======
            # sampled_topk_pixels = None
            # sampled_topk_pixels_egocentric = None

        
            # sampled_topk_pixels = observations["topk_pixels"][sample_idx : sample_idx + self._history_len]
            # sampled_topk_pixels_egocentric = observations["topk_pixels_egocentric"][sample_idx : sample_idx + self._history_len]

            # # 注意：你存的是 uint16，PyTorch 对 uint16 支持不稳定；这里转成 int64 最稳
            # sampled_topk_pixels = torch.from_numpy(np.asarray(sampled_topk_pixels, dtype=np.int64))          # [H, topk]
            # sampled_topk_pixels_egocentric = torch.from_numpy(np.asarray(sampled_topk_pixels_egocentric, dtype=np.int64))


            # Depth Maps
            sampled_depths = observations["vggt_depth"][sample_idx : sample_idx + self._history_len]
            sampled_depths_egocentric = observations["vggt_depth_egocentric"][sample_idx : sample_idx + self._history_len]
            
            # Conf Maps (New)
            raw_conf = observations["vggt_depth_conf"][sample_idx : sample_idx + self._history_len]
            raw_conf_ego = observations["vggt_depth_conf_egocentric"][sample_idx : sample_idx + self._history_len]

            # Intrinsics / Extrinsics
            sampled_intrinsic = observations["vggt_intrinsic"][sample_idx : sample_idx + self._history_len]
            sampled_extrinsic = observations["vggt_extrinsic"][sample_idx : sample_idx + self._history_len]
            
            sampled_intrinsic_ego = observations["vggt_intrinsic_egocentric"][sample_idx : sample_idx + self._history_len]
            sampled_extrinsic_ego = observations["vggt_extrinsic_egocentric"][sample_idx : sample_idx + self._history_len]



            sampled_pixel = torch.stack(
                [self.aug(sampled_pixel[i]) for i in range(len(sampled_pixel))]
            )
            sampled_pixel_egocentric = torch.stack(
                [
                    self.aug(sampled_pixel_egocentric[i])
                    for i in range(len(sampled_pixel_egocentric))
                ]
            )


    
        
                # depth2m 直接转 tensor（不归一化为0-1）
            # sampled_depths2m = torch.tensor(np.array(sampled_depths2m))
            # sampled_depths_egocentric2m = torch.tensor(np.array(sampled_depths_egocentric2m))

            sampled_depths = torch.tensor(np.array(sampled_depths))
            sampled_depths_egocentric = torch.tensor(np.array(sampled_depths_egocentric))


            # 相机参数，直接转成 (history, ...) np/tensor
            sampled_intrinsic = torch.tensor(np.array(sampled_intrinsic))
            sampled_extrinsic = torch.tensor(np.array(sampled_extrinsic))
         
            sampled_intrinsic_ego = torch.tensor(np.array(sampled_intrinsic_ego))
            sampled_extrinsic_ego = torch.tensor(np.array(sampled_extrinsic_ego))
       

            # Conf -> Tensor
                # 注意：vggt_depth_conf 可能是 (H, W)，需要变成 (H, W, 1) 或者直接处理
                # 这里统一加一个维度方便处理，或者如果已经是 (H,W) 且 aug 能处理最好
            if raw_conf.ndim == 3: # (T, H, W)
                raw_conf = raw_conf[..., np.newaxis] # -> (T, H, W, 1)
            if raw_conf_ego.ndim == 3:
                raw_conf_ego = raw_conf_ego[..., np.newaxis]
            sampled_conf = torch.tensor(np.array(raw_conf)) 
            sampled_conf_egocentric = torch.tensor(np.array(raw_conf_ego)) 

            sampled_proprioceptive_state = np.concatenate(
                [
                    observations["joint_states"][
                        sample_idx : sample_idx + self._history_len
                    ],
                    observations["gripper_states"][
                        sample_idx : sample_idx + self._history_len
                    ],
                ],
                axis=-1,
            )


            if self._temporal_agg:
                # arrange sampled action to be of shape (history_len, num_queries, action_dim)
                sampled_action = np.zeros(
                    (self._history_len, self._num_queries, actions.shape[-1])
                )
                num_actions = (
                    self._history_len + self._num_queries - 1
                )  # -1 since its num_queries including the last action of the history
                act = np.zeros((num_actions, actions.shape[-1]))
                act[
                    : min(len(actions), sample_idx + num_actions) - sample_idx
                ] = actions[sample_idx : sample_idx + num_actions]
                sampled_action = np.lib.stride_tricks.sliding_window_view(
                    act, (self._num_queries, actions.shape[-1])
                )
                sampled_action = sampled_action[:, 0]
            else:
                sampled_action = actions[sample_idx : sample_idx + self._history_len]


            if self._prompt == "text":
                return {
                    "pixels": sampled_pixel,
                    "pixels_egocentric": sampled_pixel_egocentric,

                    # ✅ 新增
                    # "topk_pixels": sampled_topk_pixels,                       # shape: [history_len, topk] or None
                    # "topk_pixels_egocentric": sampled_topk_pixels_egocentric, # shape: [history_len, topk] or None

                    "depths": sampled_depths,
                    "depths_egocentric": sampled_depths_egocentric,
                    # New Conf keys
                    "depth_conf": sampled_conf,
                    "depth_conf_egocentric": sampled_conf_egocentric,                
                    "agentview_intrinsic": sampled_intrinsic,
                    "agentview_extrinsic": sampled_extrinsic,
              
                    "eye_in_hand_intrinsic": sampled_intrinsic_ego,
                    "eye_in_hand_extrinsic": sampled_extrinsic_ego,
                  
                    "proprioceptive": self.preprocess["proprioceptive"](sampled_proprioceptive_state),
                    "actions": self.preprocess["actions"](sampled_action),
                    "task_emb": task_emb,
                    # "task": task
                }
         

    def sample_test(self, env_idx, step=None):
        episode = self._sample_episode(env_idx)
        observations = episode["observation"]
        actions = episode["action"]
        task_emb = episode["task_emb"]
        # task = episode["task"]

        if self._obs_type == "pixels":
            pixels_shape = observations["pixels"].shape

            # observation
            if self._prompt == None or self._prompt == "text":
                prompt_pixel = None
                prompt_pixel_egocentric = None
                prompt_topk = None
                prompt_topk_ego = None

                prompt_depth = None
                prompt_depth_egocentric = None
                prompt_proprioceptive_state = None
                prompt_action = None
             
                prompt_agentview_intrinsic = None
                prompt_agentview_extrinsic = None
               
                prompt_eye_in_hand_intrinsic = None
                prompt_eye_in_hand_extrinsic = None


            
            return {
                "prompt_pixels": prompt_pixel,
                "prompt_pixels_egocentric": prompt_pixel_egocentric,

                # # ✅ 新增
                # "prompt_topk_pixels": prompt_topk,                       # shape: [history_len, topk] or None
                # "prompt_topk_pixels_egocentric": prompt_topk_ego, # shape: [history_len, topk] or None

                "prompt_depths": prompt_depth,
                "prompt_depths_egocentric": prompt_depth_egocentric,
                
            
                "prompt_agentview_intrinsic": prompt_agentview_intrinsic,
                "prompt_agentview_extrinsic": prompt_agentview_extrinsic,
               
                "prompt_eye_in_hand_intrinsic": prompt_eye_in_hand_intrinsic,
                "prompt_eye_in_hand_extrinsic": prompt_eye_in_hand_extrinsic,
               
                "depth_conf": None,
                "depth_conf_egocentric": None,   
                "prompt_proprioceptive": (
                    self.preprocess["proprioceptive"](prompt_proprioceptive_state)
                    if prompt_proprioceptive_state is not None
                    else None
                ),
                "prompt_actions": (
                    self.preprocess["actions"](prompt_action)
                    if prompt_action is not None
                    else None
                ),
                "task_emb": task_emb,
                # "task": task,s
            }


    def __iter__(self):
        while True:
            yield self._sample()

    def __len__(self):
        return self._num_samples
