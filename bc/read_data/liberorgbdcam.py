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
            # store
            self._episodes[_path_idx] = []
            for i in range(min(num_demos_per_task, len(observations))):
                episode = dict(
                    observation=observations[i],
                    action=actions[i],
                    task_emb=task_emb,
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

            sampled_depths = observations["depths"][
                sample_idx : sample_idx + self._history_len
            ]

            sampled_depths_egocentric = observations["depths_egocentric"][
                sample_idx : sample_idx + self._history_len
            ]

            # 新增采样
            sampled_depths2m = observations["depths2m"][sample_idx : sample_idx + self._history_len]
            sampled_depths_egocentric2m = observations["depths_egocentric2m"][sample_idx : sample_idx + self._history_len]

            sampled_intrinsic = observations["agentview_intrinsic"][sample_idx : sample_idx + self._history_len]
            sampled_extrinsic = observations["agentview_extrinsic"][sample_idx : sample_idx + self._history_len]
            sampled_projection_mat = observations["agentview_projection_mat"][sample_idx : sample_idx + self._history_len]
            sampled_image_wh = observations["agentview_image_wh"][sample_idx : sample_idx + self._history_len]

            sampled_intrinsic_ego = observations["eye_in_hand_intrinsic"][sample_idx : sample_idx + self._history_len]
            sampled_extrinsic_ego = observations["eye_in_hand_extrinsic"][sample_idx : sample_idx + self._history_len]
            sampled_projection_mat_ego = observations["eye_in_hand_projection_mat"][sample_idx : sample_idx + self._history_len]
            sampled_image_wh_ego = observations["eye_in_hand_image_wh"][sample_idx : sample_idx + self._history_len]



            sampled_pixel = torch.stack(
                [self.aug(sampled_pixel[i]) for i in range(len(sampled_pixel))]
            )
            sampled_pixel_egocentric = torch.stack(
                [
                    self.aug(sampled_pixel_egocentric[i])
                    for i in range(len(sampled_pixel_egocentric))
                ]
            )


            sampled_depths = torch.stack(
                [self.aug(sampled_depths[i]) for i in range(len(sampled_depths))]
            )
            sampled_depths_egocentric = torch.stack(
                [
                    self.aug(sampled_depths_egocentric[i])
                    for i in range(len(sampled_depths_egocentric))
                ]
            )

                # depth2m 直接转 tensor（不归一化为0-1）
            # sampled_depths2m = torch.tensor(np.array(sampled_depths2m))
            # sampled_depths_egocentric2m = torch.tensor(np.array(sampled_depths_egocentric2m))

            sampled_depths2m  = torch.stack(
                [self.aug(sampled_depths2m[i]) for i in range(len(sampled_depths2m))]
            )
            sampled_depths_egocentric2m  = torch.stack(
                [
                    self.aug(sampled_depths_egocentric2m[i])
                    for i in range(len(sampled_depths_egocentric2m))
                ]
            )

            # 相机参数，直接转成 (history, ...) np/tensor
            sampled_intrinsic = torch.tensor(np.array(sampled_intrinsic))
            sampled_extrinsic = torch.tensor(np.array(sampled_extrinsic))
            sampled_projection_mat = torch.tensor(np.array(sampled_projection_mat))
            sampled_image_wh = torch.tensor(np.array(sampled_image_wh))
            sampled_intrinsic_ego = torch.tensor(np.array(sampled_intrinsic_ego))
            sampled_extrinsic_ego = torch.tensor(np.array(sampled_extrinsic_ego))
            sampled_projection_mat_ego = torch.tensor(np.array(sampled_projection_mat_ego))
            sampled_image_wh_ego = torch.tensor(np.array(sampled_image_wh_ego))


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
                    "depths": sampled_depths,
                    "depths_egocentric": sampled_depths_egocentric,
                    "depths2m": sampled_depths2m,
                    "depths_egocentric2m": sampled_depths_egocentric2m,
                    "agentview_intrinsic": sampled_intrinsic,
                    "agentview_extrinsic": sampled_extrinsic,
                    "agentview_projection_mat": sampled_projection_mat,
                    "agentview_image_wh": sampled_image_wh,
                    "eye_in_hand_intrinsic": sampled_intrinsic_ego,
                    "eye_in_hand_extrinsic": sampled_extrinsic_ego,
                    "eye_in_hand_projection_mat": sampled_projection_mat_ego,
                    "eye_in_hand_image_wh": sampled_image_wh_ego,
                    "proprioceptive": self.preprocess["proprioceptive"](sampled_proprioceptive_state),
                    "actions": self.preprocess["actions"](sampled_action),
                    "task_emb": task_emb,
                }
         

    def sample_test(self, env_idx, step=None):
        episode = self._sample_episode(env_idx)
        observations = episode["observation"]
        actions = episode["action"]
        task_emb = episode["task_emb"]

        if self._obs_type == "pixels":
            pixels_shape = observations["pixels"].shape

            # observation
            if self._prompt == None or self._prompt == "text":
                prompt_pixel = None
                prompt_pixel_egocentric = None
                prompt_depth = None
                prompt_depth_egocentric = None
                prompt_proprioceptive_state = None
                prompt_action = None
                prompt_depth2m = None
                prompt_depth_egocentric2m = None

                prompt_agentview_intrinsic = None
                prompt_agentview_extrinsic = None
                prompt_agentview_projection_mat = None
                prompt_agentview_image_wh = None
                prompt_eye_in_hand_intrinsic = None
                prompt_eye_in_hand_extrinsic = None
                prompt_eye_in_hand_projection_mat = None
                prompt_eye_in_hand_image_wh = None

            
            return {
                "prompt_pixels": prompt_pixel,
                "prompt_pixels_egocentric": prompt_pixel_egocentric,
                "prompt_depths": prompt_depth,
                "prompt_depths_egocentric": prompt_depth_egocentric,
                
                "prompt_depths2m": prompt_depth2m,
                "prompt_depths_egocentric2m": prompt_depth_egocentric2m,
                
                "prompt_agentview_intrinsic": prompt_agentview_intrinsic,
                "prompt_agentview_extrinsic": prompt_agentview_extrinsic,
                "prompt_agentview_projection_mat": prompt_agentview_projection_mat,
                "prompt_agentview_image_wh": prompt_agentview_image_wh,
                "prompt_eye_in_hand_intrinsic": prompt_eye_in_hand_intrinsic,
                "prompt_eye_in_hand_extrinsic": prompt_eye_in_hand_extrinsic,
                "prompt_eye_in_hand_projection_mat": prompt_eye_in_hand_projection_mat,
                "prompt_eye_in_hand_image_wh": prompt_eye_in_hand_image_wh,
            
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
            }


    def __iter__(self):
        while True:
            yield self._sample()

    def __len__(self):
        return self._num_samples
