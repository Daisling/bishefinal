#!/usr/bin/env python3

import warnings
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3, 4"
os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"
os.environ["MKL_SERVICE_FORCE_INTEL"] = "1"
os.environ["MUJOCO_GL"] = "egl"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from pathlib import Path

import hydra
import torch
import cv2
import numpy as np

import utils
from logger import Logger
from replay_buffer import make_expert_replay_loader
from video import VideoRecorder

import ray
import copy  # [新增] 用于深拷贝配置
ray.init()

warnings.filterwarnings("ignore", category=DeprecationWarning)
torch.backends.cudnn.benchmark = True

# import debugpy
# try:
#     # debugpy.connect(("127.0.0.1", 9509))
#     # 5678 is the default attach port in the VS Code debug configurations. Unless a host and port are specified, host defaults to 127.0.0.1
#     debugpy.listen(("localhost", 9505))
#     print("Waiting for debugger attach")
#     debugpy.wait_for_client()
# except Exception as e:
#     pass


def make_agent(obs_spec, action_spec, cfg):
    obs_shape = {}
    for key in cfg.suite.pixel_keys:
        obs_shape[key] = obs_spec[key].shape
    if cfg.use_proprio:
        obs_shape[cfg.suite.proprio_key] = obs_spec[cfg.suite.proprio_key].shape
    obs_shape[cfg.suite.feature_key] = obs_spec[cfg.suite.feature_key].shape
    cfg.agent.obs_shape = obs_shape
    cfg.agent.action_shape = action_spec.shape
    return hydra.utils.instantiate(cfg.agent)


@ray.remote(num_cpus=1, num_gpus=1)
class WorkspaceIL:
    def __init__(self, cfg, scene_idx, work_dir):
        # Must reset to use all cores
        os.sched_setaffinity(0, range(os.cpu_count()))

        self.scene_idx = scene_idx
        self.work_dir = work_dir
        
        self.cfg = cfg
        utils.set_seed_everywhere(cfg.seed)
        self.device = torch.device(cfg.device)

        # Modify scenes for parallel eval
        self.cfg.suite.task.scenes = self.cfg.suite.task.scenes[
            scene_idx : scene_idx + 1
        ]
        self.cfg.expert_dataset.scenes = self.cfg.suite.task.scenes
        self.cfg.suite.task_make_fn.scenes = self.cfg.suite.task.scenes

        # load data
        dataset_iterable = hydra.utils.call(self.cfg.expert_dataset)
        self.expert_replay_loader = make_expert_replay_loader(
            dataset_iterable, self.cfg.batch_size
        )
        self.expert_replay_iter = iter(self.expert_replay_loader)

        # create logger
        self.logger = Logger(self.work_dir, use_tb=self.cfg.use_tb)
        
        # create envs
        self.cfg.suite.task_make_fn.max_episode_len = (
            self.expert_replay_loader.dataset._max_episode_len
        )
        self.cfg.suite.task_make_fn.max_state_dim = (
            self.expert_replay_loader.dataset._max_state_dim
        )
        if self.cfg.suite.name == "dmc":
            self.cfg.suite.task_make_fn.max_action_dim = (
                self.expert_replay_loader.dataset._max_action_dim
            )
        self.env, self.task_descriptions = hydra.utils.call(self.cfg.suite.task_make_fn)

        # create agent
        self.agent = make_agent(
            self.env[0].observation_spec(), self.env[0].action_spec(), cfg
        )

        self.envs_till_idx = len(self.env)
        self.expert_replay_loader.dataset.envs_till_idx = self.envs_till_idx
        self.expert_replay_iter = iter(self.expert_replay_loader)

        self.timer = utils.Timer()
        self._global_step = 0
        self._global_episode = 0

        self.video_recorder = VideoRecorder(
            self.work_dir if self.cfg.save_video else None
        )
        

        # Load weights
        snapshots = {}
        bc_snapshot = Path(cfg.bc_weight)
        
        if not bc_snapshot.exists():
            raise FileNotFoundError(f"bc weight not found: {bc_snapshot}")
        
        print(f"loading bc weight: {bc_snapshot}")
        snapshots["bc"] = bc_snapshot
        self.load_snapshot(snapshots)


    @property
    def global_step(self):
        return self._global_step

    @property
    def global_episode(self):
        return self._global_episode

    @property
    def global_frame(self):
        return self.global_step * self.cfg.suite.action_repeat

    def eval(self):
        self.agent.train(False)
        episode_rewards = []
        successes = []
        print(f"[Debug] Worker Scene Index: {self.scene_idx}, Number of Envs: {self.envs_till_idx}")
        for env_idx in range(self.envs_till_idx):
            # 看看任务的名字到底是什么
            task_name = self.env[env_idx].task_name if hasattr(self.env[env_idx], 'task_name') else "Unknown"
            print(f"  - Testing Task {env_idx}: {task_name}")
            print(f"evaluating env {env_idx}")
            episode, total_reward = 0, 0
            eval_until_episode = utils.Until(self.cfg.suite.num_eval_episodes)
            success = []

            while eval_until_episode(episode):
                time_step = self.env[env_idx].reset()
                self.agent.buffer_reset()
                step = 0

                # prompt
                if self.cfg.prompt != None and self.cfg.prompt != "intermediate_goal":
                    prompt = self.expert_replay_loader.dataset.sample_test(env_idx)
                else:
                    prompt = None

                if episode == 0:
                    self.video_recorder.init(self.env[env_idx], enabled=True)

                # plot obs with cv2
                while not time_step.last():
                    if self.cfg.prompt == "intermediate_goal":
                        prompt = self.expert_replay_loader.dataset.sample_test(
                            env_idx, step
                        )
                    with torch.no_grad(), utils.eval_mode(self.agent):
                        action = self.agent.act(
                            time_step.observation,
                            prompt,
                            self.expert_replay_loader.dataset.stats,
                            step,
                            self.global_step,
                            eval_mode=True,
                        )
                    time_step = self.env[env_idx].step(action)
                    self.video_recorder.record(self.env[env_idx])
                    total_reward += time_step.reward
                    step += 1

                    if self.cfg.suite.name == "calvin" and time_step.reward == 1:
                        self.agent.buffer_reset()

                episode += 1
                success.append(time_step.observation["goal_achieved"])
            self.video_recorder.save(f"{self.scene_idx}_env{env_idx}.mp4")
            episode_rewards.append(total_reward / episode)
            successes.append(np.mean(success))
        return episode_rewards, successes

    def save_snapshot(self):
        snapshot = self.work_dir / "snapshot.pt"
        self.agent.clear_buffers()
        keys_to_save = ["timer", "_global_step", "_global_episode"]
        payload = {k: self.__dict__[k] for k in keys_to_save}
        payload.update(self.agent.save_snapshot())
        with snapshot.open("wb") as f:
            torch.save(payload, f)

        self.agent.buffer_reset()

    def load_snapshot(self, snapshots):
        # bc
        with snapshots["bc"].open("rb") as f:
            # payload = torch.load(f)
            payload = torch.load(f, weights_only=False)
        agent_payload = {}
        for k, v in payload.items():
            if k not in self.__dict__:
                agent_payload[k] = v
        if "vqvae" in snapshots:
            with snapshots["vqvae"].open("rb") as f:
                # payload = torch.load(f)
                payload = torch.load(f, weights_only=False)
            agent_payload["vqvae"] = payload
        self.agent.load_snapshot(agent_payload, eval=True)



@hydra.main(config_path="cfgs", config_name="config_eval")
def main(cfg):
    # 这是 Hydra 生成的主目录 (即截图中的 043205_hidden_dim_256)
    root_work_dir = Path.cwd()
    
    # ----------------------------------------------------------------
    # 步骤 1: 硬编码 (Hardcode) 指定的 Checkpoint 列表
    # ----------------------------------------------------------------
    # 在这里直接粘贴你的路径列表
    raw_checkpoint_paths = [
       "/workplace/BC-main/bc/exp_local/2026.06.21_train/deterministic/045610_hidden_dim_256/snapshot/0.pt"
    ]
    checkpoints = []
    for p_str in raw_checkpoint_paths:
        p = Path(p_str.strip())
        if p.exists():
            checkpoints.append(p)
        else:
            print(f"[Warning] 文件不存在，跳过: {p}")

    checkpoints.sort(key=lambda x: int(x.stem) if x.stem.isdigit() else float('inf'))

    print(f"Found {len(checkpoints)} valid checkpoints to evaluate.")

    # 在主目录下创建一个总汇总表
    log_file_path = root_work_dir / "eval_summary_log.txt"
    with open(log_file_path, "w") as f:
        f.write("Step,Mean_Reward,Mean_Success\n") 

    for ckpt in checkpoints:
        current_step = ckpt.stem # 获取文件名 "300000"
        print(f"\n========== Evaluating Checkpoint: {current_step} ==========")
        
        # [关键修改] 为当前模型创建一个子文件夹
        # 结果会存放在: .../043205_hidden_dim_256/300000/
        step_work_dir = root_work_dir / current_step
        step_work_dir.mkdir(exist_ok=True)
        
        current_cfg = copy.deepcopy(cfg)
        current_cfg.bc_weight = str(ckpt)
        
        episode_rewards = []
        successes = []
        
        num_scenes = 3
        num_scenes_per_eval = 2

        for indexes in range(0, num_scenes, num_scenes_per_eval):
            end_idx = min(indexes + num_scenes_per_eval, num_scenes)
            
            # [关键修改] 传入 step_work_dir 而不是 root_work_dir
            workspace = [
                WorkspaceIL.remote(current_cfg, env_idx, step_work_dir)
                for env_idx in range(indexes, end_idx)
            ]
            futures = [w.eval.remote() for w in workspace]
            results = ray.get(futures)

            for result in results:
                episode_rewards.extend(result[0])
                successes.extend(result[1])

        mean_reward = np.mean(episode_rewards)
        mean_success = np.mean(successes)

        print(f"Checkpoint {current_step} -> Reward: {mean_reward:.4f}, Success: {mean_success:.4f}")

        # 1. 向总表写入汇总数据 (方便画图)
        with open(log_file_path, "a") as f:
            f.write(f"{current_step},{mean_reward},{mean_success}\n")
            
        # 2. 在子文件夹里保存详细数据
        with open(step_work_dir / "results.txt", "w") as f:
            f.write(f"Episode rewards: {episode_rewards}\n")
            f.write(f"Success rates: {successes}\n")
            f.write(f"Mean Episode reward: {mean_reward}\n")
            f.write(f"Mean Success rate: {mean_success}\n")

if __name__ == "__main__":
    main()