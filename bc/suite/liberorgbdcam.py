import sys
import os


# 加入 LIBERO-master 根路径（让它能找到 libero 包）
libero_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../LIBERO-master/"))
print(libero_path)
sys.path.insert(0, libero_path)
from collections import deque
from typing import Any, NamedTuple

import gym
from gym import Wrapper, spaces
from gym.wrappers import FrameStack

import dm_env
import numpy as np
from dm_env import StepType, specs, TimeStep

import os
import cv2
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

from sentence_transformers import SentenceTransformer

sentence_encoder = SentenceTransformer("/workplace/BC-main/sentence-transformers/all-MiniLM-L6-v2")

# import debugpy
# try:
#     # debugpy.connect(("127.0.0.1", 9509))
#     # 5678 is the default attach port in the VS Code debug configurations. Unless a host and port are specified, host defaults to 127.0.0.1
#     debugpy.listen(("localhost", 9505))
#     print("Waiting for debugger attach")
#     debugpy.wait_for_client()
# except Exception as e:
#     pass


def depthimg2Meters(sim, depth):
    # 深度归一化转米，跟你大脚本的实现保持一致
    extent = sim.model.stat.extent
    near = sim.model.vis.map.znear * extent
    far = sim.model.vis.map.zfar * extent
    image = near / (1 - depth * (1 - near / far))
    return image

def get_cam_params(sim, cam_name, width, height):
    cam_id = sim.model.camera_name2id(cam_name)
    fovy = sim.model.cam_fovy[cam_id]
    fovy_rad = np.deg2rad(fovy)
    f_y = height / (2 * np.tan(fovy_rad / 2))
    f_x = f_y
    c_x = width / 2.0
    c_y = height / 2.0
    intrinsic = np.array([
        [f_x, 0, c_x],
        [0, f_y, c_y],
        [0,   0,   1],
    ], dtype=np.float32)
    intrinsic_4x4 = np.eye(4, dtype=np.float32)
    intrinsic_4x4[:3, :3] = intrinsic

    cam_pos = sim.data.cam_xpos[cam_id]      # (3,)
    cam_rotmat = sim.data.cam_xmat[cam_id].reshape(3, 3)
    extrinsic = np.eye(4)
    extrinsic[:3, :3] = cam_rotmat
    extrinsic[:3, 3] = cam_pos
    camera_axis_correction = np.array([
        [1.0, 0.0, 0.0, 0.0], 
        [0.0, -1.0, 0.0, 0.0], 
        [0.0, 0.0, -1.0, 0.0], 
        [0.0, 0.0, 0.0, 1.0]
    ])
    extrinsic = extrinsic @ camera_axis_correction

    projection_mat = intrinsic_4x4 @ extrinsic
    image_wh = np.array([height, width], dtype=np.float32)
    return intrinsic_4x4, extrinsic, projection_mat, image_wh


class RGBArrayAsObservationWrapper(dm_env.Environment):
    """
    Use env.render(rgb_array) as observation
    rather than the observation environment provides

    From: https://github.com/hill-a/stable-baselines/issues/915
    """

    def __init__(
        self, env, width=84, height=84, max_episode_len=300, max_state_dim=100
    ):
        self._env = env
        self._width = width
        self._height = height
        self._max_episode_len = max_episode_len
        self._max_state_dim = max_state_dim
        obs = self._env.reset()
        dummy_obs = obs["agentview_image"]


        self.observation_space = spaces.Box(
            low=0, high=255, shape=dummy_obs.shape, dtype=dummy_obs.dtype
        )

        # task emb
        self.task_emb = sentence_encoder.encode(self._env.language_instruction)

        # Action spec
        action_spec = self._env.env.action_spec
        self._action_spec = specs.BoundedArray(
            action_spec[0].shape, np.float32, action_spec[0], action_spec[1], "action"
        )
        # Observation spec
        robot_state = np.concatenate(
            [obs["robot0_joint_pos"], obs["robot0_gripper_qpos"]]
        )
        self._obs_spec = {}
        self._obs_spec["pixels"] = specs.BoundedArray(
            shape=dummy_obs.shape, dtype=np.uint8, minimum=0, maximum=255, name="pixels"
        )
        self._obs_spec["pixels_egocentric"] = specs.BoundedArray(
            shape=dummy_obs.shape,
            dtype=np.uint8,
            minimum=0,
            maximum=255,
            name="pixels_egocentric",
        )
        self._obs_spec["proprioceptive"] = specs.BoundedArray(
            shape=robot_state.shape,
            dtype=np.float32,
            minimum=-np.inf,
            maximum=np.inf,
            name="proprioceptive",
        )
        self._obs_spec["features"] = specs.BoundedArray(
            shape=(self._max_state_dim,),
            dtype=np.float32,
            minimum=-np.inf,
            maximum=np.inf,
            name="features",
        )

        depth_shape = (self._height, self._width)
        self._obs_spec["depths"] = specs.BoundedArray(
            shape=depth_shape,
            dtype=np.float32,
            minimum=0.0,
            maximum=1.0,
            name="depths",
        )
        self._obs_spec["depths_egocentric"] = specs.BoundedArray(
            shape=depth_shape,
            dtype=np.float32,
            minimum=0.0,
            maximum=1.0,
            name="depths_egocentric",
        )

        self.render_image = None
                # ================= 新增相机参数字段到 obs_spec =================
        # projection/intrinsic/extrinsic/image_wh 都用 (4,4)/(3,3)/(4,)/(2,) 这样的 shape，dtype float32
        self._obs_spec["depths2m"] = specs.BoundedArray(
            shape=depth_shape,
            dtype=np.float32,
            minimum=0.0,
            maximum=np.inf,     # 实际是正数
            name="depths2m",
        )
        self._obs_spec["depths_egocentric2m"] = specs.BoundedArray(
            shape=depth_shape,
            dtype=np.float32,
            minimum=0.0,
            maximum=np.inf,
            name="depths_egocentric2m",
        )

        # 相机参数 shape
        self._obs_spec["agentview_intrinsic"] = specs.BoundedArray(
            shape=(4, 4),
            dtype=np.float32,
            minimum=-np.inf,
            maximum=np.inf,
            name="agentview_intrinsic",
        )
        self._obs_spec["agentview_extrinsic"] = specs.BoundedArray(
            shape=(4, 4),
            dtype=np.float32,
            minimum=-np.inf,
            maximum=np.inf,
            name="agentview_extrinsic",
        )
        self._obs_spec["agentview_projection_mat"] = specs.BoundedArray(
            shape=(4, 4),
            dtype=np.float32,
            minimum=-np.inf,
            maximum=np.inf,
            name="agentview_projection_mat",
        )
        self._obs_spec["agentview_image_wh"] = specs.BoundedArray(
            shape=(2,),
            dtype=np.float32,
            minimum=0,
            maximum=np.inf,
            name="agentview_image_wh",
        )
        self._obs_spec["eye_in_hand_intrinsic"] = specs.BoundedArray(
            shape=(4, 4),
            dtype=np.float32,
            minimum=-np.inf,
            maximum=np.inf,
            name="eye_in_hand_intrinsic",
        )
        self._obs_spec["eye_in_hand_extrinsic"] = specs.BoundedArray(
            shape=(4, 4),
            dtype=np.float32,
            minimum=-np.inf,
            maximum=np.inf,
            name="eye_in_hand_extrinsic",
        )
        self._obs_spec["eye_in_hand_projection_mat"] = specs.BoundedArray(
            shape=(4, 4),
            dtype=np.float32,
            minimum=-np.inf,
            maximum=np.inf,
            name="eye_in_hand_projection_mat",
        )
        self._obs_spec["eye_in_hand_image_wh"] = specs.BoundedArray(
            shape=(2,),
            dtype=np.float32,
            minimum=0,
            maximum=np.inf,
            name="eye_in_hand_image_wh",
        )

        self._obs_spec["eef_states"] = specs.BoundedArray(
            shape=(7,),  # 如果你有更多维可改
            dtype=np.float32,
            minimum=-np.inf,
            maximum=np.inf,
            name="eef_states"
        )



        

    def reset(self, **kwargs):
        self._step = 0
        obs = self._env.reset(**kwargs)
        self.render_image = obs["agentview_image"][::-1, :]

        observation = {}
        img_size = (self._height, self._width)
        width, height = img_size[1], img_size[0]


        depth = self._env.sim.render(width=img_size[1], height=img_size[0], camera_name="agentview", depth=True)[1][::-1]
        depth_ego = self._env.sim.render(width=img_size[1], height=img_size[0], camera_name="robot0_eye_in_hand", depth=True)[1][::-1]
        
        # 保证是 float32 并在 0-1 之间（MuJoCo 原始就近似是 0~1）
        depth = depth.astype(np.float32)[ :, :, None]         # (1, 128, 128)
        depth_ego = depth_ego.astype(np.float32)[:, :, None] # (1, 128, 128)
        depth2m = depthimg2Meters(self._env.sim, depth[..., 0])[..., None]
        depth_ego2m = depthimg2Meters(self._env.sim, depth_ego[..., 0])[..., None]
        # ================= 获取相机参数 =================
        agentview_intrinsic, agentview_extrinsic, agentview_projection_mat, agentview_image_wh = \
            get_cam_params(self._env.sim, "agentview", width, height)
        eye_in_hand_intrinsic, eye_in_hand_extrinsic, eye_in_hand_projection_mat, eye_in_hand_image_wh = \
            get_cam_params(self._env.sim, "robot0_eye_in_hand", width, height)

        
        observation["depths"] = depth
        observation["depths_egocentric"] = depth_ego

        observation["pixels"] = obs["agentview_image"][::-1, :]
        observation["pixels_egocentric"] = obs["robot0_eye_in_hand_image"][::-1, :]
        observation["proprioceptive"] = np.concatenate(
            [obs["robot0_joint_pos"], obs["robot0_gripper_qpos"]]
        )
        # get state
        observation["features"] = np.zeros(self._max_state_dim)
        state = self._env.get_sim_state()  # TODO: Change to robot state
        observation["features"][: state.shape[0]] = state
        observation["task_emb"] = self.task_emb
        observation["goal_achieved"] = False

########
        observation["depths2m"] = depth2m

        observation["depths_egocentric2m"] = depth_ego2m
        observation["agentview_intrinsic"] = agentview_intrinsic
        observation["agentview_extrinsic"] = agentview_extrinsic
        observation["agentview_projection_mat"] = agentview_projection_mat
        observation["agentview_image_wh"] = agentview_image_wh
        observation["eye_in_hand_intrinsic"] = eye_in_hand_intrinsic
        observation["eye_in_hand_extrinsic"] = eye_in_hand_extrinsic
        observation["eye_in_hand_projection_mat"] = eye_in_hand_projection_mat
        observation["eye_in_hand_image_wh"] = eye_in_hand_image_wh

        observation["eef_states"] = np.concatenate([
            obs["robot0_eef_pos"],  # (3,)
            obs["robot0_eef_quat"]  # (4,)
        ])



        return observation

    def step(self, action):
        self._step += 1
        obs, reward, done, info = self._env.step(action)
        self.render_image = obs["agentview_image"][::-1, :]

        observation = {}
        img_size = (self._height, self._width)
        #add
        width, height = img_size[1], img_size[0]

        depth = self._env.sim.render(width=img_size[1], height=img_size[0], camera_name="agentview", depth=True)[1][::-1]
        depth_ego = self._env.sim.render(width=img_size[1], height=img_size[0], camera_name="robot0_eye_in_hand", depth=True)[1][::-1]
        
        # 保证是 float32 并在 0-1 之间（MuJoCo 原始就近似是 0~1）
        depth = depth.astype(np.float32)[ :, :, None]         # (1, 128, 128)
        depth_ego = depth_ego.astype(np.float32)[:, :, None] # (1, 128, 128)
        

        depth2m = depthimg2Meters(self._env.sim, depth[..., 0])[..., None]
        depth_ego2m = depthimg2Meters(self._env.sim, depth_ego[..., 0])[..., None]

    # ================= 获取相机参数 =================
        agentview_intrinsic, agentview_extrinsic, agentview_projection_mat, agentview_image_wh = \
            get_cam_params(self._env.sim, "agentview", width, height)
        eye_in_hand_intrinsic, eye_in_hand_extrinsic, eye_in_hand_projection_mat, eye_in_hand_image_wh = \
            get_cam_params(self._env.sim, "robot0_eye_in_hand", width, height)

   
        observation["depths"] = depth
        observation["depths_egocentric"] = depth_ego

        
        observation["pixels"] = obs["agentview_image"][::-1, :]
        observation["pixels_egocentric"] = obs["robot0_eye_in_hand_image"][::-1, :]
        observation["proprioceptive"] = np.concatenate(
            [obs["robot0_joint_pos"], obs["robot0_gripper_qpos"]]
        )
        # get state
        observation["features"] = np.zeros(self._max_state_dim)
        state = self._env.get_sim_state()  # TODO: Change to robot state
        observation["features"][: state.shape[0]] = state
        observation["task_emb"] = self.task_emb
        observation["goal_achieved"] = done


        #
        observation["depths2m"] = depth2m
        observation["depths_egocentric2m"] = depth_ego2m
        observation["agentview_intrinsic"] = agentview_intrinsic
        observation["agentview_extrinsic"] = agentview_extrinsic
        observation["agentview_projection_mat"] = agentview_projection_mat
        observation["agentview_image_wh"] = agentview_image_wh
        observation["eye_in_hand_intrinsic"] = eye_in_hand_intrinsic
        observation["eye_in_hand_extrinsic"] = eye_in_hand_extrinsic
        observation["eye_in_hand_projection_mat"] = eye_in_hand_projection_mat
        observation["eye_in_hand_image_wh"] = eye_in_hand_image_wh

        observation["eef_states"] = np.concatenate([
            obs["robot0_eef_pos"],
            obs["robot0_eef_quat"]
        ])


        return observation, reward, done, info

    def observation_spec(self):
        return self._obs_spec

    def action_spec(self):
        return self._action_spec

    def render(self, mode="rgb_array", width=256, height=256):
        return cv2.resize(self.render_image, (width, height))

    def __getattr__(self, name):
        return getattr(self._env, name)


class ActionRepeatWrapper(dm_env.Environment):
    def __init__(self, env, num_repeats):
        self._env = env
        self._num_repeats = num_repeats

    def step(self, action):
        reward = 0.0
        discount = 1.0
        for i in range(self._num_repeats):
            time_step = self._env.step(action)
            reward += (time_step.reward or 0.0) * discount
            discount *= time_step.discount
            if time_step.last():
                break

        return time_step._replace(reward=reward, discount=discount)

    def observation_spec(self):
        return self._env.observation_spec()

    def action_spec(self):
        return self._env.action_spec()

    def reset(self, **kwargs):
        return self._env.reset(**kwargs)

    def __getattr__(self, name):
        return getattr(self._env, name)


class FrameStackWrapper(dm_env.Environment):
    def __init__(self, env, num_frames):
        self._env = env
        self._num_frames = num_frames
        self._frames = deque([], maxlen=num_frames)
        self._frames_egocentric = deque([], maxlen=num_frames)

        self._frames_depths = deque([], maxlen=num_frames)
        self._frames_depths_egocentric = deque([], maxlen=num_frames)


        wrapped_obs_spec = env.observation_spec()["pixels"]

        pixels_shape = wrapped_obs_spec.shape


        if len(pixels_shape) == 4:
            pixels_shape = pixels_shape[1:]
        self._obs_spec = {}
        self._obs_spec["features"] = self._env.observation_spec()["features"]
        self._obs_spec["proprioceptive"] = self._env.observation_spec()[
            "proprioceptive"
        ]


        self._obs_spec["pixels"] = specs.BoundedArray(
            shape=np.concatenate(
                [[pixels_shape[2] * num_frames], pixels_shape[:2]], axis=0
            ),
            dtype=np.uint8,
            minimum=0,
            maximum=255,
            name="pixels",
        )
        self._obs_spec["pixels_egocentric"] = specs.BoundedArray(
            shape=np.concatenate(
                [[pixels_shape[2] * num_frames], pixels_shape[:2]], axis=0
            ),
            dtype=np.uint8,
            minimum=0,
            maximum=255,
            name="pixels_egocentric",
        )

        depth_shape = self._env.observation_spec()["depths"].shape  # (H, W)

        # 如果是 (H, W)，frame stack 后应是 (num_frames, H, W)
        self._obs_spec["depths"] = specs.BoundedArray(
            shape=(num_frames,) + depth_shape,
            dtype=np.float32,
            minimum=0.0,
            maximum=1.0,
            name="depths",
        )

        self._obs_spec["depths_egocentric"] = specs.BoundedArray(
            shape=(num_frames,) + depth_shape,
            dtype=np.float32,
            minimum=0.0,
            maximum=1.0,
            name="depths_egocentric",
        )

        # ...你原来的...
        # depth2m/egocentric2m
        self._frames_depths2m = deque([], maxlen=num_frames)
        self._frames_depths_egocentric2m = deque([], maxlen=num_frames)
        
        self._frames_agentview_intrinsic = deque([], maxlen=num_frames)
        self._frames_agentview_extrinsic = deque([], maxlen=num_frames)
        self._frames_agentview_projection_mat = deque([], maxlen=num_frames)
        self._frames_agentview_image_wh = deque([], maxlen=num_frames)

        self._frames_eye_in_hand_intrinsic = deque([], maxlen=num_frames)
        self._frames_eye_in_hand_extrinsic = deque([], maxlen=num_frames)
        self._frames_eye_in_hand_projection_mat = deque([], maxlen=num_frames)
        self._frames_eye_in_hand_image_wh = deque([], maxlen=num_frames)

        # obs_spec 加上这两个
        self._obs_spec["depths2m"] = specs.BoundedArray(
            shape=(num_frames,) + depth_shape,
            dtype=np.float32,
            minimum=0.0,
            maximum=np.inf,
            name="depths2m",
        )
        self._obs_spec["depths_egocentric2m"] = specs.BoundedArray(
            shape=(num_frames,) + depth_shape,
            dtype=np.float32,
            minimum=0.0,
            maximum=np.inf,
            name="depths_egocentric2m",
        )
        # 静态参数 shape
        camparam_shape = (4, 4)
        self._obs_spec["agentview_intrinsic"] = specs.BoundedArray(
            shape=camparam_shape, dtype=np.float32, minimum=-np.inf, maximum=np.inf, name="agentview_intrinsic")
        self._obs_spec["agentview_extrinsic"] = specs.BoundedArray(
            shape=camparam_shape, dtype=np.float32, minimum=-np.inf, maximum=np.inf, name="agentview_extrinsic")
        self._obs_spec["agentview_projection_mat"] = specs.BoundedArray(
            shape=camparam_shape, dtype=np.float32, minimum=-np.inf, maximum=np.inf, name="agentview_projection_mat")
        self._obs_spec["agentview_image_wh"] = specs.BoundedArray(
            shape=(2,), dtype=np.float32, minimum=0, maximum=np.inf, name="agentview_image_wh")
 

        camparam_shape = (4, 4)

        self._obs_spec["eye_in_hand_intrinsic"] = specs.BoundedArray(
            shape=camparam_shape,
            dtype=np.float32,
            minimum=-np.inf,
            maximum=np.inf,
            name="eye_in_hand_intrinsic"
        )
        self._obs_spec["eye_in_hand_extrinsic"] = specs.BoundedArray(
            shape=camparam_shape,
            dtype=np.float32,
            minimum=-np.inf,
            maximum=np.inf,
            name="eye_in_hand_extrinsic"
        )
        self._obs_spec["eye_in_hand_projection_mat"] = specs.BoundedArray(
            shape=camparam_shape,
            dtype=np.float32,
            minimum=-np.inf,
            maximum=np.inf,
            name="eye_in_hand_projection_mat"
        )
        self._obs_spec["eye_in_hand_image_wh"] = specs.BoundedArray(
            shape=(2,),
            dtype=np.float32,
            minimum=0,
            maximum=np.inf,
            name="eye_in_hand_image_wh"
        )
        self._frames_eef_states = deque([], maxlen=num_frames)

        self._obs_spec["eef_states"] = specs.BoundedArray(
            shape=(num_frames, 7),  # 假如每帧是7维
            dtype=np.float32,
            minimum=-np.inf,
            maximum=np.inf,
            name="eef_states",
        )





    def _transform_observation(self, time_step):
        assert len(self._frames) == self._num_frames
        assert len(self._frames_egocentric) == self._num_frames
        
        obs = {}
        obs["features"] = time_step.observation["features"]
        obs["pixels"] = np.concatenate(list(self._frames), axis=0)
        obs["pixels_egocentric"] = np.concatenate(list(self._frames_egocentric), axis=0)
        obs["depths"] = np.concatenate(list(self._frames_depths), axis=0)
        obs["depths_egocentric"] = np.concatenate(list(self._frames_depths_egocentric), axis=0)
        obs["depths2m"] = np.concatenate(list(self._frames_depths2m), axis=0)
        obs["depths_egocentric2m"] = np.concatenate(list(self._frames_depths_egocentric2m), axis=0)
 
        obs["agentview_intrinsic"] = np.stack(list(self._frames_agentview_intrinsic), axis=0)
        obs["agentview_extrinsic"] = np.stack(list(self._frames_agentview_extrinsic), axis=0)
        obs["agentview_projection_mat"] = np.stack(list(self._frames_agentview_projection_mat), axis=0)
        obs["agentview_image_wh"] = np.stack(list(self._frames_agentview_image_wh), axis=0)
        obs["eye_in_hand_intrinsic"] = np.stack(list(self._frames_eye_in_hand_intrinsic), axis=0)
        obs["eye_in_hand_extrinsic"] = np.stack(list(self._frames_eye_in_hand_extrinsic), axis=0)
        obs["eye_in_hand_projection_mat"] = np.stack(list(self._frames_eye_in_hand_projection_mat), axis=0)
        obs["eye_in_hand_image_wh"] = np.stack(list(self._frames_eye_in_hand_image_wh), axis=0)


        obs["proprioceptive"] = time_step.observation["proprioceptive"]
        obs["task_emb"] = time_step.observation["task_emb"]
        obs["goal_achieved"] = time_step.observation["goal_achieved"]

        obs["eef_states"] = np.stack(list(self._frames_eef_states), axis=0)

        return time_step._replace(observation=obs)

    def _extract_pixels(self, time_step):
        obs = time_step.observation
        # 堆叠帧的（都要 stack）
        pixels = obs["pixels"]
        pixels_egocentric = obs["pixels_egocentric"]
        depths = obs["depths"]
        depths_egocentric = obs["depths_egocentric"]
        depths2m = obs["depths2m"]
        depths_egocentric2m = obs["depths_egocentric2m"]
        # 静态参数（直接透传）
        agentview_intrinsic = obs["agentview_intrinsic"]
        agentview_extrinsic = obs["agentview_extrinsic"]
        agentview_projection_mat = obs["agentview_projection_mat"]
        agentview_image_wh = obs["agentview_image_wh"]
        eye_in_hand_intrinsic = obs["eye_in_hand_intrinsic"]
        eye_in_hand_extrinsic = obs["eye_in_hand_extrinsic"]
        eye_in_hand_projection_mat = obs["eye_in_hand_projection_mat"]
        eye_in_hand_image_wh = obs["eye_in_hand_image_wh"]

        eef_states = obs["eef_states"]
        if len(eef_states.shape) == 2:  # (batch, 7)
            eef_states = eef_states[0]  # 只取第0帧，和其他处理方式一致


        # 兼容 shape，如果有 batch 维
        for name in ["pixels", "pixels_egocentric", "depths", "depths_egocentric", "depths2m", "depths_egocentric2m"]:
            arr = locals()[name]
            if len(arr.shape) == 4:
                locals()[name] = arr[0]

        return (
            pixels.transpose(2, 0, 1).copy(),
            pixels_egocentric.transpose(2, 0, 1).copy(),
            depths.transpose(2, 0, 1).copy(),
            depths_egocentric.transpose(2, 0, 1).copy(),
            depths2m.transpose(2, 0, 1).copy(),
            depths_egocentric2m.transpose(2, 0, 1).copy(),
            agentview_intrinsic,
            agentview_extrinsic,
            agentview_projection_mat,
            agentview_image_wh,
            eye_in_hand_intrinsic,
            eye_in_hand_extrinsic,
            eye_in_hand_projection_mat,
            eye_in_hand_image_wh,
            eef_states,   # <--- 新增
        )


    def reset(self, **kwargs):
        time_step = self._env.reset(**kwargs)
        (pixels, pixels_egocentric, depths, depths_egocentric,
        depths2m, depths_egocentric2m,
        agentview_intrinsic, agentview_extrinsic, agentview_projection_mat, agentview_image_wh,
        eye_in_hand_intrinsic, eye_in_hand_extrinsic, eye_in_hand_projection_mat, eye_in_hand_image_wh, eef_states
        ) = self._extract_pixels(time_step)
        for _ in range(self._num_frames):
            self._frames.append(pixels)
            self._frames_egocentric.append(pixels_egocentric)
            self._frames_depths.append(depths)
            self._frames_depths_egocentric.append(depths_egocentric)
            self._frames_depths2m.append(depths2m)
            self._frames_depths_egocentric2m.append(depths_egocentric2m)
            self._frames_agentview_intrinsic.append(agentview_intrinsic)
            self._frames_agentview_extrinsic.append(agentview_extrinsic)
            self._frames_agentview_projection_mat.append(agentview_projection_mat)
            self._frames_agentview_image_wh.append(agentview_image_wh)
            self._frames_eye_in_hand_intrinsic.append(eye_in_hand_intrinsic)
            self._frames_eye_in_hand_extrinsic.append(eye_in_hand_extrinsic)
            self._frames_eye_in_hand_projection_mat.append(eye_in_hand_projection_mat)
            self._frames_eye_in_hand_image_wh.append(eye_in_hand_image_wh)
            self._frames_eef_states.append(eef_states)  # <--- 新增
        return self._transform_observation(time_step)

    def step(self, action):
        time_step = self._env.step(action)
        #pixels, pixels_egocentric, depths, depths_egocentric = self._extract_pixels(time_step)
        (pixels, pixels_egocentric, depths, depths_egocentric,
        depths2m, depths_egocentric2m,
        agentview_intrinsic, agentview_extrinsic, agentview_projection_mat, agentview_image_wh,
        eye_in_hand_intrinsic, eye_in_hand_extrinsic, eye_in_hand_projection_mat, eye_in_hand_image_wh, eef_states
        ) = self._extract_pixels(time_step)

        self._frames.append(pixels)
        self._frames_egocentric.append(pixels_egocentric)
        self._frames_depths.append(depths)
        self._frames_depths_egocentric.append(depths_egocentric)

        self._frames_depths2m.append(depths2m)
        self._frames_depths_egocentric2m.append(depths_egocentric2m)
        self._frames_agentview_intrinsic.append(agentview_intrinsic)
        self._frames_agentview_extrinsic.append(agentview_extrinsic)
        self._frames_agentview_projection_mat.append(agentview_projection_mat)
        self._frames_agentview_image_wh.append(agentview_image_wh)
        self._frames_eye_in_hand_intrinsic.append(eye_in_hand_intrinsic)
        self._frames_eye_in_hand_extrinsic.append(eye_in_hand_extrinsic)
        self._frames_eye_in_hand_projection_mat.append(eye_in_hand_projection_mat)
        self._frames_eye_in_hand_image_wh.append(eye_in_hand_image_wh)
        self._frames_eef_states.append(eef_states)  # <--- 新增        
        return self._transform_observation(time_step)

    def observation_spec(self):
        return self._obs_spec

    def action_spec(self):
        return self._env.action_spec()

    def __getattr__(self, name):
        return getattr(self._env, name)




class ActionDTypeWrapper(dm_env.Environment):
    def __init__(self, env, dtype):
        self._env = env
        self._discount = 1.0

        # Action spec
        wrapped_action_spec = env.action_spec()
        self._action_spec = specs.BoundedArray(
            wrapped_action_spec.shape,
            np.float32,
            wrapped_action_spec.minimum,
            wrapped_action_spec.maximum,
            "action",
        )

    def step(self, action):
        action = action.astype(self._env.action_spec().dtype)
        # Make time step for action space
        observation, reward, done, info = self._env.step(action)
        step_type = (
            StepType.LAST
            if (
                self._env._step == self._env._max_episode_len
                or observation["goal_achieved"]
            )
            else StepType.MID
        )
        return TimeStep(
            step_type=step_type,
            reward=reward,
            discount=self._discount,
            observation=observation,
        )

    def observation_spec(self):
        return self._env.observation_spec()

    def action_spec(self):
        return self._action_spec

    def reset(self, **kwargs):
        obs = self._env.reset(**kwargs)
        return TimeStep(
            step_type=StepType.FIRST, reward=0, discount=self._discount, observation=obs
        )

    def __getattr__(self, name):
        return getattr(self._env, name)





class ExtendedTimeStep(NamedTuple):
    step_type: Any
    reward: Any
    discount: Any
    observation: Any
    action: Any

    def first(self):
        return self.step_type == StepType.FIRST

    def mid(self):
        return self.step_type == StepType.MID

    def last(self):
        return self.step_type == StepType.LAST

    def __getitem__(self, attr):
        return getattr(self, attr)





class ExtendedTimeStepWrapper(dm_env.Environment):
    def __init__(self, env):
        self._env = env

    def reset(self, **kwargs):
        time_step = self._env.reset(**kwargs)
        return self._augment_time_step(time_step)

    def step(self, action):
        time_step = self._env.step(action)
        return self._augment_time_step(time_step, action)

    def _augment_time_step(self, time_step, action=None):
        if action is None:
            action_spec = self.action_spec()
            action = np.zeros(action_spec.shape, dtype=action_spec.dtype)
        return ExtendedTimeStep(
            observation=time_step.observation,
            step_type=time_step.step_type,
            action=action,
            reward=time_step.reward or 0.0,
            discount=time_step.discount or 1.0,
        )

    def _replace(
        self, time_step, observation=None, action=None, reward=None, discount=None
    ):
        if observation is None:
            observation = time_step.observation
        if action is None:
            action = time_step.action
        if reward is None:
            reward = time_step.reward
        if discount is None:
            discount = time_step.discount
        return ExtendedTimeStep(
            observation=observation,
            step_type=time_step.step_type,
            action=action,
            reward=reward,
            discount=discount,
        )

    def observation_spec(self):
        return self._env.observation_spec()

    def action_spec(self):
        return self._env.action_spec()

    def __getattr__(self, name):
        return getattr(self._env, name)




def make(
    suite,
    scenes,
    tasks,
    frame_stack,
    action_repeat,
    seed,
    height,
    width,
    max_episode_len,
    max_state_dim,
    eval,
):
    # Convert task_names, which is a list, to a dictionary
    tasks = {task_name: scene[task_name] for scene in tasks for task_name in scene}

    envs = []
    task_descriptions = []
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[suite]()
    idx2name = {}
    idx = 0
    for scene in scenes:
        for task_name in tasks[scene]:
            if task_name in task_suite.get_task_names():
                # get task id from list of task names
                task_id = task_suite.get_task_names().index(task_name)
                # create environment
                task = task_suite.get_task(task_id)
                task_name = task.name
                task_descriptions.append(task.language)
                task_bddl_file = os.path.join(
                    get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
                )
                env_args = {
                    "bddl_file_name": task_bddl_file,
                    "camera_heights": 128,
                    "camera_widths": 128,
                }
                env = OffScreenRenderEnv(**env_args)
                env.seed(seed)
                print(f"Initialized environment: {task_name}")

                # apply wrappers
                env = RGBArrayAsObservationWrapper(
                    env,
                    height=height,
                    width=width,
                    max_episode_len=max_episode_len,
                    max_state_dim=max_state_dim,
                )
                env = ActionDTypeWrapper(env, np.float32)
                env = ActionRepeatWrapper(env, action_repeat)
                env = FrameStackWrapper(env, frame_stack)
                env = ExtendedTimeStepWrapper(env)

                envs.append(env)

                idx2name[idx] = task_name
                idx += 1
            else:
                for task_id in range(task_suite.get_num_tasks()):
                    task = task_suite.get_task(task_id)
                    task_name = task.name
                    task_descriptions.append(task.language)
                    task_bddl_file = os.path.join(
                        get_libero_path("bddl_files"),
                        task.problem_folder,
                        task.bddl_file,
                    )
                    env_args = {
                        "bddl_file_name": task_bddl_file,
                        "camera_heights": 128,
                        "camera_widths": 128,
                    }
                    env = OffScreenRenderEnv(**env_args)
                    env.seed(seed)

                    # apply wrappers
                    env = RGBArrayAsObservationWrapper(
                        env,
                        height=height,
                        width=width,
                        max_episode_len=max_episode_len,
                        max_state_dim=max_state_dim,
                    )
                    env = ActionDTypeWrapper(env, np.float32)
                    env = ActionRepeatWrapper(env, action_repeat)
                    env = FrameStackWrapper(env, frame_stack)
                    env = ExtendedTimeStepWrapper(env)

                    envs.append(env)

                    if not eval:
                        break

            if not eval:
                break
        if not eval:
            break

        # write task descriptions to file
        if eval:
            with open("task_names_env.txt", "w") as f:
                for idx in idx2name:
                    f.write(f"{idx}: {idx2name[idx]}\n")

    return envs, task_descriptions


# import numpy as np
# import matplotlib.pyplot as plt

# def test_env_with_depth():
#     # 设置参数
#     suite = "libero_10"
#     scenes = ["kitchen"]  # 可换成你用的场景
#     tasks = [{"kitchen": ["OpenFridge", "CloseMicrowave"]}]  # 自定义任务
#     frame_stack = 2
#     action_repeat = 1
#     seed = 42
#     height, width = 128, 128
#     max_episode_len = 300
#     max_state_dim = 200
#     eval = False

#     # 创建环境
#     envs, task_descriptions = make(
#         suite=suite,
#         scenes=scenes,
#         tasks=tasks,
#         frame_stack=frame_stack,
#         action_repeat=action_repeat,
#         seed=seed,
#         height=height,
#         width=width,
#         max_episode_len=max_episode_len,
#         max_state_dim=max_state_dim,
#         eval=eval,
#     )

#     env = envs[0]  # 拿第一个任务环境
#     timestep = env.reset()
#     obs = timestep.observation

#     # 打印维度信息
#     print("Pixels shape:", obs["pixels"].shape)
#     print("Depth shape:", obs["depths"].shape)
#     print("Pixels (egocentric) shape:", obs["pixels_egocentric"].shape)
#     print("Depth (egocentric) shape:", obs["depths_egocentric"].shape)
#     print("Proprioceptive shape:", obs["proprioceptive"].shape)
#     print("Features shape:", obs["features"].shape)


#     # 可视化 RGB 和 Depth 图
#     fig, axs = plt.subplots(2, 2, figsize=(10, 8))

#     # 将 frame_stack 通道堆叠的 RGB 拆出来只取第一个帧的可视化
#     c = obs["pixels"].shape[0] // 3  # 每帧通道数
#     # RGB
#     rgb_img = np.transpose(obs["pixels"][:3], (1, 2, 0))
#     rgb_ego = np.transpose(obs["pixels_egocentric"][:3], (1, 2, 0))

#     # Depth
#     depth_img = obs["depths2m"][0]                # shape (128, 128)
#     depth_ego_img = obs["depths_egocentric2m"][0]

#     # 可视化
#     fig, axs = plt.subplots(2, 2, figsize=(10, 8))
#     axs[0, 0].imshow(rgb_img)
#     axs[0, 0].set_title("RGB - agentview")

#     axs[0, 1].imshow(depth_img, cmap="gray")
#     axs[0, 1].set_title("Depth - agentview")

#     axs[1, 0].imshow(rgb_ego)
#     axs[1, 0].set_title("RGB - eye-in-hand")

#     axs[1, 1].imshow(depth_ego_img, cmap="gray")
#     axs[1, 1].set_title("Depth - eye-in-hand")

#     for ax in axs.ravel():
#         ax.axis("off")

#     plt.tight_layout()
#     plt.savefig("observation_visualization.png")
#     print("Saved to observation_visualization.png")

# if __name__ == "__main__":
#     test_env_with_depth()


# import numpy as np
# import matplotlib.pyplot as plt

# # === 你已有的点云反投影工具 ===
# def depth_to_pointcloud_colored(depth, rgb, intrinsic, extrinsic=None):
#     H, W = depth.shape
#     u, v = np.meshgrid(np.arange(W), np.arange(H))
#     u = u.flatten()
#     v = v.flatten()
#     d = depth.flatten()
#     # 相机坐标
#     x = (u - intrinsic[0,2]) * d / intrinsic[0,0]
#     y = (v - intrinsic[1,2]) * d / intrinsic[1,1]
#     z = d
#     xyz_cam = np.vstack((x, y, z))  # (3, N)
#     # 世界坐标
#     if extrinsic is not None:
#         xyz_cam_homo = np.vstack((xyz_cam, np.ones_like(z)))
#         xyz_world = extrinsic @ xyz_cam_homo
#         xyz = xyz_world[:3, :]
#     else:
#         xyz = xyz_cam
#     rgb_flat = rgb.reshape(-1, 3) / 255.0  # 归一化
#     return xyz.T, rgb_flat

# def test_env_with_depth_and_camera_params():
#     # 设置参数
#     suite = "libero_10"
#     scenes = ["kitchen"]
#     tasks = [{"kitchen": ["KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it"]}]
#     frame_stack = 2
#     action_repeat = 1
#     seed = 42
#     height, width = 128, 128
#     max_episode_len = 300
#     max_state_dim = 200
#     eval = False

#     # from your_module import make  # 换成你的make导入

#     envs, task_descriptions = make(
#         suite=suite,
#         scenes=scenes,
#         tasks=tasks,
#         frame_stack=frame_stack,
#         action_repeat=action_repeat,
#         seed=seed,
#         height=height,
#         width=width,
#         max_episode_len=max_episode_len,
#         max_state_dim=max_state_dim,
#         eval=eval,
#     )

#     env = envs[0]
#     timestep = env.reset()
#     obs = timestep.observation

#     # ======== 可视化 RGB/Depth ==========
#     c = obs["pixels"].shape[0] // 3
#     rgb_img = np.transpose(obs["pixels"][:3], (1, 2, 0))
#     rgb_ego = np.transpose(obs["pixels_egocentric"][:3], (1, 2, 0))
#     depth_img = obs["depths2m"][0]
#     depth_ego_img = obs["depths_egocentric2m"][0]

#     fig, axs = plt.subplots(2, 2, figsize=(10, 8))
#     axs[0, 0].imshow(rgb_img)
#     axs[0, 0].set_title("RGB - agentview")
#     axs[0, 1].imshow(depth_img, cmap="gray")
#     axs[0, 1].set_title("Depth - agentview")
#     axs[1, 0].imshow(rgb_ego)
#     axs[1, 0].set_title("RGB - eye-in-hand")
#     axs[1, 1].imshow(depth_ego_img, cmap="gray")
#     axs[1, 1].set_title("Depth - eye-in-hand")
#     for ax in axs.ravel(): ax.axis("off")
#     plt.tight_layout()
#     plt.savefig("observation_visualization.png")
#     print("Saved to observation_visualization.png")

#     # ========= 点云可视化检查 intrinsic/extrinsic ==========
#     # agentview
#     intrinsic = obs["agentview_intrinsic"][-1] if obs["agentview_intrinsic"].ndim == 3 else obs["agentview_intrinsic"]
#     extrinsic = obs["agentview_extrinsic"][-1] if obs["agentview_extrinsic"].ndim == 3 else obs["agentview_extrinsic"]
#     points, colors = depth_to_pointcloud_colored(depth_img, rgb_img, intrinsic[:3, :3], extrinsic)

#     # eye-in-hand
#     intrinsicego = obs["eye_in_hand_intrinsic"][-1] if obs["eye_in_hand_intrinsic"].ndim == 3 else obs["eye_in_hand_intrinsic"]
#     extrinsicego = obs["eye_in_hand_extrinsic"][-1] if obs["eye_in_hand_extrinsic"].ndim == 3 else obs["eye_in_hand_extrinsic"]
#     pointsego, colorsego = depth_to_pointcloud_colored(depth_ego_img, rgb_ego, intrinsicego[:3, :3], extrinsicego)

#     # 合并
#     merged_points = np.concatenate([points, pointsego], axis=0)
#     merged_colors = np.concatenate([colors, colorsego], axis=0)

#     # EEF
#     if "eef_states" in obs:
#         eef_pos = obs["eef_states"][0][:3] if obs["eef_states"].ndim == 2 else obs["eef_states"][:3]
#     else:
#         eef_pos = None

#     # matplotlib 3D彩色点云 + EEF
#     fig = plt.figure(figsize=(8, 8))
#     ax = fig.add_subplot(111, projection='3d')
#     ax.scatter(merged_points[:, 0], merged_points[:, 1], merged_points[:, 2], c=merged_colors, s=0.5, alpha=0.8)
#     if eef_pos is not None:
#         ax.scatter([eef_pos[0]], [eef_pos[1]], [eef_pos[2]], c='r', s=300, marker='*', label='EEF Position')
#         ax.legend()
#     ax.set_xlabel("X")
#     ax.set_ylabel("Y")
#     ax.set_zlabel("Z")
#     plt.title("Frame0 Point Cloud + EEF")
#     plt.tight_layout()
#     plt.savefig("pointcloud_with_eef.png")
#     # plt.show()
#     print("Saved to pointcloud_with_eef.png")

# if __name__ == "__main__":
#     test_env_with_depth_and_camera_params()
