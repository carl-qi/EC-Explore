"""The one-cube sorting and two scene tasks from HECRL, built on OGBench."""

from functools import cached_property

import mujoco
import numpy as np
from dm_control import mjcf
from ogbench.manipspace import lie
from ogbench.manipspace.envs.cube_env import CubeEnv
from ogbench.manipspace.envs.scene_env import SceneEnv as OGBenchScene


class _PixelTask:
    def __init__(self, env_type, **kwargs):
        super().__init__(
            env_type, ob_type="pixels", pixel_transparent_arm=False,
            visualize_info=False, terminate_at_goal=False, **kwargs,
        )

    @cached_property
    def action_space(self):
        # Keep reset's two settling actions on the Gym space seeded by PixelEnv.
        return super().action_space

    def build_mjcf_model(self):
        arena = super().build_mjcf_model()
        # HECRL shows the original gripper materials and hides the cube's goal marker.
        arena.find("material", "ur5e/robotiq/black").rgba = (0.149, 0.149, 0.149, 1.0)
        arena.find("material", "ur5e/robotiq/pad_gray").rgba = (0.5, 0.5, 0.5, 1.0)
        arena.find("geom", "target_object_0").rgba[3] = 0.0
        return arena

    def get_step_info(self):
        info = self.compute_ob_info()
        info["success_frac"] = self._success_frac
        return info


class ManipObjEnv(_PixelTask, CubeEnv):
    """Move the cube to the sorting goal. Pretraining uses distance as reward."""

    def __init__(self, warmup=False):
        super().__init__("single", mode="task_sort")
        self.warmup = warmup

    def add_objects(self, arena):
        super().add_objects(arena)
        arena.find("geom", "object_0").density = 8000

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        if self.warmup:
            self._data.joint("object_joint_0").qpos[:3] = (0.50, 0.10, 0.02)
            self.pre_step()
            mujoco.mj_forward(self._model, self._data)
            self.post_step()
            obs = self.compute_observation()
        return obs, info

    def initialize_episode(self):
        cube = self._data.joint("object_joint_0")
        target = self._cube_target_mocap_ids[0]
        goal = np.array([0.30, -0.20, 0.02])
        self._data.qpos[self._arm_joint_ids] = self._home_qpos
        mujoco.mj_kinematics(self._model, self._data)
        qpos = self._data.qpos.copy()
        qvel = self._data.qvel.copy()

        # Settle the arm and cube at the goal before drawing the starting state.
        self.initialize_arm()
        yaw = self.np_random.uniform(0, 2 * np.pi)
        orientation = lie.SO3.from_z_radians(yaw).wxyz
        cube.qpos[:3] = self._data.mocap_pos[target] = goal
        cube.qpos[3:] = self._data.mocap_quat[target] = orientation
        mujoco.mj_forward(self._model, self._data)
        for _ in range(2):
            self.step(self.action_space.sample())
        self._cur_goal_ob = self.compute_observation()

        self._data.qpos[:] = qpos
        self._data.qvel[:] = qvel
        self.initialize_arm()
        for _ in range(100):
            xy = self.np_random.uniform(*self._object_sampling_bounds)
            if np.linalg.norm(xy - goal[:2]) > 0.04:
                break
        cube.qpos[:3] = (*xy, 0.02)
        yaw = self.np_random.uniform(0, 2 * np.pi)
        cube.qpos[3:] = lie.SO3.from_z_radians(yaw).wxyz
        self.pre_step()
        mujoco.mj_forward(self._model, self._data)
        self.post_step()
        self._success = False
        self._success_frac = 0.0

    def get_reset_info(self):
        info = self.compute_ob_info()
        info["goal"] = self._cur_goal_ob
        return info

    def post_step(self):
        cube = self._data.joint("object_joint_0").qpos[:3]
        goal = self._data.mocap_pos[self._cube_target_mocap_ids[0]]
        self._success = np.linalg.norm(cube - goal) <= 0.16
        self._success_frac = float(self._success)

    def compute_reward(self):
        if self.warmup:
            cube = self._data.joint("object_joint_0").qpos[:3]
            goal = self._data.mocap_pos[self._cube_target_mocap_ids[0]]
            distance = np.linalg.norm(cube.astype(np.float32) - goal.astype(np.float32), axis=-1)
            hand = self._data.site_xpos[self._pinch_site_id]
            return -float(distance) - 0.1 * np.linalg.norm(hand - cube)
        return 0.0 if self._success else -1.0


class SceneEnv(_PixelTask, OGBenchScene):
    """Open the drawer and window, with buttons initially unlocked or locked."""

    def __init__(self, task_id):
        super().__init__("scene", reward_task_id=task_id)
        self._arm_sampling_bounds[1, 0] = 0.40

    def set_tasks(self):
        for name, y, unlocked in (("task1_open", 0.05, 1), ("task2_unlock_and_open", -0.05, 0)):
            cube = np.array([[0.35, y, 0.02]])
            self.task_infos.append({
                "task_name": name,
                "init": dict(block_xyzs=cube, button_states=np.full(2, unlocked), drawer_pos=0.0, window_pos=0.0),
                "goal": dict(block_xyzs=cube, button_states=np.ones(2, dtype=int), drawer_pos=-0.16, window_pos=0.2),
            })

    def initialize_episode(self):
        super().initialize_episode()
        self._success_frac = 0.0

    def add_objects(self, arena):
        for name in ("buttons", "drawer", "window", "cube_outer", "cube_inner"):
            arena.include_copy(mjcf.from_path(str(self._desc_dir / f"{name}.xml")))
        self._cube_geoms_list = [arena.find("body", "object_0").find_all("geom")]
        self._cube_target_geoms_list = [arena.find("body", "object_target_0").find_all("geom")]
        self._button_geoms_list = [[arena.find("geom", f"btngeom_{i}")] for i in range(2)]
        arena.worldbody.add(
            "camera", name="front_pixels", pos=(0.905, 0.0, 0.762),
            xyaxes=(0.0, 1.0, 0.0, -0.771, 0.0, 0.637),
        )

    def post_step(self):
        cube = self._data.joint("object_joint_0")
        lower, upper = self._workspace_bounds
        if np.any(cube.qpos[:3] <= lower - 0.2) or np.any(cube.qpos[:3] >= upper + 0.2):
            cube.qpos[:3] = (*self.np_random.uniform(*self._object_sampling_bounds), 0.02)
            yaw = self.np_random.uniform(0, 2 * np.pi)
            cube.qpos[3:] = lie.SO3.from_z_radians(yaw).wxyz
            cube.qvel[:] = 0.0
            mujoco.mj_forward(self._model, self._data)

        for i in range(2):
            before = self._prev_ob_info[f"privileged/button_{i}_pos"][0]
            after = self._data.joint(f"buttonbox_joint_{i}").qpos[0]
            if before > -0.02 >= after:
                self._cur_button_states[i] ^= 1
        if np.any(self._cur_button_states != self._prev_button_states):
            self._apply_button_states()

        cubes, buttons, drawer, window = self._compute_successes()
        completed = cubes + buttons + [drawer, window]
        self._success = all(completed)
        self._success_frac = np.mean(completed)

    def compute_reward(self):
        return super().compute_reward() / 5  # Cube, two buttons, drawer and window.
