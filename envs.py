from collections import deque
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium.envs.registration import EnvSpec


ROBOT_TASKS = ("manip-obj", "scene-t1", "scene-t2")
MULTIROOM_LAYOUTS = {
    "MiniHack-MultiRoom-N2-v0": ("MiniGrid-MultiRoom-N2-S4-v0", 40),
    "MiniHack-MultiRoom-N4-v0": ("MiniGrid-MultiRoom-N4-S5-v0", 120),
    "MiniHack-MultiRoom-N6-v0": ("MiniGrid-MultiRoom-N6-v0", 240),
}


def _multiroom_layout(grid_id, **terminal_dimensions):
    from minigrid.envs import MultiRoomEnv
    from nle.nethack import DUNGEON_SHAPE

    # MiniHack passes the terminal's dimensions. MiniGrid 3 sets its own grid dimensions.
    class Layout(MultiRoomEnv):
        def _gen_grid(self, width, height):
            while True:
                super()._gen_grid(width, height)
                top = min(room.top[1] for room in self.rooms)
                bottom = max(room.top[1] + room.size[1] for room in self.rooms)
                if bottom - top <= DUNGEON_SHAPE[0]:
                    return

        def seed(self, seed):
            # MiniHack 1.0 seeds the layout separately from NetHack.
            self.np_random = np.random.default_rng(seed)

    return Layout(**gym.spec(grid_id).kwargs)


def _make_minihack(env_id):
    from minihack import LevelGenerator, MiniHackNavigation
    from minihack.envs.minigrid import MiniGridHack

    spec = env_id
    if env_id in MULTIROOM_LAYOUTS:
        grid_id, limit = MULTIROOM_LAYOUTS[env_id]
        layout = EnvSpec(
            id=grid_id, entry_point=_multiroom_layout, kwargs={"grid_id": grid_id},
            order_enforce=False, disable_env_checker=True,
        )
        spec = EnvSpec(
            id=env_id, entry_point=MiniGridHack, order_enforce=False,
            kwargs={"env_name": layout, "max_episode_steps": limit},
        )
    elif env_id == "MiniHack-River-Premapped-v0":
        level = LevelGenerator(map=("..................WWW....\n" * 7), flags=("hardfloor", "premapped"))
        level.set_start_rect((0, 0), (18, 6))
        level.set_area_variable("$boulder_area", type="fillrect", x1=1, y1=1, x2=18, y2=5)
        for _ in range(5):
            level.add_object_area("$boulder_area", name="boulder", symbol="`")
        level.add_goal_pos((24, 2))
        spec = EnvSpec(
            id=env_id, entry_point=MiniHackNavigation, order_enforce=False,
            kwargs={"des_file": level.get_des(), "max_episode_steps": 350},
        )
    return gym.make(spec, observation_keys=("pixel_crop",))


@lru_cache(maxsize=2)
def _hecrl_class(directory, class_name):
    source = Path(__file__).resolve().parent / ".deps" / "hecrl" / "envs" / directory / f"{directory}_env.py"
    if not source.is_file():
        raise FileNotFoundError("Install the HECRL task sources as described in README.md.")
    spec = spec_from_file_location(f"hecrl_{directory}", source)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, class_name)


def _make_hecrl(task, eclair, cube_warmup):
    if task == "manip-obj":
        cls = _hecrl_class("manip_obj", "ManipObjEnv")
        env = cls(ob_type="pixels", mode="task_sort", reward_mode="dense" if cube_warmup else "sparse")
    else:
        task_id = {"scene-t1": 1, "scene-t2": 2}[task]
        cls = _hecrl_class("scene", "SceneEnv")
        env = cls(ob_type="pixels", reward_mode="step", reward_task_id=task_id)
    gain = 4 if eclair or task == "scene-t2" else 2
    env.action_low *= gain
    env.action_high *= gain
    return env


class _CubeWarmup(gym.Wrapper):
    """Random pretraining episodes start the cube at the same position."""

    def reset(self, **kwargs):
        import mujoco

        _, info = super().reset(**kwargs)
        sim = self.unwrapped
        sim._data.joint("object_joint_0").qpos[:3] = (0.50, 0.10, 0.02)
        sim.pre_step()
        mujoco.mj_forward(sim._model, sim._data)
        sim.post_step()
        return sim.compute_observation(), info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        sim = self.unwrapped
        hand = sim._data.site_xpos[sim._pinch_site_id]
        cube = sim._data.joint("object_joint_0").qpos[:3]
        return obs, reward - 0.1 * np.linalg.norm(hand - cube), terminated, truncated, info


class PixelEnv(gym.ObservationWrapper):
    """Four recent RGB frames for MiniHack, one RGB frame for OGBench."""

    def __init__(self, env):
        super().__init__(env)
        self.action_space = env.action_space  # OGBench constructs a new Box on each access.
        self.minihack = isinstance(self.action_space, gym.spaces.Discrete)
        space = env.observation_space
        if self.minihack:
            space = space["pixel_crop"]
        self.frames = deque(maxlen=4 if self.minihack else 1)
        h, w, c = space.shape
        self.observation_space = gym.spaces.Box(0, 255, (self.frames.maxlen * c, h, w), np.uint8)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.action_space.seed(seed)
        if self.minihack:
            # NLE 1.0 has separate native RNGs for gameplay and display.
            level_seed = seed if seed is not None else int(self.np_random.integers(2**31))
            self.unwrapped.seed(level_seed, level_seed, reseed=False)
        self.frames.clear()
        return super().reset(seed=seed, options=options)

    def observation(self, obs):
        frame = np.moveaxis(obs["pixel_crop"] if self.minihack else obs, -1, 0)
        if self.frames:
            self.frames.append(frame)
        else:
            self.frames.extend([frame] * self.frames.maxlen)
        return np.concatenate(self.frames)

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        # NLE reports its internal step limit as an aborted game.
        if self.minihack and info["end_status"] == self.unwrapped.StepStatus.ABORTED:
            terminated, truncated = False, True
        return obs, reward, terminated, truncated, info

    def close(self):
        renderer = getattr(self.unwrapped, "_renderer", None)
        if renderer is not None:  # OGBench 1.2 leaves the offscreen renderer open.
            renderer.close()
        super().close()


def _pixel_env(env_id, method, warmup):
    defaults = {
        "minihack": "MiniHack-KeyRoom-S5-v0",
        "keyroom": "MiniHack-KeyRoom-S5-v0",
        "ogbench": "manip-obj",
    }
    env_id = defaults.get(env_id, env_id)
    if env_id.startswith("MiniHack-"):
        env = _make_minihack(env_id)
    elif env_id in ROBOT_TASKS:
        if warmup and env_id == "scene-t2":
            env_id = "scene-t1"
        cube_warmup = warmup and env_id == "manip-obj"
        spec = EnvSpec(
            id=env_id,
            entry_point=_make_hecrl,
            kwargs={"task": env_id, "eclair": method == "eclair", "cube_warmup": cube_warmup},
            max_episode_steps=200 if env_id == "manip-obj" else 400,
            disable_env_checker=True,
        )
        env = gym.wrappers.ClipAction(gym.make(spec))
        if cube_warmup:
            env = _CubeWarmup(env)
    elif env_id.startswith("visual-") and "-singletask" in env_id:
        import ogbench  # noqa: F401 (registers environments)

        env = gym.make(env_id)
    else:
        raise ValueError(f"Unknown task {env_id!r}. Use keyroom, manip-obj, scene-t1, scene-t2, or a supported Gymnasium ID.")
    return PixelEnv(env)


def make_env(env_id, method=None):
    """Construct one policy-training environment with the method's task defaults."""
    return _pixel_env(env_id, method, warmup=False)


def make_warmup_env(env_id):
    """Construct the source of random episodes for ECLAIR pretraining."""
    if env_id == "MiniHack-KeyRoom-Fixed-S5-v0":
        env_id = "MiniHack-KeyRoom-S5-v0"
    return _pixel_env(env_id, "eclair", warmup=True)


def curiosity_frames(envs, observations):
    """Read the latest RGB image for each simulator in a synchronous vector env."""
    if envs.envs[0].spec.id not in ROBOT_TASKS:
        return observations[:, -3:]
    import mujoco

    frames = []
    for env in envs.envs:
        sim = env.unwrapped
        mujoco.mj_forward(sim._model, sim._data)
        frames.append(np.moveaxis(sim.get_pixel_observation(), -1, 0))
    return np.stack(frames)
