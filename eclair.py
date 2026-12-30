"""Action-conditioned DDLP curiosity for PPO."""

import copy
import json
import random
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from gymnasium.spaces import Discrete
from gymnasium.wrappers.normalize import RunningMeanStd

if __package__:
    from .ddlp import DLP
    from .envs import make_warmup_env
else:
    from ddlp import DLP
    from envs import make_warmup_env


class Eclair:
    def __init__(self, action_space, device, task):
        self.task = task
        self.discrete = isinstance(action_space, Discrete)
        self.keyroom = task in ("keyroom", "minihack") or "KeyRoom" in task
        self.action_dim = max(10, int(action_space.n)) if self.discrete else int(np.prod(action_space.shape))
        defaults = json.loads((Path(__file__).with_name("ddlp") / "defaults.json").read_text())
        family = "minihack" if self.discrete else "ogbench"
        self.config = config = {**defaults["common"], **defaults[family]}
        self.device = torch.device(device)
        self.model = DLP(config, self.action_dim).to(self.device)
        self.net = self.model
        self.ngpu = torch.cuda.device_count() if self.device.type == "cuda" else 0
        self.pass_width = max(1, self.ngpu)
        if self.ngpu and min(torch.cuda.get_device_properties(i).total_memory for i in range(self.ngpu)) >= 40 * 2**30:
            self.pass_width *= config["warmup_batch_size"]
        if self.ngpu > 1:
            first = next(self.model.parameters()).device.index
            ids = [first] + [i for i in range(self.ngpu) if i != first]
            self.net = torch.nn.DataParallel(self.net, device_ids=ids)
        self.net.eval()
        self.scorer = self.net
        self.optimizer = self._optimizer()
        self.length = config["timestep_horizon"] + 1
        self.paths = []
        self.episodes = deque()
        self.bonus_stats = RunningMeanStd()

    def _optimizer(self):
        return torch.optim.Adam(self.model.parameters(), lr=self.config["lr"], eps=self.config["adam_eps"])

    def _tensors(self, clips, antialias=False):
        frames, actions = zip(*(transition for clip in clips for transition in clip))
        frames = torch.as_tensor(np.stack(frames), device=self.device).float().div_(255)
        size = self.config["image_size"]
        if frames.shape[-2:] != (size, size):
            frames = F.interpolate(frames, size=(size, size), mode="bilinear", align_corners=False, antialias=antialias)
        actions = torch.as_tensor(np.stack(actions), device=self.device)
        if self.discrete:
            actions = F.one_hot(actions.long(), self.action_dim)
        return frames.reshape(len(clips), self.length, *frames.shape[1:]), actions.float().reshape(len(clips), self.length, -1)

    def _record(self, obs, actions, done, minimum_length=1):
        size = self.config["image_size"]
        if not self.discrete and obs.shape[-2:] != (size, size):
            obs = F.interpolate(torch.from_numpy(obs).float(), (size, size), mode="bilinear",
                                align_corners=False).clamp_(0, 255).byte().numpy()
        if not self.paths:
            self.paths = [[] for _ in done]
        for i, path in enumerate(self.paths):
            path.append((obs[i].copy(), np.copy(actions[i])))
            if done[i]:
                if len(path) >= minimum_length:
                    self.episodes.append(path)
                self.paths[i] = []

    @torch.no_grad()
    def observe(self, obs, actions, successor, done):
        """Score completed windows in one batch, using the RGB stream for each environment."""
        self._record(obs, actions, done)
        indices, clips = [], []
        for i, path in enumerate(self.paths):
            if not path or len(path) % self.length:
                continue
            window = path[-self.length:]
            # MiniHack captures images after each step and OGBench captures them before each step.
            # The latest action belongs in the penultimate slot. The final frame has no outgoing action.
            frames, input_actions = zip(*window)
            if self.discrete:
                frames = frames[1:] + (successor[i],)
            acts = input_actions[1:] + (np.zeros_like(actions[i]),)
            clips.append(list(zip(frames, acts)))
            indices.append(i)

        bonus = np.zeros(len(done), np.float32)
        if clips:
            # Limit peak inference memory while still batching simultaneous windows across devices.
            width = max(1, 2 * self.ngpu)
            raw = []
            for i in range(0, len(clips), width):
                batch = self._tensors(clips[i:i + width])
                with torch.autocast(self.device.type, enabled=self.device.type == "cuda", dtype=torch.float16):
                    # Positional flags follow the tensor shards when fewer windows than GPUs are ready.
                    raw.append(self.scorer(*batch, True).float().cpu().numpy())
            raw = np.concatenate(raw)
            self.bonus_stats.update(raw)
            bonus[indices] = np.clip((raw - self.bonus_stats.mean) / (np.sqrt(self.bonus_stats.var) + 1e-8), -1, 1)
        return bonus

    def _loss(self, clips, *, static=False, training=True, antialias=False):
        # Gradient accumulation keeps the optimizer's batch size independent of the available memory.
        width = self.pass_width
        total = 0.0
        if training:
            self.optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            for i in range(0, len(clips), width):
                batch = self._tensors(clips[i:i + width], antialias=antialias)
                loss = self.net(*batch, False, static).sum() / len(clips)
                if training:
                    loss.backward()
                total += loss.item()
        if training:
            self.optimizer.step()
        return total

    def _windows(self, episodes):
        # KeyRoom draws 490 offsets per episode, clamping to the last valid start.
        return [(path, min(start, len(path) - self.length)) for path in episodes if len(path) >= self.length
                for start in range((500 if self.keyroom else len(path)) - self.length + 1)]

    def _epoch(self, windows, batch_size, *, training=True, static=False):
        self.net.train(training)
        random.shuffle(windows)
        batches = len(windows) // batch_size if training else (len(windows) + batch_size - 1) // batch_size
        if static:
            batches = min(batches, int(0.8 * batches) + 1)
        count, total = 0, 0.0
        for i in range(0, batches * batch_size, batch_size):
            batch = windows[i:i + batch_size]
            clips = [path[start:start + self.length] for path, start in batch]
            total += len(clips) * self._loss(clips, static=static, training=training, antialias=self.keyroom)
            count += len(clips)
        if not count:
            raise ValueError("DDLP warmup needs a complete batch of within-episode sequences.")
        return total / count

    def warmup(self, envs, seed):
        """Generate initial weights from random episodes, then start online fitting with fresh Adam state."""
        seed = {"scene-t1": 0, "scene-t2": 0, "manip-obj": 1, "ogbench": 1,
                "MiniHack-MultiRoom-N2-v0": 0, "MiniHack-MultiRoom-N4-v0": 0}.get(self.task, seed)
        target = self.config["warmup_steps"]
        with gym.vector.SyncVectorEnv([lambda: make_warmup_env(self.task) for _ in range(envs.num_envs)]) as source:
            env = source.envs[0]
            limit = env.spec.max_episode_steps or env.unwrapped._max_episode_steps
            self.episodes = deque(maxlen=1_000_000 // limit)
            obs, _ = source.reset(seed=seed)
            source.action_space.seed(seed)
            steps = 0
            while (len(self.episodes) < 200 if self.keyroom else steps < target):
                actions = source.action_space.sample()
                successor, _, terminated, truncated, _ = source.step(actions)
                self._record(obs[:, -3:], actions, terminated | truncated, minimum_length=10 if self.keyroom else 1)
                obs = successor
                steps += source.num_envs
        if self.keyroom:
            # Keep the first 200 completed episodes, splitting on episode boundaries.
            while len(self.episodes) > 200:
                self.episodes.pop()
        elif not self.discrete:
            self.episodes.extend(path for path in self.paths if path)
        self.paths = []
        episodes = list(self.episodes)
        train = self._windows(episodes[:180] if self.keyroom else episodes)
        valid = self._windows(episodes[180:]) if self.keyroom else []
        epochs = 50 if self.keyroom else 10
        batch_size = self.config["warmup_batch_size"] * max(1, self.ngpu)
        print(f"DDLP collected {steps} random steps, {len(train)} training windows", flush=True)
        best_loss, best_weights = float("inf"), None
        for epoch in range(epochs):
            loss = self._epoch(train, batch_size, static=epoch < self.config["static_epochs"])
            print(f"ddlp_epoch={epoch + 1}/{epochs}  ddlp_loss={loss:.4f}", flush=True)
            if valid and (epoch % 5 == 0 or epoch == epochs - 1):
                val_loss = self._epoch(valid, batch_size, training=False)
                if val_loss < best_loss:
                    best_loss = val_loss
                    best_weights = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        if best_weights is not None:
            self.model.load_state_dict(best_weights)
        # MiniHack keeps its random trajectories in replay. OGBench transfers only the initial weights.
        if not self.discrete:
            self.episodes.clear()
        self.optimizer = self._optimizer()
        self.net.eval()
        if self.ngpu > 1:
            model = copy.deepcopy(self.model).requires_grad_(False)
            self.scorer = torch.nn.DataParallel(model, device_ids=self.net.device_ids).eval()

    def update(self):
        """Fit the world model on uniform episodes and uniform within-episode offsets."""
        paths = [path for path in self.episodes if len(path) >= self.length]
        if not paths:
            return None
        if self.scorer is not self.net:
            # A parallel fit becomes visible to the scoring policy one rollout later.
            self.scorer.module.load_state_dict(self.model.state_dict())
        self.net.train()
        batch_size = self.config["online_batch_size"]
        if not self.discrete:
            batch_size *= max(1, self.ngpu - 1)  # one batch per OGBench training worker
        total = 0.0
        for _ in range(self.config["online_steps"]):
            clips = []
            for path in random.choices(paths, k=batch_size):
                start = random.randrange(len(path) - self.length + 1)
                clips.append(path[start:start + self.length])
            total += self._loss(clips)
        self.net.eval()
        return total / self.config["online_steps"]
