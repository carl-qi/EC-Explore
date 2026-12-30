"""Train a pixel policy on MiniHack or OGBench."""

import argparse
import random
from collections import deque
from pathlib import Path
from tempfile import mkdtemp

import gymnasium as gym
import numpy as np
import torch

from envs import curiosity_frames, make_env
from ppo import MINIHACK, OGBENCH, ActorCritic, RND, update


NUM_ENVS = 32


def task_budget(task, method):
    if task == "MiniHack-KeyRoom-S5-v0" and method in ("ppo", "rnd"):
        return 10_000_000
    if method in ("rnd", "eps-greedy"):
        if task == "MiniHack-KeyRoom-Fixed-S5-v0":
            return 2_000_000
        if task == "MiniHack-MultiRoom-N4-v0":
            return 1_000_000
        if task == "MiniHack-MultiRoom-N2-v0" and method == "eps-greedy":
            return 500_000
    return 5_000_000


def intrinsic_coefficient(task, method):
    if method == "rnd":
        return {"scene-t2": 0.1, "MiniHack-KeyRoom-Fixed-S5-v0": 0.25}.get(task, 1.0)
    if method == "eclair" and task in ("MiniHack-KeyRoom-S5-v0", "MiniHack-KeyRoom-Fixed-S5-v0"):
        return 2.0
    return 1.0


def train(envs, method, seed, budget, device, *, checkpoint_dir=None):
    task = envs.envs[0].spec.id
    space, shape, n = envs.single_action_space, envs.single_observation_space.shape, envs.num_envs
    intrinsic = method in ("rnd", "eclair")
    agent = ActorCritic(shape, space, intrinsic).to(device)
    cfg = MINIHACK if agent.discrete else OGBENCH
    budget = budget or task_budget(task, method)
    horizon = min(cfg.horizon, max(1, budget // n))
    batch_size = horizon * n
    iterations = max(1, budget // batch_size)
    int_coef = intrinsic_coefficient(task, method)
    anneal_steps = 100_000 if task == "MiniHack-MultiRoom-N2-v0" else 500_000
    envs.action_space.seed(seed)
    params = list(agent.parameters())
    rnd = eclair = None
    if method == "rnd":
        frame_shape = (3, *shape[-2:]) if agent.discrete else (3, 64, 64)
        rnd = RND(frame_shape).to(device)
        params.extend(rnd.predictor.parameters())
        print(f"Initializing RND pixel statistics on {50 * cfg.horizon * n:,} random transitions", flush=True)
        envs.reset(seed=seed)
        for _ in range(50 * cfg.horizon):
            obs, *_ = envs.step(envs.action_space.sample())
            rnd.pixels.update(rnd.frames(curiosity_frames(envs, obs)).numpy())
    elif method == "eclair":
        from eclair import Eclair

        eclair = Eclair(space, device, task)
        eclair.warmup(envs, seed)

    optimizer = torch.optim.Adam(params, lr=cfg.learning_rate, eps=1e-5)
    obs, _ = envs.reset(seed=seed)
    images = torch.empty((horizon, n, *shape), dtype=torch.uint8)
    actions = torch.empty((horizon, n, *space.shape), device=device,
                          dtype=torch.long if agent.discrete else torch.float32)
    logp = torch.empty(horizon, n, device=device)
    values = torch.empty(horizon, n, 1 + intrinsic, device=device)
    dones = torch.empty(horizon, n, dtype=torch.bool, device=device)
    rnd_frames = torch.empty((horizon, n, *frame_shape), dtype=torch.uint8) if rnd is not None else None
    pending_bonus = np.zeros(n, dtype=np.float32)
    episode_return = np.zeros(n)
    completed = deque(maxlen=20)
    successes = deque(maxlen=n)
    goal_fractions = deque(maxlen=n)
    steps = 0
    for iteration in range(iterations):
        optimizer.param_groups[0]["lr"] = cfg.learning_rate * (1 - iteration / iterations)
        rewards = torch.zeros_like(values)
        with torch.no_grad():
            for t in range(horizon):
                images[t].copy_(torch.from_numpy(obs))
                steps += n
                eps = max(0.05, 1 - 0.95 * steps / anneal_steps) if method == "eps-greedy" else None
                action, logp[t], _, values[t] = agent.act(images[t].to(device), epsilon=eps)
                actions[t] = action
                sampled = action.cpu().numpy()
                applied = sampled if agent.discrete else np.clip(sampled, space.low, space.high)
                if eclair is not None:
                    before = curiosity_frames(envs, obs)
                obs, reward, term, trunc, info = envs.step(applied)
                done = term | trunc
                rewards[t, :, 0] = torch.as_tensor(reward, device=device)
                dones[t] = torch.as_tensor(done, device=device)
                episode_return += reward
                completed.extend(episode_return[done])
                episode_return[done] = 0
                finished = np.flatnonzero(done)
                for i in finished:
                    terminal = info["final_info"][i]
                    successes.append(bool(terminal["success"]))
                    if "success_frac" in terminal:
                        goal_fractions.append(terminal["success_frac"])
                if rnd is not None:
                    rnd_frames[t].copy_(rnd.frames(curiosity_frames(envs, obs)))
                if eclair is not None:
                    successor = obs[:, -3:].copy()
                    for i in finished:
                        successor[i] = info["final_observation"][i][-3:]
                    # A completed window pays out on the next step. OGBench credits its first prediction.
                    target = t if agent.discrete else max(0, t - (eclair.length - 2))
                    rewards[target, :, 1] += torch.as_tensor(pending_bonus, device=device)
                    pending_bonus = eclair.observe(before, sampled, successor, done)
            _, last_value = agent(torch.as_tensor(obs, device=device))
            if rnd is not None:
                rewards[..., 1] = rnd.rewards(rnd_frames, device)

        loss = update(agent, optimizer, cfg, images, actions, logp, values, rewards, last_value,
                      dones, int_coef, rnd, rnd_frames)
        metrics = [f"steps={steps}", f"loss={loss:.4f}"]
        episode_metrics = {}
        if successes:
            episode_metrics["success_rate"] = float(np.mean(successes))
        if goal_fractions:
            episode_metrics["success_frac"] = float(np.mean(goal_fractions))
        metrics.extend(f"{name}={value:.3f}" for name, value in episode_metrics.items())
        if completed:
            metrics.append(f"return={np.mean(completed):.3f}")
        if intrinsic:
            metrics.append(f"intrinsic_reward={rewards[..., 1].mean().item():.4f}")
        if eclair is not None:
            world_loss = eclair.update()
            if world_loss is not None:
                metrics.append(f"ddlp_loss={world_loss:.4f}")
        print("  ".join(metrics), flush=True)
    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        run = mkdtemp(prefix=f"{task}-{method}-{seed}-", dir=checkpoint_dir)
        path = Path(run) / "policy.pt"
        policy = {name: tensor.cpu() for name, tensor in agent.state_dict().items()}
        torch.save({"env": task, "method": method, "seed": seed, "steps": steps,
                    "policy": policy, **episode_metrics}, path)
        print(f"Saved {path}")
    return agent, steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", default="keyroom", help="task alias or published MiniHack environment ID")
    parser.add_argument("--method", choices=("ppo", "rnd", "eps-greedy", "eclair"), default="ppo")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, help="policy transition budget (defaults to the task budget)")
    args = parser.parse_args()
    if (args.steps is not None and args.steps < 1) or not 0 <= args.seed < 2**32:
        parser.error("--steps must be positive and --seed must be an unsigned 32-bit integer")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = min(NUM_ENVS, args.steps or NUM_ENVS)
    with gym.vector.SyncVectorEnv([lambda: make_env(args.env, args.method)] * n) as envs:
        task = envs.envs[0].spec.id
        print(f"env={task}  method={args.method}  device={device}  envs={n}", flush=True)
        train(envs, args.method, args.seed, args.steps, device, checkpoint_dir="runs")


if __name__ == "__main__":
    main()
