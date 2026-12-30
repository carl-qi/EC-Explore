"""Evaluate a saved policy on 100 fresh episodes of its training task."""

import argparse
import json
import random

import numpy as np
import torch

from envs import make_env
from ppo import ActorCritic


@torch.no_grad()
def evaluate(checkpoint):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    first_seed, episodes = 10_001, 100
    torch.manual_seed(first_seed)
    torch.backends.cudnn.deterministic = True
    random.seed(first_seed)
    np.random.seed(first_seed)
    returns, final_success_fractions = [], []
    successes, final_successes, steps = 0, 0, 0
    with make_env(saved["env"], saved["method"]) as env:
        intrinsic = saved["method"] in ("rnd", "eclair")
        agent = ActorCritic(env.observation_space.shape, env.action_space, intrinsic).to(device)
        agent.load_state_dict(saved["policy"])
        agent.eval()
        for seed in range(first_seed, first_seed + episodes):
            obs, _ = env.reset(seed=seed)
            episode_return, success = 0.0, False
            while True:
                policy, _ = agent(torch.as_tensor(obs[None], device=device))
                sample = policy.sample()[0]
                action = (sample.item() if agent.discrete else
                          np.clip(sample.cpu().numpy(), env.action_space.low, env.action_space.high))
                obs, reward, terminated, truncated, info = env.step(action)
                reached = (info["end_status"] == env.unwrapped.StepStatus.TASK_SUCCESSFUL
                           if agent.discrete else info["success"])
                success = success or bool(reached)
                episode_return += float(reward)
                steps += 1
                if terminated or truncated:
                    break
            returns.append(episode_return)
            successes += success
            if "success_frac" in info:
                final_successes += bool(info["success"])
                final_success_fractions.append(float(info["success_frac"]))
    result = dict(env=saved["env"], method=saved["method"], seed=saved["seed"], training_steps=saved["steps"],
                  evaluation_episodes=episodes, mean_return=float(np.mean(returns)), successes=successes,
                  mean_length=steps / episodes)
    if final_success_fractions:
        result["final_success_rate"] = final_successes / episodes
        result["mean_final_success_fraction"] = float(np.mean(final_success_fractions))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="policy.pt saved by train.py")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print(json.dumps(evaluate(parser.parse_args().checkpoint), indent=2))
