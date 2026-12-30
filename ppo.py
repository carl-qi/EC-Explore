"""Pixel policies, random network distillation, and the shared PPO update."""

import math
from dataclasses import dataclass

import numpy as np
import torch
from gymnasium.spaces import Discrete
from gymnasium.wrappers.normalize import RunningMeanStd
from torch import nn
from torch.distributions import Categorical, Independent, Normal
from torch.nn import functional as F


@dataclass(frozen=True)
class Defaults:
    horizon: int
    learning_rate: float
    minibatches: int
    epochs: int
    clip: float
    entropy_coef: float
    value_coef: float
    target_kl: float


MINIHACK = Defaults(horizon=128, learning_rate=1e-4, minibatches=4, epochs=4,
                   clip=0.1, entropy_coef=0.01, value_coef=0.5, target_kl=float("inf"))
OGBENCH = Defaults(horizon=512, learning_rate=3e-4, minibatches=8, epochs=10,
                  clip=0.2, entropy_coef=0.0, value_coef=1.0, target_kl=0.01)
GAMMA = 0.99


def layer(module, gain=2**0.5):
    nn.init.orthogonal_(module.weight, gain)
    nn.init.zeros_(module.bias)
    return module


def image_encoder(shape, width, activation):
    channels, height, width_px = shape
    layers = []
    for filters, kernel, stride in ((32, 8, 4), (64, 4, 2), (64, 3, 1)):
        layers.extend([layer(nn.Conv2d(channels, filters, kernel, stride)), activation()])
        channels = filters
        height = (height - kernel) // stride + 1
        width_px = (width_px - kernel) // stride + 1
    layers.extend([nn.Flatten(), layer(nn.Linear(channels * height * width_px, width))])
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, shape, action_space, intrinsic):
        super().__init__()
        self.discrete = isinstance(action_space, Discrete)
        if self.discrete:
            self.encoder = nn.Sequential(image_encoder(shape, 256, nn.ReLU), nn.ReLU(),
                                         layer(nn.Linear(256, 448)), nn.ReLU())
            self.actor = nn.Sequential(layer(nn.Linear(448, 448), 0.01), nn.ReLU(),
                                       layer(nn.Linear(448, action_space.n), 0.01))
            self.critic_hidden = nn.Sequential(layer(nn.Linear(448, 448), 0.1), nn.ReLU())
            self.critic = layer(nn.Linear(448, 1 + intrinsic), 0.01)
        else:
            self.encoder = nn.Sequential(image_encoder(shape, 512, nn.ReLU), nn.ReLU())
            self.actor = layer(nn.Linear(512, action_space.shape[0]), 0.01)
            self.critic = layer(nn.Linear(512, 1 + intrinsic), 1.0)
            self.log_std = nn.Parameter(torch.zeros(action_space.shape))
            self.register_buffer("low", torch.as_tensor(action_space.low))
            self.register_buffer("high", torch.as_tensor(action_space.high))

    def forward(self, obs):
        hidden = self.encoder(obs.float() / 255)
        output = self.actor(hidden)
        if self.discrete:
            return Categorical(logits=output), self.critic(hidden + self.critic_hidden(hidden))
        return Independent(Normal(output, self.log_std.exp()), 1), self.critic(hidden)

    def act(self, obs, epsilon=None, action=None):
        policy, value = self(obs)
        if action is None:
            action = policy.sample()
            if epsilon is not None:
                explore = torch.rand(len(obs), device=obs.device) < epsilon
                if self.discrete:
                    uniform = torch.randint_like(action, policy.logits.shape[-1])
                else:
                    uniform = self.low + torch.rand_like(action) * (self.high - self.low)
                    explore = explore[:, None]
                action = torch.where(explore, uniform, action)
        logp = policy.log_prob(action)
        if epsilon is not None:
            eps = torch.as_tensor(epsilon, device=obs.device)
            uniform_logp = -math.log(policy.logits.shape[-1]) if self.discrete else -(self.high - self.low).log().sum()
            logp = torch.logaddexp(logp + (1 - eps).clamp_min(1e-8).log(), eps.log() + uniform_logp)
        return action, logp, policy.entropy(), value


class RND(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.target = image_encoder(shape, 512, nn.LeakyReLU).requires_grad_(False)
        self.predictor = nn.Sequential(image_encoder(shape, 512, nn.LeakyReLU), nn.ReLU(),
                                       layer(nn.Linear(512, 512)), nn.ReLU(), layer(nn.Linear(512, 512)))
        self.pixels = RunningMeanStd(shape=shape)
        self.returns = RunningMeanStd()
        self.discounted = 0.0

    def frames(self, obs):
        rgb = torch.from_numpy(obs[:, -3:])
        size = self.pixels.mean.shape[-2:]
        if rgb.shape[-2:] != size:
            rgb = F.interpolate(rgb.float(), size=size, mode="bilinear", align_corners=False).byte()
        return rgb

    def error(self, pixels, moments):
        mean, std = moments
        normalized = ((pixels.to(mean.device) - mean) / std).clamp_(-5, 5)
        return (self.predictor(normalized) - self.target(normalized)).square()

    def moments(self, device):
        return (torch.as_tensor(self.pixels.mean, device=device, dtype=torch.float32),
                torch.as_tensor(np.sqrt(self.pixels.var), device=device, dtype=torch.float32).clamp_min_(1e-8))

    @torch.no_grad()
    def rewards(self, frames, device):
        flat = frames.flatten(0, 1)
        moments = self.moments(device)
        reward = torch.cat([0.5 * self.error(chunk, moments).sum(-1) for chunk in flat.split(128)])
        reward = reward.reshape(frames.shape[:2])
        # Each vector slot contributes a rollout to the running scale.
        filtered = []
        for trajectory in reward.T:
            self.discounted = GAMMA * self.discounted + trajectory
            filtered.append(self.discounted)
        samples = torch.stack(filtered).cpu().numpy()
        self.returns.update_from_moments(samples.mean(), samples.var(), len(samples))
        for chunk in flat.split(128):
            self.pixels.update(chunk.numpy())
        return reward / np.sqrt(self.returns.var + 1e-8)


def advantages(rewards, values, last_value, done):
    """Compute time-ordered GAE for each environment and value head."""
    continues = torch.ones_like(rewards)
    continues[..., 0] = ~done
    adv = torch.empty_like(values)
    carry = 0.0
    for t in reversed(range(len(values))):
        discount = GAMMA * continues[t]
        delta = rewards[t] + discount * last_value - values[t]
        carry = delta + discount * 0.95 * carry
        adv[t] = carry
        last_value = values[t]
    return adv


def update(agent, optimizer, cfg, obs, actions, old_logp, values, rewards, last_value, done,
           int_coef, rnd=None, rnd_frames=None):
    adv = advantages(rewards, values, last_value, done).flatten(0, 1)
    values = values.flatten(0, 1)
    returns = adv + values
    policy_adv = adv[:, 0] if adv.shape[1] == 1 else 2 * adv[:, 0] + int_coef * adv[:, 1]
    obs, actions, old_logp = (x.flatten(0, 1) for x in (obs, actions, old_logp))
    if rnd is not None:
        rnd_frames = rnd_frames.flatten(0, 1)
        moments = rnd.moments(values.device)

    for _ in range(cfg.epochs):
        for idx in torch.randperm(len(obs)).chunk(cfg.minibatches):
            a = policy_adv[idx]
            if len(a) > 1:
                a = (a - a.mean()) / (a.std() + 1e-8)
            if rnd is not None:
                mask = (torch.rand_like(a) < 0.25).float()
                weights = mask * (len(idx) / mask.sum().clamp_min(1))
            optimizer.zero_grad(set_to_none=True)
            loss_sum = kl_sum = 0.0
            # Accumulate one PPO minibatch without moving a whole image rollout to the GPU.
            for start in range(0, len(idx), 128):
                part = slice(start, start + 128)
                ix = idx[part]
                _, logp, entropy, v = agent.act(obs[ix].to(values.device), action=actions[ix])
                log_ratio = logp - old_logp[ix]
                ratio = log_ratio.exp()
                surrogate = torch.minimum(a[part] * ratio, a[part] * ratio.clamp(1 - cfg.clip, 1 + cfg.clip))
                error = (v - returns[ix]).square()
                clipped = values[ix, 0] + (v[:, 0] - values[ix, 0]).clamp(-cfg.clip, cfg.clip)
                value_loss = 0.5 * (torch.maximum(error[:, 0], (clipped - returns[ix, 0]).square())
                                    + error[:, 1:].sum(-1))
                objective = -surrogate + cfg.value_coef * value_loss - cfg.entropy_coef * entropy
                if rnd is not None:
                    objective = objective + weights[part] * rnd.error(rnd_frames[ix], moments).mean(-1)
                loss = objective.sum() / len(idx)
                loss.backward()
                loss_sum = loss_sum + loss.detach()
                kl_sum = kl_sum + (ratio.detach() - 1 - log_ratio.detach()).sum() / len(idx)
            nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 0.5)
            optimizer.step()
        if kl_sum.item() > cfg.target_kl:
            break
    return loss_sum.item()
