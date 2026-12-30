"""Deep dynamic latent particles for action-conditioned video."""

# Adapted from LPWM by Tal Daniel. See LICENSE in this directory.
import math

import numpy as np
import torch
from torch import nn

from .losses import ChamferLossKL, calc_kl, calc_kl_beta_dist, calc_reconstruction_loss
from .modules import DLPContext, DLPDecoder, DLPDynamics, DLPEncoder


class DLP(nn.Module):
    def __init__(self, config, action_dim):
        super().__init__()
        self.beta_kl = config["beta_kl"]
        self.beta_dyn = config["beta_dyn"]
        self.beta_obj = config["beta_obj"]
        self.kl_balance = config["kl_balance"]

        anchor = config["anchor_s"]
        self.register_buffer("logvar_kp", torch.tensor(0.0))
        self.register_buffer("mu_scale_prior", torch.tensor(np.log(0.75 * anchor / (1 - 0.75 * anchor + 1e-5))))
        self.register_buffer("logvar_scale_p", torch.log(torch.tensor(config["scale_std"] ** 2)))
        self.register_buffer("logvar_offset_p", torch.log(torch.tensor(config["offset_std"] ** 2)))
        self.register_buffer("obj_on_a_p", torch.tensor(config["obj_on_alpha"]))
        self.register_buffer("obj_on_b_p", torch.tensor(config["obj_on_beta"]))

        particles = config["n_kp_enc"]
        channels = config["base_channels"]
        mlp = config["mlp_hidden_dim"]
        width = config["pint_dim"]
        horizon = config["timestep_horizon"]
        dropout = config["dropout"]
        presence = dict(obj_on_min=math.log(1e-4), obj_on_max=math.log(100))
        scene = dict(
            image_size=config["image_size"],
            anchor_s=anchor,
            learned_feature_dim=config["learned_feature_dim"],
            learned_bg_feature_dim=config["learned_bg_feature_dim"],
            obj_ch_mult=config["obj_ch_mult"],
            obj_base_ch=channels,
            obj_final_cnn_ch=channels,
            bg_ch_mult=config["bg_ch_mult"],
            bg_final_cnn_ch=channels,
            mlp_hidden_dim=mlp,
        )
        self.encoder_module = DLPEncoder(
            **scene,
            **presence,
            n_kp_enc=particles,
            obj_ch_mult_prior=config["obj_ch_mult"],
            bg_base_ch=channels,
            embed_init_std=0.02,
            projection_dim=mlp,
            pte_layers=1,
            pte_heads=1,
        )
        self.prior_module = self.encoder_module.prior_encoder
        anchors = self.encoder_module.patch_centers[:, :-1].reshape(1, particles, 2)
        self.decoder_module = DLPDecoder(**scene, obj_res_from_fc=config["obj_res_from_fc"])
        self.ctx_module = DLPContext(
            particles,
            dropout=dropout,
            learned_feature_dim=scene["learned_feature_dim"],
            learned_bg_feature_dim=scene["learned_bg_feature_dim"],
            projection_dim=width,
            timestep_horizon=horizon,
            pte_layers=4,
            pte_heads=config["pint_heads"],
            context_dim=config["context_dim"],
            hidden_dim=width,
            particle_anchors=anchors,
            action_dim=action_dim,
        )
        self.encoder_module.ctx_enc = self.ctx_module
        self.dyn_module = DLPDynamics(
            scene["learned_feature_dim"],
            scene["learned_bg_feature_dim"],
            width,
            width,
            **presence,
            n_head=config["pint_heads"],
            n_layer=6,
            block_size=horizon,
            dropout=dropout,
            max_delta=1.0,
            context_dim=config["context_dim"],
            n_fg_particles=particles,
            particle_anchors=anchors,
            context_decoder=self.ctx_module,
            scale_init=anchor,
        )
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.constant_(module.bias, 0)
        self.prior_module.init_weights()
        self.encoder_module.init_weights()
        self.decoder_module.init_weights()
        self.dyn_module.init_weights()

    def forward(self, frames, actions, score=False, warmup=False):
        if score:
            return self.particle_kl(frames, actions)

        batch, length = frames.shape[:2]
        posterior = self.encoder_module(frames, actions=actions)
        state = self._state(posterior)
        reconstruction = self.decoder_module(
            state[0], state[1], state[4], state[2], state[3], state[5], posterior["z_context"]
        )["rec"]
        # The transition t -> t+1 uses the context inferred from frame t+1.
        state[0] = posterior["z_base"] + posterior["z_offset"]
        prior = self.dyn_module([value[:, :-1] for value in state], posterior["z_context"][:, 1:])
        static_steps = length - 2 if warmup else 1

        pixel_error = calc_reconstruction_loss(frames.flatten(0, 1), reconstruction).view(batch, length)
        reconstruction_loss = (
            pixel_error[:, :static_steps].sum(-1).mean() + pixel_error[:, static_steps:].sum(-1).mean()
        )
        static_kl, presence_penalty = self._static_loss(posterior, static_steps)
        observed = {key: value[:, static_steps:] for key, value in self._posterior(posterior).items()}
        observed["mu"] = (posterior["z_base"] + posterior["mu_offset"])[:, static_steps:]
        predicted = {key: value[:, static_steps - 1 :] for key, value in prior.items()}
        transition_kl = self._dynamic_kl(observed, predicted).sum(-1).mean()
        context_kl = (
            calc_kl(
                posterior["logvar_context"][:, static_steps:],
                posterior["mu_context"][:, static_steps:],
                posterior["mu_context_dyn"][:, static_steps - 1 : -1],
                posterior["logvar_context_dyn"][:, static_steps - 1 : -1],
            )
            .sum(-1)
            .sum(-1)
            .mean()
        )

        loss = reconstruction_loss + self.beta_kl * static_kl
        loss = loss + self.beta_dyn * transition_kl + self.beta_dyn * context_kl + self.beta_obj * presence_penalty
        # Each replica averages its loss. Return a copy per sequence to weight uneven replica sizes equally.
        return (0.1 * ((1.0 / length) * loss)).reshape(1).expand(batch)

    @staticmethod
    def _state(posterior):
        return [
            posterior[key] for key in ("z", "z_scale", "obj_on", "z_depth", "z_features", "z_bg_features", "z_score")
        ]

    def _static_loss(self, p, count):
        """Regularize the initial frame(s) against patch proposals and fixed attribute priors."""
        batch, length = p["z"].shape[:2]
        mask = p["obj_on"][:, :count].squeeze(-1)

        def masked(kl):
            return (kl * mask).sum(-1).sum(-1).mean()

        anchors = p["mu_anchor"][:, :count].flatten(0, 1)
        proposals = p["kp_p"].unflatten(0, (batch, length))[:, :count].flatten(0, 1)
        coverage = ChamferLossKL()(anchors, torch.zeros_like(anchors), proposals, self.logvar_kp.expand_as(proposals))
        coverage = coverage.view(batch, count).sum(-1).mean()
        position = 0.5 * self.kl_balance * coverage + masked(
            calc_kl(
                p["logvar_offset"][:, :count],
                p["mu_offset"][:, :count],
                logvar_o=self.logvar_offset_p,
            )
        )
        depth = masked(calc_kl(p["logvar_depth"][:, :count], p["mu_depth"][:, :count]))
        scale = masked(
            calc_kl(p["logvar_scale"][:, :count], p["mu_scale"][:, :count], self.mu_scale_prior, self.logvar_scale_p)
        )
        presence = calc_kl_beta_dist(
            p["obj_on_a"][:, :count], p["obj_on_b"][:, :count], self.obj_on_a_p, self.obj_on_b_p
        )
        presence = presence.sum(-1).sum(-1).mean()
        foreground = masked(calc_kl(p["logvar_features"][:, :count], p["mu_features"][:, :count]))
        background = calc_kl(p["logvar_bg_features"][:, :count], p["mu_bg_features"][:, :count]).sum(-1).mean()
        kl = position + scale + presence + depth + self.kl_balance * (foreground + background)
        return kl, mask.sum(-1).square().sum(-1).mean()

    @staticmethod
    def _posterior(p):
        keys = (
            "mu_depth",
            "logvar_depth",
            "mu_scale",
            "logvar_scale",
            "mu_features",
            "logvar_features",
            "mu_bg_features",
            "logvar_bg_features",
            "obj_on_a",
            "obj_on_b",
            "obj_on",
        )
        return dict(mu=p["mu_tot"], logvar=p["logvar_offset"], **{key: p[key] for key in keys})

    @staticmethod
    def _dynamic_kl(post, prior, clip=None):
        """Gaussian geometry/appearance and Beta visibility KL for every frame."""

        def gaussian(suffix):
            m, v = "mu" + suffix, "logvar" + suffix
            return calc_kl(post[v], post[m], prior[m], prior[v])

        particles = gaussian("") + gaussian("_depth") + gaussian("_scale") + gaussian("_features")
        if clip is not None:
            particles = particles.clamp(0, clip)
        visible = (particles * post["obj_on"].squeeze(-1)).sum(-1)
        presence = calc_kl_beta_dist(post["obj_on_a"], post["obj_on_b"], prior["obj_on_a"], prior["obj_on_b"])
        return visible + presence.sum(-1) + gaussian("_bg_features")

    def particle_kl(self, frames, actions):
        """Compare observed particles to an open-loop forecast conditioned on the first frame and actions."""
        posterior = self.encoder_module(frames)
        seed_state = [value[:, :1] for value in self._state(posterior)]
        prior = self.dyn_module.sample(seed_state, actions)
        observed = {key: value[:, 1:].float().contiguous() for key, value in self._posterior(posterior).items()}
        predicted = {key: value.float().contiguous() for key, value in prior.items()}
        return self._dynamic_kl(observed, predicted, clip=20.0).mean(1)
