"""Particle encoders, renderers and causal particle transformers used by ECLAIR."""

# Adapted from LPWM by Tal Daniel. See LICENSE in this directory.
import math

import numpy as np
import torch
from torch import nn
from torch.distributions import Beta
from torch.nn import functional as F

from .utils import create_masks_fast, modulate, reparameterize, spatial_transform
from .vision import Decoder, Encoder


class SpatialSoftmaxKeypoints(torch.nn.Module):
    """Compute the mean and covariance of a 2D keypoint heatmap."""

    def __init__(self):
        super().__init__()
        self.kp_range = (-1, 1)

    def forward(self, heatmap):
        batch_size, n_kp, height, width = heatmap.shape
        logits = heatmap.view(batch_size, n_kp, -1)
        scores = torch.softmax(logits, dim=-1)
        scores = scores.view(batch_size, n_kp, height, width)
        y_axis = (
            torch.linspace(self.kp_range[0], self.kp_range[1], height, device=scores.device)
            .type_as(scores)
            .expand(1, 1, -1)
        )
        x_axis = (
            torch.linspace(self.kp_range[0], self.kp_range[1], width, device=scores.device)
            .type_as(scores)
            .expand(1, 1, -1)
        )
        sm_h = scores.sum(dim=-1)
        sm_w = scores.sum(dim=-2)
        kp_h = torch.sum(sm_h * y_axis, dim=-1, keepdim=True)
        kp_h = kp_h.squeeze(-1)
        kp_w = torch.sum(sm_w * x_axis, dim=-1, keepdim=True)
        kp_w = kp_w.squeeze(-1)
        kp = torch.stack([kp_h, kp_w], dim=-1)
        y_sq = (scores * y_axis.unsqueeze(-1) ** 2).sum(dim=(-2, -1))
        v_h = (y_sq - kp_h**2).clamp_min(1e-06)
        x_sq = (scores * x_axis.unsqueeze(-2) ** 2).sum(dim=(-2, -1))
        v_w = (x_sq - kp_w**2).clamp_min(1e-06)
        xy_sq = (scores * (y_axis.unsqueeze(-1) * x_axis.unsqueeze(-2))).sum(dim=(-2, -1))
        cov = xy_sq - kp_h * kp_w
        var = torch.stack([v_h, v_w, cov], dim=-1)
        return (kp, var)


class ImagePatcher(nn.Module):
    """Split an RGB frame into a grid of non-overlapping proposal patches."""

    def __init__(self, cdim=3, image_size=128, patch_size=16):
        super().__init__()
        self.cdim = cdim
        self.image_size = image_size
        self.patch_size = patch_size
        self.kh, self.kw = (self.patch_size, self.patch_size)
        self.dh, self.dw = (self.patch_size, patch_size)

    def get_patch_location_idx(self):
        h = np.arange(0, self.image_size)[:: self.patch_size]
        w = np.arange(0, self.image_size)[:: self.patch_size]
        ww, hh = np.meshgrid(h, w)
        hw = np.stack((hh, ww), axis=-1)
        hw = hw.reshape(-1, 2)
        return torch.tensor(hw, dtype=torch.int)

    def get_patch_centers(self):
        mid = self.patch_size // 2
        patch_locations_idx = self.get_patch_location_idx()
        patch_locations_idx += mid
        return patch_locations_idx

    def get_unfold_shape(self):
        dummy_input = torch.zeros(1, self.cdim, self.image_size, self.image_size)
        patches = dummy_input.unfold(2, self.kh, self.dh).unfold(3, self.kw, self.dw)
        unfold_shape = patches.shape[1:]
        return unfold_shape

    def img_to_patches(self, x):
        patches = x.unfold(2, self.kh, self.dh).unfold(3, self.kw, self.dw)
        patches = patches.contiguous().view(patches.shape[0], patches.shape[1], -1, self.kh, self.kw)
        return patches


class RMSNorm(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.scale = dim**0.5
        self.g = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.normalize(x, dim=-1) * self.scale * self.g


def latent_mlp(input_dim, hidden_dim, output_dim):
    return nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, output_dim))


def project_features(input_dim, hidden_dim, output_dim):
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim), RMSNorm(hidden_dim), nn.GELU(), nn.Linear(hidden_dim, output_dim)
    )


class ParticleAttention(nn.Module):
    """Multi-head particle attention with a temporal mask for the dynamics blocks."""

    def __init__(self, width, heads, attention_dropout, residual_dropout, horizon=None):
        super().__init__()
        self.key = nn.Linear(width, width, bias=False)
        self.query = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.attn_drop = nn.Dropout(attention_dropout)
        self.proj = nn.Linear(width, width, bias=False)
        self.resid_drop = nn.Dropout(residual_dropout)
        mask = None if horizon is None else torch.ones(horizon, horizon).tril().view(1, 1, 1, horizon, 1, horizon)
        self.register_buffer("mask", mask)
        self.n_head = heads

    def forward(self, x):
        batch, particles, steps, width = x.shape

        def project(layer):
            return layer(x).view(batch, particles * steps, self.n_head, width // self.n_head).transpose(1, 2)

        k, q, v = (project(self.key), project(self.query), project(self.value))
        weights = q @ k.transpose(-2, -1) * (1.0 / math.sqrt(k.size(-1)))
        if self.mask is not None:
            weights = weights.view(batch, -1, particles, steps, particles, steps)
            weights = weights.masked_fill(self.mask[:, :, :, :steps, :, :steps] == 0, float("-inf"))
            weights = weights.view(batch, -1, particles * steps, particles * steps)
        attended = self.attn_drop(weights.softmax(-1)) @ v
        attended = attended.transpose(1, 2).contiguous().view(batch, particles * steps, width)
        return self.resid_drop(self.proj(attended)).view(batch, particles, steps, width)


class ParticleBlock(nn.Module):
    """Transformer residual block, with context-conditioned normalization in the dynamics model."""

    def __init__(
        self,
        width,
        heads,
        attention_dropout,
        residual_dropout,
        hidden_dim_multiplier,
        conditioned=False,
        horizon=None,
    ):
        super().__init__()
        self.ln1 = RMSNorm(width)
        self.ln2 = RMSNorm(width)
        self.attn = ParticleAttention(width, heads, attention_dropout, residual_dropout, horizon)
        self.mlp = MLP(width, residual_dropout, hidden_dim_multiplier)
        if conditioned:
            self.c_proj = nn.Linear(width, 6 * width)
            nn.init.zeros_(self.c_proj.weight)
            nn.init.zeros_(self.c_proj.bias)

    def forward(self, x, context=None):
        if context is None:
            x = x + self.attn(self.ln1(x))
            return x + self.mlp(self.ln2(x))
        sa, sb, shift_a, shift_b, gate_a, gate_b = self.c_proj(context).chunk(6, dim=-1)
        x = x + gate_a * self.attn(modulate(self.ln1(x), sa, shift_a))
        return x + gate_b * self.mlp(modulate(self.ln2(x), sb, shift_b))


class SpatioTemporalBlock(nn.Module):
    """Alternate attention across particles at each frame and across time within each particle."""

    def __init__(self, n_embed, n_head, block_size, attn_pdrop, resid_pdrop, hidden_dim_multiplier):
        super().__init__()
        args = (n_embed, n_head, attn_pdrop, resid_pdrop, hidden_dim_multiplier)
        self.spatio_block = ParticleBlock(*args, conditioned=True)
        self.temp_block = ParticleBlock(*args, conditioned=True, horizon=block_size)

    def forward(self, x, c):
        batch, particles, steps, width = x.shape
        per_frame = x.permute(0, 2, 1, 3).reshape(-1, particles, 1, width)
        per_frame_c = c.permute(0, 2, 1, 3).reshape(-1, c.shape[1], 1, width)
        x = self.spatio_block(per_frame, per_frame_c).view(batch, steps, particles, width).permute(0, 2, 1, 3)
        x = self.temp_block(x.reshape(-1, 1, steps, width), c.reshape(-1, 1, steps, width))
        return x.view(batch, particles, steps, width)


class MLP(nn.Module):

    def __init__(self, n_embed, resid_pdrop=0.1, hidden_dim_multiplier=4):
        super().__init__()
        self.fc_1 = nn.Linear(n_embed, hidden_dim_multiplier * n_embed)
        self.act = nn.GELU()
        self.proj = nn.Linear(hidden_dim_multiplier * n_embed, n_embed)
        self.dropout = nn.Dropout(resid_pdrop)

    def forward(self, x):
        x = self.dropout(self.proj(self.act(self.fc_1(x))))
        return x


class FinalTransformerLayer(nn.Module):

    def __init__(self, n_embed, output_dim):
        super().__init__()
        self.norm = RMSNorm(n_embed)
        self.head = nn.Linear(n_embed, output_dim, bias=True)
        self.c_proj = nn.Linear(n_embed, 2 * n_embed)
        nn.init.constant_(self.c_proj.weight, 0.0)
        nn.init.constant_(self.c_proj.bias, 0.0)

    def forward(self, x, c=None):
        scale, shift = self.c_proj(c).chunk(2, dim=-1)
        x = self.head(modulate(self.norm(x), scale, shift))
        return x


class ParticleSpatioTemporalTransformer(nn.Module):
    """Model particle histories with spatial and causal temporal attention."""

    def __init__(
        self,
        n_embed,
        n_head,
        n_layer,
        block_size,
        output_dim,
        attn_pdrop=0.1,
        resid_pdrop=0.1,
        hidden_dim_multiplier=4,
        particles_first=True,
        init_std=0.02,
    ):
        super().__init__()
        self.particles_first = particles_first
        self.init_std = init_std
        self.pos_embed_t_embedding = nn.Parameter(self.init_std * torch.randn(1, 1, block_size, n_embed))
        self.blocks = nn.Sequential(
            *[
                SpatioTemporalBlock(n_embed, n_head, block_size, attn_pdrop, resid_pdrop, hidden_dim_multiplier)
                for _ in range(n_layer)
            ]
        )
        self.head = FinalTransformerLayer(n_embed, output_dim)
        self.block_size = block_size

    def forward(self, x, c=None):
        if self.particles_first:
            b, n, t, f = x.size()
        else:
            b, t, n, f = x.size()
            x = x.permute(0, 2, 1, 3)
            c = c.permute(0, 2, 1, 3)
        c_t = self.pos_embed_t_embedding[:, :, :t].repeat(x.shape[0], x.shape[1], 1, 1)
        c = c + c_t
        c_in = c
        for block in self.blocks:
            x = block(x, c_in)
        logits = self.head(x, c)
        if not self.particles_first:
            logits = logits.permute(0, 2, 1, 3)
        return logits


class ParticleSelfAttTransformer(nn.Module):
    """Infer interactions among particles within a single frame."""

    def __init__(
        self,
        n_embed,
        n_head,
        n_layer,
        block_size,
        output_dim,
        attn_pdrop=0.0,
        resid_pdrop=0.0,
        hidden_dim_multiplier=4,
        init_std=0.02,
    ):
        super().__init__()
        self.pos_emb = nn.Parameter(init_std * torch.randn(1, block_size, n_embed))
        self.blocks = nn.Sequential(
            *[ParticleBlock(n_embed, n_head, attn_pdrop, resid_pdrop, hidden_dim_multiplier) for _ in range(n_layer)]
        )
        self.ln_f = RMSNorm(n_embed)
        self.head = nn.Linear(n_embed, output_dim, bias=False)

    def forward(self, x):
        x = x.permute(0, 2, 1, 3)
        _, _, t, _ = x.size()
        position_embeddings = self.pos_emb[:, None, :t, :]
        x = x + position_embeddings
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.head(x)
        logits = logits.permute(0, 2, 1, 3)
        return logits


class ParticleFeatureProjection(torch.nn.Module):
    """Project geometry, visibility, and appearance for the transition model."""

    def __init__(self, in_features_dim, bg_features_dim, hidden_dim, output_dim, base_dim=32, init_std=0.02):
        super().__init__()
        self.in_features_dim = in_features_dim
        self.init_std = init_std
        self.n_entities = 5
        self.n_entities += 1
        self.particle_dim = base_dim * self.n_entities
        input_mult = 1
        self.xy_projection = project_features(2 * input_mult, hidden_dim, base_dim)
        self.scale_projection = project_features(2 * input_mult, hidden_dim, base_dim)
        self.obj_on_projection = project_features(1 * input_mult, hidden_dim, base_dim)
        self.depth_projection = project_features(1 * input_mult, hidden_dim, base_dim)
        self.features_projection = project_features(in_features_dim * input_mult, hidden_dim, base_dim)
        self.xy_mask = nn.Parameter(2 * torch.ones(2 * input_mult))
        self.scale_mask = nn.Parameter(0.1 * torch.ones(2 * input_mult))
        self.depth_mask = nn.Parameter(init_std * torch.randn(1 * input_mult))
        self.features_mask = nn.Parameter(init_std * torch.randn(self.in_features_dim * input_mult))
        self.origin_projection = project_features(4, hidden_dim, base_dim)
        self.orig_mask = nn.Parameter(2 * torch.ones(4))
        self.particle_projection = project_features(self.particle_dim, hidden_dim, output_dim)
        bg_output_dim = output_dim
        self.bg_features_projection = project_features(bg_features_dim, hidden_dim, bg_output_dim)
        n_particles = 1
        self.particle_embedding = nn.Parameter(self.init_std * torch.randn(1, n_particles, output_dim))
        self.bg_embedding = nn.Parameter(self.init_std * torch.randn(1, output_dim))

    def forward(self, z, z_scale, z_obj_on, z_depth, z_features, z_bg_features=None, z_orig=None):
        z_offset = z - z_orig
        z_orig_tot = torch.cat([z_orig, z_offset], dim=-1)
        z_gate = torch.where(z_obj_on > 0.2, 1.0, 0.0)
        z = z_gate * z + (1 - z_gate) * self.xy_mask
        z_scale = z_gate * z_scale + (1 - z_gate) * self.scale_mask
        z_depth = z_gate * z_depth + (1 - z_gate) * self.depth_mask
        z_features = z_gate * z_features + (1 - z_gate) * self.features_mask
        z_orig_mask = self.orig_mask
        z_orig_tot = z_gate * z_orig_tot + (1 - z_gate) * z_orig_mask
        z_proj = self.xy_projection(z)
        z_scale_proj = self.scale_projection(z_scale)
        z_obj_on_proj = self.obj_on_projection(z_obj_on)
        z_depth_proj = self.depth_projection(z_depth)
        z_features_proj = self.features_projection(z_features)
        z_all = torch.cat([z_proj, z_scale_proj, z_obj_on_proj, z_depth_proj, z_features_proj], dim=-1)
        z_orig_proj = self.origin_projection(z_orig_tot)
        z_all = torch.cat([z_all, z_orig_proj], dim=-1)
        z_all_proj = self.particle_projection(z_all)
        z_bg_features_proj = self.bg_features_projection(z_bg_features)
        z_all_proj = z_all_proj + self.particle_embedding
        z_bg_features_proj = z_bg_features_proj + self.bg_embedding
        z_processed = torch.cat([z_all_proj, z_bg_features_proj.unsqueeze(1)], dim=1)
        return z_processed


class ParticleAttributesProjection(torch.nn.Module):
    """Embed the measured attributes of foreground and background particles."""

    def __init__(
        self,
        in_features_dim,
        hidden_dim,
        output_dim,
        bg_features_dim,
        base_dim=32,
        depth=True,
        init_std=0.2,
        particle_score=False,
    ):
        super().__init__()
        self.with_depth = depth
        self.with_score = particle_score
        self.base_dim = base_dim
        self.n_entities = 3
        if self.with_depth:
            self.n_entities += 1
        self.n_entities += 1
        if self.with_score:
            self.n_entities += 1
        self.n_entities += 1
        self.particle_dim = self.base_dim * self.n_entities
        self.xy_projection = project_features(2, hidden_dim, self.base_dim)
        self.scale_projection = project_features(2, hidden_dim, self.base_dim)
        self.obj_on_projection = project_features(1, hidden_dim, self.base_dim)
        self.xy_mask = nn.Parameter(2 * torch.ones(2))
        self.scale_mask = nn.Parameter(0.1 * torch.ones(2))
        self.features_mask = nn.Parameter(init_std * torch.randn(in_features_dim))
        if self.with_depth:
            self.depth_projection = project_features(1, hidden_dim, self.base_dim)
            self.depth_mask = nn.Parameter(init_std * torch.randn(1))
        self.features_projection = project_features(in_features_dim, hidden_dim, self.base_dim)
        if self.with_score:
            self.score_projection = project_features(1, hidden_dim, self.base_dim)
        self.bg_projection = project_features(bg_features_dim, hidden_dim, output_dim)
        self.origin_projection = project_features(4, hidden_dim, base_dim)
        self.orig_mask = nn.Parameter(2 * torch.ones(4))
        self.particle_projection = project_features(self.particle_dim, hidden_dim, output_dim)

    def forward(self, z, z_scale, z_obj_on, z_depth, z_features, z_bg_features=None, z_score=None, z_orig=None):
        z_offset = z - z_orig
        z_orig_tot = torch.cat([z_orig, z_offset], dim=-1)
        z_gate = torch.where(z_obj_on > 0.2, 1.0, 0.0)
        z = z_gate * z + (1 - z_gate) * self.xy_mask
        z_scale = z_gate * z_scale + (1 - z_gate) * self.scale_mask
        z_features = z_gate * z_features + (1 - z_gate) * self.features_mask
        z_orig_mask = self.orig_mask
        z_orig_tot = z_gate * z_orig_tot + (1 - z_gate) * z_orig_mask
        z_proj = self.xy_projection(z)
        z_scale_proj = self.scale_projection(z_scale)
        z_features_proj = self.features_projection(z_features)
        z_all = torch.cat([z_proj, z_scale_proj, z_features_proj], dim=-1)
        z_obj_on_proj = self.obj_on_projection(z_obj_on)
        z_all = torch.cat([z_all, z_obj_on_proj], dim=-1)
        if self.with_depth:
            z_depth = z_gate * z_depth + (1 - z_gate) * self.depth_mask
            z_depth_proj = self.depth_projection(z_depth)
            z_all = torch.cat([z_all, z_depth_proj], dim=-1)
        if self.with_score and z_score is not None:
            z_score_proj = self.score_projection(z_score)
            z_all = torch.cat([z_all, z_score_proj], dim=-1)
        z_orig_proj = self.origin_projection(z_orig_tot)
        z_all = torch.cat([z_all, z_orig_proj], dim=-1)
        z_all_proj = self.particle_projection(z_all)
        z_bg_features_proj = self.bg_projection(z_bg_features)
        z_all_proj = torch.cat([z_all_proj, z_bg_features_proj.unsqueeze(-2)], dim=-2)
        return z_all_proj


class ParticleAttributeDecoder(nn.Module):

    def __init__(self, input_dim, hidden_dim, features_dim, bg_features_dim=None):
        super().__init__()
        self.features_dim = features_dim
        self.bg_features_dim = bg_features_dim
        self.depth_head = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 2))
        output_feat_dim = 2 * features_dim
        self.features_head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, output_feat_dim)
        )
        output_bg_feat_dim = 2 * bg_features_dim
        self.bg_backbone = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU())
        self.bg_features_head = nn.Linear(hidden_dim, output_bg_feat_dim)
        self.init_weights()

    def init_weights(self):
        nn.init.constant_(self.features_head[-1].weight[: self.features_dim], 0.0)
        nn.init.constant_(self.features_head[-1].bias[: self.features_dim], 0.0)
        nn.init.constant_(self.features_head[-1].weight[self.features_dim :], 0.0)
        nn.init.constant_(self.features_head[-1].bias[self.features_dim :], math.log(0.001**2))
        nn.init.constant_(self.bg_features_head.weight[: self.bg_features_dim], 0.0)
        nn.init.constant_(self.bg_features_head.bias[: self.bg_features_dim], 0.0)
        nn.init.constant_(self.bg_features_head.weight[self.bg_features_dim :], 0.0)
        nn.init.constant_(self.bg_features_head.bias[self.bg_features_dim :], math.log(0.001**2))

    def forward(self, x):
        _, _, n_particles = (x.shape[0], x.shape[1], x.shape[2])
        fg_particles = n_particles - 2
        x_fg = x[:, :, :fg_particles]
        fg_features = x_fg
        depth = self.depth_head(fg_features)
        mu_depth, logvar_depth = torch.chunk(depth, 2, dim=-1)
        lobj_on_a = lobj_on_b = None
        features = self.features_head(fg_features)
        mu_features, logvar_features = torch.chunk(features, 2, dim=-1)
        x_bg = x[:, :, fg_particles]
        bg_features = self.bg_backbone(x_bg)
        bg_features = self.bg_features_head(bg_features)
        mu_bg_features, logvar_bg_features = torch.chunk(bg_features, 2, dim=-1)
        decoder_out = {
            "mu_depth": mu_depth,
            "logvar_depth": logvar_depth,
            "lobj_on_a": lobj_on_a,
            "lobj_on_b": lobj_on_b,
            "mu_features": mu_features,
            "logvar_features": logvar_features,
            "mu_bg_features": mu_bg_features,
            "logvar_bg_features": logvar_bg_features,
        }
        return decoder_out


class ParticleFeatureDecoderDyn(nn.Module):
    """Predict a Gaussian for each continuous attribute and Beta visibility parameters."""

    def __init__(self, input_dim, features_dim, bg_features_dim, hidden_dim, max_delta=1.0, scale_init=0.125):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.features_dim = features_dim
        self.max_delta = max_delta
        self.scale_init = scale_init
        xy_output_dim = 4
        scale_output_dim = 4
        depth_output_dim = 2
        feature_output_dim = 2 * features_dim
        bg_output_dim = 2 * bg_features_dim
        self.offset_xy_head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, xy_output_dim)
        )
        self.scale_xy_head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, scale_output_dim)
        )
        self.obj_on_head = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))
        self.depth_head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, depth_output_dim)
        )
        self.features_head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, feature_output_dim)
        )
        self.bg_backbone = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU())
        self.bg_features_head = nn.Linear(self.hidden_dim, bg_output_dim)
        self.init_weights()

    def init_weights(self):
        torch.nn.init.constant_(self.offset_xy_head[-1].weight[:2], 0.0)
        torch.nn.init.constant_(self.offset_xy_head[-1].bias[:2], 0.0)
        torch.nn.init.constant_(self.offset_xy_head[-1].weight[2:], 0.0)
        torch.nn.init.constant_(self.offset_xy_head[-1].bias[2:], math.log(0.1**2))
        scale_init = 0.75 * self.scale_init + 1e-05
        torch.nn.init.constant_(self.scale_xy_head[-1].weight[:2], 0.0)
        torch.nn.init.constant_(self.scale_xy_head[-1].bias[:2], np.log(scale_init / (1 - scale_init)))
        torch.nn.init.constant_(self.scale_xy_head[-1].weight[2:], 0.0)
        torch.nn.init.constant_(self.scale_xy_head[-1].bias[2:], math.log(0.2**2))

    def forward(self, x):
        bs, n_particles, _ = x.shape
        fg_features, bg_features = x.split([n_particles - 1, 1], dim=1)
        bg_features = self.bg_backbone(bg_features)
        xy = scale = obj_on = depth = features = fg_features
        offset_features = xy
        offset_xy = self.offset_xy_head(offset_features)
        offset_xy = offset_xy.view(bs, -1, offset_xy.shape[-1])
        mu_offset, logvar_offset = torch.chunk(offset_xy, chunks=2, dim=-1)
        mu_offset = torch.tanh(mu_offset)
        mu_offset = self.max_delta * mu_offset
        scale_features = scale
        scale_xy = self.scale_xy_head(scale_features)
        scale_xy = scale_xy.view(bs, -1, scale_xy.shape[-1])
        mu_scale, logvar_scale = torch.chunk(scale_xy, chunks=2, dim=-1)
        obj_on_1 = self.obj_on_head(obj_on)
        obj_on_1 = obj_on_1.view(bs, -1, 1)
        lobj_on_a = lobj_on_b = obj_on_1
        depth = self.depth_head(depth)
        depth = depth.view(bs, -1, 2)
        mu_depth, logvar_depth = torch.chunk(depth, 2, dim=-1)
        feat_features = features
        features = self.features_head(feat_features)
        features = features.view(bs, -1, 2 * self.features_dim)
        mu_features, logvar_features = torch.chunk(features, 2, dim=-1)
        bg_features = self.bg_features_head(bg_features.squeeze(1))
        mu_bg_features, logvar_bg_features = torch.chunk(bg_features, 2, dim=-1)
        decoder_out = {
            "mu_offset": mu_offset,
            "logvar_offset": logvar_offset,
            "lobj_on_a": lobj_on_a,
            "lobj_on_b": lobj_on_b,
            "mu_depth": mu_depth,
            "logvar_depth": logvar_depth,
            "mu_scale": mu_scale,
            "logvar_scale": logvar_scale,
            "mu_features": mu_features,
            "logvar_features": logvar_features,
            "mu_bg_features": mu_bg_features,
            "logvar_bg_features": logvar_bg_features,
        }
        return decoder_out


class ObjectDecoderCNN(nn.Module):

    def __init__(
        self,
        patch_size,
        num_chans=4,
        bottleneck_size=128,
        res_from_fc=4,
        ch_mult=(1, 4, 8),
        base_ch=32,
        final_cnn_ch=32,
        mlp_hidden_dim=256,
        init_conv_fg_std=0.02,
    ):
        super().__init__()
        self.init_conv_fg_std = init_conv_fg_std
        self.patch_size = patch_size
        self.num_chans = num_chans
        self.features_dim = bottleneck_size
        self.mlp_hidden_dim = mlp_hidden_dim
        self.fc_res = res_from_fc
        feature_map_size = self.fc_res**2
        self.ch_feature_dim = final_cnn_ch
        output_z_cnn = (self.ch_feature_dim, self.fc_res, self.fc_res)
        flattened_z_cnn = np.prod(output_z_cnn)
        self.projection_mode = "fc"
        self.from_latent_lin = latent_mlp(self.features_dim, self.mlp_hidden_dim, flattened_z_cnn)
        self.info = f"ObjectDecoderCNN: requested latent size: {self.features_dim}, cnn input (h*w): {feature_map_size}, (latent_size / h*w)={self.features_dim / feature_map_size} -> latent projection mode: {self.projection_mode}, project {self.features_dim} -> {output_z_cnn} ({flattened_z_cnn})"
        self.num_upsample = max(int(np.log2(patch_size[0])) - int(np.log2(self.fc_res)), 0)
        ch_mult = ch_mult[: self.num_upsample + 1]
        z_channels = self.ch_feature_dim
        self.cnn = Decoder(
            ch=base_ch, out_ch=self.num_chans, ch_mult=ch_mult, z_channels=z_channels, padding_mode="replicate"
        )
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, self.init_conv_fg_std)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.from_latent_lin(x)
        x = x.view(-1, self.ch_feature_dim, self.fc_res, self.fc_res)
        z = x
        conv_in = z
        out = self.cnn(conv_in).view(-1, self.num_chans, *self.patch_size)
        out_a, out_rgb = torch.split(out, [1, out.shape[1] - 1], dim=1)
        rgb_func = torch.sigmoid
        out = torch.cat([torch.sigmoid(out_a), rgb_func(out_rgb)], dim=1)
        return out


class FCToCNN(nn.Module):

    def __init__(self, n_ch=8, features_dim=2, res_from_fc=8, mlp_hidden_dim=256):
        super().__init__()
        self.features_dim = features_dim
        self.n_ch = n_ch
        self.fmap_size = res_from_fc
        self.mlp_hidden_fim = mlp_hidden_dim
        feature_map_size = self.fmap_size**2
        self.ch_features_dim = self.n_ch
        output_z_cnn = (self.ch_features_dim, self.fmap_size, self.fmap_size)
        flattened_z_cnn = np.prod(output_z_cnn)
        self.projection_mode = "fc"
        self.from_latent_lin = latent_mlp(self.features_dim, self.mlp_hidden_fim, flattened_z_cnn)
        self.info = f"FCToCNN: requested latent size: {self.features_dim}, cnn input (h*w): {feature_map_size}, (latent_size / h*w)={self.features_dim / feature_map_size} -> latent projection mode: {self.projection_mode}, project {self.features_dim} -> {output_z_cnn} ({flattened_z_cnn})"

    def forward(self, features):
        features = self.from_latent_lin(features)
        x = features.view(-1, self.ch_features_dim, self.fmap_size, self.fmap_size)
        z = x
        cnn_out = z
        return cnn_out


class BgDecoder(nn.Module):

    def __init__(
        self,
        cdim=3,
        image_size=128,
        learned_bg_feature_dim=16,
        bg_res_from_fc=8,
        bg_ch_mult=(1, 1, 1, 4, 8),
        bg_final_cnn_ch=32,
        mlp_hidden_dim=256,
        init_conv_bg_std=0.005,
    ):
        super().__init__()
        self.features_dim = int(image_size // 2 ** (len(bg_ch_mult) - 1))
        self.learned_bg_feature_dim = learned_bg_feature_dim
        self.cdim = cdim
        self.init_conv_bg_std = init_conv_bg_std
        decoder_n_kp = bg_final_cnn_ch
        self.latent_to_feat_map = FCToCNN(
            n_ch=decoder_n_kp,
            features_dim=self.learned_bg_feature_dim,
            res_from_fc=bg_res_from_fc,
            mlp_hidden_dim=mlp_hidden_dim,
        )
        self.num_bg_upsample = max(int(np.log2(image_size)) - int(np.log2(self.features_dim)), 0)
        bg_ch_mult = bg_ch_mult[: self.num_bg_upsample + 1]
        in_z_ch = self.latent_to_feat_map.ch_features_dim
        self.cnn = Decoder(
            ch=decoder_n_kp, out_ch=self.cdim, ch_mult=bg_ch_mult, z_channels=in_z_ch, padding_mode="replicate"
        )
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0, self.init_conv_bg_std)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, z_bg_features):
        feature_maps = self.latent_to_feat_map(z_bg_features)
        bg_rec = self.cnn(feature_maps)
        out_func = torch.sigmoid
        decoder_out = out_func(bg_rec)
        return decoder_out


class BgEncoder(nn.Module):

    def __init__(
        self,
        cdim=3,
        image_size=128,
        learned_feature_dim=16,
        ch_mult=(1, 1, 1, 4, 8),
        base_ch=32,
        final_cnn_ch=32,
        mlp_hidden_dim=256,
        init_conv_bg_std=0.005,
    ):
        super().__init__()
        self.image_size = image_size
        self.output_feat_map_size = int(image_size // 2 ** (len(ch_mult) - 1))
        self.features_dim = learned_feature_dim
        self.cdim = cdim
        self.mlp_hidden_dim = mlp_hidden_dim
        self.init_conv_bg_std = init_conv_bg_std
        self.bg_cnn_enc = Encoder(
            ch=base_ch, ch_mult=ch_mult, in_channels=self.cdim, z_channels=final_cnn_ch, padding_mode="zeros"
        )
        self.cnn_out_shape = self.get_cnn_shape()
        feature_map_size = self.output_feat_map_size**2
        self.ch_learned_feature_dim = final_cnn_ch
        output_z_cnn = (self.ch_learned_feature_dim, self.cnn_out_shape[-2], self.cnn_out_shape[-1])
        flattened_z_cnn = np.prod(output_z_cnn)
        self.projection_mode = "fc"
        self.to_mu = latent_mlp(flattened_z_cnn, self.mlp_hidden_dim, self.features_dim)
        self.info = f"BgEncoder: requested latent size: {self.features_dim}, cnn output (h*w): {feature_map_size}, (latent_size / h*w)={self.features_dim / feature_map_size} -> latent projection mode: {self.projection_mode}, project {output_z_cnn} ({flattened_z_cnn}) -> {self.features_dim}"
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0, self.init_conv_bg_std)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def get_cnn_shape(self):
        dummy_input = torch.rand(1, self.cdim, self.image_size, self.image_size)
        out = self.bg_cnn_enc(dummy_input)
        return out.shape[1:]

    def encode_bg_features(self, x, masks=None):
        x_in = x * masks
        enc_out = self.bg_cnn_enc(x_in)
        cnn_features = enc_out
        features = cnn_features
        features = features.view(features.shape[0], -1)
        mu_bg = features
        logvar_bg = None
        mu_bg = self.to_mu(mu_bg)
        return (mu_bg, logvar_bg)

    def forward(self, x, masks=None):
        mu_bg, logvar_bg = self.encode_bg_features(x, masks)
        z_bg = mu_bg
        z_kp = torch.zeros(mu_bg.shape[0], 1, 2, device=x.device, dtype=torch.float)
        encode_dict = {"mu_bg": mu_bg, "logvar_bg": logvar_bg, "z_bg": z_bg, "z_kp": z_kp}
        return encode_dict


class ParticleAttributeEncoder(nn.Module):
    """Infer position, scale, and presence from crops around the proposals."""

    def __init__(
        self,
        anchor_size,
        image_size,
        margin=0,
        ch=3,
        max_offset=1.0,
        hidden_dim=512,
        ch_mult=(1, 4, 8),
        base_ch=32,
        final_cnn_ch=32,
        obj_on_min=0.0001,
        obj_on_max=100.0,
        init_conv_fg_std=0.02,
    ):
        super().__init__()
        self.patch_size = np.round(anchor_size * (image_size - 1)).astype(int)
        self.crop_size = self.patch_size + 2 * margin
        self.ch = ch
        self.max_offset = max_offset
        self.hidden_dim = hidden_dim
        self.obj_on_min = obj_on_min
        self.obj_on_max = obj_on_max
        self.init_conv_fg_std = init_conv_fg_std
        self.cnn = Encoder(
            ch=base_ch, ch_mult=ch_mult, in_channels=self.ch, z_channels=final_cnn_ch, padding_mode="zeros"
        )
        feature_map_size = (self.crop_size // 2 ** (len(ch_mult) - 1)) ** 2
        fc_in_dim = final_cnn_ch * feature_map_size
        self.xy_head = nn.Sequential(nn.Linear(fc_in_dim, self.hidden_dim), nn.GELU(), nn.Linear(self.hidden_dim, 4))
        scale_output = 4
        self.scale_xy_head = nn.Sequential(
            nn.Linear(fc_in_dim, self.hidden_dim), nn.GELU(), nn.Linear(self.hidden_dim, scale_output)
        )
        self.obj_on_head = nn.Sequential(
            nn.Linear(fc_in_dim, self.hidden_dim), nn.GELU(), nn.Linear(self.hidden_dim, 1, bias=False)
        )
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, self.init_conv_fg_std)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        torch.nn.init.constant_(self.xy_head[-1].weight[:2], 0.0)
        torch.nn.init.constant_(self.xy_head[-1].bias[:2], 0.0)
        torch.nn.init.constant_(self.xy_head[-1].weight[2:], 0.0)
        torch.nn.init.constant_(self.xy_head[-1].bias[2:], math.log(0.01**2))
        torch.nn.init.constant_(self.scale_xy_head[-1].bias[:2], 0.0)
        torch.nn.init.constant_(self.scale_xy_head[-1].bias[2:], math.log(0.1**2))
        torch.nn.init.constant_(self.scale_xy_head[-1].weight, 0.0)
        torch.nn.init.constant_(self.obj_on_head[-1].weight, 0.0)

    def forward(self, x, kp, z_scale=None):
        batch_size, _, _, img_size = x.shape
        _, n_kp, _ = kp.shape
        x_repeated = x.unsqueeze(1).repeat(1, n_kp, 1, 1, 1)
        x_repeated = x_repeated.view(-1, *x.shape[1:])
        z_scale = self.patch_size / img_size * torch.ones_like(kp)
        z_pos = kp.reshape(-1, kp.shape[-1])
        z_scale = z_scale.view(-1, z_scale.shape[-1])
        out_dims = (batch_size * n_kp, x.shape[1], self.patch_size, self.patch_size)
        cropped_objects = spatial_transform(
            x_repeated, z_pos, z_scale, out_dims, inverse=False, padding_mode="border"
        )
        enc_out = self.cnn(cropped_objects)
        cropped_objects_cnn = enc_out
        cropped_objects_flat = cropped_objects_cnn.reshape(batch_size, n_kp, -1)
        backbone_features = cropped_objects_flat
        obj_on_feat = backbone_features
        obj_on = self.obj_on_head(obj_on_feat)
        obj_on = obj_on.view(batch_size, n_kp, 1)
        lobj_on_a = lobj_on_b = obj_on
        obj_on_a_gate = lobj_on_a.sigmoid()
        obj_on_a = ((1 - obj_on_a_gate) * self.obj_on_min + obj_on_a_gate * self.obj_on_max).exp()
        obj_on_b_gate = 1 - (lobj_on_b * 0 + lobj_on_a).sigmoid()
        obj_on_b = ((1 - obj_on_b_gate) * self.obj_on_min + obj_on_b_gate * self.obj_on_max).exp()
        obj_on_beta_dist = torch.distributions.Beta(obj_on_a, obj_on_b)
        mu_obj_on = obj_on_beta_dist.mean
        z_obj_on = obj_on_beta_dist.rsample()
        xy = self.xy_head(backbone_features)
        xy = xy.view(batch_size, n_kp, -1)
        mu, logvar = torch.chunk(xy, chunks=2, dim=-1)
        scale_xy = self.scale_xy_head(backbone_features)
        scale_xy = scale_xy.view(batch_size, n_kp, -1)
        mu_scale, logvar_scale = torch.chunk(scale_xy, chunks=2, dim=-1)
        mu = self.max_offset * torch.tanh(mu)
        mu_depth = logvar_depth = None
        spatial_out = {
            "mu": mu,
            "logvar": logvar,
            "mu_scale": mu_scale,
            "logvar_scale": logvar_scale,
            "lobj_on_a": lobj_on_a,
            "lobj_on_b": lobj_on_b,
            "obj_on": obj_on,
            "mu_depth": mu_depth,
            "logvar_depth": logvar_depth,
            "obj_on_a": obj_on_a,
            "obj_on_b": obj_on_b,
            "z_obj_on": z_obj_on,
            "mu_obj_on": mu_obj_on,
        }
        return spatial_out


class ParticleFeaturesEncoder(nn.Module):
    """Crop visible image regions and project each crop into a feature vector."""

    def __init__(
        self,
        anchor_size,
        features_dim,
        image_size,
        margin=0,
        ch=3,
        hidden_dim=256,
        ch_mult=(1, 4, 8),
        base_ch=32,
        final_cnn_ch=32,
        init_conv_fg_std=0.02,
    ):
        super().__init__()
        self.patch_size = np.round(anchor_size * (image_size - 1)).astype(int)
        self.crop_size = self.patch_size + 2 * margin
        self.ch = ch
        self.features_dim = features_dim
        self.hidden_dim = hidden_dim
        self.init_conv_fg_std = init_conv_fg_std
        self.cnn = Encoder(
            ch=base_ch, ch_mult=ch_mult, in_channels=self.ch, z_channels=final_cnn_ch, padding_mode="zeros"
        )
        self.cnn_out_shape = self.get_cnn_shape()
        feature_map_size = (self.crop_size // 2 ** (len(ch_mult) - 1)) ** 2
        self.ch_feature_dim = final_cnn_ch
        output_z_cnn = (self.ch_feature_dim, self.cnn_out_shape[-2], self.cnn_out_shape[-1])
        flattened_z_cnn = np.prod(output_z_cnn)
        self.projection_mode = "fc"
        self.to_mu = latent_mlp(flattened_z_cnn, self.hidden_dim, self.features_dim)
        self.init_weights()
        self.info = f"ParticleFeaturesEncoder: requested latent size: {self.features_dim}, cnn output (h*w): {feature_map_size}, (latent_size / h*w)={self.features_dim / feature_map_size} -> latent projection mode: {self.projection_mode}, project {output_z_cnn} ({flattened_z_cnn}) -> {self.features_dim}"

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, self.init_conv_fg_std)
                nn.init.constant_(m.bias, 0)

    def get_cnn_shape(self):
        dummy_input = torch.rand(1, self.ch, self.patch_size, self.patch_size)
        out = self.cnn(dummy_input)
        return out.shape[1:]

    def forward(self, x, kp, z_scale=None):
        batch_size = x.shape[0]
        n_kp = kp.shape[1]
        x_repeated = x.unsqueeze(1).repeat(1, n_kp, 1, 1, 1)
        x_repeated = x_repeated.view(-1, *x.shape[1:])
        z_scale = torch.sigmoid(z_scale)
        z_pos = kp.reshape(-1, kp.shape[-1])
        z_scale = z_scale.view(-1, z_scale.shape[-1])
        out_dims = (batch_size * n_kp, x.shape[1], self.patch_size, self.patch_size)
        cropped_objects = spatial_transform(
            x_repeated, z_pos, z_scale, out_dims, inverse=False, padding_mode="border"
        )
        enc_out = self.cnn(cropped_objects)
        cropped_objects_cnn = enc_out
        features = cropped_objects_cnn
        features = features.view(batch_size, n_kp, -1)
        mu_features = features
        mu_features = self.to_mu(mu_features)
        logvar_features = None
        cropped_objects = cropped_objects.view(batch_size, -1, *cropped_objects.shape[1:])
        spatial_out = {
            "mu_features": mu_features,
            "logvar_features": logvar_features,
            "cropped_objects": cropped_objects,
        }
        return spatial_out


class DLPPrior(nn.Module):
    """Propose one keypoint per patch and convert its location to image coordinates."""

    def __init__(
        self, cdim=3, image_size=128, n_kp=1, patch_size=16, ch_mult=(1, 4, 8), base_ch=32, init_conv_fg_std=0.02
    ):
        super().__init__()
        self.image_size = image_size
        self.kp_range = (-1, 1)
        self.n_kp = n_kp
        self.init_conv_fg_std = init_conv_fg_std
        self.patcher = ImagePatcher(cdim=cdim, image_size=image_size, patch_size=patch_size)
        self.enc = Encoder(ch=base_ch, ch_mult=ch_mult, in_channels=cdim, z_channels=n_kp, padding_mode="replicate")
        self.ssm = SpatialSoftmaxKeypoints()
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, self.init_conv_fg_std)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        m = self.enc.conv_out
        d = -1.0 * self.init_conv_fg_std
        nn.init.constant_(m.weight, d)
        nn.init.constant_(m.bias, 0)

    def img_to_patches(self, x):
        return self.patcher.img_to_patches(x)

    def get_global_kp(self, local_kp):
        _, _, n_kp, _ = local_kp.shape
        global_coor = self.patcher.get_patch_location_idx().to(local_kp.device)
        global_coor = global_coor[:, None, :].repeat(1, n_kp, 1)
        global_coor = (
            (local_kp - self.kp_range[0]) / (self.kp_range[1] - self.kp_range[0]) * (self.patcher.patch_size - 1)
            + global_coor
        ) / (self.image_size - 1)
        global_coor = global_coor * (self.kp_range[1] - self.kp_range[0]) + self.kp_range[0]
        return global_coor

    def get_patch_centers(self):
        centers = self.patcher.get_patch_centers() / (self.image_size - 1)
        return centers

    def encode_prior(self, x):
        batch_size, cdim, _, _ = x.shape
        x_patches = self.img_to_patches(x)
        x_patches = x_patches.permute(0, 2, 1, 3, 4)
        x_patches = x_patches.contiguous().view(-1, cdim, self.patcher.patch_size, self.patcher.patch_size)
        enc_out = self.enc(x_patches)
        z = enc_out
        kp_p, var_kp = self.ssm(z)
        kp_p = kp_p.view(batch_size, -1, self.n_kp, 2)
        kp_p = self.get_global_kp(kp_p)
        var_kp = var_kp.view(batch_size, kp_p.shape[1], self.n_kp, -1)
        kp_p = kp_p.view(x.shape[0], -1, 2)
        var_kp = var_kp.view(x.shape[0], kp_p.shape[1], -1)
        return (kp_p, var_kp)

    def forward(self, x):
        kp_p, var_kp = self.encode_prior(x)
        return (kp_p, var_kp)


class ParticleInteractionEncoder(nn.Module):
    """Update depth and appearance using the other particles and the scene image."""

    def __init__(
        self,
        n_kp_enc,
        dropout=0.0,
        learned_feature_dim=16,
        learned_bg_feature_dim=16,
        embed_init_std=0.02,
        projection_dim=128,
        pte_layers=1,
        pte_heads=1,
        hidden_dim=256,
        ch_mult=(1, 1, 1, 4, 8),
        base_ch=32,
        final_cnn_ch=32,
        cdim=3,
        image_size=128,
        particle_anchors=None,
        init_conv_fg_std=0.02,
    ):
        super().__init__()
        self.n_kp_enc = n_kp_enc
        self.learned_feature_dim = learned_feature_dim
        self.learned_bg_feature_dim = learned_bg_feature_dim
        self.embed_init_std = embed_init_std
        self.projection_dim = projection_dim
        self.hidden_dim = hidden_dim
        self.init_conv_fg_std = init_conv_fg_std
        self.register_buffer("particles_anchor", particle_anchors)
        self.ctx_pre_pte_latent_dim = projection_dim
        self.image_size = image_size
        self.output_feat_map_size = int(image_size // 2 ** (len(ch_mult) - 1))
        self.cdim = cdim
        self.ctx_cnn_enc = Encoder(
            ch=base_ch, ch_mult=ch_mult, in_channels=self.cdim, z_channels=final_cnn_ch, padding_mode="zeros"
        )
        self.cnn_out_shape = self.get_cnn_shape()
        feature_map_size = self.output_feat_map_size**2
        self.ch_learned_feature_dim = math.ceil(max(self.ctx_pre_pte_latent_dim / feature_map_size, 1))
        out_ch = self.ch_learned_feature_dim
        self.to_latent = nn.Conv2d(in_channels=final_cnn_ch, out_channels=out_ch, kernel_size=1)
        output_z_cnn = (self.ch_learned_feature_dim, self.cnn_out_shape[-2], self.cnn_out_shape[-1])
        flattened_z_cnn = np.prod(output_z_cnn)
        self.projection_mode = "fcn"
        self.info = f"ParticleInteractionEncoder: requested latent size: {self.ctx_pre_pte_latent_dim}, cnn output (h*w): {feature_map_size}, (latent_size / h*w)={self.ctx_pre_pte_latent_dim / feature_map_size} -> latent projection mode: {self.projection_mode}, project {output_z_cnn} ({flattened_z_cnn}) -> {self.ctx_pre_pte_latent_dim}"
        self.ctx_embeddings = nn.Parameter(self.embed_init_std * torch.randn(1, 1, 1, projection_dim))
        self.bg_embeddings = nn.Parameter(self.embed_init_std * torch.randn(1, 1, 1, projection_dim))
        self.particle_embeddings = nn.Parameter(
            self.embed_init_std * torch.randn(1, 1, self.n_kp_enc, projection_dim)
        )
        self.basic_particle_proj = ParticleAttributesProjection(
            in_features_dim=self.learned_feature_dim,
            hidden_dim=self.hidden_dim,
            output_dim=projection_dim,
            bg_features_dim=self.learned_bg_feature_dim,
            depth=not True,
            particle_score=True,
        )
        block_size = 1
        self.pte = ParticleSelfAttTransformer(
            n_embed=self.projection_dim,
            n_head=pte_heads,
            n_layer=pte_layers,
            block_size=block_size,
            output_dim=self.projection_dim,
            attn_pdrop=dropout,
            resid_pdrop=dropout,
            hidden_dim_multiplier=4,
            init_std=embed_init_std,
        )
        self.particle_decoder = ParticleAttributeDecoder(
            input_dim=projection_dim,
            hidden_dim=self.hidden_dim,
            features_dim=learned_feature_dim,
            bg_features_dim=learned_bg_feature_dim,
        )
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0, self.init_conv_fg_std)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        self.particle_decoder.init_weights()

    def get_cnn_shape(self):
        dummy_input = torch.rand(1, self.cdim, self.image_size, self.image_size)
        out = self.ctx_cnn_enc(dummy_input)
        return out.shape[1:]

    def encode_ctx_features(self, x):
        x_in = x
        enc_out = self.ctx_cnn_enc(x_in)
        cnn_features = enc_out
        features = self.to_latent(cnn_features)
        features = features.view(features.shape[0], -1)
        return features

    def encode_all(self, x, z, z_scale, z_obj_on, z_depth, z_features, z_bg_features=None, z_score=None):
        bs, timestep_horizon = (z.shape[0], z.shape[1])
        z_v = z
        z_scale_v = z_scale
        z_obj_on_v = z_obj_on
        z_depth_v = z_depth
        z_features_v = z_features
        z_bg_features_v = z_bg_features
        z_score_v = z_score.detach()
        z_orig_v = self.particles_anchor.unsqueeze(0).repeat(z_v.shape[0], z_v.shape[1], 1, 1)
        particle_projection = self.basic_particle_proj(
            z=z_v,
            z_scale=z_scale_v,
            z_obj_on=z_obj_on_v,
            z_depth=z_depth_v,
            z_features=z_features_v,
            z_bg_features=z_bg_features_v,
            z_score=z_score_v,
            z_orig=z_orig_v,
        )
        p_embeddings = self.particle_embeddings.repeat(bs, timestep_horizon, 1, 1)
        bg_embeddings = self.bg_embeddings.repeat(bs, timestep_horizon, 1, 1)
        p_embeddings = torch.cat([p_embeddings, bg_embeddings], dim=2)
        particle_projection = particle_projection + p_embeddings
        x_in = x
        ctx_features = self.encode_ctx_features(x_in)
        ctx_features = ctx_features.view(bs, timestep_horizon, 1, -1)
        ctx_features = ctx_features + self.ctx_embeddings.repeat(bs, timestep_horizon, 1, 1)
        particle_projection = torch.cat([particle_projection, ctx_features], dim=2)
        particle_projection = particle_projection.view(-1, 1, *particle_projection.shape[2:])
        particles_out = self.pte(particle_projection)
        particles_out = particles_out.view(-1, timestep_horizon, *particles_out.shape[2:])
        particle_decoder_out = self.particle_decoder(particles_out)
        mu_depth = particle_decoder_out["mu_depth"]
        logvar_depth = particle_decoder_out["logvar_depth"]
        z_depth = reparameterize(mu_depth, logvar_depth)
        mu_features = particle_decoder_out["mu_features"]
        logvar_features = particle_decoder_out["logvar_features"]
        mu_bg_features = particle_decoder_out["mu_bg_features"]
        logvar_bg_features = particle_decoder_out["logvar_bg_features"]
        mu_features = z_features + mu_features
        z_features = reparameterize(mu_features, logvar_features)
        mu_bg_features = z_bg_features + mu_bg_features
        z_bg_features = reparameterize(mu_bg_features, logvar_bg_features)
        obj_on_a = obj_on_b = z_obj_on = mu_obj_on = None
        encode_dict = {
            "mu_depth": mu_depth,
            "logvar_depth": logvar_depth,
            "z_depth": z_depth,
            "obj_on_a": obj_on_a,
            "obj_on_b": obj_on_b,
            "z_obj_on": z_obj_on,
            "mu_obj_on": mu_obj_on,
            "mu_features": mu_features,
            "logvar_features": logvar_features,
            "z_features": z_features,
            "mu_bg_features": mu_bg_features,
            "logvar_bg_features": logvar_bg_features,
            "z_bg_features": z_bg_features,
            "z_scale": z_scale,
            "z": z,
        }
        return encode_dict

    def forward(self, x, z, z_scale, z_obj_on, z_features, z_bg_features=None, z_score=None):
        output_dict = self.encode_all(x, z, z_scale, z_obj_on, None, z_features, z_bg_features, z_score)
        return output_dict


class ParticleContextDecoder(nn.Module):
    """Infer per-particle Gaussian context parameters from transformer states."""

    def __init__(self, n_particles, input_dim, context_dim=7):
        super().__init__()
        self.n_particles = n_particles
        self.ctx_dim = context_dim
        ctx_output_dim = 2 * self.ctx_dim
        ctx_head_in_dim = input_dim
        self.context_head = nn.Sequential(nn.Identity(), nn.Linear(ctx_head_in_dim, ctx_output_dim))

    def reparameterize(self, mu_context, logvar_context, deterministic=False):
        z_context = reparameterize(mu_context, logvar_context) if not deterministic else mu_context
        return z_context

    def forward(self, x, c=None, deterministic=False):
        ctx_feat = x[:, :, : self.n_particles + 1]
        ctx_feat = self.context_head(ctx_feat)
        context_features = ctx_feat
        mu_context, logvar_context = torch.chunk(context_features, 2, dim=-1)
        z_context = self.reparameterize(mu_context, logvar_context, deterministic)
        decoder_out = {"mu_context": mu_context, "logvar_context": logvar_context, "z_context": z_context}
        return decoder_out


class ParticleEncoder(nn.Module):
    """Infer position and appearance for every foreground particle in a video."""

    def __init__(
        self,
        cdim=3,
        image_size=128,
        n_kp_per_patch=1,
        patch_size=16,
        learned_feature_dim=16,
        anchor_s=0.125,
        obj_ch_mult_prior=(1, 4, 8),
        obj_ch_mult=(1, 4, 8),
        obj_base_ch=32,
        obj_final_cnn_ch=32,
        mlp_hidden_dim=256,
        obj_on_min=0.0001,
        obj_on_max=100.0,
        init_conv_fg_std=0.02,
    ):
        super().__init__()
        self.kp_range = (-1, 1)
        self.n_kp_per_patch = n_kp_per_patch
        self.anchor_s = anchor_s
        self.obj_on_min = obj_on_min
        self.obj_on_max = obj_on_max
        self.prior_encoder = DLPPrior(
            cdim=cdim,
            image_size=image_size,
            n_kp=self.n_kp_per_patch,
            patch_size=patch_size,
            ch_mult=obj_ch_mult_prior,
            base_ch=obj_base_ch,
            init_conv_fg_std=init_conv_fg_std,
        )
        self.particle_attribute_enc = ParticleAttributeEncoder(
            anchor_size=anchor_s,
            image_size=image_size,
            margin=0,
            ch=cdim,
            max_offset=1.0,
            ch_mult=obj_ch_mult,
            base_ch=obj_base_ch,
            final_cnn_ch=obj_final_cnn_ch,
            hidden_dim=mlp_hidden_dim,
            obj_on_min=self.obj_on_min,
            obj_on_max=self.obj_on_max,
            init_conv_fg_std=init_conv_fg_std,
        )
        self.particle_features_enc = ParticleFeaturesEncoder(
            anchor_s,
            learned_feature_dim,
            image_size,
            margin=0,
            ch_mult=obj_ch_mult,
            base_ch=obj_base_ch,
            final_cnn_ch=obj_final_cnn_ch,
            hidden_dim=mlp_hidden_dim,
            init_conv_fg_std=init_conv_fg_std,
        )
        patch_centers = (
            self.prior_encoder.get_patch_centers().unsqueeze(0) * (self.kp_range[1] - self.kp_range[0])
            + self.kp_range[0]
        )
        patch_centers = torch.cat([patch_centers, torch.zeros(1, 1, 2)], dim=1)
        self.register_buffer("patch_centers", patch_centers)
        self.register_buffer("mu_scale_prior", torch.tensor(np.log(self.anchor_s / (1 - self.anchor_s + 1e-05))))
        self.init_weights()

    def init_weights(self):
        self.prior_encoder.init_weights()

    def encode_prior(self, x):
        return self.prior_encoder(x)

    def encode_pos_scale_with_prior(self, x):
        kp_p, var_kp = self.encode_prior(x)
        kp_init = kp_p
        mu = kp_init
        logvar = torch.zeros_like(mu)
        z_base = mu + 0.0 * logvar
        particle_stats_dict = self.particle_attribute_enc(x, z_base)
        mu_offset = particle_stats_dict["mu"]
        logvar_offset = particle_stats_dict["logvar"]
        mu_scale = particle_stats_dict["mu_scale"]
        logvar_scale = particle_stats_dict["logvar_scale"]
        obj_on_a = particle_stats_dict["obj_on_a"]
        obj_on_b = particle_stats_dict["obj_on_b"]
        mu_obj_on = particle_stats_dict["mu_obj_on"]
        z_obj_on = particle_stats_dict["z_obj_on"]
        mu_depth = logvar_depth = z_depth = None
        mu_tot = z_base + mu_offset
        mu_scale = self.mu_scale_prior + mu_scale
        z_offset = reparameterize(mu_offset, logvar_offset)
        z_scale = reparameterize(mu_scale, logvar_scale)
        z = z_base + z_offset
        z_base_var = var_kp.detach()
        confidence_score = particle_stats_dict["logvar"].detach()
        z_base_var = torch.cat([z_base_var, confidence_score], dim=-1)
        z_base_id = torch.arange(z_base.shape[-2], device=z_base.device)[None, :, None]
        z_base_id = z_base_id.repeat(z_base.shape[0], 1, 1)
        patch_id_embed = None
        mu_score = z_base_var.sum(-1, keepdim=True) / 30 * 2 - 1
        logvar_score = math.log(0.2**2) * torch.ones_like(mu_score)
        z_score = mu_score
        out_dict = {
            "mu": mu,
            "logvar": logvar,
            "z_base": z_base,
            "z": z,
            "mu_tot": mu_tot,
            "patch_id_embed": patch_id_embed,
            "mu_scale": mu_scale,
            "logvar_scale": logvar_scale,
            "z_scale": z_scale,
            "mu_depth": mu_depth,
            "logvar_depth": logvar_depth,
            "z_depth": z_depth,
            "mu_offset": mu_offset,
            "logvar_offset": logvar_offset,
            "z_offset": z_offset,
            "kp_p": kp_p,
            "var_kp": var_kp,
            "z_base_var": z_base_var,
            "obj_on_a": obj_on_a,
            "obj_on_b": obj_on_b,
            "z_obj_on": z_obj_on,
            "mu_obj_on": mu_obj_on,
            "mu_score": mu_score,
            "logvar_score": logvar_score,
            "z_score": z_score,
        }
        return out_dict

    def encode_appearance(self, x, z, z_scale):
        obj_enc_out = self.particle_features_enc(x, z, z_scale=z_scale)
        mu_features = obj_enc_out["mu_features"]
        logvar_features = obj_enc_out["logvar_features"]
        cropped_objects = obj_enc_out["cropped_objects"]
        z_features = mu_features
        out_dict = {
            "mu_features": mu_features,
            "logvar_features": logvar_features,
            "z_features": z_features,
            "cropped_objects": cropped_objects,
        }
        return out_dict

    def forward(self, x):
        bs, timestep_horizon, _, _, _ = x.shape
        x = x.view(bs * timestep_horizon, *x.shape[2:])
        stage1_dict = self.encode_pos_scale_with_prior(x)
        kp_p = stage1_dict["kp_p"]
        var_kp = stage1_dict["var_kp"]
        z_base_var = stage1_dict["z_base_var"]
        patch_id_embed = stage1_dict["patch_id_embed"]
        z_base = stage1_dict["z_base"]
        mu_offset = stage1_dict["mu_offset"]
        logvar_offset = stage1_dict["logvar_offset"]
        z_offset = stage1_dict["z_offset"]
        mu_tot = stage1_dict["mu_tot"]
        z = stage1_dict["z"]
        mu_scale = stage1_dict["mu_scale"]
        logvar_scale = stage1_dict["logvar_scale"]
        z_scale = stage1_dict["z_scale"]
        mu_depth = stage1_dict["mu_depth"]
        logvar_depth = stage1_dict["logvar_depth"]
        z_depth = stage1_dict["z_depth"]
        obj_on_a = stage1_dict["obj_on_a"]
        obj_on_b = stage1_dict["obj_on_b"]
        mu_obj_on = stage1_dict["mu_obj_on"]
        z_obj_on = stage1_dict["z_obj_on"]
        mu_score = stage1_dict["mu_score"]
        logvar_score = stage1_dict["logvar_score"]
        z_score = stage1_dict["z_score"]
        stage2_dict = self.encode_appearance(x, z, z_scale)
        cropped_objects = stage2_dict["cropped_objects"]
        mu_features = stage2_dict["mu_features"]
        logvar_features = stage2_dict["logvar_features"]
        z_features = stage2_dict["z_features"]
        z_base = z_base.view(bs, timestep_horizon, *z_base.shape[1:])
        z_base_var = z_base_var.view(bs, timestep_horizon, *z_base_var.shape[1:])
        mu_offset = mu_offset.view(bs, timestep_horizon, *mu_offset.shape[1:])
        logvar_offset = logvar_offset.view(bs, timestep_horizon, *logvar_offset.shape[1:])
        z_offset = z_offset.view(bs, timestep_horizon, *z_offset.shape[1:])
        mu_tot = mu_tot.view(bs, timestep_horizon, *mu_tot.shape[1:])
        z = z.view(bs, timestep_horizon, *z.shape[1:])
        mu_scale = mu_scale.view(bs, timestep_horizon, *mu_scale.shape[1:])
        logvar_scale = logvar_scale.view(bs, timestep_horizon, *logvar_scale.shape[1:])
        z_scale = z_scale.view(bs, timestep_horizon, *z_scale.shape[1:])
        z_features = z_features.view(bs, timestep_horizon, *z_features.shape[1:])
        cropped_objects = cropped_objects.view(-1, *cropped_objects.shape[2:])
        obj_on_a = obj_on_a.view(bs, timestep_horizon, *obj_on_a.shape[1:])
        obj_on_b = obj_on_b.view(bs, timestep_horizon, *obj_on_b.shape[1:])
        mu_obj_on = mu_obj_on.view(bs, timestep_horizon, *mu_obj_on.shape[1:])
        z_obj_on = z_obj_on.view(bs, timestep_horizon, *z_obj_on.shape[1:])
        mu_score = mu_score.view(bs, timestep_horizon, *mu_score.shape[1:])
        logvar_score = logvar_score.view(bs, timestep_horizon, *logvar_score.shape[1:])
        z_score = z_score.view(bs, timestep_horizon, *z_score.shape[1:])
        encode_dict = {
            "mu_anchor": z_base,
            "logvar_anchor": torch.zeros_like(z_base),
            "z_base": z_base,
            "z": z,
            "mu_offset": mu_offset,
            "logvar_offset": logvar_offset,
            "z_offset": z_offset,
            "mu_tot": mu_tot,
            "mu_features": mu_features,
            "logvar_features": logvar_features,
            "z_features": z_features,
            "cropped_objects": cropped_objects.detach(),
            "patch_id_embed": patch_id_embed,
            "obj_on_a": obj_on_a,
            "obj_on_b": obj_on_b,
            "z_obj_on": z_obj_on,
            "mu_obj_on": mu_obj_on,
            "mu_depth": mu_depth,
            "logvar_depth": logvar_depth,
            "z_depth": z_depth,
            "mu_scale": mu_scale,
            "logvar_scale": logvar_scale,
            "z_scale": z_scale,
            "kp_p": kp_p,
            "var_kp": var_kp,
            "z_base_var": z_base_var,
            "mu_score": mu_score,
            "logvar_score": logvar_score,
            "z_score": z_score,
        }
        return encode_dict


class DLPEncoder(nn.Module):
    """Encode frames into foreground particles, background features, and transition contexts."""

    def __init__(
        self,
        cdim=3,
        image_size=128,
        n_kp_per_patch=1,
        patch_size=16,
        n_kp_enc=64,
        learned_feature_dim=16,
        learned_bg_feature_dim=16,
        anchor_s=0.125,
        embed_init_std=0.02,
        projection_dim=128,
        pte_layers=1,
        pte_heads=1,
        obj_ch_mult_prior=(1, 4, 8),
        obj_ch_mult=(1, 4, 8),
        obj_base_ch=32,
        obj_final_cnn_ch=32,
        mlp_hidden_dim=256,
        bg_ch_mult=(1, 1, 1, 4, 8),
        bg_base_ch=32,
        bg_final_cnn_ch=32,
        obj_on_min=0.0001,
        obj_on_max=100,
        init_conv_fg_std=0.02,
        init_conv_bg_std=0.005,
    ):
        super().__init__()
        self.kp_range = (-1, 1)
        self.n_kp_per_patch = n_kp_per_patch
        self.patch_size = patch_size
        self.anchor_s = anchor_s
        self.obj_on_min = obj_on_min
        self.obj_on_max = obj_on_max
        self.register_buffer("scale_anchor", torch.tensor(np.log(anchor_s / (1 - anchor_s + 1e-05))))
        self.particle_enc = ParticleEncoder(
            cdim=cdim,
            image_size=image_size,
            n_kp_per_patch=self.n_kp_per_patch,
            patch_size=self.patch_size,
            learned_feature_dim=learned_feature_dim,
            anchor_s=anchor_s,
            obj_ch_mult_prior=obj_ch_mult_prior,
            obj_ch_mult=obj_ch_mult,
            obj_base_ch=obj_base_ch,
            obj_final_cnn_ch=obj_final_cnn_ch,
            mlp_hidden_dim=mlp_hidden_dim,
            obj_on_min=self.obj_on_min,
            obj_on_max=self.obj_on_max,
            init_conv_fg_std=init_conv_fg_std,
        )
        self.prior_encoder = self.particle_enc.prior_encoder
        self.bg_encoder = BgEncoder(
            cdim=cdim,
            image_size=image_size,
            learned_feature_dim=learned_bg_feature_dim,
            ch_mult=bg_ch_mult,
            base_ch=bg_base_ch,
            final_cnn_ch=bg_final_cnn_ch,
            mlp_hidden_dim=mlp_hidden_dim,
            init_conv_bg_std=init_conv_bg_std,
        )
        patch_centers = (
            self.prior_encoder.get_patch_centers().unsqueeze(0) * (self.kp_range[1] - self.kp_range[0])
            + self.kp_range[0]
        )
        patch_centers = torch.cat([patch_centers, torch.zeros(1, 1, 2)], dim=1)
        self.register_buffer("patch_centers", patch_centers)
        particle_anchors = patch_centers[:, :-1]
        particle_anchors = particle_anchors.unsqueeze(-2).repeat(1, 1, self.n_kp_per_patch, 1).view(1, -1, 2)
        self.particle_inter_enc = ParticleInteractionEncoder(
            n_kp_enc=n_kp_enc,
            dropout=0.0,
            learned_feature_dim=learned_feature_dim,
            learned_bg_feature_dim=learned_bg_feature_dim,
            embed_init_std=embed_init_std,
            projection_dim=projection_dim,
            pte_layers=pte_layers,
            pte_heads=pte_heads,
            hidden_dim=mlp_hidden_dim,
            cdim=cdim,
            image_size=image_size,
            ch_mult=bg_ch_mult,
            base_ch=bg_base_ch,
            final_cnn_ch=bg_final_cnn_ch,
            particle_anchors=particle_anchors,
            init_conv_fg_std=init_conv_fg_std,
        )
        self.ctx_enc = None
        self.init_weights()

    def init_weights(self):
        self.particle_enc.init_weights()
        self.bg_encoder.init_weights()
        self.prior_encoder.init_weights()

    def get_bg_mask_from_particle_glimpses(self, z, z_obj_on, mask_size):
        with torch.no_grad():
            obj_fmap_masks = create_masks_fast(z.detach(), anchor_s=self.anchor_s, feature_dim=mask_size)
            z_gate = torch.where(z_obj_on.detach() > 0.2, 1.0, 0.0)[:, :, None, None, None]
            obj_fmap_masks = obj_fmap_masks.clamp(0, 1) * z_gate
            bg_mask = 1 - obj_fmap_masks.squeeze(2).sum(1, keepdim=True).clamp(0, 1)
        return bg_mask

    def forward(self, frames, actions=None):
        """Propose particles per patch, infer joint attributes, then model their context over time."""
        batch, length = frames.shape[:2]
        posterior = self.particle_enc(frames)
        x = frames.flatten(0, 1)
        z = posterior["z"]
        scale = posterior["z_scale"]
        presence = posterior["obj_on"] = posterior.pop("z_obj_on")
        mask = self.get_bg_mask_from_particle_glimpses(
            z.flatten(0, 1), presence.flatten(0, 1).squeeze(-1), mask_size=x.shape[-1]
        )
        background = self.bg_encoder(x, mask)["z_bg"].view(batch, length, -1)
        interaction = self.particle_inter_enc(
            x,
            posterior["z_base"] + posterior["z_offset"],
            scale,
            presence,
            posterior["z_features"],
            background,
            posterior["z_score"],
        )
        for name in ("features", "bg_features", "depth"):
            for stat in ("mu", "logvar", "z"):
                key = stat + "_" + name
                posterior[key] = interaction[key]
        context = self.ctx_enc(
            posterior["z_base"] + posterior["z_offset"],
            scale,
            presence,
            posterior["z_depth"],
            posterior["z_features"],
            posterior["z_bg_features"],
            posterior["z_score"],
            actions=actions,
        )
        posterior.update(context)
        return posterior


class DLPDecoder(nn.Module):
    """Composite decoded objects by depth and blend the remaining pixels with the background."""

    def __init__(
        self,
        cdim=3,
        image_size=128,
        learned_feature_dim=16,
        learned_bg_feature_dim=16,
        anchor_s=0.125,
        mlp_hidden_dim=256,
        obj_res_from_fc=4,
        obj_ch_mult=(1, 4, 8),
        obj_base_ch=32,
        obj_final_cnn_ch=32,
        bg_res_from_fc=8,
        bg_ch_mult=(1, 1, 1, 4, 8),
        bg_final_cnn_ch=32,
        init_conv_fg_std=0.02,
        init_conv_bg_std=0.005,
    ):
        super().__init__()
        self.feature_map_size = image_size
        self.obj_patch_size = np.round(anchor_s * (image_size - 1)).astype(int)
        self.particle_dec = ObjectDecoderCNN(
            patch_size=(self.obj_patch_size, self.obj_patch_size),
            num_chans=4,
            bottleneck_size=learned_feature_dim,
            res_from_fc=obj_res_from_fc,
            ch_mult=obj_ch_mult,
            base_ch=obj_base_ch,
            final_cnn_ch=obj_final_cnn_ch,
            mlp_hidden_dim=mlp_hidden_dim,
            init_conv_fg_std=init_conv_fg_std,
        )
        self.bg_dec = BgDecoder(
            cdim=cdim,
            image_size=image_size,
            learned_bg_feature_dim=learned_bg_feature_dim,
            bg_res_from_fc=bg_res_from_fc,
            bg_ch_mult=bg_ch_mult,
            bg_final_cnn_ch=bg_final_cnn_ch,
            mlp_hidden_dim=mlp_hidden_dim,
            init_conv_bg_std=init_conv_bg_std,
        )
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if not isinstance(m, nn.Conv2d):
                if isinstance(m, (nn.GroupNorm, nn.LayerNorm)):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.Linear):
                    nn.init.constant_(m.bias, 0)

    def translate_patches(self, kp_batch, patches_batch, scale=None):
        batch_size, n_kp, ch_patch, _, _ = patches_batch.shape
        img_size = self.feature_map_size
        z_scale = torch.sigmoid(scale)
        z_pos = kp_batch.reshape(-1, kp_batch.shape[-1])
        z_scale = z_scale.view(-1, z_scale.shape[-1])
        patches_batch = patches_batch.reshape(-1, *patches_batch.shape[2:])
        out_dims = (batch_size * n_kp, ch_patch, img_size, img_size)
        trans_patches_batch = spatial_transform(patches_batch, z_pos, z_scale, out_dims, inverse=True)
        trans_padded_patches_batch = trans_patches_batch.view(batch_size, n_kp, *trans_patches_batch.shape[1:])
        return trans_padded_patches_batch

    def get_objects_alpha_rgb(self, z_kp, z_features, z_scale=None):
        dec_objects = self.particle_dec(z_features)
        dec_objects = dec_objects.view(-1, z_kp.shape[1], *dec_objects.shape[1:])
        dec_objects_trans = self.translate_patches(z_kp, dec_objects, z_scale)
        a_obj, rgb_obj = torch.split(dec_objects_trans, [1, dec_objects_trans.shape[2] - 1], dim=2)
        return (dec_objects, a_obj, rgb_obj)

    def get_objects_alpha_rgb_with_depth(self, a_obj, rgb_obj, obj_on, z_depth, eps=1e-05):
        a_obj = obj_on[:, :, None, None, None] * a_obj
        rgba_obj = a_obj * rgb_obj
        importance_map = a_obj * torch.sigmoid(-z_depth[:, :, :, None, None])
        importance_map = importance_map / (torch.sum(importance_map, dim=1, keepdim=True) + eps)
        dec_objects_trans = (rgba_obj * importance_map).sum(dim=1)
        alpha_mask = 1.0 - (importance_map * a_obj).sum(dim=1)
        a_obj = importance_map * a_obj
        return (a_obj, alpha_mask, dec_objects_trans)

    def decode_objects(self, z_kp, z_features, obj_on, z_scale=None, z_depth=None):
        dec_objects, a_obj, rgb_obj = self.get_objects_alpha_rgb(z_kp, z_features, z_scale=z_scale)
        alpha_masks, bg_mask, dec_objects_trans = self.get_objects_alpha_rgb_with_depth(
            a_obj, rgb_obj, obj_on=obj_on, z_depth=z_depth
        )
        return (dec_objects, dec_objects_trans, alpha_masks, bg_mask)

    def decode_all(self, z, z_scale, z_features, obj_on, z_depth, z_bg_features, z_ctx=None):
        z = z.view(-1, *z.shape[2:])
        z_scale = z_scale.view(-1, *z_scale.shape[2:])
        obj_on = obj_on.view(-1, *obj_on.shape[2:])
        z_depth = z_depth.view(-1, *z_depth.shape[2:])
        z_features = z_features.view(-1, *z_features.shape[2:])
        z_bg_features = z_bg_features.view(-1, *z_bg_features.shape[2:])
        z_ctx = z_ctx.view(-1, *z_ctx.shape[2:])
        obj_on = obj_on.squeeze(-1)
        object_dec_out = self.decode_objects(z, z_features, obj_on, z_depth=z_depth, z_scale=z_scale)
        _, dec_objects_trans, _, bg_mask = object_dec_out
        bg_rec = self.bg_dec(z_bg_features)
        rec = bg_mask * bg_rec + dec_objects_trans
        decoder_out = {"rec": rec}
        return decoder_out

    def forward(self, z, z_scale, z_features, obj_on_sample, z_depth, z_bg_features, z_ctx=None):
        return self.decode_all(z, z_scale, z_features, obj_on_sample, z_depth, z_bg_features, z_ctx)


class DLPContext(nn.Module):
    """Use causal attention to infer posterior or action-conditioned prior contexts."""

    def __init__(
        self,
        n_kp_enc,
        dropout=0.1,
        learned_feature_dim=16,
        learned_bg_feature_dim=16,
        embed_init_std=0.02,
        projection_dim=128,
        timestep_horizon=10,
        pte_layers=4,
        pte_heads=1,
        context_dim=7,
        hidden_dim=256,
        particle_anchors=None,
        action_dim=0,
    ):
        super().__init__()
        self.n_kp_enc = n_kp_enc
        self.learned_feature_dim = learned_feature_dim
        self.learned_bg_feature_dim = learned_bg_feature_dim
        self.embed_init_std = embed_init_std
        self.projection_dim = projection_dim
        self.timestep_horizon = timestep_horizon + 1
        self.context_dim = context_dim
        self.hidden_dim = hidden_dim
        self.action_dim = action_dim
        self.action_proj = nn.Sequential(nn.Linear(self.action_dim, hidden_dim), RMSNorm(hidden_dim), nn.GELU())
        self.register_buffer("particles_anchor", particle_anchors)
        n_particles = self.n_kp_enc
        n_particles += 1
        self.bg_embeddings = nn.Parameter(self.embed_init_std * torch.randn(1, 1, 1, projection_dim))
        self.particle_embeddings = nn.Parameter(self.embed_init_std * torch.randn(1, 1, 1, projection_dim))
        n_particles += (1 - 1) * (self.n_kp_enc + 1)
        self.pos_p_embeddings = nn.Parameter(self.embed_init_std * torch.randn(1, 1, n_particles, self.hidden_dim))
        proj_out_dim = projection_dim
        self.basic_particle_proj = ParticleAttributesProjection(
            in_features_dim=self.learned_feature_dim,
            hidden_dim=self.hidden_dim,
            output_dim=proj_out_dim,
            bg_features_dim=self.learned_bg_feature_dim,
            depth=True,
            particle_score=False,
        )
        block_size = self.timestep_horizon
        self.pte = ParticleSpatioTemporalTransformer(
            n_embed=self.projection_dim,
            n_head=pte_heads,
            n_layer=pte_layers,
            block_size=block_size,
            output_dim=self.projection_dim,
            attn_pdrop=dropout,
            resid_pdrop=dropout,
            hidden_dim_multiplier=4,
            particles_first=False,
            init_std=embed_init_std,
        )
        self.posterior_decoder = ParticleContextDecoder(
            n_particles=self.n_kp_enc, input_dim=projection_dim, context_dim=self.context_dim
        )
        self.prior_decoder = ParticleContextDecoder(
            n_particles=self.n_kp_enc, input_dim=projection_dim, context_dim=self.context_dim
        )

    def forward(
        self,
        z,
        z_scale,
        z_obj_on,
        z_depth,
        z_features,
        z_bg_features=None,
        z_score=None,
        deterministic=False,
        encode_posterior=True,
        actions=None,
    ):
        bs, timestep_horizon = (z.shape[0], z.shape[1])
        z_v = z
        z_scale_v = z_scale
        z_obj_on_v = z_obj_on
        z_depth_v = z_depth
        z_features_v = z_features
        z_bg_features_v = z_bg_features
        z_score_v = z_score.detach()
        z_orig_v = self.particles_anchor.unsqueeze(0).repeat(z_v.shape[0], z_v.shape[1], 1, 1)
        particle_projection = self.basic_particle_proj(
            z=z_v,
            z_scale=z_scale_v,
            z_obj_on=z_obj_on_v,
            z_depth=z_depth_v,
            z_features=z_features_v,
            z_bg_features=z_bg_features_v,
            z_score=z_score_v,
            z_orig=z_orig_v,
        )
        p_embeddings = self.particle_embeddings.repeat(bs, timestep_horizon, self.n_kp_enc, 1)
        bg_embeddings = self.bg_embeddings.repeat(bs, timestep_horizon, 1, 1)
        p_embeddings = torch.cat([p_embeddings, bg_embeddings], dim=2)
        particle_projection = particle_projection + p_embeddings
        c = c_a = None
        if actions is not None:
            c_a = self.action_proj(actions)
            n_particles = particle_projection.shape[2]
            c_a = c_a.unsqueeze(2).repeat(1, 1, n_particles, 1)
            c = c_a
        c_pe = self.pos_p_embeddings[:, :, : particle_projection.shape[2]].repeat(
            particle_projection.shape[0], particle_projection.shape[1], 1, 1
        )
        if c is not None:
            c = c + c_pe
        else:
            c = c_pe
        particles_out = self.pte(particle_projection, c=c)
        if encode_posterior:
            particle_decoder_out = self.posterior_decoder(particles_out, deterministic=deterministic)
            mu_context = particle_decoder_out["mu_context"]
            logvar_context = particle_decoder_out["logvar_context"]
            z_context = particle_decoder_out["z_context"]
        else:
            mu_context = logvar_context = z_context = None
        prior_decoder_out = self.prior_decoder(particles_out, deterministic=deterministic)
        mu_context_dyn = prior_decoder_out["mu_context"]
        logvar_context_dyn = prior_decoder_out["logvar_context"]
        z_context_dyn = prior_decoder_out["z_context"]
        encode_dict = {
            "mu_context": mu_context,
            "logvar_context": logvar_context,
            "z_context": z_context,
            "mu_context_dyn": mu_context_dyn,
            "logvar_context_dyn": logvar_context_dyn,
            "z_context_dyn": z_context_dyn,
        }
        return encode_dict


class DLPDynamics(nn.Module):
    """Predict distributions over particle attributes at the next timestep."""

    def __init__(
        self,
        features_dim,
        bg_features_dim,
        hidden_dim,
        projection_dim,
        n_head=8,
        n_layer=6,
        block_size=10,
        dropout=0.1,
        max_delta=1.0,
        context_dim=7,
        n_fg_particles=64,
        init_std=0.02,
        context_decoder=None,
        particle_anchors=None,
        scale_init=0.125,
        obj_on_min=0.0001,
        obj_on_max=100,
    ):
        super().__init__()
        self.projection_dim = projection_dim
        self.n_fg_particles = n_fg_particles
        self.context_dim = context_dim
        self.init_std = init_std
        self.obj_on_min = obj_on_min
        self.obj_on_max = obj_on_max
        self.register_buffer("scale_anchor", torch.tensor(0.0))
        self.register_buffer("particles_anchor", particle_anchors)
        self.particle_projection = ParticleFeatureProjection(
            features_dim, bg_features_dim, hidden_dim, self.projection_dim, init_std=self.init_std
        )
        self.context_proj = nn.Linear(self.context_dim, hidden_dim)
        self.cond_activation = nn.GELU()
        n_particles = 1 * (self.n_fg_particles + 1)
        self.pos_p_embeddings = nn.Parameter(self.init_std * torch.randn(1, n_particles, 1, hidden_dim))
        self.particle_transformer = ParticleSpatioTemporalTransformer(
            self.projection_dim,
            n_head,
            n_layer,
            block_size,
            self.projection_dim,
            attn_pdrop=dropout,
            resid_pdrop=dropout,
            hidden_dim_multiplier=4,
            init_std=self.init_std,
        )
        self.particle_decoder = ParticleFeatureDecoderDyn(
            self.projection_dim, features_dim, bg_features_dim, hidden_dim, max_delta=max_delta, scale_init=scale_init
        )
        self.context_decoder = context_decoder

    def init_weights(self):
        self.particle_decoder.init_weights()

    def forward(self, state, context, last_only=False):
        """Predict attribute distributions for the next frame of each particle history."""
        batch, steps = context.shape[:2]
        z, scale, presence, depth, features, background = [value.flatten(0, 1) for value in state[:6]]
        anchors = self.particles_anchor.repeat(batch * steps, 1, 1)
        tokens = self.particle_projection(z, scale, presence, depth, features, background, anchors)
        tokens = tokens.unflatten(0, (batch, steps)).permute(0, 2, 1, 3)
        condition = self.context_proj(context.flatten(0, 1)).unflatten(0, (batch, steps)).permute(0, 2, 1, 3)
        condition = self.cond_activation(condition) + self.pos_p_embeddings.repeat(batch, 1, steps, 1)
        states = self.particle_transformer(tokens, condition)
        if last_only:
            states = states[:, :, -1]
            steps = 1
        else:
            states = states.permute(0, 2, 1, 3).flatten(0, 1)
        decoded = self.particle_decoder(states)
        alpha_gate = decoded["lobj_on_a"].sigmoid()
        beta_gate = 1 - (decoded["lobj_on_b"] * 0 + decoded["lobj_on_a"]).sigmoid()
        alpha = ((1 - alpha_gate) * self.obj_on_min + alpha_gate * self.obj_on_max).exp()
        beta = ((1 - beta_gate) * self.obj_on_min + beta_gate * self.obj_on_max).exp()
        keys = (
            "mu_depth",
            "logvar_depth",
            "logvar_scale",
            "mu_features",
            "logvar_features",
            "mu_bg_features",
            "logvar_bg_features",
        )
        prior = {key: decoded[key] for key in keys}
        prior.update(
            mu=self.particles_anchor + decoded["mu_offset"],
            logvar=decoded["logvar_offset"],
            mu_scale=decoded["mu_scale"] + self.scale_anchor,
            obj_on_a=alpha,
            obj_on_b=beta,
        )
        return {key: value.unflatten(0, (batch, steps)) for key, value in prior.items()}

    def sample(self, state, actions):
        """Roll the context prior and the particle dynamics forward using their means."""
        contexts, forecast = ([], [])
        for step in range(actions.shape[1] - 1):
            z, scale, presence, depth, features, background, score = state
            context = self.context_decoder(
                z,
                scale,
                presence,
                depth,
                features,
                background,
                z_score=score,
                deterministic=True,
                encode_posterior=False,
                actions=actions[:, : step + 1],
            )["z_context_dyn"][:, -1:]
            contexts.append(context)
            prior = self(state, torch.cat(contexts, 1), last_only=True)
            forecast.append(prior)
            successor = (
                prior["mu"],
                prior["mu_scale"],
                Beta(prior["obj_on_a"], prior["obj_on_b"]).mean,
                prior["mu_depth"],
                prior["mu_features"],
                prior["mu_bg_features"],
                prior["logvar"].sum(-1, keepdim=True),
            )
            state = [torch.cat((old, new), 1) for old, new in zip(state, successor)]
        return {key: torch.cat([prediction[key] for prediction in forecast], 1) for key in forecast[0]}
