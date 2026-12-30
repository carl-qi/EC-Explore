import torch
from torch.nn import functional as F


def reparameterize(mu, logvar):
    return mu + torch.randn_like(mu) * (0.5 * logvar).exp()


def modulate(x, scale, shift):
    return (scale + 1) * x + shift


def _sample(image, scale, offset, size, mode, padding_mode):
    affine = torch.cat((torch.diag_embed(scale), offset.unsqueeze(-1)), dim=-1).float()
    grid = F.affine_grid(affine, size, align_corners=False)
    return F.grid_sample(image, grid, mode=mode, padding_mode=padding_mode, align_corners=False)


def spatial_transform(image, z_pos, z_scale, out_dims, inverse=False, padding_mode="zeros"):
    """Sample a particle crop, or place a crop back into the image with its inverse map."""
    # Particle coordinates are (row, column). PyTorch grids take (x, y).
    scale, offset = z_scale.flip(-1), z_pos.flip(-1)
    if inverse:
        denominator = scale + 1e-9
        scale, offset = denominator.reciprocal(), -offset / denominator
    return _sample(image, scale, offset, out_dims, "bilinear", padding_mode)


def create_masks_fast(center, anchor_s, feature_dim):
    batch, particles = center.shape[:2]
    side = round(anchor_s * (feature_dim - 1))
    square = torch.ones(batch * particles, 1, side, side, device=center.device)
    margin = (feature_dim - side) // 2
    square = F.pad(square, (margin,) * 4)
    offset = -center.reshape(-1, 2).flip(-1)
    masks = _sample(square, torch.ones_like(offset), offset, square.shape, "nearest", "zeros")
    return masks.reshape(batch, particles, *square.shape[1:])
