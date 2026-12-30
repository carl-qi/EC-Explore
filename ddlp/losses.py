import torch
from torch import nn
from torch.nn import functional as F


def calc_reconstruction_loss(x, recon_x):
    return F.mse_loss(recon_x.flatten(1), x.flatten(1), reduction="none").sum(1)


def calc_kl(logvar, mu, mu_o=0.0, logvar_o=0.0):
    mu_o = torch.as_tensor(mu_o, device=mu.device)
    logvar_o = torch.as_tensor(logvar_o, device=mu.device)
    distance = (mu - mu_o).square() * (-logvar_o).exp()
    return -0.5 * (1 + logvar - logvar_o - (logvar - logvar_o).exp() - distance).sum(-1)


def _log_beta(a, b):
    return torch.lgamma(a + 1e-5) + torch.lgamma(b + 1e-5) - torch.lgamma(a + b + 1e-5)


def calc_kl_beta_dist(alpha_post, beta_post, alpha_prior, beta_prior):
    kl = _log_beta(alpha_prior, beta_prior) - _log_beta(alpha_post, beta_post)
    kl = kl + (alpha_post - alpha_prior) * torch.digamma(alpha_post + 1e-5)
    kl = kl + (beta_post - beta_prior) * torch.digamma(beta_post + 1e-5)
    delta = alpha_prior - alpha_post + beta_prior - beta_post
    kl = kl + delta * torch.digamma(alpha_post + beta_post + 1e-5)
    return kl.squeeze(-1)


class ChamferLossKL(nn.Module):
    """Sum nearest-neighbor Gaussian KL distances in both particle sets."""

    def forward(self, mu_preds, logvar_preds, mu_gts, logvar_gts):
        pred_lv = logvar_preds.unsqueeze(2)
        gt_lv = logvar_gts.unsqueeze(1)
        gt_var = gt_lv.exp()
        delta = mu_preds.unsqueeze(2) - mu_gts.unsqueeze(1)
        pairwise = -0.5 * (1 + pred_lv - gt_lv - pred_lv.exp() / gt_var - delta.square() / gt_var).sum(-1)
        return pairwise.min(1).values.sum(1) + pairwise.min(2).values.sum(1)
