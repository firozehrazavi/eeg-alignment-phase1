"""Deterministic concept-level retrieval metrics and paired statistics.

Ranks are computed against a gallery sorted by string identity, then ties are
broken by that order (stable sort), so results are independent of row order.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def ranks(scores, query_ids, gallery_ids):
    """1-based rank of each query's unique gallery identity."""
    if scores.ndim != 2 or tuple(scores.shape) != (len(query_ids), len(gallery_ids)):
        raise ValueError("Score/identity shape mismatch")
    if len(set(gallery_ids)) != len(gallery_ids):
        raise ValueError("Gallery identities must be unique")
    if not query_ids or not set(query_ids) <= set(gallery_ids):
        raise ValueError("Every query needs its identity in the gallery")
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite scores")
    order = sorted(range(len(gallery_ids)), key=lambda j: str(gallery_ids[j]))
    position = {gallery_ids[j]: k for k, j in enumerate(order)}
    ordered = scores[:, order].double()
    truth = torch.tensor([position[q] for q in query_ids], device=scores.device)
    target = ordered.gather(1, truth[:, None])
    columns = torch.arange(len(order), device=scores.device)[None, :]
    above = (ordered > target) | ((ordered == target) & (columns < truth[:, None]))
    return above.sum(1).cpu().long() + 1


def summarize(rank_values, prefix=""):
    r = torch.as_tensor(rank_values, dtype=torch.float64)
    return {
        prefix + "top1": 100.0 * (r <= 1).double().mean().item(),
        prefix + "top5": 100.0 * (r <= 5).double().mean().item(),
        prefix + "top10": 100.0 * (r <= 10).double().mean().item(),
        prefix + "mrr": (1.0 / r).mean().item(),
        prefix + "median_rank": float(r.median().item()),
        prefix + "queries": int(len(r)),
    }


def retrieval(scores, query_ids, gallery_ids, prefix=""):
    r = ranks(scores, query_ids, gallery_ids)
    return summarize(r, prefix), r


def paired_bootstrap(a, b, iterations=10000, seed=0):
    """Mean(a-b) with a percentile CI over resampled queries."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) < 2:
        raise ValueError("Paired samples must be equal-length vectors")
    rng = np.random.default_rng(seed)
    diff = a - b
    samples = rng.integers(0, len(diff), size=(iterations, len(diff)))
    means = diff[samples].mean(1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"mean_difference": float(diff.mean()), "ci95_low": float(low),
            "ci95_high": float(high), "iterations": int(iterations), "n": int(len(diff))}


def wilcoxon_signed_rank(a, b):
    """Two-sided exact/normal Wilcoxon on paired subject-level values."""
    from scipy.stats import wilcoxon
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or len(a) < 2:
        raise ValueError("Need paired subject-level values")
    diff = a - b
    if not np.any(diff):
        return {"statistic": 0.0, "p_value": 1.0, "n": int(len(a))}
    result = wilcoxon(a, b)
    return {"statistic": float(result.statistic), "p_value": float(result.pvalue), "n": int(len(a))}


@torch.no_grad()
def fit_ortho(source, target, weights=None, rho=0.1):
    """Notebook-09 regularized orthogonal Procrustes, unchanged."""
    w = (torch.ones(len(source), device=source.device) if weights is None
         else len(source) * weights / weights.sum())
    wn = w / w.sum()
    mu_x = (wn[:, None] * source).sum(0)
    mu_y = (wn[:, None] * target).sum(0)
    cross = ((source - mu_x) * w[:, None]).T @ (target - mu_y)
    regularized = cross + rho * torch.linalg.matrix_norm(cross, ord=2) * torch.eye(
        cross.shape[0], device=cross.device, dtype=cross.dtype)
    u, _, vh = torch.linalg.svd(regularized.double())
    rotation = (u @ vh).to(source.dtype)
    return lambda z: F.normalize((z - mu_x) @ rotation + mu_y, dim=-1)


@torch.no_grad()
def shrink_map(source, target, k, k0=100, rho=0.1):
    """Notebook-09 SHRINK: k-adaptive identity pull; identity at k=0."""
    if k == 0:
        return lambda z: z
    mapping = fit_ortho(source, target, rho=rho * (1 + k0 / k))
    alpha = k / (k + k0)
    return lambda z: F.normalize((1 - alpha) * z + alpha * mapping(z), dim=-1)


@torch.no_grad()
def shrunk_stats(calibration, mu_source, sd_source, n0=50):
    """Notebook-09 target statistics shrunk towards source-subject moments."""
    k = len(calibration)
    if k == 0:
        return mu_source, sd_source
    mu_k = calibration.mean(0)
    var_k = calibration.var(0, unbiased=False) if k > 1 else torch.zeros_like(mu_k)
    mu = (k * mu_k + n0 * mu_source) / (k + n0)
    var = (k * (var_k + (mu_k - mu) ** 2)
           + n0 * (sd_source ** 2 + (mu_source - mu) ** 2)) / (k + n0)
    return mu, var.sqrt()


@torch.no_grad()
def moment_match(values, mu, sd, reference):
    """Notebook-09 mm_stats: standardize, then match reference moments."""
    return F.normalize((values - mu) / (sd + 1e-6) * reference.std(0) + reference.mean(0), dim=-1)


def bootstrap_draw(rows, k, seed):
    if k < 0 or k > len(rows):
        raise ValueError("Calibration count outside the available rows")
    rng = np.random.default_rng(seed)
    return sorted(int(x) for x in rng.choice(np.asarray(rows), size=k, replace=False))


def finite_ci(values):
    values = [float(v) for v in values]
    if not values or not all(math.isfinite(v) for v in values):
        raise ValueError("Need finite values")
    mean = float(np.mean(values))
    if len(values) < 2:
        return {"mean": mean, "sd": None, "n": 1}
    return {"mean": mean, "sd": float(np.std(values, ddof=1)), "n": len(values)}
