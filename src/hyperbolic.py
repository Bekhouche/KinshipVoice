"""
Poincare-ball operations: Mobius addition, exponential map at the origin,
geodesic distance and the entailment-cone energy used to score parent-child pairs.

Usage:
    python src/hyperbolic.py
"""
import torch

EPS = 1e-6


def clamp_norm(x, max_norm=1.0 - 1e-3):
    """Project points back inside the open Poincare ball."""
    norm = x.norm(dim=-1, keepdim=True).clamp_min(EPS)
    factor = torch.where(norm > max_norm, max_norm / norm, torch.ones_like(norm))
    return x * factor


def expmap0(v, c=1.0):
    """Exponential map at the origin: R^n -> Poincare ball of curvature -c."""
    sqrt_c = c ** 0.5
    v_norm = v.norm(dim=-1, keepdim=True).clamp_min(EPS)
    coef = torch.tanh(sqrt_c * v_norm) / (sqrt_c * v_norm)
    return clamp_norm(coef * v)


def mobius_add(x, y, c=1.0):
    """Mobius addition x (+) y in the Poincare ball of curvature -c."""
    x2 = (x * x).sum(dim=-1, keepdim=True)
    y2 = (y * y).sum(dim=-1, keepdim=True)
    xy = (x * y).sum(dim=-1, keepdim=True)
    num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
    denom = (1 + 2 * c * xy + c * c * x2 * y2).clamp_min(EPS)
    return clamp_norm(num / denom)


def poincare_distance(x, y, c=1.0):
    """Symmetric geodesic distance between x and y in the Poincare ball."""
    sqrt_c = c ** 0.5
    diff = mobius_add(-x, y, c=c)
    diff_norm = diff.norm(dim=-1).clamp(max=1 - EPS)
    return (2 / sqrt_c) * torch.atanh((sqrt_c * diff_norm).clamp(max=1 - EPS))


def half_aperture(x, K=0.1, c=1.0):
    """Half-aperture angle psi(x) of the entailment cone rooted at x.
    Shrinks as ||x|| -> 1 (boundary / more specific concepts), widens as
    ||x|| -> 0 (origin / most general concept) -- Ganea et al. Eq. 3.
    """
    sqrt_c = c ** 0.5
    r = (sqrt_c * x.norm(dim=-1)).clamp(min=EPS, max=1 - EPS)
    val = (K * (1 - r * r) / r).clamp(min=-1 + EPS, max=1 - EPS)
    return torch.asin(val)


def cone_angle_at_x(x, y, c=1.0, eps=EPS):
    """Angle, measured at vertex x, between the geodesic (x -> y) and the
    geodesic (x -> origin) -- Ganea et al. Eq. 4 (Euclidean parametrization).
    """
    x2 = (x * x).sum(dim=-1)
    y2 = (y * y).sum(dim=-1)
    xy = (x * y).sum(dim=-1)
    x_norm = x.norm(dim=-1).clamp_min(eps)
    e_dist = (x - y).norm(dim=-1).clamp_min(eps)
    numer = xy * (1 + c * x2) - c * x2 * (1 + c * y2)
    denom = (x_norm * e_dist * torch.sqrt((1 + c * c * x2 * y2 - 2 * c * xy).clamp_min(eps)))
    cos_angle = (numer / denom.clamp_min(eps)).clamp(min=-1 + eps, max=1 - eps)
    return torch.acos(cos_angle)


def entailment_energy(parent, child, K=0.1, c=1.0):
    """E(parent, child) = max(0, angle_at_parent(parent, child) - psi(parent)).
    Zero (or near-zero) energy means `child` falls inside `parent`'s
    entailment cone -- i.e. the directional parent -> child relation holds.
    Not symmetric: entailment_energy(a, b) != entailment_energy(b, a).
    """
    angle = cone_angle_at_x(parent, child, c=c)
    psi = half_aperture(parent, K=K, c=c)
    return torch.clamp(angle - psi, min=0.0)
