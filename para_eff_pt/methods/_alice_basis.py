from __future__ import annotations

import math

import torch
from torch import Tensor


def alice_compensation(
    g: Tensor,
    u: Tensor,
    p_prev: Tensor | None,
    phi_prev: float,
    gamma: float,
    beta: float,
    eps: float,
) -> tuple[Tensor, Tensor, float]:
    m, r = u.shape
    n = g.shape[1]
    device, dtype = g.device, g.dtype
    if p_prev is None:
        p_prev = torch.zeros(n, device=device, dtype=dtype)
    col_g2 = g.pow(2).sum(dim=0)
    ug = u.t().mm(g)
    col_ug2 = ug.pow(2).sum(dim=0)
    p = beta * p_prev + (1.0 - beta) * (col_g2 - col_ug2)
    p = p.clamp_min(eps)
    residual = g - u.mm(ug)
    scale = math.sqrt(max(m - r, 0))
    inv_sqrt_p = p.rsqrt()
    c = scale * residual * inv_sqrt_p.unsqueeze(0)
    c_norm = float(c.norm().item())
    if phi_prev > 0 and c_norm > 0:
        eta = gamma / max(c_norm / phi_prev, gamma)
    else:
        eta = 1.0
    c = c * eta
    phi_new = float(c.norm().item())
    return c, p, phi_new


def alice_switch_from_gradient(
    g, r, l, u_prev, q_tilde, beta3, eps, *, on_initialize=None
):
    dtype = g.dtype
    m, n = g.shape
    if r > min(m, n):
        raise ValueError("Alice rank exceeds gradient dimensions")
    gf = g.float() if dtype in (torch.bfloat16, torch.float16) else g
    if u_prev is None or float(u_prev.abs().sum()) < eps:
        if on_initialize is not None:
            on_initialize()
        u, _, _ = torch.linalg.svd(gf, full_matrices=False)
        return u[:, :r].to(dtype)
    uf = u_prev.to(gf.dtype)
    qt = q_tilde.to(gf.dtype)

    def action(x):
        return beta3 * uf @ (qt @ (uf.T @ x)) + (1 - beta3) * gf @ (gf.T @ x)

    uprime, _ = torch.linalg.qr(action(uf), mode="reduced")
    rayleigh = uprime.T @ action(uprime)
    _, rot = torch.linalg.eigh((rayleigh + rayleigh.T) * 0.5)
    uprime = uprime @ rot.flip(dims=(1,))
    if l >= r or l <= 0:
        return uprime.to(dtype)
    if r - l > m - r:
        raise ValueError("Alice complement has insufficient dimension")
    reflectors, tau = torch.geqrf(uprime)
    indices = torch.randperm(m - r, device=g.device)[: r - l] + r
    coordinates = torch.zeros(m, r - l, device=g.device, dtype=gf.dtype)
    coordinates[indices, torch.arange(r - l, device=g.device)] = 1
    complement = torch.ormqr(reflectors, tau, coordinates, left=True, transpose=False)
    return torch.cat((uprime[:, :l], complement), dim=1).to(dtype)
