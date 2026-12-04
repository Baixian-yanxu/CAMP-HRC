#!/usr/bin/env python3
"""Numerics-only HRC audit: enforce algebraic identities without changing HRC coefficients."""
import torch

def exact_identity_safe_full(raw, prior, relations, buffers, role_score, original_normalize):
    """
    Original stage-2 formula for all *nonconstant* cells, unchanged.

    Mathematical identities:
      * inactive relation: HRC_FULL == RAW;
      * when role delta is constant within a 16-cell:
        normalized (exp(delta) * p) / exp(delta) == p, hence FULL == PRIOR.

    These bypass parallel floating-point reductions that can split A*Net's
    large exact-score ties by ~1e-15.
    """
    if raw.ndim != 2 or prior.shape != raw.shape:
        raise RuntimeError("NUMERIC_AUDIT_INVALID_SCORE_SHAPE")
    if raw.dtype != torch.float32 or prior.dtype != torch.float32:
        raise RuntimeError("NUMERIC_AUDIT_REQUIRES_FLOAT32_ASTARNET")
    if relations.ndim != 1 or relations.shape[0] != raw.shape[0]:
        raise RuntimeError("NUMERIC_AUDIT_RELATION_SHAPE_MISMATCH")

    active = buffers["active"][relations]
    cells = buffers["cell16"][relations]
    u = role_score[relations].to(torch.float64)
    if not bool(torch.isfinite(u).all()):
        raise RuntimeError("NUMERIC_AUDIT_NONFINITE_ROLE")

    old_full = original_normalize(prior, relations, buffers, role_score)
    if old_full.dtype != torch.float64:
        raise RuntimeError("NUMERIC_AUDIT_ORIGINAL_FULL_DTYPE_CHANGED")

    # Min/max (rather than floating-point sums) make uniformity classification
    # independent of reduction order; min/max give exact equality for identical u.
    B = raw.shape[0]
    cell_min = torch.full((B, 16), float("inf"), dtype=torch.float64,
                          device=raw.device)
    cell_max = torch.full((B, 16), float("-inf"), dtype=torch.float64,
                          device=raw.device)
    cell_min.scatter_reduce_(1, cells, u, reduce="amin", include_self=True)
    cell_max.scatter_reduce_(1, cells, u, reduce="amax", include_self=True)
    uniform = (cell_min == cell_max).gather(1, cells)

    # For nonuniform cells, keep the *original* HRC result byte-identical.
    safe = torch.where(uniform, prior.to(torch.float64), old_full)
    # Inactive HRC must be an exact identity, irrespective of CUDA scatter order.
    safe = torch.where(active[:, None], safe, raw.to(torch.float64))

    if not bool(torch.isfinite(safe).all()):
        raise RuntimeError("NUMERIC_AUDIT_SAFE_FULL_NONFINITE")
    if bool((~active).any()):
        if not torch.equal(safe[~active], raw[~active].to(torch.float64)):
            raise RuntimeError("INACTIVE_SCORE_IDENTITY_FAILED")
    if bool((uniform & active[:, None]).any()):
        mask = uniform & active[:, None]
        if not torch.equal(safe[mask], prior.to(torch.float64)[mask]):
            raise RuntimeError("UNIFORM_CELL_SCORE_IDENTITY_FAILED")
    changed = (~uniform) & active[:, None]
    if bool(changed.any()):
        if not torch.equal(safe[changed], old_full[changed]):
            raise RuntimeError("NONUNIFORM_HRC_FORMULA_CHANGED")

    return safe, old_full, {
        "inactive_rows": int((~active).sum().item()),
        "uniform_cell_candidates": int((uniform & active[:, None]).sum().item()),
        "nonuniform_cell_candidates": int(changed.sum().item()),
        "raw_dtype": str(raw.dtype),
        "full_dtype": str(safe.dtype),
    }
