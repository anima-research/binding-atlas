"""Multiple-testing correction and permutation-control diagnostics for Binding Atlas.

Pure standard-library helpers for:
- Benjamini-Hochberg step-up FDR adjustment (`bh_adjust`)
- Holm-Bonferroni step-down FWER adjustment (`holm_adjust`)
- Exact Phipson-Smyth permutation p-value and seed-count power diagnostics for
  random-set ablation controls (`permutation_pvalue`)
- Optional grid-wide cell adjustment and badge summaries (`annotate_grid_cells`)
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence


def _validate_pvalues(p_values: Sequence[float]) -> list[float]:
    out: list[float] = []
    for i, raw in enumerate(p_values):
        val = float(raw)
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            raise ValueError(f"p_values[{i}] must be a finite probability in [0, 1], got {raw!r}")
        out.append(val)
    return out


def bh_adjust(p_values: Sequence[float]) -> list[float]:
    """Return Benjamini-Hochberg (1995) step-up FDR-adjusted q-values in input order."""
    ps = _validate_pvalues(p_values)
    m = len(ps)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: ps[i])
    adjusted = [0.0] * m
    running_min = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_idx = order[rank_idx]
        rank = rank_idx + 1
        q = min(1.0, ps[orig_idx] * m / rank)
        if q < running_min:
            running_min = q
        adjusted[orig_idx] = running_min
    return adjusted


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Return Holm-Bonferroni (1979) step-down FWER-adjusted p-values in input order."""
    ps = _validate_pvalues(p_values)
    m = len(ps)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: ps[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank_idx, orig_idx in enumerate(order):
        val = min(1.0, ps[orig_idx] * (m - rank_idx))
        if val > running_max:
            running_max = val
        adjusted[orig_idx] = running_max
    # Ensure tied raw p-values share the same adjusted value (maximum across the tie group).
    i = 0
    while i < m:
        j = i + 1
        while j < m and ps[order[j]] == ps[order[i]]:
            j += 1
        if j - i > 1:
            tied = adjusted[order[j - 1]]
            for k in range(i, j):
                adjusted[order[k]] = tied
        i = j
    return adjusted


def two_sided_z_pvalue(score: float, se: float) -> float:
    """Two-sided normal-approximation p-value testing score == 0."""
    s = float(score)
    err = float(se)
    if not (math.isfinite(s) and math.isfinite(err)):
        raise ValueError(f"score and se must be finite, got score={score!r}, se={se!r}")
    if err <= 0.0:
        return 1.0 if s == 0.0 else 0.0
    z = abs(s) / err
    return min(1.0, max(0.0, math.erfc(z / math.sqrt(2.0))))


def min_controls_for_alpha(alpha: float = 0.05) -> int:
    """Minimum number of random permutation controls required so 1 / (B + 1) <= alpha."""
    if not math.isfinite(alpha) or alpha <= 0.0 or alpha >= 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    return max(1, math.ceil(1.0 / alpha) - 1)


def permutation_pvalue(
    observed: float,
    controls: Sequence[float],
    *,
    alternative: str = "two-sided",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Exact Phipson-Smyth permutation p-value and seed-count power diagnostic.

    Computes ``p = (1 + n_extreme) / (1 + B)`` where ``B = len(controls)``.
    Reports ``min_p = 1 / (B + 1)`` and whether ``B`` is large enough to reach
    significance at ``alpha`` (for example, 3 random seeds give ``min_p = 0.25``
    and cannot reject at ``alpha = 0.05`` regardless of effect size).
    """
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError(f"alternative must be 'two-sided', 'less', or 'greater', got {alternative!r}")
    obs = float(observed)
    if not math.isfinite(obs):
        raise ValueError(f"observed must be finite, got {observed!r}")
    ctrls = [float(c) for c in controls]
    if any(not math.isfinite(c) for c in ctrls):
        raise ValueError("controls must contain only finite numbers")
    b = len(ctrls)
    if b == 0:
        raise ValueError("controls must contain at least one random control value")
    if alternative == "two-sided":
        extreme = sum(1 for c in ctrls if abs(c) >= abs(obs))
    elif alternative == "less":
        extreme = sum(1 for c in ctrls if c <= obs)
    else:
        extreme = sum(1 for c in ctrls if c >= obs)
    p = (1 + extreme) / (1 + b)
    min_p = 1.0 / (1 + b)
    needed = min_controls_for_alpha(alpha)
    return {
        "p": round(p, 6),
        "min_p": round(min_p, 6),
        "n_controls": b,
        "n_extreme": extreme,
        "alpha": alpha,
        "min_controls": needed,
        "can_reject": min_p <= alpha,
    }


def annotate_grid_cells(
    cells: Mapping[str, Mapping[str, Any]],
    *,
    alpha: float = 0.05,
    in_place: bool = False,
) -> dict[str, Any]:
    """Compute BH-FDR and Holm-Bonferroni adjusted p-values across an atlas cell map.

    Cells with numeric ``score`` and positive ``se`` are included in the testing
    family. Returns a summary dict with per-cell diagnostics and badge survival counts;
    when ``in_place=True``, also attaches ``p_raw``, ``q_bh``, ``p_holm``, ``state_bh``,
    and ``state_holm`` fields to each tested cell dict.
    """
    if not math.isfinite(alpha) or alpha <= 0.0 or alpha >= 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    keys: list[str] = []
    p_raw: list[float] = []
    for key, cell in cells.items():
        score = cell.get("score")
        se = cell.get("se")
        if isinstance(score, (int, float)) and isinstance(se, (int, float)) and se > 0:
            keys.append(key)
            p_raw.append(two_sided_z_pvalue(score, se))

    q_bh = bh_adjust(p_raw)
    p_holm = holm_adjust(p_raw)

    per_cell: dict[str, dict[str, Any]] = {}
    raw_above = raw_below = bh_above = bh_below = holm_above = holm_below = 0
    for key, pr, qb, ph in zip(keys, p_raw, q_bh, p_holm):
        cell = cells[key]
        score = float(cell["score"])
        direction = "above" if score > 0 else "below" if score < 0 else "at"
        st_raw = cell.get("state") or (direction if pr <= alpha else "at")
        st_bh = direction if qb <= alpha else "at"
        st_holm = direction if ph <= alpha else "at"
        if st_raw == "above":
            raw_above += 1
        elif st_raw == "below":
            raw_below += 1
        if st_bh == "above":
            bh_above += 1
        elif st_bh == "below":
            bh_below += 1
        if st_holm == "above":
            holm_above += 1
        elif st_holm == "below":
            holm_below += 1
        diag = {
            "p_raw": round(pr, 6),
            "q_bh": round(qb, 6),
            "p_holm": round(ph, 6),
            "state_bh": st_bh,
            "state_holm": st_holm,
        }
        per_cell[key] = diag
        if in_place and isinstance(cell, dict):
            cell.update(diag)

    return {
        "alpha": alpha,
        "n_tested": len(keys),
        "badges": {
            "raw_above": raw_above,
            "raw_below": raw_below,
            "bh_above": bh_above,
            "bh_below": bh_below,
            "holm_above": holm_above,
            "holm_below": holm_below,
        },
        "cells": per_cell,
    }
