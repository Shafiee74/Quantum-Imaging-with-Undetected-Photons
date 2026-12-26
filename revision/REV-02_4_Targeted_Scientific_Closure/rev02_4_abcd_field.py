"""ABCD / field-level helpers for REV-02.4."""
from __future__ import annotations

import numpy as np

F_MM = 150.0


def P(L: float) -> np.ndarray:
    return np.array([[1.0, L], [0.0, 1.0]], dtype=np.float64)


def L(f: float) -> np.ndarray:
    return np.array([[1.0, 0.0], [-1.0 / f, 1.0]], dtype=np.float64)


def M_rt(delta_mm: float) -> np.ndarray:
    a = F_MM + delta_mm
    b = F_MM - delta_mm
    return P(a) @ L(F_MM) @ P(2 * b) @ L(F_MM) @ P(a)


def parity_matrix() -> np.ndarray:
    """Nominal reflection parity on ray height (unfolded model)."""
    return np.array([[-1.0, 0.0], [0.0, 1.0]], dtype=np.float64)


def M_rt_relative(delta_mm: float) -> np.ndarray:
    """Round-trip relative to aligned (delta=0) reference."""
    if abs(delta_mm) < 1e-12:
        return np.eye(2)
    return M_rt(delta_mm) @ np.linalg.inv(M_rt(0.0))


def symbolic_expected(delta_mm: float) -> np.ndarray:
    d = delta_mm
    f = F_MM
    A = -1.0 - 2 * d * d / (f * f)
    B = -2 * d * (1 + d * d / (f * f))
    C = -2 * d / (f * f)
    return np.array([[A, B], [C, A]], dtype=np.float64)


def factorization(delta_mm: float, tol: float = 1e-6) -> dict:
    """Verify -M_rt = P(d) L(-f^2/(2d)) P(d) for delta != 0."""
    if abs(delta_mm) < 1e-9:
        return {"delta_mm": 0.0, "identity_limit": True, "max_abs_err": 0.0}
    d = delta_mm
    f = F_MM
    left = -M_rt(d)
    f_eff = -(f * f) / (2.0 * d)
    right = P(d) @ L(f_eff) @ P(d)
    err = float(np.max(np.abs(left - right)))
    return {
        "delta_mm": d,
        "factorization_max_abs_err": err,
        "factorization_ok": err < tol,
        "effective_lens_mm": f_eff,
    }


def d_mm(delta_mm: float) -> float:
    f = F_MM
    return f * f * delta_mm / (f * f + delta_mm * delta_mm)


def delta_vs_d_table(deltas: list[float]) -> list[dict]:
    rows = []
    for d in deltas:
        dd = d_mm(d)
        rows.append(
            {
                "delta_mm": d,
                "d_mm": dd,
                "delta_minus_d_mm": d - dd,
                "relative_diff": (d - dd) / d if d > 0 else 0.0,
                "two_d_mm": 2.0 * dd,
            }
        )
    return rows