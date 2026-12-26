"""REV-01.2 independent operator-level Bogoliubov reference (NumPy only)."""
from __future__ import annotations

import cmath
import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np

RTOL_REF = 1e-10
ATOL_REF = 1e-14
COMM_TOL = 1e-12


def uv_from_r(r: float, phi_p: float = 0.0) -> tuple[complex, complex]:
    r = float(r)
    return complex(math.cosh(r)), cmath.exp(1j * float(phi_p)) * math.sinh(r)


def _r_from_n(n: float) -> float:
    n = float(n)
    return 0.0 if n <= 0.0 else math.asinh(math.sqrt(n))


@dataclass(frozen=True)
class BosonOp:
    A: np.ndarray
    B: np.ndarray

    def dag(self) -> BosonOp:
        return BosonOp(np.conjugate(self.B), np.conjugate(self.A))

    def __add__(self, other: BosonOp) -> BosonOp:
        return BosonOp(self.A + other.A, self.B + other.B)

    def __sub__(self, other: BosonOp) -> BosonOp:
        return BosonOp(self.A - other.A, self.B - other.B)

    def __mul__(self, scalar: complex) -> BosonOp:
        s = complex(scalar)
        return BosonOp(s * self.A, s * self.B)

    def __rmul__(self, scalar: complex) -> BosonOp:
        return self * scalar

    def vacuum_number(self) -> float:
        return float(np.vdot(self.B, self.B).real)

    def vacuum_cross(self, other: BosonOp) -> complex:
        return complex(np.vdot(other.B, self.B))

    def commutator_dag(self, other: BosonOp) -> complex:
        """[self, other†]."""
        return complex(np.vdot(other.A, self.A) - np.vdot(other.B, self.B))

    def commutator(self, other: BosonOp) -> complex:
        """[self, other]."""
        return complex(np.dot(self.A, other.B) - np.dot(self.B, other.A))


def mode_annih(index: int, size: int) -> BosonOp:
    a = np.zeros(size, dtype=np.complex128)
    a[index] = 1.0
    return BosonOp(a, np.zeros(size, dtype=np.complex128))


def mode_create(index: int, size: int) -> BosonOp:
    b = np.zeros(size, dtype=np.complex128)
    b[index] = 1.0
    return BosonOp(np.zeros(size, dtype=np.complex128), b)


def beam_split(field: BosonOp, env_idx: int, t: complex) -> BosonOp:
    leak = cmath.sqrt(max(0.0, 1.0 - abs(t) ** 2))
    env = mode_annih(env_idx, field.A.size)
    return complex(t) * field + leak * env


def dp_metrics(N1: float, N2: float, C12: complex) -> dict[str, float]:
    dc = float(N1 + N2)
    fringe = 2.0 * abs(complex(C12))
    i_min = dc - fringe
    return {
        "I_DC": dc,
        "fringe_amplitude": fringe,
        "I_max": dc + fringe,
        "I_min": i_min,
        "peak_to_peak": 2.0 * fringe,
        "visibility": fringe / dc if dc > 0 else float("nan"),
        "I_min_unclipped": i_min,
    }


def tc_metrics(N1: float, N2: float, C12: complex) -> dict[str, float]:
    dc = 0.5 * (float(N1) + float(N2))
    fringe = abs(complex(C12))
    i_min = dc - fringe
    return {
        "I_DC": dc,
        "fringe_amplitude": fringe,
        "I_max": dc + fringe,
        "I_min": i_min,
        "peak_to_peak": 2.0 * fringe,
        "visibility": fringe / dc if dc > 0 else float("nan"),
        "I_min_unclipped": i_min,
    }


def dc_from_phase_average_dp(N1, N2, C12, *, n_phase: int = 4096, theta0: float = 0.17):
    th = theta0 + np.linspace(0, 2 * np.pi, n_phase, endpoint=False)
    vals = [intensity_dp_plus(N1, N2, C12, t) for t in th]
    return float(np.mean(vals))


def dc_from_phase_average_tc(N1, N2, C12, *, n_phase: int = 4096, theta0: float = 0.17):
    th = theta0 + np.linspace(0, 2 * np.pi, n_phase, endpoint=False)
    vals = [intensity_combiner_half(N1, N2, C12, t)[0] for t in th]
    return float(np.mean(vals))


def elementary_commutator_sanity() -> list[dict]:
    size = 3
    a0 = mode_annih(0, size)
    ad0 = a0.dag()
    a1 = mode_annih(1, size)
    tests = [
        ("aa", a0.commutator(a0), 0.0),
        ("aa_dag", a0.commutator_dag(a0), 1.0),
        ("adag_a", ad0.commutator(a0), -1.0),
        ("cross_mode", a0.commutator(a1), 0.0),
        ("cross_mode_dag", a0.commutator_dag(a1), 0.0),
    ]
    out = []
    for name, got, want in tests:
        out.append(
            {
                "test": name,
                "value_real": got.real,
                "value_imag": got.imag,
                "expected": want,
                "passed": abs(got - want) <= COMM_TOL,
            }
        )
    return out


def closed_form_dp(
    n1: float, n2: float, as_: complex, ai: complex, *, chi_s: bool = True
) -> dict[str, float | complex]:
    Ts, Ti = abs(as_) ** 2, abs(ai) ** 2
    if chi_s:
        N1 = Ts * n1 * (1.0 + n2)
        N2 = n2 * (1.0 + Ti * n1)
        amp = math.sqrt(max(0.0, n1 * n2 * (1.0 + n1) * (1.0 + n2)))
        C12 = as_ * ai * amp
    else:
        N1 = Ts * n1
        N2 = n2 * (1.0 + Ti * n1)
        amp = math.sqrt(max(0.0, n1 * (1.0 + n1) * n2))
        C12 = as_ * ai * amp
    return {"N1": N1, "N2": N2, "C12": complex(C12)}


def closed_form_dp_low_gain(
    n1: float, n2: float, as_: complex, ai: complex
) -> dict[str, float | complex]:
    Ts = abs(as_) ** 2
    N1 = Ts * n1
    N2 = n2
    C12 = as_ * ai * math.sqrt(max(0.0, n1 * n2))
    return {"N1": N1, "N2": N2, "C12": complex(C12)}


def closed_form_tc(n1: float, n2: float, t: complex) -> dict[str, float | complex]:
    T = abs(t) ** 2
    N1 = n1
    N2 = n2 * (1.0 + T * n1)
    C12 = t * math.sqrt(max(0.0, n1 * n2 * (1.0 + n1)))
    return {"N1": N1, "N2": N2, "C12": complex(C12)}


def dp_physical_metrics(N1: float, N2: float, C12: complex) -> dict[str, float]:
    dc = float(N1 + N2)
    fringe = 2.0 * abs(complex(C12))
    return {
        "I_DC": dc,
        "fringe_amplitude": fringe,
        "I_max": dc + fringe,
        "I_min": max(0.0, dc - fringe),
        "visibility": fringe / dc if dc > 0.0 else float("nan"),
    }


def intensity_dp_plus(N1, N2, C12, theta: float, delta_phi: float = 0.0) -> float:
    ph = float(theta) + float(delta_phi)
    return float(N1 + N2 + 2.0 * np.real(np.asarray(C12, dtype=np.complex128) * np.exp(1j * ph)))


def intensity_dp_minus(N1, N2, C12, theta: float, delta_phi: float = 0.0) -> float:
    ph = float(theta) + float(delta_phi)
    return float(N1 + N2 - 2.0 * np.real(np.asarray(C12, dtype=np.complex128) * np.exp(1j * ph)))


def intensity_combiner_half(N1, N2, C12, theta: float, delta_phi: float = 0.0) -> tuple[float, float]:
    n1 = np.asarray(N1, dtype=np.float64)
    n2 = np.asarray(N2, dtype=np.float64)
    c = np.asarray(C12, dtype=np.complex128)
    ph = float(theta) + np.asarray(delta_phi, dtype=np.float64)
    cross = np.real(c * np.exp(1j * ph))
    mid = 0.5 * n1 + 0.5 * n2
    if mid.ndim == 0:
        return float(mid + cross), float(mid - cross)
    return mid + cross, mid - cross


def double_pass_operator_moments(
    n1: float,
    n2: float,
    as_: complex,
    ai: complex,
    *,
    phi_p1: float = 0.0,
    phi_p2: float = 0.0,
) -> dict:
    n1, n2 = float(n1), float(n2)
    u1, v1 = uv_from_r(_r_from_n(n1), phi_p1)
    u2, v2 = uv_from_r(_r_from_n(n2), phi_p2)
    S0, I0, ES, EI = 0, 1, 2, 3
    size = 5
    s0, i0 = mode_annih(S0, size), mode_annih(I0, size)
    s1 = u1 * s0 + v1 * mode_create(I0, size)
    i1 = u1 * i0 + v1 * mode_create(S0, size)
    sr, ir = beam_split(s1, ES, as_), beam_split(i1, EI, ai)
    X, Y = u2 * sr, v2 * ir.dag()
    sout = X + Y
    iout = u2 * ir + v2 * sr.dag()
    C12 = complex(np.vdot(Y.B, X.B))
    return {
        "N1": X.vacuum_number(),
        "N2": Y.vacuum_number(),
        "C12": C12,
        "sout": sout,
        "iout": iout,
        "X": X,
        "Y": Y,
        "comm_sout_soutdag": sout.commutator_dag(sout),
        "comm_iout_ioutdag": iout.commutator_dag(iout),
        "comm_sout_ioutdag": sout.commutator_dag(iout),
        "comm_sout_iout": sout.commutator(iout),
        "phi_p1": phi_p1,
        "phi_p2": phi_p2,
    }


def two_crystal_operator_moments(
    n1: float, n2: float, t: complex, *, phi_p1: float = 0.0, phi_p2: float = 0.0
) -> dict:
    u1, v1 = uv_from_r(_r_from_n(n1), phi_p1)
    u2, v2 = uv_from_r(_r_from_n(n2), phi_p2)
    S1, I1, S2, EI, OP, OM = 0, 1, 2, 3, 4, 5
    size = 6
    s1_v, i1_v, s2_v = mode_annih(S1, size), mode_annih(I1, size), mode_annih(S2, size)
    a_s1 = u1 * s1_v + v1 * mode_create(I1, size)
    a_i1 = u1 * i1_v + v1 * mode_create(S1, size)
    ir = beam_split(a_i1, EI, t)
    a_s2 = u2 * s2_v + v2 * ir.dag()
    d1, d2 = a_s1, a_s2
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    o_plus = inv_sqrt2 * (d1 + d2)
    o_minus = inv_sqrt2 * (d1 - d2)
    return {
        "N1": d1.vacuum_number(),
        "N2": d2.vacuum_number(),
        "C12": complex(np.vdot(d2.B, d1.B)),
        "comm_d1_d1dag": d1.commutator_dag(d1),
        "comm_d2_d2dag": d2.commutator_dag(d2),
        "comm_d1_d2dag": d1.commutator_dag(d2),
        "comm_d1_d2": d1.commutator(d2),
        "comm_oplus_oplusdag": o_plus.commutator_dag(o_plus),
        "comm_ominus_ominusdag": o_minus.commutator_dag(o_minus),
        "comm_oplus_ominusdag": o_plus.commutator_dag(o_minus),
    }


def independent_signal_path_losses(
    N1: float, N2: float, C12: complex, *, eta_s1: float, eta_s2: float, gamma: float
) -> dict[str, float | complex]:
    e1, e2, g = max(float(eta_s1), 0.0), max(float(eta_s2), 0.0), float(gamma)
    g = min(max(g, 0.0), 1.0)
    return {
        "N1": e1 * N1,
        "N2": e2 * N2,
        "C12": math.sqrt(e1 * e2) * g * complex(C12),
    }