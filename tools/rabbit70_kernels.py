"""Isolated October Rabbit70 diagnostics. No global profile or runtime patches."""
from __future__ import annotations
import time
from typing import Any
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from optics import (_stable_sqrt_positive_product, apply_spdc_psf, propagate_correlated_object_to_camera,
                    SPDCGainOverflowError, far_field_signal_marginal_from_spdc,
                    delta_k_qpm_per_m_from_setup, spdc_crystal_state)
from setup_params import (SetupParams, IMAGING_MODE_FAR, normalize_imaging_mode,
                          resolved_pump_waist_um, internal_camera_sampling_pixel_um,
                          resolved_spatial_mapping, resolve_setup_selection as production_setup)


def resolve_setup_selection(name="C_lab_rabbit70"):
    if name != "C_lab_rabbit70":
        raise ValueError("This diagnostic accepts only C_lab_rabbit70")
    return production_setup("C_lab").overridden(
        far_field_idler_relay_magnification=1., far_field_signal_relay_magnification=1.,
        delta_L_mm=0., object_type="reflective", object_interaction_count=1,
        rabbit_object_flip_x=False, enable_lens_rings=False, relative_interferometric_phase=0.)


def idler_conditioned_seed_from_parts(
    eta_mode,
    eta_i_path,
    t_conditioned,
    T_conditioned,
):
    """Seed moments for an unresolved idler-coordinate distribution.

    The coherence moment contains ``E[t]`` while stimulated emission contains
    ``E[|t|^2]``.  Keeping these two quantities separate is required whenever
    the SPDC correlation kernel has finite width.  Collapsing both to
    ``|E[t]|^2`` suppresses the second-pass intensity at object edges and is
    the Rabbit70 profile defect documented by the Z7 review.
    """
    eta_m = float(np.clip(float(eta_mode), 0.0, 1.0))
    eta_i = float(np.clip(float(eta_i_path), 0.0, 1.0))
    t_c = np.asarray(t_conditioned, dtype=np.complex128)
    T_c = np.asarray(T_conditioned, dtype=np.float64)
    if t_c.shape != T_c.shape:
        raise ValueError("conditioned idler amplitude and intensity shapes must match")
    if not np.all(np.isfinite(t_c)) or not np.all(np.isfinite(T_c)):
        raise ValueError("conditioned idler moments must be finite")
    if np.any(T_c < -1.0e-12) or np.any(T_c > 1.0 + 1.0e-9):
        raise ValueError("conditioned idler intensity must be in [0, 1]")
    T_c = np.clip(T_c, 0.0, 1.0)
    amp2 = np.real(t_c * np.conjugate(t_c))
    if np.any(amp2 > T_c + 2.0e-7):
        raise ValueError("conditioned idler moments violate |E[t]|^2 <= E[|t|^2]")
    eta = eta_m * eta_i
    return {
        "t_seed": np.sqrt(eta) * t_c,
        "T_seed": eta * T_c,
        "eta_mode": eta_m,
        "eta_i_path": eta_i,
        "conditioned_moments": True,
    }


def spdc_michelson_return_moments(
    nbar1,
    nbar2,
    idler_return_amplitude,
    signal_return_amplitude,
    *,
    signal_seeds_second_interaction: bool = True,
    idler_return_intensity=None,
):
    """Two-squeezer single-crystal Michelson component moments.

    With ``u_j=sqrt(1+n_j)`` and ``v_j=sqrt(n_j)``, the first-pass fields
    propagate as ``s_r=a_s s_1+loss`` and ``i_r=a_i i_1+loss`` before the
    backward squeezer.  The detected backward signal is decomposed into its
    returned first-pass and second-interaction contributions.  In the phase
    convention used by the shared combiner, ``C12=<S2^dagger S1_return>``.

    When the returned signal enters interaction 2:

    ``N1=(1+n2)|a_s|^2 n1``
    ``N2=n2(1+|a_i|^2 n1)``
    ``C12=a_s a_i sqrt[n1(1+n1)n2(1+n2)]``.

    If the selected topology bypasses signal seeding, the ``(1+n2)`` factors
    are absent from N1 and C12.  Loss vacua preserve commutators and contribute
    no normally ordered photons.
    """
    n1 = float(nbar1)
    n2 = float(nbar2)
    if not np.isfinite(n1) or n1 < 0.0:
        raise ValueError("nbar1 must be finite and >= 0")
    if not np.isfinite(n2) or n2 < 0.0:
        raise ValueError("nbar2 must be finite and >= 0")
    if type(signal_seeds_second_interaction) is not bool:
        raise ValueError("signal_seeds_second_interaction must be a boolean")
    ai = np.asarray(idler_return_amplitude, dtype=np.complex128)
    a_s = complex(signal_return_amplitude)
    if not np.all(np.isfinite(ai)) or not all(
        np.isfinite(v) for v in (a_s.real, a_s.imag)
    ):
        raise ValueError("Michelson return amplitudes must be finite")
    amp2 = np.real(ai * np.conjugate(ai))
    if idler_return_intensity is None:
        T_i = amp2
    else:
        T_i = np.asarray(idler_return_intensity, dtype=np.float64)
        if T_i.shape != ai.shape:
            raise ValueError("idler_return_intensity shape must match amplitude")
        if not np.all(np.isfinite(T_i)):
            raise ValueError("idler_return_intensity must be finite")
        if np.any(amp2 > T_i + 2.0e-7):
            raise ValueError(
                "idler return violates |E[t]|^2 <= E[|t|^2]"
            )
    if np.any(T_i < -1.0e-12) or np.any(T_i > 1.0 + 1.0e-9):
        raise ValueError("idler return intensity must be in [0, 1]")
    if abs(a_s) > 1.0 + 1.0e-9:
        raise ValueError("signal return amplitude magnitude must be <= 1")
    T_i = np.clip(T_i, 0.0, 1.0)
    signal_gain = 1.0 + n2 if signal_seeds_second_interaction else 1.0
    with np.errstate(over="raise", invalid="raise"):
        try:
            N1_src = np.full_like(T_i, signal_gain * (abs(a_s) ** 2) * n1)
            N2_spont = np.full_like(T_i, n2, dtype=np.float64)
            N2_stim = n2 * T_i * n1
            N2_src = N2_spont + N2_stim
        except FloatingPointError as exc:
            raise SPDCGainOverflowError(
                "Michelson intensity moment exceeds float64 domain"
            ) from exc
    factors = [n1, 1.0 + n1, n2]
    if signal_seeds_second_interaction:
        factors.append(1.0 + n2)
    coherence_scale = _stable_sqrt_positive_product(*factors)
    C12_src = a_s * ai * coherence_scale
    if not (
        np.all(np.isfinite(N1_src))
        and np.all(np.isfinite(N2_src))
        and np.all(np.isfinite(C12_src))
    ):
        raise SPDCGainOverflowError("Michelson source moments are non-finite")
    return {
        "N1_source": N1_src,
        "N2_source": N2_src,
        "N2_spont_source": N2_spont,
        "N2_stim_source": N2_stim,
        "C12_source": C12_src,
        "T_seed": T_i,
        "t_seed": ai,
        "signal_return_amplitude": a_s,
        "signal_return_intensity": float(abs(a_s) ** 2),
        "signal_seeds_second_interaction": signal_seeds_second_interaction,
        "moment_model": "single_crystal_two_squeezer_bogoliubov",
        "assumptions": (
            "undepleted pump; one matched spatiotemporal mode per pixel; "
            "passive loss represented by vacuum ports"
        ),
    }


def far_field_idler_marginal_from_spdc(
    setup: SetupParams,
    shape: tuple[int, int],
    *,
    radial_samples: int | None = None,
    pump_radial_samples: int = 72,
    angular_samples: int = 96,
) -> dict[str, Any]:
    """Physical idler marginal on the declared idler Fourier/object grid.

    This evaluates ``I(q_i)=integral |Phi(q_s,q_i)|^2 d2q_s`` directly.  It is
    deliberately not a wavelength-rescaled copy of the signal-camera array.
    """
    if normalize_imaging_mode(getattr(setup, "imaging_mode", None)) != IMAGING_MODE_FAR:
        raise ValueError("far_field_idler_marginal_from_spdc requires far_field mode")
    if len(shape) != 2 or min(int(shape[0]), int(shape[1])) < 2:
        raise ValueError(f"idler shape must be a two-dimensional grid, got {shape!r}")
    h, w = int(shape[0]), int(shape[1])
    n_r = int(radial_samples or max(512, max(h, w)))
    n_p, n_theta = int(pump_radial_samples), int(angular_samples)
    if n_r < 64 or n_p < 16 or n_theta < 24:
        raise ValueError("idler-marginal quadrature is undersampled")

    waist_um = resolved_pump_waist_um(setup, interaction=1)
    if waist_um is None or float(waist_um) <= 0.0:
        raise ValueError("idler marginal requires a finite positive pump waist")
    waist_m = float(waist_um) * 1.0e-6
    crystal = spdc_crystal_state(setup, interaction=1)
    length_m = float(crystal["crystal_length_m"])
    lambda_p_m = float(setup.lambda_p_nm) * 1.0e-9
    lambda_s_m = float(setup.lambda_s_nm) * 1.0e-9
    lambda_i_m = float(setup.lambda_i_nm) * 1.0e-9
    k_p = 2.0 * np.pi * float(crystal["n_pump"]) / lambda_p_m
    k_s = 2.0 * np.pi * float(crystal["n_signal"]) / lambda_s_m
    k_i = 2.0 * np.pi * float(crystal["n_idler"]) / lambda_i_m
    k_i_air = 2.0 * np.pi / lambda_i_m
    delta_k0 = float(delta_k_qpm_per_m_from_setup(setup, interaction=1))
    mapping = resolved_spatial_mapping(setup)
    f_i_m = float(mapping["far_field_idler_focal_mm"]) * 1.0e-3
    m_i = abs(float(mapping["far_field_idler_relay_magnification"]))
    pixel_m = float(setup.object_map_pixel_um) * 1.0e-6
    cx, cy = 0.5 * (w - 1), 0.5 * (h - 1)
    corner_radius_px = max(
        np.hypot(x - cx, y - cy)
        for x in (0.0, float(w - 1))
        for y in (0.0, float(h - 1))
    )
    q_per_pixel = k_i_air * pixel_m / (m_i * f_i_m)
    q_i_max = float(corner_radius_px * q_per_pixel)

    started = time.perf_counter()
    q_i_radial = np.linspace(0.0, q_i_max, n_r, dtype=np.float64)
    q_p_radial = np.linspace(0.0, 6.0 / waist_m, n_p, dtype=np.float64)
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    cos_theta = np.cos(theta)[None, None, :]
    qp = q_p_radial[None, :, None]
    qp2 = qp * qp
    pump_angular = np.exp(-0.5 * (waist_m * q_p_radial) ** 2)
    profile = np.empty_like(q_i_radial)
    batch = 64
    for start in range(0, n_r, batch):
        qi = q_i_radial[start : start + batch, None, None]
        qi2 = qi * qi
        qs2 = qp2 + qi2 - 2.0 * qp * qi * cos_theta
        delta_k = (
            delta_k0
            - qp2 / (2.0 * k_p)
            + qs2 / (2.0 * k_s)
            + qi2 / (2.0 * k_i)
        )
        phase_matching = np.sinc((0.5 * length_m * delta_k) / np.pi) ** 2
        angular_integral = 2.0 * np.pi * np.mean(
            pump_angular[None, :, None] * phase_matching, axis=2
        )
        profile[start : start + batch] = np.trapz(
            angular_integral * q_p_radial[None, :], q_p_radial, axis=1
        )
    peak = float(np.max(profile))
    if peak <= 0.0 or not np.isfinite(peak) or not np.all(np.isfinite(profile)):
        raise ValueError("physical far-field idler marginal is non-finite or zero")
    profile = np.clip(profile / peak, 0.0, None)
    yy, xx = np.indices((h, w), dtype=np.float64)
    q_grid = np.hypot(xx - cx, yy - cy) * q_per_pixel
    idler = np.interp(q_grid.ravel(), q_i_radial, profile).reshape(h, w)
    idler = np.clip(idler, 0.0, None)
    idler /= float(np.max(idler))
    return {
        "intensity": idler,
        "q_i_radial_per_m": q_i_radial,
        "idler_marginal_radial": profile,
        "pump_q_radial_per_m": q_p_radial,
        "pump_angular_intensity": pump_angular,
        "metadata": {
            "model": "physical_spdc_idler_marginal_v1",
            "equation": (
                "P_i(q_i)=integral exp[-w_p^2|q_s+q_i|^2/2] "
                "sinc^2[L*Delta_k(q_s,q_i)/2] d^2q_s"
            ),
            "signal_marginalization_implemented": True,
            "normalization": "peak_one_after_signal_marginalization",
            "idler_fourier_mapping": "q_i=k_i_air*rho_object/(M_i*f_i)",
            "shape": [h, w],
            "pixel_pitch_um": float(setup.object_map_pixel_um),
            "idler_focal_length_mm": 1.0e3 * f_i_m,
            "idler_relay_magnification": m_i,
            "q_per_pixel_per_m": float(q_per_pixel),
            "radial_samples": n_r,
            "pump_radial_samples": n_p,
            "angular_samples": n_theta,
            "computation_time_s": float(time.perf_counter() - started),
            "resize_used": False,
        },
    }


def far_field_object_conditioned_transfer_from_spdc(
    field: np.ndarray,
    setup: SetupParams,
    *,
    mapping: dict[str, Any] | None = None,
    sigma_camera_px_override: float | None = None,
) -> dict[str, Any]:
    """Object-conditioned intensity and field averages before idler removal.

    The optimized path evaluates the conditional pump-angular-spectrum kernel
    on the camera grid.  Intensity transmission and complex field amplitude
    are integrated independently: ``T_cond=E[|t|^2]`` and
    ``t_cond=E[t]``.  Keeping these two moments separate is essential;
    generally ``E[|t|^2] != |E[t]|^2``.
    """
    value = np.asarray(field, dtype=np.complex128)
    if value.ndim != 2 or not np.all(np.isfinite(value)):
        raise ValueError("far-field conditioned object field must be finite and 2-D")
    mapping = dict(mapping) if mapping is not None else resolved_spatial_mapping(setup)
    sigma = (
        float(mapping["correlation_sigma_camera_px"])
        if sigma_camera_px_override is None
        else float(sigma_camera_px_override)
    )
    if not np.isfinite(sigma) or sigma < 0.0:
        raise ValueError("conditional SPDC sigma must be finite and nonnegative")

    mapped_t = propagate_correlated_object_to_camera(
        value,
        setup,
        sigma_camera_px=0.0,
        apply_correlation_psf=False,
        mapping=mapping,
    )["field"]
    mapped_T = np.real(
        propagate_correlated_object_to_camera(
            np.abs(value) ** 2,
            setup,
            sigma_camera_px=0.0,
            apply_correlation_psf=False,
            mapping=mapping,
        )["field"]
    )
    denominator = np.ones(value.shape, dtype=np.float64)
    if sigma > 0.0:
        t_numerator = apply_spdc_psf(mapped_t, sigma)
        T_numerator = gaussian_filter(mapped_T.astype(np.float64), sigma=sigma)
        denominator = gaussian_filter(denominator, sigma=sigma)
    else:
        t_numerator = np.asarray(mapped_t, dtype=np.complex128)
        T_numerator = np.asarray(mapped_T, dtype=np.float64)
    live = denominator > (np.finfo(np.float64).eps * float(np.max(denominator)))
    t_cond = np.divide(
        t_numerator,
        denominator,
        out=np.zeros_like(t_numerator, dtype=np.complex128),
        where=live,
    )
    T_cond = np.divide(
        T_numerator,
        denominator,
        out=np.zeros_like(T_numerator, dtype=np.float64),
        where=live,
    )
    T_cond = np.clip(T_cond, 0.0, 1.0)
    # Enforce Jensen's inequality only at round-off level.  A material repair
    # would indicate a bug and is rejected.
    amp2 = np.abs(t_cond) ** 2
    violation = amp2 - T_cond
    if float(np.max(violation)) > 5.0e-10:
        raise ValueError("conditioned transfer violates |E[t]|^2 <= E[|t|^2]")
    scale = np.sqrt(
        np.divide(T_cond, amp2, out=np.ones_like(T_cond), where=amp2 > T_cond)
    )
    t_cond = t_cond * scale
    return {
        "field": t_cond,
        "intensity_transfer": T_cond,
        "field_before_correlation_psf": np.asarray(mapped_t, dtype=np.complex128),
        "intensity_before_correlation_psf": np.asarray(mapped_T, dtype=np.float64),
        "mapping": mapping,
        "spdc_psf_applied": bool(sigma > 0.0),
        "sigma_spdc_applied_px": sigma,
        "integral_model": (
            "D=int J dqi; B_T=int J |t|^2 dqi; B_t=int J t dqi; "
            "T_cond=B_T/D; t_cond=B_t/D (pump-spectrum optimized kernel)"
        ),
        "model": "joint_spdc_conditional_optimized_v1",
        "intensity_and_amplitude_integrated_separately": True,
    }


def far_field_object_conditioned_reference_from_spdc(
    field: np.ndarray,
    setup: SetupParams,
    *,
    pump_radial_samples: int = 32,
    angular_samples: int = 48,
    max_grid_n: int = 128,
) -> dict[str, Any]:
    """Correctness-first joint-SPDC object integral for reduced grids.

    This reference path samples the object at every quadrature idler coordinate
    before eliminating ``q_i``.  It is intentionally bounded to reduced grids
    and is used to validate the optimized full-camera kernel.
    """
    value = np.asarray(field, dtype=np.complex128)
    if value.ndim != 2 or max(value.shape) > int(max_grid_n):
        raise ValueError(f"reference joint integral requires a grid <= {max_grid_n}")
    if min(int(pump_radial_samples), int(angular_samples)) < 8:
        raise ValueError("reference joint integral quadrature is undersampled")
    h, w = value.shape
    mapping = resolved_spatial_mapping(setup)
    waist_um = resolved_pump_waist_um(setup, interaction=1)
    if waist_um is None or float(waist_um) <= 0.0:
        raise ValueError("reference joint integral requires pump waist")
    waist_m = float(waist_um) * 1.0e-6
    crystal = spdc_crystal_state(setup, interaction=1)
    length_m = float(crystal["crystal_length_m"])
    lp = float(setup.lambda_p_nm) * 1.0e-9
    ls = float(setup.lambda_s_nm) * 1.0e-9
    li = float(setup.lambda_i_nm) * 1.0e-9
    kp = 2.0 * np.pi * float(crystal["n_pump"]) / lp
    ks = 2.0 * np.pi * float(crystal["n_signal"]) / ls
    ki = 2.0 * np.pi * float(crystal["n_idler"]) / li
    dk0 = float(delta_k_qpm_per_m_from_setup(setup, interaction=1))
    fs = float(mapping["far_field_signal_focal_mm"]) * 1.0e-3
    fi = float(mapping["far_field_idler_focal_mm"]) * 1.0e-3
    ms = float(mapping["far_field_signal_relay_magnification"])
    mi = float(mapping["far_field_idler_relay_magnification"])
    p_cam_m = float(internal_camera_sampling_pixel_um(setup)) * 1.0e-6
    p_obj_um = float(mapping["object_plane_pixel_um"])
    q_per_camera_pixel = (2.0 * np.pi / ls) * p_cam_m / (ms * fs)

    cy = 0.5 * (h - 1) + float(getattr(setup, "camera_center_y_px", 0.0) or 0.0)
    cx = 0.5 * (w - 1) + float(getattr(setup, "camera_center_x_px", 0.0) or 0.0)
    yy, xx = np.indices((h, w), dtype=np.float64)
    qsx = ((xx - cx) * q_per_camera_pixel).ravel()
    qsy = ((yy - cy) * q_per_camera_pixel).ravel()
    qs2_all = qsx * qsx + qsy * qsy

    nr, nt = int(pump_radial_samples), int(angular_samples)
    qr = np.linspace(0.0, 6.0 / waist_m, nr, dtype=np.float64)
    theta = np.linspace(0.0, 2.0 * np.pi, nt, endpoint=False)
    qpx = (qr[:, None] * np.cos(theta)[None, :]).ravel()
    qpy = (qr[:, None] * np.sin(theta)[None, :]).ravel()
    qp2 = qpx * qpx + qpy * qpy
    dr = float(qr[1] - qr[0])
    radial_weight = np.repeat(qr, nt) * dr * (2.0 * np.pi / nt)
    radial_weight[:nt] *= 0.5
    radial_weight[-nt:] *= 0.5
    base_weight = np.exp(-0.5 * waist_m * waist_m * qp2) * radial_weight

    T_obj = np.clip(np.abs(value) ** 2, 0.0, 1.0)
    center_row, center_col = 0.5 * (h - 1), 0.5 * (w - 1)
    D = np.empty(h * w, dtype=np.float64)
    BT = np.empty_like(D)
    Bt = np.empty(h * w, dtype=np.complex128)
    batch = 64
    idler_scale_um_per_q = mi * li * fi * 1.0e6 / (2.0 * np.pi)
    for start in range(0, h * w, batch):
        stop = min(start + batch, h * w)
        qi_x = qpx[None, :] - qsx[start:stop, None]
        qi_y = qpy[None, :] - qsy[start:stop, None]
        qi2 = qi_x * qi_x + qi_y * qi_y
        delta_k = (
            dk0
            - qp2[None, :] / (2.0 * kp)
            + qs2_all[start:stop, None] / (2.0 * ks)
            + qi2 / (2.0 * ki)
        )
        weight = base_weight[None, :] * (
            np.sinc((0.5 * length_m * delta_k) / np.pi) ** 2
        )
        cols = center_col + (idler_scale_um_per_q * qi_x) / p_obj_um
        rows = center_row + (idler_scale_um_per_q * qi_y) / p_obj_um
        coords = np.vstack([rows.ravel(), cols.ravel()])
        sampled_T = map_coordinates(
            T_obj, coords, order=1, mode="constant", cval=0.0, prefilter=False
        ).reshape(rows.shape)
        sampled_re = map_coordinates(
            value.real, coords, order=1, mode="constant", cval=0.0, prefilter=False
        ).reshape(rows.shape)
        sampled_im = map_coordinates(
            value.imag, coords, order=1, mode="constant", cval=0.0, prefilter=False
        ).reshape(rows.shape)
        den = np.sum(weight, axis=1)
        D[start:stop] = den
        BT[start:stop] = np.sum(weight * sampled_T, axis=1)
        Bt[start:stop] = np.sum(weight * (sampled_re + 1j * sampled_im), axis=1)
    live = D > np.finfo(np.float64).eps * float(np.max(D))
    T_cond = np.divide(BT, D, out=np.zeros_like(BT), where=live).reshape(h, w)
    t_cond = np.divide(Bt, D, out=np.zeros_like(Bt), where=live).reshape(h, w)
    return {
        "D": D.reshape(h, w),
        "B_T": BT.reshape(h, w),
        "B_t": Bt.reshape(h, w),
        "intensity_transfer": np.clip(T_cond, 0.0, 1.0),
        "field": t_cond,
        "metadata": {
            "model": "joint_spdc_object_conditioned_reference_v1",
            "pump_radial_samples": nr,
            "angular_samples": nt,
            "object_evaluated_before_idler_marginalization": True,
            "cross_mode_kernel_assumption": (
                "same configured source mode for both passes; external return phases "
                "are applied after this source-conditioned integral"
            ),
        },
    }
