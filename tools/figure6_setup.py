"""Figure 6 no-object geometry from Table 1 and Supplementary Table S2."""
from setup_params import resolve_setup_selection


def figure6_setup():
    """Keep the original Y1 calibration and the optical pass factor intact."""
    return resolve_setup_selection("C_lab").overridden(
        far_field_idler_relay_magnification=1.0,
        far_field_signal_relay_magnification=1.0,
    )
