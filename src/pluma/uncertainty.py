"""Incertezas: escala, azimute (bússola/declinação) e vento (resolução do ERA5)."""
from __future__ import annotations

import numpy as np

from .geometry import wrap180


def k_rel_uncertainty(rel_U, rel_mpp, delta_deg, sigma_delta_deg):
    """Incerteza relativa de K (independente entre as fontes).

    Os estimadores obedecem K ∝ U · (m/px) · |sen Δ|, logo:
    (σK/K)² = (σU/U)² + (σmpp/mpp)² + (cot Δ · σΔ)².
    """
    rel_sin = abs(np.radians(sigma_delta_deg) / np.tan(np.radians(delta_deg)))
    return float(np.sqrt(rel_U**2 + rel_mpp**2 + rel_sin**2))


def azimuth_sigma(sigma_compass_deg=5.0, sigma_declination_deg=1.0, sigma_wind_dir_deg=0.0):
    """Incerteza (graus) de Δ = direção do vento - azimute da câmera."""
    return float(np.sqrt(sigma_compass_deg**2 + sigma_declination_deg**2 + sigma_wind_dir_deg**2))


def direction_check(observed_deg, expected_deg, sigma_deg):
    """Diferença circular observado - esperado e se cabe em 1 e 2 sigma. Compatibilidade não prova causa."""
    d = float(wrap180(observed_deg - expected_deg))
    return dict(diferenca_deg=d, em_1_sigma=abs(d) <= sigma_deg, em_2_sigma=abs(d) <= 2 * sigma_deg)
