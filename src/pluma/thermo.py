"""Temperatura e umidade: UR (Magnus), empuxo, elevação da pluma (Briggs), difusividade molecular."""
from __future__ import annotations

import numpy as np

G = 9.80665


def relative_humidity(t_c, td_c):
    """UR (%) a partir de temperatura e ponto de orvalho (°C); Magnus, Alduchov & Eskridge (1996)."""
    a, b = 17.625, 243.04
    rh = 100.0 * np.exp(a * td_c / (b + td_c)) / np.exp(a * t_c / (b + t_c))
    return np.clip(rh, 0.0, 100.0)


def buoyancy_flux(v_exit, d_m, t_stack_k, t_amb_k):
    """Fluxo de empuxo F (m^4/s^3) = g v d²/4 (Ts - Ta)/Ts."""
    return max(0.0, G * v_exit * d_m**2 / 4.0 * (t_stack_k - t_amb_k) / t_stack_k)


def _x_final(F):
    return 49.0 * F**0.625 if F < 55 else 119.0 * F**0.4


def briggs_final_rise(F, u):
    """Elevação final (m), atmosfera neutra/instável (Briggs). Não cobre atmosfera estável (E/F)."""
    if F <= 0:
        return 0.0
    return (21.425 * F**0.75 if F < 55 else 38.71 * F**0.6) / max(u, 0.1)


def briggs_rise(F, u, x_m):
    """Elevação (m) a x_m de distância: 1,6 F^(1/3) x^(2/3) / u, limitada à elevação final."""
    if F <= 0:
        return 0.0
    return 1.6 * F ** (1 / 3) * min(x_m, _x_final(F)) ** (2 / 3) / max(u, 0.1)


def molecular_diffusivity(t_k, p_hpa, d0=2.5e-5, t0=298.15, p0=1013.25):
    """Difusividade molecular (m²/s) por escala T^1,75/p; d0 ~ vapor d'água no ar (ordem de grandeza)."""
    return d0 * (t_k / t0) ** 1.75 * (p0 / p_hpa)
