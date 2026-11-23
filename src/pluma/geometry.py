"""Geometria: azimutes, declinação magnética, ângulo câmera-vento e escala (m/px)."""
from __future__ import annotations

import math

import numpy as np

R_TERRA = 6371008.8


def wrap180(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def to_true_bearing(magnetic_deg, declination_deg):
    """Azimute da bússola (magnético) -> verdadeiro. Declinação: leste positivo.

    O ERA5 usa norte verdadeiro; a bússola usa o magnético. No Sudeste do Brasil a
    diferença é da ordem de 20° (oeste): calcule o valor exato (NOAA WMM / Observatório Nacional).
    """
    return (np.asarray(magnetic_deg, float) + declination_deg) % 360.0


def view_factor(wind_to_deg, camera_bearing_deg):
    """(|sen Δ|, Δ), com Δ = direção do vento - azimute da câmera, em (-180, 180].

    |sen Δ| é a fração do deslocamento horizontal da pluma visível no plano da imagem:
    comprimento real = comprimento na imagem / |sen Δ|. Δ > 0: a pluma anda para a direita.
    """
    d = float(wrap180(float(wind_to_deg) - float(camera_bearing_deg)))
    return abs(math.sin(math.radians(d))), d


def scale_drift(length_m, delta_deg, distance_m):
    """Erro relativo de escala por a pluma se aproximar/afastar da câmera (cos Δ)."""
    return abs(length_m * math.cos(math.radians(delta_deg)) / distance_m)


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R_TERRA * math.asin(math.sqrt(a))


def initial_bearing(lat1, lon1, lat2, lon2):
    p1, p2, dl = math.radians(lat1), math.radians(lat2), math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return math.degrees(math.atan2(y, x)) % 360.0


def mpp_from_reference(length_m, length_px):
    """Escala por objeto de tamanho conhecido (ex.: altura da chaminé) no plano da pluma."""
    return length_m / length_px


def hfov_from_equiv_focal(f_eq_mm, aspect=(16, 9)):
    """FOV horizontal a partir da focal equivalente 35 mm (definida pela diagonal, 43,27 mm)."""
    w = 43.267 * aspect[0] / math.hypot(*aspect)
    return math.degrees(2 * math.atan(w / (2 * f_eq_mm)))


def mpp_from_fov(distance_m, hfov_deg, width_px):
    return 2 * distance_m * math.tan(math.radians(hfov_deg) / 2) / width_px
