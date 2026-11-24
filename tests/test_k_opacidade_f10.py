"""F10 da noite: K pelos perfis (σ² × t) com pluma gaussiana sintética de K conhecido."""
import numpy as np
import pytest

from pluma import k_opacidade as ko


def test_k_recuperado_em_pluma_gaussiana():
    H, W = 200, 400
    yy, xx = np.mgrid[:H, :W]
    v, K_px = 20.0, 30.0                         # px/s e px²/s
    x = (xx - 20).clip(min=1e-3)
    s2 = 4.0 + 2 * K_px * x / v                  # σ² = σ0² + 2 K t
    peso = np.where(xx >= 20, np.exp(-((yy - 100) ** 2) / (2 * s2)) / np.sqrt(s2), 0)
    mask = peso > 0.3 * peso.max(axis=0, keepdims=True).clip(min=1e-9)
    tab = ko.perfis(peso, mask & (xx >= 20), (20, 100), (1.0, 0.0), faixa_px=10, banda_px=40, x_min_px=10)
    inc, n = ko.inclinacao(tab, v)
    assert n >= 10 and inc / 2 == pytest.approx(K_px, rel=0.1)
    r = ko.k_monte_carlo([inc] * 6, mpp=0.5, sigma_log_mpp=0.05, v_px_s=v, ep_v_px_s=0.5)
    assert r["mediana"] == pytest.approx(K_px * 0.25, rel=0.12) and r["ic95"][0] < r["mediana"] < r["ic95"][1]


def test_sem_direcao_ou_sem_dados():
    assert ko.perfis(np.zeros((10, 10)), np.zeros((10, 10), bool), (5, 5), (0, 0)).empty
    assert np.isnan(ko.k_monte_carlo([], 0.1, 0.1, 5, 1)["mediana"])
