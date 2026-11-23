import math

import numpy as np
import pytest

from pluma import diffusion as dif

K, U, L = 2.0, 3.0, 120.0


def test_formas_fechadas_consistentes_com_o_modelo():
    x = np.linspace(0, L, 20001)
    w = dif.width(x, K, L, U)
    A = dif._trapz(w, x)
    assert x[w.argmax()] / L == pytest.approx(1 / math.e, abs=1e-3)
    assert dif.K_from_peak(w.max(), L, U) == pytest.approx(K, rel=1e-3)
    assert dif.K_from_area(A, L, U) == pytest.approx(K, rel=1e-3)
    assert dif.area_model(K, L, U) == pytest.approx(A, rel=1e-3)


def test_curva_de_colapso():
    xi = np.linspace(0, 1, 10001)
    c = dif.collapse_curve(xi)
    assert c.max() == pytest.approx(1.0, abs=1e-6)
    assert xi[c.argmax()] == pytest.approx(1 / math.e, abs=1e-3)
    assert c[0] == 0 and c[-1] == 0


def test_ajuste_recupera_K_e_L_com_ruido():
    rng = np.random.default_rng(1)
    x = np.arange(2, 140, 3.0)
    w = np.clip(dif.width(x, K, L, U) * (1 + 0.05 * rng.normal(size=x.size)), 0, None)
    fit = dif.fit_visible_plume(x, w, U)
    assert fit["success"]
    assert fit["K"] == pytest.approx(K, rel=0.1)
    assert fit["L"] == pytest.approx(L, rel=0.05)


def test_ajuste_sem_dados():
    assert dif.fit_visible_plume([1, 2], [0, 0], U) is None


def test_tendencia_detecta_queda_e_nao_inventa_tendencia():
    rng = np.random.default_rng(0)
    t = np.arange(0, 120, 0.5)
    ruido = np.convolve(rng.normal(size=t.size + 9), np.ones(10) / 10, "valid")  # autocorrelacionado
    queda = dif.trend_summary(t, 100 - 0.2 * t + 4 * ruido)
    plano = dif.trend_summary(t, 100 + 4 * ruido)
    assert queda["verdict"] == "diminuindo" and queda["slope_per_min"] == pytest.approx(-12, rel=0.3)
    assert plano["verdict"] == "sem tendência significativa"
    assert dif.trend_summary([0, 1], [1, 2])["verdict"] == "amostra insuficiente"
    assert dif.trend_summary(t, 100 - 0.2 * t + 4 * ruido, tau_s=60)["verdict"].startswith("inconclusivo")  # 120 s < 5 L/U
    assert dif.renewal_time(120, 3) == 40


def test_mascara_prevista_e_espelhada_pela_direcao():
    kw = dict(K=K, L=L, U=U, mpp=0.25, sin_delta=1.0)
    a = dif.predicted_mask((300, 800), (100, 150), 1, **kw)
    b = dif.predicted_mask((300, 800), (700, 150), -1, **kw)
    assert a.any() and dif.iou(a, b[:, ::-1]) > 0.99
    assert a[:, :100].sum() == 0  # nada "contra o vento"


def test_briggs_ordem_de_grandeza():
    assert dif.briggs_sigma_z(100, "D") == pytest.approx(0.06 * 100 / math.sqrt(1.15), rel=1e-6)
    assert dif.briggs_sigma_z(500, "A") > dif.briggs_sigma_z(500, "D") > dif.briggs_sigma_z(500, "F")  # mais instável, mais dispersão
    Keq = dif.K_equiv_briggs(np.array([100.0, 200.0, 300.0]), 3.0, "D")
    assert 0.2 < Keq[1] < 5  # m²/s: plausível para turbulência atmosférica
