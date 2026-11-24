"""E5c (F5 da noite): opacidade por Beer-Lambert, céu em volta, pluma clara, conservação e semente."""
import cv2
import numpy as np
import pytest

from pluma import opacidade as op

H, W = 120, 160


def cena(tau_pico=1.0, clara=False):
    """Céu com gradiente suave + pluma gaussiana de opacidade conhecida (luminância linear)."""
    yy, xx = np.mgrid[:H, :W]
    ceu = 0.5 + 0.2 * (yy / H) + 0.05 * (xx / W)
    tau = tau_pico * np.exp(-((xx - 70) ** 2 / (2 * 18 ** 2) + (yy - 60) ** 2 / (2 * 10 ** 2)))
    lum = ceu * np.exp(-tau) if not clara else ceu * (1 + 0.6 * tau)
    return lum.astype(np.float32), ceu, tau, tau > 0.02


def test_ceu_e_tau_recuperados():
    lum, ceu_v, tau_v, m = cena()
    ceu, info = op.ceu_em_volta(lum, m)
    assert np.nanmax(np.abs(ceu - ceu_v)[m]) < 0.01 and info["n_anel"] > 100
    tau = op.mapa_tau(lum, ceu, m)
    assert np.nanmax(np.abs(tau - tau_v)[m]) < 0.03
    assert op.diagnostico(lum, ceu, m)["beer_lambert_valido"]


def test_ceu_robusto_a_predio_no_anel():
    lum, ceu_v, tau_v, m = cena()
    lum = lum.copy(); lum[90:, 60:80] = 0.05                   # prédio escuro tocando o anel
    ceu, _ = op.ceu_em_volta(lum, m)
    assert np.nanmax(np.abs(ceu - ceu_v)[m]) < 0.02


def test_pluma_clara_invalida_beer_lambert():
    lum, ceu_v, _, m = cena(clara=True)
    d = op.diagnostico(lum, op.ceu_em_volta(lum, m)[0], m)
    assert not d["beer_lambert_valido"] and d["frac_clara"] > 0.9 and "MAIS CLARA" in d["motivo"]


def test_conservacao_com_ampliacao():
    lum, ceu_v, tau_v, m = cena()
    s0 = op.soma_tau(op.mapa_tau(lum, ceu_v, m))
    up = cv2.resize(lum, (W * 4, H * 4), interpolation=cv2.INTER_LINEAR)
    cu = cv2.resize(ceu_v.astype(np.float32), (W * 4, H * 4), interpolation=cv2.INTER_LINEAR)
    mu = cv2.resize(m.astype(np.uint8), (W * 4, H * 4), interpolation=cv2.INTER_NEAREST) > 0
    s4 = op.soma_tau(op.mapa_tau(up, cu, mu), area_pixel=1 / 16)
    c = op.conservacao(dict(original=s0, bicubico=s4, inventada=1.3 * s0))
    assert c["bicubico"]["passa"] and not c["inventada"]["passa"]


def test_semente_ligada_a_chamine():
    lum, ceu_v, tau_v, m = cena()
    t = op.mapa_tau(lum, ceu_v)
    t[10:20, 140:150] = 2.0                                     # mancha escura solta: fora
    s = op.semente_opacidade(t, (70, 60), limiar=0.15)
    assert s[60, 70] and not s[15, 145]
    assert not op.semente_opacidade(t, (5, 5), limiar=0.15).any()
