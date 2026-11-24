"""F7 da noite: direção lateral só com significância e concordância; calmaria; Δ cruzando 0/180; ressecção; azimute."""
import numpy as np
import pytest

from pluma import direcao as dr


def test_lado_por_trecho():
    assert dr.lado_por_trecho(-11.0, 0.5, -12.1, 0.5)[0] == "esquerda"
    assert dr.lado_por_trecho(1.7, 0.6, 3.0, 0.5)[0] == "direita"
    assert dr.lado_por_trecho(0.5, 0.4)[0] == "inconclusivo"                     # dentro da incerteza
    assert "discordam" in dr.lado_por_trecho(2.0, 0.3, -1.0, 0.3)[1]


def test_lado_esperado_calmo_e_linha_de_visada():
    assert dr.lado_esperado(40, 0.37, 24)[0] == "inconclusivo"                  # ERA5 quase calmo
    lado, d, s, _ = dr.lado_esperado(120, 3.0, 24, 10, 5)
    assert lado == "direita" and d == pytest.approx(96)
    assert dr.lado_esperado(30, 3.0, 24, 20, 5)[0] == "inconclusivo"            # Δ = 6° ± 41°: cruza 0°
    assert dr.compara("direita", "esquerda") == "oposto" and dr.compara("direita", "inconclusivo") == "inconclusivo"


def test_ressecao_um_marco():
    # marco a leste exato da câmera (rumo 90°) visto 6,3° à direita do centro (HFOV 63°, 1920 px)
    f = 960 / np.tan(np.radians(31.5))
    x = 960 + f * np.tan(np.radians(6.3))
    r = dr.ressecao_rumo(0.0, 0.0, [(0.0, 0.01, x)], 1920, 63, sigma_px=0.1, sigma_hfov_graus=0.1)
    assert r["azimute"] == pytest.approx(83.7, abs=0.1) and r["sigma"] < 0.5


def test_azimute_pluma_deitada():
    # câmera olhando para o norte (0°), fonte a 300 m à frente; pluma vai para a direita (leste) na altura de 100 m
    H, W, hf = 1080, 1920, 63.0
    f = (W / 2) / np.tan(np.radians(hf / 2))
    m = np.zeros((H, W), bool)
    for xm in np.linspace(0, 200, 60):                   # pontos da pluma no plano z = 100 m, y = 300 m, x de 0 a 200 m
        d = np.hypot(xm, 300.0)
        u = int(W / 2 + f * xm / 300.0)
        v = int(H / 2 - f * 100.0 / d)
        m[v - 3:v + 3, u - 3:u + 3] = True
    r = dr.azimute_pluma(m, (W / 2, H / 2 - f * 100 / 300), 300.0, 100.0, 0.0, hf, sigma_az=1, sigma_hfov=1,
                         sigma_altura_rel=0.05, sigma_pitch_graus=0.2)
    assert r["motivo"] == "definido" and r["azimute"] == pytest.approx(90, abs=8)
