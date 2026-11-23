"""E4: velocidade pelo fluxo óptico (textura, passa-alta, ida e volta, desconto da câmera) e trechos como janelas."""
import cv2
import numpy as np
import pandas as pd
import pytest

from pluma import flow, janelas

H, W = 200, 240


def textura(seed=0, sigma=2.0, amp=40.0):
    rng = np.random.default_rng(seed)
    n = cv2.GaussianBlur(rng.normal(size=(H + 80, W + 80)).astype(np.float32), (0, 0), sigma)
    return amp * n / n.std()


def quadro(tex, dx, dy, cam=(0, 0), envelope=True):
    """Céu + envelope PARADO (borda forte) + textura deslocada (dx, dy); câmera desloca tudo por cam."""
    y, x = np.mgrid[:H + 80, :W + 80]
    img = np.full((H + 80, W + 80), 150.0, np.float32)
    if envelope:
        img -= 60 * np.exp(-((x - 160) ** 2 + (y - 140) ** 2) / (2 * 45 ** 2))
    img += np.roll(tex, (dy, dx), axis=(0, 1)) * (envelope_mask(x, y) if envelope else 1)
    img = np.roll(img, (cam[1], cam[0]), axis=(0, 1))
    return np.clip(img[40:40 + H, 40:40 + W], 0, 255).astype(np.uint8)


def envelope_mask(x, y):
    return np.exp(-((x - 160) ** 2 + (y - 140) ** 2) / (2 * 45 ** 2))


MASCARA = np.zeros((H, W), bool)
MASCARA[60:140, 70:170] = True


def test_textura_subindo_e_camera_deslizando():
    tex = textura()
    g0 = quadro(tex, 0, 0)
    g1 = quadro(tex, 2, -4, cam=(3, 1))                    # fumaça: +2 px em x, sobe 4 px; câmera: (3, 1)
    a, b = flow.passa_alta(g0), flow.passa_alta(g1)
    r = flow.fluxo_textura(a, b, MASCARA, cam_dxdy=(3, 1))
    assert r["vx"] == pytest.approx(2, abs=0.4) and r["vy"] == pytest.approx(-4, abs=0.4)
    sem = flow.fluxo_textura(a, b, MASCARA)                 # sem descontar a câmera: viés de (3, 1)
    assert sem["vx"] == pytest.approx(5, abs=0.5)
    lk = flow.fluxo_lk(a, b, MASCARA, cam_dxdy=(3, 1))
    assert lk["vx"] == pytest.approx(2, abs=0.5) and lk["vy"] == pytest.approx(-4, abs=0.5) and lk["n"] >= 10


def test_contorno_parado_nao_puxa_para_zero_com_passa_alta():
    tex = textura(1, amp=6.0)                               # textura fraca sobre um contorno forte e parado
    g0, g1 = quadro(tex, 3, 0), quadro(tex, 6, 0)          # textura anda 3 px; contorno não
    bruto = flow.advection(flow.farneback(g0, g1), MASCARA, 1.0, 1.0)["vx_px_frame"]
    r = flow.fluxo_textura(flow.passa_alta(g0), flow.passa_alta(g1), MASCARA)
    assert bruto < 0.8 * 3                                  # método antigo: subestima (contorno parado pesa na mediana)
    assert r["vx"] == pytest.approx(3, abs=0.4) and abs(r["vx"] - 3) < abs(bruto - 3)


def test_pixels_validos_exige_movimento_e_consistencia():
    tex = textura(2)
    g0 = flow.passa_alta(quadro(tex, 0, 0, envelope=False))
    g1 = flow.passa_alta(quadro(tex, 2, 0, envelope=False))
    fwd, bwd = flow.farneback(g0, g1), flow.farneback(g1, g0)
    ok = flow.pixels_validos(g0, g1, MASCARA, fwd, bwd)
    assert ok[~MASCARA].sum() == 0 and 0.05 < ok[MASCARA].mean() < 0.6
    assert not flow.pixels_validos(g0, g1, np.zeros_like(MASCARA), fwd, bwd).any()


def test_subida_por_altura():
    ys = np.arange(100, 200)
    r = dict(n=100, ys=ys, dy=-np.where(ys < 150, 4.0, 2.0))   # mais alto (y menor) sobe mais rápido
    f = flow.subida_por_altura(r, topo_y=200, faixa_px=50, min_px=10)
    assert [(x["altura0_px"], x["w"]) for x in f] == [(0, 2.0), (50, 4.0)]
    f2 = flow.subida_por_altura(r, topo_y=200, faixa_px=50, zoom=2.0, min_px=10)   # zoom 2: alturas pela metade
    assert [x["altura0_px"] for x in f2] == [0]


def test_intervalo_do_par():
    assert flow.k_do_par(30, 5, "curto") == 3 and flow.k_do_par(30, 5, "analise") == 6
    assert flow.k_do_par(2, 1, "curto") == 1 and flow.k_do_par(2, 1, "analise") == 2
    with pytest.raises(ValueError):
        flow.k_do_par(30, 5, "outro")


def test_movimento_em_video_com_camera(tmp_path):
    tex = textura(3)
    p = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (W, H))
    cams = [(i, 0) for i in range(8)]                       # câmera desliza 1 px/quadro para a direita
    for i in range(8):
        g = quadro(tex, 2 * i, -3 * i, cam=cams[i], envelope=False)
        w.write(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
    w.release()
    pares, alt = flow.movimento(p, [0, 2, 4], ["C1"], lambda q, pid: MASCARA, 10.0, 1, {0: 0, 2: 0, 4: 1},
                                cam_xy=lambda q: (100.0 + cams[q][0], 150.0), topo_y=lambda q, pid: 150.0,
                                mpp_de=lambda q: 0.5)
    assert len(pares) == 3 and (pares.cam_dx_px == 1).all()
    assert pares.vx_px_s.median() == pytest.approx(20, abs=4)   # 2 px/quadro × 10 fps, câmera descontada
    assert pares.w_px_s.median() == pytest.approx(30, abs=4)    # sobe 3 px/quadro
    assert pares.w_m_s.median() == pytest.approx(15, abs=2)
    assert len(alt) and (alt.w_px_s > 0).all()


def test_janelas_trechos_independentes():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(dict(t_s=np.r_[np.linspace(0, 4, 20), np.linspace(12, 14, 20)],
                           y=np.r_[10 + rng.normal(0, .3, 20), 20 + rng.normal(0, .3, 20)],
                           trecho=[0] * 20 + [1] * 20))
    tr = janelas.tendencia_por_trecho(df, "y")
    assert (tr.veredito == "sem tendência significativa").all()   # uma reta única veria "aumentando"
    res = janelas.resultado_geral(janelas.resumo_por_trecho(df, "y"), zooms={0: 1.0, 1: 1.72})
    c = res["comparacoes"].iloc[0]
    assert c.diferenca == pytest.approx(10, abs=0.5) and c.intervalo_s == pytest.approx(11, abs=0.01)
    assert c.razao_zoom == pytest.approx(1.72) and not c.compativel_2sigma
    assert res["combinacao"]["compativeis"] is False and "INCOMPATÍVEIS" in res["combinacao"]["nota"]


def test_combinar_e_n_efetivo():
    c = janelas.combinar([1.0, 1.2], [0.2, 0.2])
    assert c["media"] == pytest.approx(1.1) and c["sigma"] == pytest.approx(0.2 / np.sqrt(2)) and c["compativeis"]
    assert janelas.combinar([2.0, np.nan], [0.1, 0.1])["n"] == 1
    assert janelas.combinar([np.nan], [np.nan])["n"] == 0
    rng = np.random.default_rng(1)
    assert janelas.n_efetivo(rng.normal(size=400)) > 250
    ar = np.cumsum(rng.normal(size=400)) * 0 + np.convolve(rng.normal(size=440), np.ones(40) / 40, "valid")[:400]
    assert janelas.n_efetivo(ar) < 60                          # série muito correlacionada: poucas amostras independentes


def test_tendencia_exige_amostras_independentes():
    t = np.linspace(0, 1.6, 9)
    y = 100 + 30 * t + np.convolve(np.random.default_rng(3).normal(0, 1, 13), np.ones(5) / 5, "valid")
    tr = janelas.tendencia_por_trecho(pd.DataFrame(dict(t_s=t, y=y, trecho=0)), "y", min_n_eff=8)
    assert tr.veredito.iloc[0].startswith("amostra insuficiente")
    rng = np.random.default_rng(4)
    t2 = np.linspace(0, 300, 300)
    tr2 = janelas.tendencia_por_trecho(pd.DataFrame(dict(t_s=t2, y=100 - 0.05 * t2 + rng.normal(0, 1, 300), trecho=0)), "y")
    assert tr2.veredito.iloc[0] == "diminuindo"


def test_ruido_do_registro_e_concordancia():
    from pluma import camera
    rng = np.random.default_rng(5)
    t = np.linspace(0, 4, 21)
    r = camera.ruido_registro(10 * t + rng.normal(0, 0.5, 21), -5 * t ** 2 + rng.normal(0, 0.5, 21))   # trajetória suave + ruído 0,5 px
    assert 0.3 < r["sx"] < 0.8 and 0.3 < r["sy"] < 0.8 and r["n"] == 21
    assert np.isnan(camera.ruido_registro([1, 2], [1, 2])["sx"])
    pa = dict(por_trecho=pd.DataFrame(dict(trecho=[0, 1], media=[6.5, 2.6], ep=[0.5, 0.4])))
    pb = dict(por_trecho=pd.DataFrame(dict(trecho=[0, 1], media=[7.2, 1.0], ep=[0.5, 0.3])))
    c = janelas.concordancia(pa, pb, "farneback", "lk")
    assert list(c.concordam) == [True, False] and c.z.iloc[1] == pytest.approx(-3.2)


def test_tempo_de_renovacao_e_regra_de_duracao():
    m = np.zeros((200, 100), bool)
    m[20:180, 40:60] = True                                   # pluma vertical: 160 px de altura
    ext = flow.extensao_ao_longo(m, 0.0, 8.0)
    assert ext == pytest.approx(0.9 * 159, abs=2)             # entre os percentis 5 e 95
    assert flow.tempo_renovacao(ext, 0.0, 8.0) == pytest.approx(ext / 8)
    assert flow.extensao_ao_longo(m, 8.0, 0.0) == pytest.approx(0.9 * 19, abs=2)   # deitada: largura
    assert np.isnan(flow.tempo_renovacao(np.nan, 1, 1)) and np.isnan(flow.extensao_ao_longo(m, 0, 0))
    t = np.linspace(0, 4, 21)
    df = pd.DataFrame(dict(t_s=t, y=100 + 20 * t + np.random.default_rng(6).normal(0, 1, 21), trecho=0))
    tr = janelas.tendencia_por_trecho(df, "y", tau_s={0: 18.0}, min_n_eff=0)
    assert tr.veredito.iloc[0].startswith("inconclusivo") and tr.tau_s.iloc[0] == 18.0
