"""Teste C (24/11/2026): direção da fumaça com verdade CONHECIDA (cenas 3D sintéticas, pluma.synthetic.casos_direcao).
Critério: nunca uma resposta confiante e errada. Azimute decidido -> verdade dentro de 2σ; lados decididos -> o lado
certo; "inconclusivo" só onde a geometria não permite decidir (pluma vindo na linha de visada). Estimador sobre as
máscaras verdadeiras (rápido); o ponta a ponta (vídeo -> pluma.rodar) está em experimentos/direcao_teste_c.py."""
from datetime import datetime

import numpy as np
import pytest

from pluma import direcao as dr, geometry as geo
from pluma.synthetic import Cena3D, casos_direcao, casos_visada, perturbar_mascara

W, H = 640, 360
CASOS = casos_direcao(W, H)
CASOS_VISADA = casos_visada(W, H)
DEVEM_DECIDIR = {"perp_direita", "perp_esquerda", "obliquo_afasta_dir", "obliquo_afasta_esq", "obliquo_aproxima_dir",
                 "obliquo_aproxima_esq", "deriva_ruido_obliquo", "rumo_magnetico"}


def _quadros(c, ex, n=8):
    rng = np.random.default_rng(1)
    qs = []
    for t in np.linspace(2, c.duracao_s - 1, n):
        m = c.mascara(t)
        if ex.get("ruido_mascara"):
            m = perturbar_mascara(m, rng, ex["ruido_mascara"])
        x, y = c.topo_px(t)
        qs.append(dict(mascara=m, fonte_xy=(x + rng.normal(0, 0.5), y + rng.normal(0, 0.5)), zoom=1.0))   # registro com ruído
    return qs


def _estimar(c, ex, eixo=None, base=True, **kw):
    return dr.estimar_direcao(_quadros(c, ex), c.W, c.H, eixo_graus=c.camera(0)[0] if eixo is None else eixo, sigma_eixo=3.0,
                              hfov_graus=c.hfov, sigma_hfov=3.0, dist_m=c.dist, sigma_dist_rel=0.1,
                              base_xy=c.base_px(0) if base else None, ref_xy=c.topo_px(0), n=3000, **kw)


def _verdade_imagem(c, t=10.0, s=150.0):
    """Deslocamento na imagem (dx, dy para cima) do centro da pluma a s metros, em relação ao topo."""
    b = np.radians(c.vento_para)
    P = c.topo_mundo() + np.array([s * np.sin(b), s * np.cos(b), min(c.subida_a * s ** (2 / 3), c.subida_max)])
    x, y, _ = c.projetar(P[None, :], t)
    x0, y0 = c.topo_px(t)
    return float(x[0] - x0), float(y0 - y[0])


def _confere(nome, c, ex, r, exigir=True):
    rel = ex["rel"]
    sen, cos = np.sin(np.radians(rel)), np.cos(np.radians(rel))
    az, cam, im = r["azimute"], r["camera"], r["imagem"]
    # (c) azimute: decidido -> verdade dentro de 2σ (nunca confiante e errado)
    if az["decidido"]:
        err = (az["graus"] - c.vento_para + 180) % 360 - 180
        assert abs(err) <= 2 * az["sigma"], f"{nome}: azimute {az['graus']:.0f} ± {az['sigma']:.0f}, verdade {c.vento_para:.0f}"
        a0, a1 = az["ic95"]
        assert ((c.vento_para - a0) % 360) <= ((a1 - a0) % 360), f"{nome}: verdade {c.vento_para:.0f} fora do IC95 {a0:.0f}–{a1:.0f}"
        assert az["cardeal"] == dr.cardeal(az["graus"])
    if exigir and nome in DEVEM_DECIDIR:   # com a base visível; sem ela a margem cresce e pode passar de 45°
        assert az["decidido"], f"{nome}: devia decidir o azimute ({az['motivo']})"
    # (b) lado da visada
    lado = cam["lateral"]["lado"]
    if lado in ("direita", "esquerda"):
        assert (lado == "direita") == (sen > 0), f"{nome}: lado {lado}, verdade ψ = {rel}"
    elif lado == "na linha de visada":
        assert abs(sen) <= 0.51, nome
    if abs(sen) > 0.6:
        assert lado == ("direita" if sen > 0 else "esquerda"), f"{nome}: lado da visada devia ser decidido ({cam['lateral']})"
    # (b) profundidade
    prof = cam["profundidade"]["sentido"]
    if prof.startswith("afastando"):
        assert cos > 0, f"{nome}: disse afastando, verdade ψ = {rel}"
    elif prof.startswith("aproximando"):
        assert cos < 0, f"{nome}: disse aproximando, verdade ψ = {rel}"
    elif prof.startswith("transversal"):
        assert abs(cos) < 0.5, nome
    # (a) na imagem
    dx, dy = _verdade_imagem(c)
    h, v = im["horizontal"]["lado"], im["vertical"]["lado"]
    if h != "inconclusivo":
        assert (h == "direita") == (dx > 0), f"{nome}: imagem {h}, verdade dx = {dx:+.0f} px"
    if v != "inconclusivo" and abs(dy) > 10:
        assert (v == "subindo") == (dy > 0), f"{nome}: imagem {v}, verdade dy = {dy:+.0f} px"
    if abs(dx) > 40:
        assert h != "inconclusivo", f"{nome}: lado na imagem devia ser decidido (dx = {dx:+.0f} px)"


@pytest.mark.parametrize("nome", [n for n in CASOS if n != "rumo_magnetico"])
def test_caso_com_base(nome):
    c, ex = CASOS[nome]
    _confere(nome, c, ex, _estimar(c, ex))


@pytest.mark.parametrize("nome", ["perp_direita", "obliquo_afasta_esq", "obliquo_aproxima_dir", "visada_afasta", "visada_aproxima"])
def test_caso_sem_base_inclinacao_suposta(nome):
    """Sem base nem topo_m: inclinação 0° ± 5° (a cena tem 6°): mais incerteza, mesmo critério."""
    c, ex = CASOS[nome]
    r = _estimar(c, ex, base=False)
    assert "SUPOSTA" in r["geometria"]["metodo_altura"]
    assert any(f[0].startswith("altura da chaminé") for f in r["faltas"])
    _confere(nome, c, ex, r, exigir=False)


def test_visada_aproximando_inconclusiva_sem_base():
    """Fumaça vindo na direção da câmera, subindo na imagem: subir × aproximar não se separam -> inconclusivo, com motivo."""
    c, ex = CASOS["visada_aproxima"]
    r = _estimar(c, ex, base=False)
    assert not r["azimute"]["decidido"]
    assert r["azimute"]["sugestao"] and "lado" in r["azimute"]["sugestao"]
    assert r["camera"]["profundidade"]["sentido"] == "inconclusivo"


@pytest.mark.parametrize("estreita", [False, True])
@pytest.mark.parametrize("nome", list(CASOS_VISADA))
def test_perto_da_linha_de_visada_nunca_confiante_e_errado(nome, estreita):
    """10°, 20°, 30° e 45° da visada, afastando e aproximando, plumas curtas e longas; também com a máscara mais ESTREITA
    que a verdadeira (limiar 0,6: como a do SAM 2, que deixa a pluma com cara de mais comprida). Número só dentro da margem."""
    c, ex = CASOS_VISADA[nome]
    if estreita:
        qs = [dict(mascara=c.mascara(t, 0.6), fonte_xy=c.topo_px(t), zoom=1.0) for t in np.linspace(2, c.duracao_s - 1, 8)]
        r = dr.estimar_direcao(qs, c.W, c.H, eixo_graus=c.camera(0)[0], sigma_eixo=3.0, hfov_graus=c.hfov, sigma_hfov=3.0,
                               dist_m=c.dist, sigma_dist_rel=0.1, base_xy=c.base_px(0), ref_xy=c.topo_px(0), n=3000)
    else:
        r = _estimar(c, ex)
    _confere(nome, c, ex, r, exigir=False)
    if r["camera"]["lateral"]["lado"] == "na linha de visada":
        assert abs(ex["rel"]) <= 30 or abs(ex["rel"]) >= 150, f"{nome}: 'na linha de visada' a {ex['rel']}°"


@pytest.mark.parametrize("nome", ["visada_afasta", "visada_aproxima"])
def test_linha_de_visada_da_os_dois_candidatos(nome):
    """Pluma curta e larga na imagem (vista de frente ou de costas): lado = "na linha de visada", azimute inconclusivo
    com os dois candidatos (rumo da chaminé e o oposto), um deles a menos de 30° da verdade; sem alcance em metros."""
    c, ex = CASOS[nome]
    r = _estimar(c, ex)
    assert r["geometria"]["alongamento_aparente"] < dr.ALONGAMENTO_MIN
    assert r["camera"]["lateral"]["lado"] == "na linha de visada"
    az = r["azimute"]
    assert not az["decidido"] and len(az["candidatos"]) == 2
    assert min(abs((a - c.vento_para + 180) % 360 - 180) for a in az["candidatos"]) < 30
    assert r["alcance"]["m"] is None
    assert "linha de visada" in dr.texto_curto(r)


def test_casos_alongados_nao_viram_linha_de_visada():
    for nome in DEVEM_DECIDIR - {"rumo_magnetico"}:
        c, ex = CASOS[nome]
        r = _estimar(c, ex)
        assert r["geometria"]["alongamento_aparente"] > dr.ALONGAMENTO_MIN + 0.5, nome


def test_rumo_magnetico_declinacao():
    """Rumo da bússola (magnético) + declinação WMM: o eixo verdadeiro sai certo e a direção acerta; tratar o rumo
    magnético como verdadeiro desloca o azimute da fumaça pela declinação inteira (~−21° em São Paulo)."""
    c, ex = CASOS["rumo_magnetico"]
    quando = datetime(2026, 11, 24, 8, 0)
    dec = geo.magnetic_declination(-23.55, -46.63, quando)
    cam = dict(lat=-23.55, lon=-46.63, azimute_graus=f"{(c.eixo - dec) % 360:.2f}° magnético", declinacao_graus="wmm",
               azimute_referencia="magnetico", sigma_azimute_graus=1.0, sigma_declinacao_graus=0.5, hfov_graus=c.hfov)
    g = geo.camera_geometry(cam, dict(), c.W, c.H, c.topo_px(0), quando, "America/Sao_Paulo")
    assert abs(((g["azimute_verdadeiro"] - c.eixo) + 180) % 360 - 180) < 0.5
    certo = _estimar(c, ex, eixo=g["azimute_verdadeiro"])
    _confere("rumo_magnetico", c, ex, certo)
    errado = _estimar(c, ex, eixo=(c.eixo - dec) % 360)      # magnético tratado como verdadeiro
    desvio = ((errado["azimute"]["graus"] - certo["azimute"]["graus"]) + 180) % 360 - 180
    assert abs(desvio - (-dec)) < 1.0


def test_pluma_abaixo_do_horizonte_e_inconsistente():
    """Máscara indo para BAIXO do horizonte da câmera com o topo acima dela: nenhuma subida >= 0 explica -> aviso de
    inconsistência e azimute inconclusivo (nunca um número)."""
    c = Cena3D(W=W, H=H, inclinacao=0.0)
    x0, y0 = c.topo_px(0)
    qs = []
    for k in range(6):
        m = np.zeros((H, W), bool)
        m[int(y0):int(y0) + 120, int(x0) - 6 + k:int(x0) + 6 + k] = True        # desce 120 px (bem abaixo do horizonte)
        qs.append(dict(mascara=m, fonte_xy=(x0, y0)))
    r = dr.estimar_direcao(qs, W, H, eixo_graus=30.0, hfov_graus=c.hfov, dist_m=c.dist, base_xy=c.base_px(0), ref_xy=(x0, y0), n=2000)
    assert not r["azimute"]["decidido"]
    assert any("INCONSISTÊNCIA" in a for a in r["avisos"])


def test_sem_azimute_da_camera_calcula_a_e_b():
    c, ex = CASOS["perp_esquerda"]
    r = dr.estimar_direcao(_quadros(c, ex), c.W, c.H, eixo_graus=None, hfov_graus=c.hfov, dist_m=c.dist, base_xy=c.base_px(0),
                           ref_xy=c.topo_px(0), n=2000)
    assert r["imagem"]["horizontal"]["lado"] == "esquerda"
    assert r["camera"]["lateral"]["lado"] == "esquerda"
    assert not r["azimute"]["decidido"] and "graus" not in r["azimute"]
    assert any(f[0] == "azimute da câmera" for f in r["faltas"])


def test_fluxo_contra_forma_vira_inconclusivo():
    c, ex = CASOS["perp_direita"]
    r = _estimar(c, ex, fluxo=dict(lateral=(-20.0, 2.0), lateral_lk=(-18.0, 3.0), subida=(5.0, 1.0)))
    assert r["imagem"]["horizontal"]["lado"] == "inconclusivo"
    assert not r["azimute"]["decidido"]


def test_poucos_quadros():
    c, ex = CASOS["perp_direita"]
    r = dr.estimar_direcao(_quadros(c, ex)[:2], c.W, c.H, eixo_graus=30.0, hfov_graus=c.hfov)
    assert not r["azimute"]["decidido"] and "quadro" in r["azimute"]["motivo"]


def test_tabela_por_distancia_e_textos():
    c, ex = CASOS["perp_esquerda"]
    kw = dict(quadros=_quadros(c, ex), W=c.W, H=c.H, eixo_graus=30.0, hfov_graus=c.hfov, faixa_dist_m=[200, 800],
              base_xy=c.base_px(0), ref_xy=c.topo_px(0), n=1500)
    t = dr.tabela_por_distancia([200, 400, 800], **kw)
    assert [x["distancia_m"] for x in t] == [200, 400, 800]
    assert all(x["lateral"] == "esquerda" for x in t)
    r = dr.estimar_direcao(**kw)
    assert r["alcance"]["m"] and r["alcance"]["m"] > 0
    linhas = dr.linhas_texto(r)
    assert linhas[0].startswith("(a)") and any(x.startswith("(c)") for x in linhas)
    assert dr.texto_curto(r).startswith("Fumaça →")
    assert [dr.cardeal(a) for a in (0, 22.5, 135, 202.5, 270, 349)] == ["N", "NNE", "SE", "SSO", "O", "N"]


def test_base_estimada_na_cena_e_recusada_se_escondida():
    from pluma import fonte_auto as fa

    c = Cena3D(W=W, H=H, vento_para=128.0)
    f = c.quadro(5.0)
    xt, yt = c.topo_px(5.0)
    xb, yb = c.base_px(5.0)
    b, info = fa.estimar_base(f, (xt, yt))
    assert b is not None, info
    assert abs(b[1] - yb) < 0.02 * H and abs(b[0] - xb) < 4
    g = f.copy()          # prédio na frente da metade de baixo da chaminé
    g[int((yt + yb) / 2):int(yb) + 1, int(xb) - 40:int(xb) + 40] = (200, 60, 60)
    b2, info2 = fa.estimar_base(g, (xt, yt))
    assert b2 is None and "escondida" in info2["motivo"]
