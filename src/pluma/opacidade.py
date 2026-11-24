"""Opacidade da pluma pela lei de Beer-Lambert (E5c).

τ = −ln T, com T = I / I_céu: I é a luminância da pluma e I_céu a do céu que estaria atrás dela, estimada por uma
superfície quadrática ajustada (com pesos robustos) aos pixels de um anel em volta da pluma. Tudo em luminância
LINEAR (desfaz o gama sRGB; o gama real da câmera é desconhecido: limitação).

Vale para pluma que ABSORVE/escurece (fumaça escura contra o céu). Pluma mais clara que o céu (vapor branco,
espalhamento) tem T > 1: Beer-Lambert por transmitância não vale e o τ não tem sentido físico; nesse caso só o
contraste |I − I_céu| / I_céu é reportado (`diagnostico`).

Conservação: Σ τ × (área do pixel) sobre a pluma deve ser igual no original, no bicúbico e na super-resolução (pixel
ampliado ×s vale 1/s² do original). A SR que altera essa soma está inventando (ou apagando) opacidade e é rejeitada.
Limitações: gama e exposição automática da câmera, compressão do vídeo, céu não uniforme, nuvens atrás da pluma,
espalhamento (plumas brancas) e luz do sol na face da pluma.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi


def luminancia_linear(rgb):
    """Luminância relativa linear (sRGB -> linear, pesos Rec. 709), em [0, 1]."""
    c = rgb.astype(np.float32) / 255
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]


def ceu_em_volta(lum, mask, anel_px=(4, 30), iteracoes=5):
    """Céu de fundo estimado por superfície quadrática ajustada ao anel em volta da máscara (pesos de Tukey para tirar
    prédios/árvores do anel). Devolve (I_céu no quadro inteiro, dict com n do anel e resíduo robusto relativo)."""
    H, W = lum.shape
    fora = ndi.binary_dilation(mask, iterations=anel_px[1]) & ~ndi.binary_dilation(mask, iterations=anel_px[0])
    ys, xs = np.nonzero(fora)
    if xs.size < 20:
        return np.full((H, W), np.nan, np.float32), dict(n_anel=int(xs.size), residuo_rel=np.nan)
    sx, sy = W / 2, H / 2

    def base(x, y):
        x, y = (x - sx) / sx, (y - sy) / sy
        return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)

    A, b = base(xs.astype(np.float64), ys.astype(np.float64)), lum[ys, xs].astype(np.float64)
    w = np.ones_like(b)
    for _ in range(iteracoes):
        coef = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)[0]
        r = b - A @ coef
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-6
        u = r / (4.685 * s)
        w = np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0.0)
    yy, xx = np.mgrid[:H, :W]
    ceu = (base(xx.astype(np.float64), yy.astype(np.float64)) @ coef).astype(np.float32)
    return ceu, dict(n_anel=int(xs.size), residuo_rel=float(s / max(np.median(b), 1e-6)))


def diagnostico(lum, ceu, mask):
    """Fração da pluma mais clara que o céu e contraste mediano. Beer-Lambert só vale se a pluma é mais ESCURA."""
    m = mask & np.isfinite(ceu) & (ceu > 0)
    if not m.any():
        return dict(frac_clara=np.nan, contraste_mediano=np.nan, beer_lambert_valido=False, motivo="sem céu estimado")
    T = lum[m] / ceu[m]
    fc = float((T > 1).mean())
    ok = fc < 0.5
    return dict(frac_clara=fc, contraste_mediano=float(np.median(np.abs(T - 1))), beer_lambert_valido=ok,
                motivo="pluma mais escura que o céu" if ok else f"{fc:.0%} da pluma é MAIS CLARA que o céu (vapor/espalhamento): "
                "Beer-Lambert por transmitância não vale; só contraste")


def mapa_tau(lum, ceu, mask=None, t_min=1e-3):
    """τ = −ln(I / I_céu); T limitado a [t_min, 1] (T > 1 -> τ = 0: nada a absorver). Fora da máscara: NaN."""
    T = np.clip(lum / np.where(ceu > 0, ceu, np.nan), t_min, 1.0)
    tau = -np.log(T)
    if mask is not None:
        tau = np.where(mask, tau, np.nan)
    return tau.astype(np.float32)


def soma_tau(tau, area_pixel=1.0):
    """Σ τ × área do pixel (na unidade de área do pixel ORIGINAL se area_pixel = 1/s² para imagem ampliada ×s)."""
    return float(np.nansum(tau) * area_pixel)


def conservacao(somas, ref="original", tol=0.05):
    """{versão: Σ τ} -> {versão: dict(razao, passa)}; passa se |Σ/Σ_ref − 1| <= tol."""
    s0 = somas[ref]
    return {k: dict(soma=v, razao=v / s0 if s0 else np.nan, passa=bool(s0 and abs(v / s0 - 1) <= tol)) for k, v in somas.items()}


def semente_opacidade(tau_quadro, topo_xy, limiar=0.15, raio_topo_px=12, abertura=1):
    """Máscara automática (semente do SAM 2): τ >= limiar, ligada ao topo da chaminé, sem buracos."""
    m = np.nan_to_num(tau_quadro, nan=0.0) >= limiar
    if abertura:
        m = ndi.binary_opening(m, iterations=abertura)
    lab, n = ndi.label(m)
    if not n:
        return m
    H, W = m.shape
    yy, xx = np.ogrid[:H, :W]
    perto = (xx - topo_xy[0]) ** 2 + (yy - topo_xy[1]) ** 2 <= raio_topo_px ** 2
    ids = set(np.unique(lab[perto & m])) - {0}
    return ndi.binary_fill_holes(np.isin(lab, list(ids))) if ids else np.zeros_like(m)


def tau_do_quadro(rgb, regiao_mask, anel_px=(4, 30)):
    """τ no quadro inteiro, com o céu estimado em volta de `regiao_mask` (ex.: caixa ou máscara dilatada)."""
    lum = luminancia_linear(rgb)
    ceu, info = ceu_em_volta(lum, regiao_mask, anel_px)
    return mapa_tau(lum, ceu), lum, ceu, info


def ceu_envelope(lum, janela_frac=0.35, suave_frac=0.15):
    """Céu SEM máscara prévia (para semente automática): envelope superior local da luminância (dilatação cinza numa
    janela de janela_frac × largura) suavizado. Serve para fumaça ESCURA mais estreita que a janela; superestima o céu
    perto de nuvens claras e subestima onde não há céu (prédios)."""
    H, W = lum.shape
    k = max(3, int(janela_frac * W) | 1)
    env = ndi.grey_dilation(lum, size=(k, k))
    s = max(1.0, suave_frac * W)
    return cv2.GaussianBlur(env.astype(np.float32), (0, 0), s)
