"""Estimativa AUTOMÁTICA do topo da chaminé (saída da pluma) no 1º quadro, quando `topo_xy_px` não foi dado (F9).

1. Em n quadros do 1º trecho, uma máscara da pluma por quadro: detector + SAM 2 na caixa; se o detector não acha nada,
   a opacidade (fumaça escura: τ = −ln(I/I_céu), céu pelo envelope) restrita à metade de cima do quadro.
2. Persistência: fração dos quadros em que cada pixel está na máscara. Perto da saída a pluma é estável; longe dela,
   muda. Fica a região com persistência >= `p_min`.
3. A fonte é a PONTA MAIS FINA do esqueleto da região persistente (a pluma se alarga longe da chaminé); empate: a mais
   baixa. O resultado é uma PROPOSTA: a figura `topo_estimado.png` mostra o ponto para o usuário conferir, e
   `chamine.topo_xy_px` na config sempre vence.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def pontas_do_esqueleto(mask):
    """Pontas (y, x) do esqueleto da máscara (pixels do esqueleto com 1 vizinho)."""
    from skimage.morphology import skeletonize

    sk = skeletonize(mask)
    viz = ndi.convolve(sk.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") - sk
    ys, xs = np.nonzero(sk & (viz == 1))
    return list(zip(ys, xs)), sk


def topo_da_mascara(persistente, raio_px=20):
    """Ponta mais fina (menor espessura média num raio) do esqueleto; empate (±10%): a mais baixa. Devolve (x, y, info)."""
    m = ndi.binary_opening(persistente, iterations=2)
    lab, n = ndi.label(m)
    if not n:
        return None
    m = lab == (np.argmax(ndi.sum(m, lab, range(1, n + 1))) + 1)
    pontas, sk = pontas_do_esqueleto(m)
    if not pontas:
        ys, xs = np.nonzero(m)
        i = int(np.argmax(ys))
        return float(xs[i]), float(ys[i]), dict(metodo="ponto mais baixo (sem pontas no esqueleto)")
    dt = ndi.distance_transform_edt(m)
    yy, xx = np.nonzero(sk)
    cand = []
    for (y, x) in pontas:
        perto = (yy - y) ** 2 + (xx - x) ** 2 <= raio_px ** 2
        cand.append((float(np.mean(dt[yy[perto], xx[perto]])), -y, x, y))
    cand.sort()
    fino = cand[0][0]
    empate = [c for c in cand if c[0] <= fino * 1.1]
    e, _, x, y = min(empate, key=lambda c: c[1])        # a mais baixa (maior y)
    # o topo da chaminé fica logo abaixo da ponta: desce até a borda da máscara na vertical
    col = m[:, x]
    yb = y
    while yb + 1 < m.shape[0] and col[yb + 1]:
        yb += 1
    return float(x), float(yb), dict(metodo="ponta mais fina do esqueleto da região persistente", espessura_px=e,
                                     n_pontas=len(pontas))


def topo_pelo_eixo(persistente, frac_ponta=0.12):
    """Ponta mais ESTREITA ao longo do eixo principal (PCA) da maior região persistente: a pluma se alarga longe da
    chaminé. Na ponta escolhida, o topo é o pixel mais baixo da máscara perto da extremidade. Devolve (x, y, info)."""
    m = ndi.binary_opening(persistente, iterations=2)
    lab, n = ndi.label(m)
    if not n:
        return None
    m = lab == (np.argmax(ndi.sum(m, lab, range(1, n + 1))) + 1)
    ys, xs = np.nonzero(m)
    c = np.array([xs.mean(), ys.mean()])
    X = np.stack([xs - c[0], ys - c[1]], 1).astype(float)
    w, V = np.linalg.eigh(np.cov(X.T))
    eixo, perp = V[:, -1], V[:, 0]
    t, u = X @ eixo, X @ perp
    lo, hi = np.quantile(t, [frac_ponta, 1 - frac_ponta])
    esp = {}
    for nome, sel in (("min", t <= lo), ("max", t >= hi)):
        esp[nome] = float(np.quantile(u[sel], 0.95) - np.quantile(u[sel], 0.05)) if sel.sum() > 5 else np.inf
    ponta = min(esp, key=esp.get)
    # extremo da ponta estreita AO LONGO DO EIXO (1% mais extremo): é por ali que a pluma sai da chaminé
    sel = t <= np.quantile(t, 0.01) if ponta == "min" else t >= np.quantile(t, 0.99)
    return float(np.median(xs[sel])), float(np.max(ys[sel])), dict(metodo="extremo da ponta mais estreita do eixo principal da região persistente",
                                                                   espessuras_px=esp, alongamento=float(np.sqrt(w[-1] / max(w[0], 1e-9))))


def _sem_bordas(m, bordas=("esquerda", "direita", "baixo")):
    """Remove componentes que tocam as bordas laterais/de baixo (árvores, prédios, chão): a pluma sai de cima da chaminé."""
    lab, n = ndi.label(m)
    tocam = set()
    if "esquerda" in bordas:
        tocam |= set(np.unique(lab[:, 0]))
    if "direita" in bordas:
        tocam |= set(np.unique(lab[:, -1]))
    if "baixo" in bordas:
        tocam |= set(np.unique(lab[-1, :]))
    tocam.discard(0)
    return m & ~np.isin(lab, list(tocam))


def mascaras_iniciais(quadros_rgb, detector=None, segmentador=None, prompt="interior"):
    """Uma máscara por quadro: detector + SAM 2; sem detecção, opacidade na metade de cima. Devolve (lista, fonte)."""
    from . import opacidade as op
    from .segmentation import segment_in_box

    out, fontes = [], []
    for f in quadros_rgb:
        m, fonte = None, None
        if detector is not None:
            ds = detector.detect_all(f)
            if ds:
                d = max(ds, key=lambda d: d.conf)
                m = d.mask if d.mask is not None else (segment_in_box(f, d.box, segmentador, prompt) if segmentador is not None else None)
                fonte = "deteccao"
        if m is None or not m.any() or m.mean() > 0.35:
            lum = op.luminancia_linear(f)
            tau = op.mapa_tau(lum, op.ceu_envelope(lum))
            tau[int(0.6 * f.shape[0]):, :] = 0
            m = ndi.binary_opening(np.nan_to_num(tau) >= 0.25, iterations=2)   # sem escolher componente: a persistência decide
            fonte = "opacidade"
        if m is not None and m.any():
            out.append(m.astype(bool))
            fontes.append(fonte)
    return out, fontes


def estimar_topo(quadros_rgb, detector=None, segmentador=None, p_min=0.6):
    """(x, y, info) do topo estimado no sistema do 1º quadro da lista (quadros próximos: câmera ~parada)."""
    ms, fontes = mascaras_iniciais(quadros_rgb, detector, segmentador)
    if len(ms) < 2:
        return None, dict(motivo=f"só {len(ms)} máscara(s) inicial(is): não dá para estimar; defina chamine.topo_xy_px")
    P = np.mean(ms, axis=0)
    r = topo_pelo_eixo(_sem_bordas(P >= p_min))       # árvores/prédios que tocam as bordas saem DEPOIS da persistência
    if r is None:
        return None, dict(motivo="região persistente vazia; defina chamine.topo_xy_px")
    x, y, info = r
    info.update(n_mascaras=len(ms), fontes=sorted(set(fontes)), p_min=p_min)
    return (x, y), dict(info, persistencia=P)


def figura(quadro_rgb, xy, info, caminho):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 7 * quadro_rgb.shape[0] / quadro_rgb.shape[1]))
    ax.imshow(quadro_rgb)
    if "persistencia" in info:
        ax.contour(info["persistencia"], [info.get("p_min", 0.6)], colors="yellow", linewidths=1)
    if xy is not None:
        ax.plot(*xy, "r+", ms=25, mew=3)
    ax.set_title(f"topo da chaminé ESTIMADO (conferir!) {tuple(round(v) for v in xy) if xy else ''}\n"
                 f"{info.get('metodo', info.get('motivo', ''))}; amarelo = região persistente", fontsize=9)
    ax.axis("off")
    fig.savefig(caminho, dpi=90, bbox_inches="tight")
    plt.close(fig)
    return caminho


def estimar_topo_fluxo(pares_rgb, y0_fundo=0.6, pct_mov=90, frac_montante=0.03):
    """Topo da chaminé pelo MOVIMENTO (2º método, independente da largura e da cor): a fumaça nasce na fonte e se
    afasta dela. Para cada par de quadros próximos: fluxo de Farnebäck numa imagem passa-alta, menos o deslocamento da
    câmera (correlação de fase no fundo, y >= y0_fundo·H); média da magnitude nos pares; região que mais se move (acima do
    fundo); direção média do movimento; a fonte é a ponta MAIS A MONTANTE dessa região (menor projeção na direção do
    movimento). Devolve ((x, y), info) ou (None, info)."""
    import cv2

    from .flow import farneback, passa_alta, to_gray

    mags, vs = [], []
    for a, b in pares_rgb:
        ga, gb = to_gray(a), to_gray(b)
        H, W = ga.shape
        y0 = int(y0_fundo * H)
        (dx, dy), _ = cv2.phaseCorrelate(ga[y0:].astype(np.float32), gb[y0:].astype(np.float32))
        fl = farneback(passa_alta(ga, 0.025 * max(H, W)), passa_alta(gb, 0.025 * max(H, W)))
        fl[..., 0] -= dx
        fl[..., 1] -= dy
        mags.append(np.hypot(fl[..., 0], fl[..., 1]))
        vs.append(fl)
    if not mags:
        return None, dict(motivo="sem pares de quadros")
    M = np.mean(mags, axis=0)
    H, W = M.shape
    M[int(y0_fundo * H):] = 0                                  # fundo (prédios/chão) fora
    mov = M >= np.percentile(M[: int(y0_fundo * H)], pct_mov)
    mov = ndi.binary_closing(ndi.binary_opening(mov, iterations=2), iterations=5)
    lab, n = ndi.label(mov)
    if not n:
        return None, dict(motivo="nenhuma região em movimento")
    reg = lab == (np.argmax(ndi.sum(mov, lab, range(1, n + 1))) + 1)
    V = np.mean(vs, axis=0)
    d = np.array([np.median(V[..., 0][reg]), np.median(V[..., 1][reg])])
    if not np.hypot(*d):
        return None, dict(motivo="movimento sem direção")
    d = d / np.hypot(*d)
    ys, xs = np.nonzero(reg)
    proj = xs * d[0] + ys * d[1]
    sel = proj <= np.quantile(proj, frac_montante)
    xy = (float(np.median(xs[sel])), float(np.median(ys[sel])))
    return xy, dict(metodo="ponta a montante da região em movimento (fluxo óptico, câmera descontada)",
                    direcao_movimento=[float(d[0]), float(d[1])], persistencia=reg.astype(float), p_min=0.5)


def medir_pluma(quadros_rgb, detector=None, segmentador=None, topo_xy=None, raio_frac=0.06):
    """Tamanho da pluma (lado MENOR da caixa da máscara, px) em quadros do 1º trecho, SEMPRE (com ou sem topo dado):
    máscaras iniciais (detector + SAM 2; sem detecção, opacidade). Com topo_xy, só a parte ligada ao topo (até
    raio_frac × maior lado do quadro). Devolve (lado mediano ou None, info)."""
    ms, fontes = mascaras_iniciais(quadros_rgb, detector, segmentador)
    lados = []
    for m in ms:
        if topo_xy is not None:
            H, W = m.shape
            lab, n = ndi.label(m)
            yy, xx = np.ogrid[:H, :W]
            perto = (xx - topo_xy[0]) ** 2 + (yy - topo_xy[1]) ** 2 <= (raio_frac * max(H, W)) ** 2
            ids = set(np.unique(lab[perto & m])) - {0}
            if not ids:
                continue
            m = np.isin(lab, list(ids))
        ys, xs = np.nonzero(m)
        if xs.size:
            lados.append(float(min(np.ptp(xs), np.ptp(ys)) + 1))
    if not lados:
        return None, dict(n_mascaras=len(ms), fontes=sorted(set(fontes)),
                          motivo="nenhuma máscara inicial" + (" ligada ao topo da chaminé" if topo_xy is not None and ms else "") +
                                 " (detecção e opacidade falharam)")
    return float(np.median(lados)), dict(n_mascaras=len(lados), fontes=sorted(set(fontes)), lados_px=lados)


def estimar_base(quadro_rgb, topo_xy, comprimento_min_frac=0.06, frac_cor_min=0.6, tol_cor=45.0, faixa_chao_frac=0.03):
    """Base da chaminé (onde ela encontra o chão) a partir do topo, no MESMO quadro.

    1. Chão = região ligada à borda de baixo do quadro com a cor da faixa de baixo (grama, asfalto), tolerância
       `tol_cor` (RGB). A linha do chão sob a chaminé é o topo dessa região na coluna do topo.
    2. A base só é ACEITA se a cor da chaminé (amostrada logo abaixo do topo) aparece em >= `frac_cor_min` das linhas
       entre o topo e a linha do chão, numa faixa estreita em volta da coluna (a chaminé desce inteira até o chão), se
       a estrutura visível tem >= `comprimento_min_frac` da altura do quadro e se o chão aparece acima da borda de baixo.
       Chaminé escondida atrás de um prédio (cor diferente entre o topo e o chão) é recusada: melhor sem base que com
       base errada (a do prédio na frente).
    Uma estrutura de treliça (Moorburg) passa porque as partes escuras se repetem até o chão. É uma PROPOSTA: a figura
    `base_estimada.png` mostra o ponto e `chamine.base_xy_px` na config sempre vence. Devolve (xy ou None, info)."""
    H, W = quadro_rgb.shape[:2]
    x0, y0 = int(round(topo_xy[0])), int(round(topo_xy[1]))
    if not (0 <= x0 < W and 0 <= y0 < H - 3):
        return None, dict(motivo="topo fora do quadro")
    img = quadro_rgb.astype(np.float32)
    meia = max(3, int(round(0.012 * max(W, H))))         # meia largura da faixa da chaminé
    a, b = min(H - 1, y0 + max(2, int(0.01 * H))), min(H, y0 + max(6, int(0.03 * H)))
    cor_ch = np.median(img[a:b, max(0, x0 - 2):x0 + 3].reshape(-1, 3), axis=0)
    # chão ligado à borda de baixo
    import cv2

    nb = max(3, int(faixa_chao_frac * H))
    suave = cv2.GaussianBlur(img, (0, 0), max(1.0, 0.012 * H))     # tira a textura do chão (grama, cascalho)
    cor_chao = np.median(suave[H - nb:].reshape(-1, 3), axis=0)
    parecido = np.linalg.norm(suave - cor_chao, axis=2) < tol_cor
    lab, _ = ndi.label(ndi.binary_opening(parecido, iterations=1))
    ids = set(np.unique(lab[H - nb:])) - {0}
    chao = np.isin(lab, list(ids)) if ids else np.zeros((H, W), bool)
    cols = range(max(0, x0 - meia), min(W, x0 + meia + 1))
    tops = []
    for c in cols:
        y = H - 1
        while y > y0 and chao[y, c]:
            y -= 1
        tops.append(y + 1)
    yg = float(np.median(tops))
    info = dict(cor_chamine=[round(float(v)) for v in cor_ch], cor_chao=[round(float(v)) for v in cor_chao], linha_chao_y=yg,
                faixa_px=meia)
    if yg >= H - nb or yg >= H - 2:
        return None, dict(info, motivo="não há chão visível sob a chaminé (a estrutura vai até a borda de baixo)")
    if yg - y0 < comprimento_min_frac * H:
        return None, dict(info, motivo=f"chão logo abaixo do topo ({yg - y0:.0f} px < {comprimento_min_frac:.0%} da altura): base escondida")
    # chão ACIMA da linha achada (chão com textura forte quebrado em pedaços): linha do chão errada -> recusa
    fs = suave[y0 + 1:int(yg), max(0, x0 - meia):min(W, x0 + meia + 1)]
    cara_chao = float((np.linalg.norm(np.median(fs, axis=1) - cor_chao, axis=1) < tol_cor).mean()) if fs.size else 0.0
    info["frac_linhas_cara_de_chao"] = round(cara_chao, 2)
    if cara_chao > 0.15:
        return None, dict(info, motivo=f"{cara_chao:.0%} da faixa entre o topo e a linha do chão parece chão: linha do chão incerta")
    faixa = img[y0 + 1:int(yg), max(0, x0 - meia):min(W, x0 + meia + 1)]
    perto = (np.linalg.norm(faixa - cor_ch, axis=2) < tol_cor).any(axis=1)
    frac = float(perto.mean()) if perto.size else 0.0
    info["frac_linhas_cor_chamine"] = round(frac, 2)
    if frac < frac_cor_min:
        return None, dict(info, motivo=f"a cor da chaminé some entre o topo e o chão ({frac:.0%} das linhas < {frac_cor_min:.0%}): "
                                       "base provavelmente escondida (prédio, árvore)")
    return (float(x0), yg), dict(info, metodo="linha do chão sob a chaminé, com a cor da chaminé contínua até ela",
                                 altura_visivel_px=round(yg - y0, 1))


def figura_base(quadro_rgb, topo_xy, base_xy, info, caminho):
    """Figura para conferir a base estimada (cruz azul) e o topo (cruz vermelha)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 8 * quadro_rgb.shape[0] / quadro_rgb.shape[1] + 0.6))
    ax.imshow(quadro_rgb)
    ax.plot(*topo_xy, "r+", ms=18, mew=2, label="topo")
    if base_xy is not None:
        ax.plot(*base_xy, "c+", ms=18, mew=2, label="base ESTIMADA")
        ax.plot([topo_xy[0], base_xy[0]], [topo_xy[1], base_xy[1]], "c--", lw=1)
    ax.legend(loc="upper left")
    ax.set_title(("base da chaminé ESTIMADA: conferir (chamine.base_xy_px na config vence)" if base_xy is not None
                  else f"base NÃO estimada: {info.get('motivo')}"), fontsize=9)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(caminho, dpi=80)
    plt.close(fig)
    return caminho
