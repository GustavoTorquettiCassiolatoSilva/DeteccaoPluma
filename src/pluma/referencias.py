"""Referências PROPOSTAS (a revisar) e avaliação contra elas (guia §2, §3.1, §7).

Quando não há máscaras feitas à mão, gera propostas com o método mais cuidadoso disponível sem cliques humanos:
1. máscara de CONTRASTE de cor: pixels claros e pouco saturados (pluma branca) ou escuros (fumaça escura), ligados
   ao topo da chaminé e dentro da caixa do detector (dilatada);
2. cliques automáticos a partir dela: positivos nos máximos da transformada de distância (interior da pluma),
   negativos no fundo (céu e estruturas claras soltas) dentro da caixa;
3. SAM 2 (modo imagem) com esses cliques desenha a máscara final;
4. "revisão de bordas": IoU entre a máscara do SAM e a de contraste; IoU baixo = borda duvidosa, conferir primeiro.

Cada proposta é salva como f<quadro>.png + f<quadro>.json com status "PROPOSTA — REVISAR". Toda métrica contra
elas é PROVISÓRIA até o usuário revisar (`anotacao.abrir` refaz qualquer quadro). Viés: referência feita com o SAM
favorece métodos baseados no SAM; a máscara de contraste favorece limiares de cor.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

STATUS_PROPOSTA = "PROPOSTA — REVISAR"


def mascara_contraste(frame_rgb, caixa, topo_xy, clara=True, raio_topo_px=50, s_max=50, v_min=110, v_max=90,
                      dilata_caixa=0.10):
    """Pluma por cor dentro da caixa (dilatada) e LIGADA ao topo da chaminé.
    clara=True: pixels com saturação <= s_max e valor >= v_min (vapor branco); senão valor <= v_max (fumaça escura)."""
    H, W = frame_rgb.shape[:2]
    hsv = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2HSV)
    m = (hsv[..., 1] <= s_max) & (hsv[..., 2] >= v_min) if clara else hsv[..., 2] <= v_max
    x1, y1, x2, y2 = caixa
    dx, dy = dilata_caixa * (x2 - x1), dilata_caixa * (y2 - y1)
    lim = np.zeros((H, W), bool)
    lim[max(0, int(y1 - dy)):min(H, int(y2 + dy)), max(0, int(x1 - dx)):min(W, int(x2 + dx))] = True
    m &= lim
    m = ndi.binary_opening(m, iterations=2)
    lab, n = ndi.label(m)
    if not n:
        return m
    yy, xx = np.ogrid[:H, :W]
    perto = (xx - topo_xy[0]) ** 2 + (yy - topo_xy[1]) ** 2 <= raio_topo_px ** 2
    ids = set(np.unique(lab[perto & m])) - {0}
    out = np.isin(lab, list(ids)) if ids else np.zeros_like(m)
    return ndi.binary_fill_holes(out)


def cliques_automaticos(mask, caixa, n_pos=6, n_neg=6, sep_px=60, seed=0, fundo_valido=None):
    """Positivos nos máximos da transformada de distância da máscara (separados por sep_px); negativos no fundo dentro
    da caixa, longe da máscara (>= sep_px/2). Devolve (pontos [(x, y)], rótulos [1/0])."""
    rng = np.random.default_rng(seed)
    dt = ndi.distance_transform_edt(mask)
    pos = []
    cand = np.argsort(dt.ravel())[::-1]
    H, W = mask.shape
    for i in cand[:200000]:
        y, x = divmod(int(i), W)
        if dt[y, x] <= 2:
            break
        if all((x - a) ** 2 + (y - b) ** 2 >= sep_px ** 2 for a, b in pos):
            pos.append((x, y))
        if len(pos) >= n_pos:
            break
    fundo = ~ndi.binary_dilation(mask, iterations=max(1, sep_px // 2))
    if fundo_valido is not None:      # ex.: só céu de verdade (um negativo sobre a pluma estraga a máscara do SAM)
        fundo &= fundo_valido
    x1, y1, x2, y2 = (int(v) for v in caixa)
    sub = np.zeros_like(mask)
    sub[max(0, y1):min(H, y2), max(0, x1):min(W, x2)] = True
    ys, xs = np.nonzero(fundo & sub)
    neg = []
    if xs.size:
        for i in rng.permutation(xs.size)[:5000]:
            x, y = int(xs[i]), int(ys[i])
            if all((x - a) ** 2 + (y - b) ** 2 >= sep_px ** 2 for a, b in neg):
                neg.append((x, y))
            if len(neg) >= n_neg:
                break
    return [(float(x), float(y)) for x, y in pos + neg], [1] * len(pos) + [0] * len(neg)


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else np.nan


def propor(frame_rgb, quadro, caixa, topo_xy, segmentador, pasta, video=None, video_sha=None, clara=True, n_pos=10,
           sep_px=80, usar_caixa=True, **kw):
    """Gera e salva UMA referência proposta (f<quadro>.png/.json). Devolve dict com o resumo."""
    mc = mascara_contraste(frame_rgb, caixa, topo_xy, clara=clara, **kw)
    if mc.sum() < 50:
        return dict(quadro=int(quadro), ok=False, motivo="máscara de contraste vazia")
    hsv = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2HSV)
    ceu = hsv[..., 1] >= 100 if clara else hsv[..., 2] >= kw.get("v_max", 90) + 40   # fundo bem diferente da pluma
    pts, rot = cliques_automaticos(mc, caixa, n_pos=n_pos, sep_px=sep_px, fundo_valido=ceu)
    segmentador.set_image(frame_rgb, ("ref", str(video), int(quadro)))
    ys, xs = np.nonzero(mc)
    caixa_mc = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
    try:     # caixa da máscara de contraste + pontos: só pontos deixava partes grandes da pluma de fora (F2)
        ms = segmentador(pts, rot, caixa=caixa_mc) if usar_caixa else segmentador(pts, rot)
    except TypeError:
        ms = segmentador(pts, rot)
    if ms is None or not ms.any():
        return dict(quadro=int(quadro), ok=False, motivo="SAM 2 sem máscara")
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    nome = f"f{int(quadro):06d}"
    cv2.imwrite(str(pasta / f"{nome}.png"), ms.astype(np.uint8) * 255)
    cv2.imwrite(str(pasta / f"{nome}_contraste.png"), mc.astype(np.uint8) * 255)
    r = dict(quadro=int(quadro), ok=True, status=STATUS_PROPOSTA, pontos=pts, rotulos=rot, video=None if video is None else str(video),
             video_sha256=video_sha, area_px=int(ms.sum()), area_contraste_px=int(mc.sum()), iou_sam_contraste=iou(ms, mc),
             caixa=[float(v) for v in caixa], topo_xy=[float(v) for v in topo_xy], pluma_clara=bool(clara),
             metodo="SAM 2 (imagem) com caixa + cliques automáticos a partir da máscara de contraste (pluma.referencias)" if usar_caixa else "SAM 2 (imagem) com cliques automáticos a partir da máscara de contraste (pluma.referencias)",
             salvo_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    (pasta / f"{nome}.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
    return r


def status_referencias(pasta):
    """{quadro: status} das referências (json). Sem json ou sem 'status' = feita à mão (revisada)."""
    out = {}
    for p in sorted(Path(pasta).glob("f??????.json")):
        out[int(p.stem[1:])] = json.loads(p.read_text()).get("status", "revisada")
    return out


def folha_revisao(video, pasta, caminho, colunas=4):
    """Grade para o usuário aprovar/corrigir: recorte do quadro, contorno do SAM (vermelho), da máscara de contraste
    (amarelo) e cliques (verde +, vermelho x). Título: quadro, IoU SAM × contraste e status."""
    import matplotlib.pyplot as plt

    from .video import read_frame

    pasta = Path(pasta)
    js = sorted(pasta.glob("f??????.json"))
    if not js:
        return None
    nl = int(np.ceil(len(js) / colunas))
    fig, axes = plt.subplots(nl, colunas, figsize=(4.2 * colunas, 3.2 * nl), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, j in zip(axes.ravel(), js):
        r = json.loads(j.read_text())
        q = int(j.stem[1:])
        f = read_frame(video, q)
        ms = cv2.imread(str(pasta / f"f{q:06d}.png"), 0) > 0
        mc_p = pasta / f"f{q:06d}_contraste.png"
        x1, y1, x2, y2 = (int(v) for v in r.get("caixa", (0, 0, f.shape[1], f.shape[0])))
        pad = 40
        ys, xs = slice(max(0, y1 - pad), min(f.shape[0], y2 + pad)), slice(max(0, x1 - pad), min(f.shape[1], x2 + pad))
        ax.imshow(f[ys, xs])
        ax.contour(ms[ys, xs], [0.5], colors="red", linewidths=1)
        if mc_p.exists():
            ax.contour((cv2.imread(str(mc_p), 0) > 0)[ys, xs], [0.5], colors="yellow", linewidths=0.8)
        for (x, y), l in zip(r.get("pontos", []), r.get("rotulos", [])):
            ax.plot(x - xs.start, y - ys.start, "+" if l else "x", color="lime" if l else "red", ms=8, mew=2)
        iou_t = r.get("iou_sam_contraste")
        ax.set_title(f"quadro {q} | IoU SAM×contraste {iou_t:.2f}\n{r.get('status', 'revisada')}", fontsize=8,
                     color="darkred" if iou_t is not None and iou_t < 0.8 else "black")
    fig.suptitle("Referências PROPOSTAS — revisar (vermelho = SAM 2 com cliques automáticos; amarelo = contraste de cor)", fontsize=10)
    plt.tight_layout()
    fig.savefig(caminho, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return caminho


def avaliar_execucao(deteccoes_csv, pasta_ref, pluma=None):
    """IoU/precisão/recall das máscaras de uma execução (deteccoes.csv do notebook 02) contra as referências.
    Rotula 'provisória' se alguma referência ainda é proposta. Devolve (tabela, rotulo)."""
    from .anotacao import carregar_referencias
    from .plume_metrics import mask_scores
    from .video import load_mask_file

    refs = carregar_referencias(pasta_ref)
    st = status_referencias(pasta_ref)
    df = pd.read_csv(deteccoes_csv)
    if pluma is None:
        pluma = df.pluma.iloc[0]
    d = df[df.pluma == pluma].set_index("frame")
    rows = []
    for q, ref in sorted(refs.items()):
        a = d.arquivo.get(q) if q in d.index else None
        m = load_mask_file(a) if isinstance(a, str) else None
        m = np.zeros_like(ref) if m is None else m
        sem = bool(d.origem.get(q) == "semente") if "origem" in d and q in d.index else False
        rows.append(dict(quadro=q, analisado=q in d.index, semente=sem, status_ref=st.get(q, "revisada"),
                         **mask_scores(m, ref)))
    tab = pd.DataFrame(rows)
    rot = "provisória (referência não revisada)" if (tab.status_ref == STATUS_PROPOSTA).any() else "referências revisadas"
    return tab, rot


def main(argv=None):
    """python -m pluma.referencias <deteccoes.csv> <pasta de referências>: recalcula o IoU (use depois de revisar)."""
    import sys

    a = sys.argv[1:] if argv is None else argv
    if len(a) < 2:
        print(main.__doc__)
        return 2
    tab, rot = avaliar_execucao(a[0], a[1])
    print(f"IoU contra as referências ({rot}):")
    print(tab.round(3).to_string(index=False))
    ok = tab[tab.analisado & ~tab.semente]
    if len(ok):
        print(f"média fora das sementes: IoU {ok.IoU.mean():.3f} (n = {len(ok)}; mín {ok.IoU.min():.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
