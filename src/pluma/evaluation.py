"""Avaliação do detector: precisão/recall com caixas anotadas e taxa de falsos positivos em negativos."""
from __future__ import annotations

import cv2
import pandas as pd


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def evaluate_detector(detector, items, iou_thr=0.5):
    """items: dicts com `path`, `box` (x1,y1,x2,y2) ou None (negativo: imagem SEM pluma) e tags livres
    (ex.: iluminacao, distancia, fundo). Uma linha por imagem."""
    rows = []
    for it in items:
        img = cv2.cvtColor(cv2.imread(str(it["path"])), cv2.COLOR_BGR2RGB)
        det = detector(img)
        gt = it.get("box")
        iou = box_iou(det.box, gt) if (det is not None and gt is not None) else 0.0
        rows.append(dict(
            path=str(it["path"]), negativo=gt is None, detectou=det is not None,
            conf=None if det is None else det.conf, iou_caixa=iou,
            tp=gt is not None and iou >= iou_thr, fp=det is not None and (gt is None or iou < iou_thr),
            fn=gt is not None and (det is None or iou < iou_thr), **{k: v for k, v in it.items() if k not in ("path", "box")},
        ))
    return pd.DataFrame(rows)


def summarize(df, by=None):
    """Precisão, recall, IoU médio das caixas e taxa de falso positivo nas imagens negativas."""
    def one(g):
        tp, fp, fn = int(g.tp.sum()), int(g.fp.sum()), int(g.fn.sum())
        neg = g[g.negativo]
        return pd.Series(dict(
            n=len(g), precisao=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
            iou_medio=g.loc[~g.negativo, "iou_caixa"].mean(),
            fp_em_negativos=float(neg.detectou.mean()) if len(neg) else float("nan")))
    return one(df) if by is None else df.groupby(by).apply(one)
