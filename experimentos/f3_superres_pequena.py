"""F3: SR quando a pluma ocupa POUCOS pixels (Moorburg degradado ×16 -> pluma com ~25-30 px de lado menor).
BR16 (120x68 px, H.264) -> ×4 por bicúbico ou SwinIR (480x270) -> YOLO + SAM 2 -> máscara ampliada ao original -> IoU
contra a referência PROPOSTA. Uso: .venv/bin/python experimentos/f3_superres_pequena.py <results/superres-...>"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from pluma import config, paths, segmentation as seg, superres as sr, video as vid
from pluma.plume_metrics import mask_scores

root = paths.project_root()
paths.load_dotenv(root)
OUT = Path(sys.argv[1])
cfg = config.carregar("config/teste_moorburg.yaml")
V, REF = cfg["video"]["arquivo"], Path(cfg["analise"]["referencia_dir"])
det, _ = seg.build_detector(cfg["deteccao"], api_key=os.environ.get("ROBOFLOW_API_KEY"))
sam = seg.build_segmenter(cfg["segmentacao"], root / "modelos")
swin = sr.carregar("swinir", root / "modelos")
Q = [120, 570, 1020, 1470, 1920, 2370]
hr = {q: vid.read_frame(V, q) for q in Q}
br = dict(zip(Q, sr.comprimir_h264([sr.degradar(hr[q], 16, 1.6) for q in Q], crf=28, fps=1)))
rows = []
for q in Q:
    ref = cv2.imread(str(REF / f"f{q:06d}.png"), 0) > 0
    ys, xs = np.nonzero(cv2.resize(ref.astype(np.uint8), br[q].shape[1::-1], interpolation=cv2.INTER_AREA))
    lado = min(np.ptp(xs), np.ptp(ys)) + 1 if xs.size else 0
    for m in ("BR16 nativa", "bicubico", "swinir"):
        img = br[q] if m == "BR16 nativa" else sr.ampliar(br[q], m, swin if m == "swinir" else None, 4)
        ds = [d for d in det.detect_all(img) if d.conf >= 0.25]
        mk = seg.segment_in_box(img, max(ds, key=lambda d: d.conf).box, sam, "interior") if ds else None
        mk = np.zeros_like(ref) if mk is None else cv2.resize(mk.astype(np.uint8), ref.shape[::-1], interpolation=cv2.INTER_LINEAR) > 0
        rows.append(dict(quadro=q, entrada=m, lado_menor_pluma_px_BR16=int(lado), detectou=bool(ds),
                         conf=max([d.conf for d in ds], default=np.nan), **mask_scores(mk, ref)))
        print(q, m, lado, rows[-1]["detectou"], round(rows[-1]["IoU"], 3), flush=True)
T = pd.DataFrame(rows)
T.to_csv(OUT / "pluma_pequena_x16.csv", index=False)
r = T.groupby("entrada").agg(IoU=("IoU", "mean"), IoU_min=("IoU", "min"), detectou=("detectou", "mean"), precisao=("precisao", "mean"), recall=("recall", "mean"))
d = T.pivot(index="quadro", columns="entrada", values="IoU")
txt = (f"\nPLUMA PEQUENA (BR ×16; lado menor da pluma {T.lado_menor_pluma_px_BR16.min()}–{T.lado_menor_pluma_px_BR16.max()} px):\n"
       + r.round(3).to_string() + f"\nSwinIR − bicúbico por quadro: {(d['swinir'] - d['bicubico']).mean():+.3f} ± {(d['swinir'] - d['bicubico']).std():.3f}\n")
print(txt)
with open(OUT / "resumo.txt", "a") as fh:
    fh.write(txt)
