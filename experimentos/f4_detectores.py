"""F4 da noite (E3b, guia §2 pergunta 1 e §3.1): comparação de detectores (+ SAM 2 na caixa), com e sem SR.

Uso (da raiz): .venv/bin/python experimentos/f4_detectores.py
Detectores: workflow YOLO do usuário (Roboflow), modelos públicos do Roboflow Universe "chimney-pgkuy/1" e
"smoke-detection-cp8ei/2" (classe smoke). SAM 3 é testado à parte (memória). Cada detecção de maior confiança
(>= 0,25) vira a caixa do SAM 2 (prompt "interior"); IoU contra as referências:
- Moorburg (DESENVOLVIMENTO): 12 referências PROPOSTAS (provisório);
- Joinville (TESTE independente): 5 referências por cliques do usuário (data/referencia/joinville_ure_2025-11-24).
Com SR: Joinville (baixa resolução nativa 480x848) com SwinIR ×4 na região da pluma (caixa do workflow) e detecção
no quadro ampliado; a máscara volta à resolução original. Falsos positivos: os 34 negativos (data/negativos).
Saídas: results/detectores-<data>/.
"""
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from pluma import anotacao, config, negativos as ng, paths, referencias as rf, segmentation as seg, superres as sr, video as vid
from pluma.plume_metrics import mask_scores

root = paths.project_root()
paths.load_dotenv(root)
KEY = os.environ.get("ROBOFLOW_API_KEY")
OUT = root / "results" / f"detectores-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
OUT.mkdir(parents=True)
cm, cj = config.carregar("config/teste_moorburg.yaml"), config.carregar("config/exemplo.yaml")
DET = {"workflow YOLO (usuário)": cm["deteccao"],
       "chimney-pgkuy/1": dict(detector="roboflow_modelo", roboflow_modelo="chimney-pgkuy/1", conf_min=0.25),
       "smoke-detection-cp8ei/2": dict(detector="roboflow_modelo", roboflow_modelo="smoke-detection-cp8ei/2", conf_min=0.25)}
dets = {n: seg.build_detector(dict(dict(detector="roboflow", roboflow_url=None, roboflow_modelo=None, pesos_yolo=None, conf_min=0.25), **c),
                              api_key=KEY)[0] for n, c in DET.items()}
sam = seg.build_segmenter(cm["segmentacao"], root / "modelos")
CASOS = {"Moorburg (desenvolvimento)": (cm["video"]["arquivo"], Path(cm["analise"]["referencia_dir"])),
         "Joinville (teste)": (cj["video"]["arquivo"], Path(cj["analise"]["referencia_dir"]))}

rows = []
for caso, (video, pasta) in CASOS.items():
    refs = anotacao.carregar_referencias(pasta)
    st = rf.status_referencias(pasta)
    for q, ref in sorted(refs.items()):
        f = vid.read_frame(video, q)
        for nome, d in dets.items():
            t = time.time()
            ds = [x for x in d.detect_all(f) if x.conf >= 0.25]
            t_det = time.time() - t
            m = seg.segment_in_box(f, max(ds, key=lambda x: x.conf).box, sam, "interior") if ds else None
            m = np.zeros_like(ref) if m is None else m
            rows.append(dict(caso=caso, quadro=q, detector=nome, sr="não", detectou=bool(ds), n_caixas=len(ds),
                             conf=max([x.conf for x in ds], default=np.nan), tempo_det_s=t_det,
                             ref=st.get(q, "revisada (usuário)"), **mask_scores(m, ref)))
            print(caso[:9], q, nome, "IoU", round(rows[-1]["IoU"], 3), flush=True)

# Joinville com SwinIR ×4 na região da pluma (caixa do workflow; sem caixa = sem SR naquele quadro)
swin = sr.carregar("swinir", root / "modelos")
video, pasta = CASOS["Joinville (teste)"]
refs = anotacao.carregar_referencias(pasta)
st = rf.status_referencias(pasta)
for q in (48, 96, 420):
    f = vid.read_frame(video, q)
    ds = dets["workflow YOLO (usuário)"].detect_all(f)
    caixa = max(ds, key=lambda x: x.conf).box if ds else (0, 0, f.shape[1], f.shape[0])
    x1, y1, x2, y2 = sr.regiao(caixa, f.shape, margem=0.10, multiplo=1)
    t = time.time()
    img = sr.ampliar(f, "bicubico", escala=4)
    img[y1 * 4:y2 * 4, x1 * 4:x2 * 4] = sr.ampliar(f[y1:y2, x1:x2], "swinir", swin, 4)
    t_sr = time.time() - t
    for nome, d in dets.items():
        ds = [x for x in d.detect_all(img) if x.conf >= 0.25]
        m = seg.segment_in_box(img, max(ds, key=lambda x: x.conf).box, sam, "interior") if ds else None
        m = np.zeros_like(refs[q]) if m is None else cv2.resize(m.astype(np.uint8), refs[q].shape[::-1], interpolation=cv2.INTER_AREA) > 0
        rows.append(dict(caso="Joinville (teste)", quadro=q, detector=nome, sr="SwinIR ×4 na região", detectou=bool(ds),
                         n_caixas=len(ds), conf=max([x.conf for x in ds], default=np.nan), tempo_det_s=np.nan, tempo_sr_s=t_sr,
                         ref=st.get(q, "revisada (usuário)"), **mask_scores(m, refs[q])))
        print("Joinville SR", q, nome, "IoU", round(rows[-1]["IoU"], 3), flush=True)
T = pd.DataFrame(rows)
T.to_csv(OUT / "deteccao_segmentacao.csv", index=False)

# falsos positivos nos negativos
negs = ng.carregar(root / "data/negativos/moorburg") + ng.carregar(root / "data/negativos/joinville")
fps = []
for nome, d in dets.items():
    tab, _ = ng.falsos_positivos(lambda rgb, d=d: [x for x in d.detect_all(rgb) if x.conf >= 0.25], negs)
    fps.append(tab.assign(detector=nome))
FP = pd.concat(fps, ignore_index=True)
FP.to_csv(OUT / "falsos_positivos.csv", index=False)

pd.set_option("display.width", 220)
R = T.groupby(["caso", "sr", "detector"]).agg(quadros=("quadro", "size"), detectou=("detectou", "mean"), IoU=("IoU", "mean"),
                                               IoU_min=("IoU", "min"), IoU_dp=("IoU", "std"), precisao=("precisao", "mean"),
                                               recall=("recall", "mean"), tempo_det_s=("tempo_det_s", "mean"))
RF = FP.groupby(["detector", "video", "tipo"]).falso_positivo.agg(["size", "sum"]).rename(columns={"size": "recortes", "sum": "falsos_pos"})
print(R.round(3).to_string()); print(RF.to_string())
(OUT / "resumo.txt").write_text(R.round(3).to_string() + "\n\n" + RF.to_string() + "\n")
print("saídas:", OUT)
