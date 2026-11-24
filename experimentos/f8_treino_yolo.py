"""F8 da noite (guia §4 e §6): treino LOCAL de um YOLO pequeno, com registro completo.

Uso (da raiz): .venv/bin/python experimentos/f8_treino_yolo.py <deteccoes.csv Moorburg> <deteccoes.csv Joinville>
- Rótulos: PSEUDO-RÓTULOS (caixa da máscara do pipeline SAM 2 + semente). Limitação: o detector imita o pipeline.
- Divisão ANTES do treino (split.json), por grupo e bloco de tempo, com intervalo de exclusão:
  treino = Moorburg 0–40 s (+ negativos de nuvem tirados de quadros desse período); validação = Moorburg 50–90,7 s;
  teste = Joinville inteiro (outro local, data, céu e fumaça). Conferência automática de vazamento.
- Modelo: yolo11n.pt (Hugging Face Ultralytics/YOLO11, sha256 0ebbc80d…), CPU, imgsz 640, 15 épocas, semente 0,
  aumentos plausíveis (brilho/saturação moderados, translação 0,1, escala 0,2, espelho horizontal; SEM inversão
  vertical, SEM mosaico/mixup: cenas impossíveis).
- Avaliação: mAP50 na validação (Moorburg) e no teste (Joinville, pseudo-rótulos); detecção + SAM 2 na caixa contra as
  referências de Joinville (do usuário) e de Moorburg do período de validação (propostas); falsos positivos nos
  negativos que NÃO entraram no treino. Figuras de anotações × predições. Registro em results/registro.jsonl.
"""
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from pluma import anotacao, config, dataset_yolo as dy, negativos as ng, paths, registry, segmentation as seg, video as vid
from pluma.plume_metrics import mask_scores

root = paths.project_root()
RUN_ID = registry.new_run_id("treino")
OUT = root / "results" / "treino" / RUN_ID
DS = OUT / "dataset"
cm, cj = config.carregar("config/teste_moorburg.yaml"), config.carregar("config/exemplo.yaml")
BLOCOS_M = [("train", 0.0, 40.0), ("val", 50.0, 91.0)]
fontes = [dict(video=cm["video"]["arquivo"], deteccoes_csv=sys.argv[1], pluma="C1", grupo="moorburg", blocos=BLOCOS_M),
          dict(video=cj["video"]["arquivo"], deteccoes_csv=sys.argv[2], pluma="C1", grupo="joinville", blocos=[("test", 0.0, 99.0)])]
tab = dy.montar(fontes, DS, largura_max=960)
negs = ng.carregar(root / "data/negativos/moorburg")
negs_treino = [n for n in negs if n["quadro"] / (359 / 12) <= 40.0 and n["tipo"] == "nuvem"]
negs_fora = [n for n in negs if n["quadro"] / (359 / 12) >= 50.0] + ng.carregar(root / "data/negativos/joinville")
tab = pd.concat([tab, dy.adicionar_fundo(negs_treino, DS, "train")], ignore_index=True)
menor = dy.conferir_vazamento(tab, intervalo_min_s=5.0)
yaml = dy.escrever_yaml(DS)
split = dict(criada_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), antes_do_treino=True,
             regra="Moorburg: treino 0–40 s, validação 50–91 s, 40–50 s excluído; Joinville = teste; negativos de nuvem só do período de treino",
             menor_distancia_treino_vs_outros_s=menor, contagem=tab.groupby(["divisao", "grupo"]).size().to_dict().__repr__())
(OUT / "split.json").write_text(json.dumps(split, indent=1, ensure_ascii=False))
tab.to_csv(OUT / "dataset_indice.csv", index=False)
print("divisão:", tab.groupby(["divisao", "grupo"]).size().to_dict(), "| menor Δt treino×outros:", menor, "s", flush=True)

from ultralytics import YOLO
import ultralytics

PESOS0 = root / "modelos" / "yolo11n.pt"
sha0 = hashlib.sha256(PESOS0.read_bytes()).hexdigest()
assert sha0 == "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1", "pesos iniciais diferentes do Hugging Face"
HP = dict(epochs=15, imgsz=640, batch=8, workers=0, seed=0, deterministic=True, device="cpu", amp=False, patience=8,
          hsv_h=0.01, hsv_s=0.3, hsv_v=0.3, degrees=0.0, translate=0.1, scale=0.2, shear=0.0, perspective=0.0,
          flipud=0.0, fliplr=0.5, mosaic=0.0, mixup=0.0, copy_paste=0.0, close_mosaic=0, plots=False, verbose=False)   # plots=False: o ultralytics baixaria uma fonte do site dele
registry.set_seed(0)
model = YOLO(str(PESOS0))
res = model.train(data=str(yaml), project=str(OUT), name="yolo", exist_ok=True, **HP)
best = OUT / "yolo" / "weights" / "best.pt"
sha_best = hashlib.sha256(best.read_bytes()).hexdigest()
m_val = YOLO(str(best)).val(data=str(yaml), split="val", imgsz=640, device="cpu", verbose=False, plots=False, project=str(OUT), name="val", exist_ok=True)
m_test = YOLO(str(best)).val(data=str(yaml), split="test", imgsz=640, device="cpu", verbose=False, plots=False, project=str(OUT), name="test", exist_ok=True)
metr = dict(val_moorburg=dict(mAP50=float(m_val.box.map50), mAP50_95=float(m_val.box.map), P=float(m_val.box.mp), R=float(m_val.box.mr)),
            teste_joinville=dict(mAP50=float(m_test.box.map50), mAP50_95=float(m_test.box.map), P=float(m_test.box.mp), R=float(m_test.box.mr)))
print("métricas (pseudo-rótulos):", metr, flush=True)

# detecção + SAM 2 contra as referências (Joinville = usuário; Moorburg = propostas do período de validação)
det = seg.UltralyticsDetector(str(best), conf=0.25, imgsz=640)
sam = seg.build_segmenter(cm["segmentacao"], root / "modelos")
rows = []
for caso, video, pasta, qs in (("Joinville (teste)", cj["video"]["arquivo"], cj["analise"]["referencia_dir"], None),
                               ("Moorburg (validação)", cm["video"]["arquivo"], cm["analise"]["referencia_dir"], [1470, 1680, 1920, 2130, 2370, 2580])):
    refs = anotacao.carregar_referencias(pasta)
    for q in (qs or sorted(refs)):
        f, ref = vid.read_frame(video, q), refs[q]
        ds = [d for d in det.detect_all(f) if d.conf >= 0.25]
        mk = seg.segment_in_box(f, max(ds, key=lambda d: d.conf).box, sam, "interior") if ds else None
        rows.append(dict(caso=caso, quadro=q, detectou=bool(ds), conf=max([d.conf for d in ds], default=np.nan),
                         **mask_scores(np.zeros_like(ref) if mk is None else mk, ref)))
IOU = pd.DataFrame(rows)
IOU.to_csv(OUT / "iou_referencias.csv", index=False)
fp, _ = ng.falsos_positivos(lambda rgb: [d for d in det.detect_all(rgb) if d.conf >= 0.25], negs_fora)
fp.to_csv(OUT / "falsos_positivos.csv", index=False)
resumo = IOU.groupby("caso").agg(IoU=("IoU", "mean"), detectou=("detectou", "mean"), n=("quadro", "size")).round(3)
fpr = fp.groupby(["video", "tipo"]).falso_positivo.agg(["size", "sum"])
print(resumo.to_string(), "\n", fpr.to_string(), flush=True)

# figura: anotações (verde) × predições (vermelho) no teste (Joinville) e na validação
import matplotlib.pyplot as plt
ims = sorted((DS / "images" / "test").glob("*.jpg"))[::5][:4] + sorted((DS / "images" / "val").glob("*.jpg"))[::10][:4]
fig, ax = plt.subplots(2, 4, figsize=(18, 9))
for a, p in zip(ax.ravel(), ims):
    img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]
    lab = (DS / "labels" / p.parent.name / f"{p.stem}.txt").read_text().split()
    if lab:
        _, xc, yc, w, h = map(float, lab)
        a.add_patch(plt.Rectangle(((xc - w / 2) * W, (yc - h / 2) * H), w * W, h * H, fill=False, color="lime", lw=2))
    for d in det.detect_all(img):
        x1, y1, x2, y2 = d.box
        a.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color="red", lw=2))
        a.text(x1, y1, f"{d.conf:.2f}", color="red")
    a.imshow(img); a.set_title(f"{p.parent.name}: {p.stem}", fontsize=8); a.axis("off")
fig.suptitle("verde = pseudo-rótulo (máscara do pipeline) | vermelho = predição do YOLO treinado")
plt.tight_layout(); fig.savefig(OUT / "anotacoes_x_predicoes.png", dpi=80, bbox_inches="tight")

registry.log_run(RUN_ID, path=root / "results" / "registro.jsonl", notebook="experimentos/f8_treino_yolo.py", seed=0,
                 modelo=dict(base="yolo11n.pt", origem="https://huggingface.co/Ultralytics/YOLO11/resolve/main/yolo11n.pt",
                             sha256_base=sha0, ultralytics=ultralytics.__version__, hiperparametros=HP),
                 dados=dict(rotulos="PSEUDO-RÓTULOS: caixa da máscara do pipeline", divisao=split, indice=str(OUT / "dataset_indice.csv")),
                 pesos=dict(arquivo=str(best), sha256=sha_best), metricas=dict(**metr, iou_referencias=resumo.to_dict(),
                 falsos_positivos=int(fp.falso_positivo.sum()), negativos=len(fp)))
(OUT / "resumo.txt").write_text(json.dumps(metr, indent=1) + "\n\n" + resumo.to_string() + "\n\n" + fpr.to_string() + "\n")
print("saídas:", OUT)
