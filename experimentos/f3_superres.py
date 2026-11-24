"""F3 da noite (E5b, guia §5): super-resolução ANTES da detecção, avaliada em Moorburg (desenvolvimento).

Uso (da raiz): .venv/bin/python experimentos/f3_superres.py [quadros ...]
1. Original 1920x1080 -> degradado (desfoque σ 0,8 + redução ×4 = 480x270 + H.264 crf 28) = "baixa resolução" (BR).
2. Ampliação ×4: quadro inteiro em bicúbico; na região em volta da pluma (caixa da referência /4, margem 15%), o
   método testado (bicubico, swinir, realesrgan). Original e ampliada ficam ligadas (mesmo quadro, caixa, fator).
3. Fidelidade no recorte da pluma contra o original: PSNR, SSIM, razão de alta frequência (> 1 = detalhe a mais).
4. Detecção + segmentação nas MESMAS imagens: YOLO (Roboflow) + SAM 2 com a caixa (prompt "interior"), em: original
   (limite superior), BR nativa (máscara ampliada ×4 por vizinho), bicúbico, SwinIR, Real-ESRGAN. IoU contra a
   referência PROPOSTA em alta resolução (provisória).
5. Falsos positivos: negativos de nuvem de Moorburg degradados ×4 e ampliados por cada método.
Saídas: results/superres-<data>/ (tabelas, figuras, recortes BR/SR ligados com .json).
"""
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from pluma import config, negativos as ng, paths, referencias as rf, segmentation as seg, superres as sr, video as vid
from pluma.plume_metrics import mask_scores

root = paths.project_root()
paths.load_dotenv(root)
cfg = config.carregar("config/teste_moorburg.yaml")
VIDEO = cfg["video"]["arquivo"]
REF = Path(cfg["analise"]["referencia_dir"])
QUADROS = [int(q) for q in sys.argv[1:]] or [330, 1020, 1680, 2370]
OUT = root / "results" / f"superres-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
OUT.mkdir(parents=True)
(OUT / "recortes").mkdir()
det, det_id = seg.build_detector(cfg["deteccao"], video_path=VIDEO, api_key=os.environ.get("ROBOFLOW_API_KEY"))
sam = seg.build_segmenter(cfg["segmentacao"], root / "modelos")
modelos = {m: sr.carregar(m, root / "modelos") for m in ("swinir", "realesrgan")}
F = 4

# 1. baixa resolução realista (a compressão H.264 é feita na sequência dos quadros, como num vídeo)
hr = {q: vid.read_frame(VIDEO, q) for q in QUADROS}
br = dict(zip(QUADROS, sr.comprimir_h264([sr.degradar(hr[q], F, 0.8) for q in QUADROS], crf=28, fps=1)))
refs = {q: cv2.imread(str(REF / f"f{q:06d}.png"), 0) > 0 for q in QUADROS}


def segmentar(img):
    ds = det.detect_all(img)
    if not ds:
        return None, None
    d = max(ds, key=lambda d: d.conf)
    return seg.segment_in_box(img, d.box, sam, "interior"), float(d.conf)


fid, segm, tempos = [], [], []
for q in QUADROS:
    caixa = json.loads((REF / f"f{q:06d}.json").read_text())["caixa"]
    x1, y1, x2, y2 = sr.regiao([v / F for v in caixa], br[q].shape, margem=0.15, multiplo=1)
    base = sr.ampliar(br[q], "bicubico", escala=F)
    versoes = {}
    for m in sr.METODOS:
        t = time.time()
        rec = sr.ampliar(br[q][y1:y2, x1:x2], m, modelos.get(m), F)
        dt = time.time() - t
        img = base.copy()
        img[y1 * F:y2 * F, x1 * F:x2 * F] = rec
        versoes[m] = img
        hr_rec = hr[q][y1 * F:y2 * F, x1 * F:x2 * F]
        fid.append(dict(quadro=q, metodo=m, **sr.metricas(rec, hr_rec), tempo_s=dt, regiao_br=[x1, y1, x2, y2],
                        px_br=(x2 - x1) * (y2 - y1)))
        cv2.imwrite(str(OUT / "recortes" / f"q{q}_{m}.png"), cv2.cvtColor(rec, cv2.COLOR_RGB2BGR))
        print(f"q{q} {m}: {fid[-1]['psnr']:.2f} dB, SSIM {fid[-1]['ssim']:.3f}, AF {fid[-1]['alta_freq_razao']:.2f}, {dt:.0f} s", flush=True)
    cv2.imwrite(str(OUT / "recortes" / f"q{q}_br.png"), cv2.cvtColor(br[q][y1:y2, x1:x2], cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(OUT / "recortes" / f"q{q}_original.png"), cv2.cvtColor(hr[q][y1 * F:y2 * F, x1 * F:x2 * F], cv2.COLOR_RGB2BGR))
    (OUT / "recortes" / f"q{q}.json").write_text(json.dumps(dict(video=str(VIDEO), quadro=q, fator=F, regiao_br=[x1, y1, x2, y2],
                                                                regiao_original=[x1 * F, y1 * F, x2 * F, y2 * F],
                                                                degradacao="GaussianBlur σ 0,8 + INTER_AREA ×4 + H.264 crf 28",
                                                                pesos={k: sr.PESOS[k] for k in sr.PESOS}), indent=1))
    # 4. detecção + segmentação nas mesmas imagens
    entradas = {"original (alta)": (hr[q], 1), "BR nativa": (br[q], F), **{f"BR + {m}": (versoes[m], 1) for m in sr.METODOS}}
    for nome, (img, fator) in entradas.items():
        t = time.time()
        m, conf = segmentar(img)
        dt = time.time() - t
        if m is not None and fator != 1:
            m = cv2.resize(m.astype(np.uint8), (hr[q].shape[1], hr[q].shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        m = np.zeros_like(refs[q]) if m is None else m
        segm.append(dict(quadro=q, entrada=nome, detectou=conf is not None, conf=conf, **mask_scores(m, refs[q]), tempo_s=dt))
        print(f"   {nome}: det {conf}, IoU {segm[-1]['IoU']:.3f}", flush=True)

TF, TS = pd.DataFrame(fid), pd.DataFrame(segm)
TF.to_csv(OUT / "fidelidade.csv", index=False)
TS.to_csv(OUT / "segmentacao.csv", index=False)

# 5. falsos positivos nos negativos de nuvem (degradados e ampliados)
negs = [n for n in ng.carregar(root / "data/negativos/moorburg") if n["tipo"] == "nuvem"][:8]
fp = []
for n in negs:
    b = sr.degradar(n["rgb"], F, 0.8)
    for m in sr.METODOS:
        up = sr.ampliar(b, m, modelos.get(m), F)
        ds = det.detect_all(up)
        fp.append(dict(arquivo=n["arquivo"], metodo=m, n_det=len(ds), conf_max=max([d.conf for d in ds], default=np.nan)))
    ds = det.detect_all(n["rgb"])
    fp.append(dict(arquivo=n["arquivo"], metodo="original (alta)", n_det=len(ds), conf_max=max([d.conf for d in ds], default=np.nan)))
TP = pd.DataFrame(fp)
TP.to_csv(OUT / "falsos_positivos_nuvens.csv", index=False)

# resumo
rf_ = TF.groupby("metodo").agg(psnr=("psnr", "mean"), ssim=("ssim", "mean"), alta_freq=("alta_freq_razao", "mean"), tempo_s=("tempo_s", "mean"), px_br=("px_br", "mean"))
rs = TS.groupby("entrada").agg(IoU=("IoU", "mean"), IoU_min=("IoU", "min"), precisao=("precisao", "mean"), recall=("recall", "mean"),
                               detectou=("detectou", "mean"), tempo_s=("tempo_s", "mean"))
rp = TP.assign(fp=TP.n_det > 0).groupby("metodo").agg(recortes=("arquivo", "size"), falsos_positivos=("fp", "sum"))
pd.set_option("display.width", 200)
print("\nFIDELIDADE (recorte da pluma, contra o original):\n", rf_.round(3).to_string())
print("\nSEGMENTAÇÃO (IoU contra a referência PROPOSTA = provisório):\n", rs.round(3).to_string())
print("\nFALSOS POSITIVOS em nuvens:\n", rp.to_string())
(OUT / "resumo.md").write_text("# F3 super-resolução (Moorburg, desenvolvimento)\n\nReferências: PROPOSTAS (provisório).\n\n"
                               + "```\n" + rf_.round(3).to_string() + "\n\n" + rs.round(3).to_string() + "\n\n" + rp.to_string() + "\n```\n")

# figura: recorte original, BR, bicúbico, SwinIR, Real-ESRGAN e |SR - original| de um quadro
import matplotlib.pyplot as plt
q = QUADROS[0]
cols = ["original", "br", "bicubico", "swinir", "realesrgan"]
ims = {c: cv2.cvtColor(cv2.imread(str(OUT / "recortes" / f"q{q}_{c}.png")), cv2.COLOR_BGR2RGB) for c in cols}
fig, ax = plt.subplots(2, 5, figsize=(22, 6))
for k, c in enumerate(cols):
    ax[0, k].imshow(ims[c]); ax[0, k].set_title(c); ax[0, k].axis("off")
    if c not in ("original", "br"):
        d = np.abs(ims[c].astype(int) - ims["original"].astype(int)).mean(-1)
        ax[1, k].imshow(d, cmap="magma", vmin=0, vmax=60); ax[1, k].set_title(f"|{c} − original|")
    ax[1, k].axis("off")
fig.suptitle(f"Moorburg q{q}: baixa resolução (×4, H.264) ampliada por cada método; mapas de diferença (0–60 níveis)")
plt.tight_layout(); fig.savefig(OUT / "comparacao_sr.png", dpi=80, bbox_inches="tight")
print("saídas:", OUT)
