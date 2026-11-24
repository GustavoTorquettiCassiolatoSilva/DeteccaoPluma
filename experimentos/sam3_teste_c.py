"""Teste do SAM 3, etapa C (SÓ TESTE): variante (iii), modo vídeo do SAM 3 (SAM3VideoSemanticPredictor, texto).
O modo vídeo processa TODOS os quadros da fonte; para ficar nos mesmos quadros da execução-base, cada trecho vira um
clipe só com os quadros analisados (H.264 crf 10, em results/sam3_teste/clipe_*.mp4). Se o 1º quadro passar de 5 min
(ou qualquer quadro), pula e registra. Joinville primeiro; Moorburg só se o tempo por quadro permitir (< 60 s).
Uso: ... python experimentos/sam3_teste_c.py <texto_moorburg> <texto_joinville>
"""
import json
import signal
import sys
import threading
import time

import cv2
import numpy as np
import pandas as pd

from pluma import anotacao, config, paths, video as vid
from pluma.plume_metrics import mask_scores
from pluma.saida_video import GravadorVideo

root = paths.project_root()
OUT = root / "results" / "sam3_teste"
LIMITE_S = 300
pico = {"tot": 0}


def _amostra():
    while True:
        d = {k: int(v.split()[0]) // 1024 for k, v in (ln.split(":") for ln in open("/proc/self/status") if ln.startswith(("VmRSS:", "VmSwap:")))}
        pico["tot"] = max(pico["tot"], sum(d.values()))
        time.sleep(0.2)


threading.Thread(target=_amostra, daemon=True).start()


class Estourou(Exception):
    pass


def _alarme(*_):
    raise Estourou(f"um quadro passou de {LIMITE_S} s")


signal.signal(signal.SIGALRM, _alarme)
textos = dict(Moorburg=sys.argv[1], Joinville=sys.argv[2])
cm, cj = config.carregar("config/teste_moorburg.yaml"), config.carregar("config/exemplo.yaml")
CASOS = {
    "Joinville": dict(video=cj["video"]["arquivo"], ref=cj["analise"]["referencia_dir"], base="results/pluma-20261124T110531Z", fps=5),
    "Moorburg": dict(video=cm["video"]["arquivo"], ref=cm["analise"]["referencia_dir"], base="results/pluma-20261124T024150Z", fps=1),
}
from ultralytics.models.sam import SAM3VideoSemanticPredictor   # noqa: E402

reg, linhas = {}, []
for nome, c in CASOS.items():
    if nome == "Moorburg" and reg.get("Joinville", {}).get("s_por_quadro", 1e9) > 60:
        reg[nome] = "pulado: tempo por quadro em Joinville > 60 s (91 quadros em full HD levariam > 1,5 h)"
        continue
    base = pd.read_csv(f"{c['base']}/deteccoes.csv").query("pluma == 'C1'").set_index("frame")
    refs = anotacao.carregar_referencias(c["ref"])
    masc, tempos, info = {}, [], {}
    try:
        for tr, g in base.groupby("trecho"):
            qs = sorted(g.index)
            f0 = vid.read_frame(c["video"], qs[0])
            clipe = OUT / f"clipe_{nome}_t{tr}.mp4"
            gv = GravadorVideo(clipe, c["fps"], f0.shape[1], f0.shape[0], crf_h264=10)
            for q in qs:
                gv.escrever(vid.read_frame(c["video"], q))
            gv.fechar()
            t = time.time()
            pred = SAM3VideoSemanticPredictor(overrides=dict(conf=0.25, task="segment", mode="predict", model=str(root / "modelos" / "sam3.pt"),
                                                             half=False, verbose=False, save=False))
            info["carga_s"] = info.get("carga_s", 0) + time.time() - t
            gen = pred(source=str(clipe), text=[textos[nome]], stream=True)
            for i, q in enumerate(qs):
                t = time.time()
                signal.alarm(LIMITE_S)
                r = next(gen)
                signal.alarm(0)
                tempos.append(time.time() - t)
                m = None
                if r.masks is not None and len(r.masks):
                    m = r.masks.data.cpu().numpy().astype(bool).any(0)
                    if m.shape != f0.shape[:2]:
                        m = cv2.resize(m.astype(np.uint8), f0.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
                    m = m if m.any() else None
                masc[q] = m
                if m is not None:
                    cv2.imwrite(str(OUT / f"iii_{nome}_{q:06d}.png"), m.astype(np.uint8) * 255)
                print("(iii)", nome, tr, q, None if m is None else round(float(m.mean()), 3), f"{tempos[-1]:.0f}s", flush=True)
            del pred, gen
    except Estourou as e:
        info["parado"] = str(e) + (" no 1º quadro" if not tempos else f" no quadro {len(tempos) + 1}")
        print("(iii) PARADO:", info["parado"], flush=True)
    info.update(s_primeiro_quadro=tempos[0] if tempos else None, s_por_quadro=float(np.mean(tempos[1:] or tempos or [np.nan])),
                quadros=len(masc), frac_com_mascara=float(np.mean([m is not None for m in masc.values()])) if masc else None)
    r_iou = {q: mask_scores(masc[q] if masc[q] is not None else np.zeros_like(refs[q]), refs[q])["IoU"] for q in sorted(refs) if q in masc}
    info.update(IoU_ref=r_iou, IoU_ref_medio=float(np.mean(list(r_iou.values()))) if r_iou else None)
    reg[nome] = info
    (OUT / "etapa_c.json").write_text(json.dumps(dict(textos=textos, casos=reg, pico_memoria_mb=pico["tot"]), indent=1, ensure_ascii=False, default=float))
(OUT / "etapa_c.json").write_text(json.dumps(dict(textos=textos, casos=reg, pico_memoria_mb=pico["tot"]), indent=1, ensure_ascii=False, default=float))
print(json.dumps(reg, indent=1, ensure_ascii=False, default=float), "\npico (MB):", pico["tot"], flush=True)
