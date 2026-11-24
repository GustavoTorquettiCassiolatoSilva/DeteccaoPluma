"""Teste do SAM 3, etapa A (SÓ TESTE; o pipeline padrão não usa o SAM 3). Rodar com limite de memória e swap:
  YOLO_AUTOINSTALL=false systemd-run --user --scope -p MemoryMax=<disponível−1G> -p MemorySwapMax=4G \
      .venv/bin/python experimentos/sam3_teste_a.py
Um processo, SAM 3 carregado uma vez:
1. escolha do texto ("smoke", "plume", "steam") em 2 quadros com referência por vídeo (IoU médio);
2. (i) SAM 3 como detector quadro a quadro (união das instâncias) nos quadros com referência (<= 8 por vídeo);
3. (iv) Joinville com SwinIR ×4 na região da pluma (caixa do workflow YOLO; sem caixa, da 1ª detecção do SAM 3);
4. falsos positivos em 10 negativos de nuvem (5 Moorburg, 5 Joinville);
5. (ii) semente: SAM 3 em 1 quadro por trecho (o mesmo quadro do meio usado pelo pipeline), parte ligada à chaminé,
   validada como as outras sementes; máscaras salvas para a etapa B (propagação com o SAM 2, outro processo).
Para se um quadro passar de 5 min. Saídas em results/sam3_teste/.
"""
import json
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from pluma import anotacao, config, metodos_seg as ms, negativos as ng, paths, segmentation as seg, sementes as sm, superres as sr, video as vid
from pluma.plume_metrics import mask_scores

root = paths.project_root()
paths.load_dotenv(root)
OUT = root / "results" / "sam3_teste"
OUT.mkdir(parents=True, exist_ok=True)
LIMITE_S = 300.0

pico = {"tot": 0, "rss": 0, "swap": 0}


def _amostra():
    while True:
        d = {}
        for ln in open("/proc/self/status"):
            if ln.startswith(("VmRSS:", "VmSwap:")):
                k, v = ln.split(":")
                d[k] = int(v.split()[0]) // 1024
        t = d.get("VmRSS", 0) + d.get("VmSwap", 0)
        if t > pico["tot"]:
            pico.update(tot=t, rss=d.get("VmRSS", 0), swap=d.get("VmSwap", 0))
        time.sleep(0.2)


threading.Thread(target=_amostra, daemon=True).start()
registro = dict(inicio=time.strftime("%H:%M:%S"), etapas={})


def salvar():
    registro["pico_memoria_mb"] = dict(pico)
    (OUT / "etapa_a.json").write_text(json.dumps(registro, indent=1, ensure_ascii=False, default=str))


class Parar(Exception):
    pass


def chamar(det, img):
    t = time.time()
    r = det(img)
    dt = time.time() - t
    if dt > LIMITE_S:
        registro["parado"] = f"um quadro levou {dt:.0f} s (> {LIMITE_S:.0f} s)"
        salvar()
        raise Parar(registro["parado"])
    return r, dt


cm, cj = config.carregar("config/teste_moorburg.yaml"), config.carregar("config/exemplo.yaml")
CASOS = {
    "Moorburg": dict(video=cm["video"]["arquivo"], refs=anotacao.carregar_referencias(cm["analise"]["referencia_dir"]),
                     quadros=[120, 570, 780, 1230, 1470, 1920, 2370, 2580], escolha=[330, 1680],
                     base=pd.read_csv("results/pluma-20261124T024150Z/deteccoes.csv").query("pluma == 'C1'").set_index("frame"),
                     sementes=[(0, 1350)]),
    "Joinville": dict(video=cj["video"]["arquivo"], refs=anotacao.carregar_referencias(cj["analise"]["referencia_dir"]),
                      quadros=[0, 48, 96, 378, 420], escolha=[48, 420],
                      base=pd.read_csv("results/pluma-20261124T110531Z/deteccoes.csv").query("pluma == 'C1'").set_index("frame"),
                      sementes=[(0, 60), (1, 396)]),
}
t0 = time.time()
det = ms.Sam3TextDetector(root / "modelos" / "sam3.pt", "smoke", conf=0.25, fator_memoria=0.0)   # limite real: o systemd-run
linhas, textos = [], {}
try:
    # 1. escolha do texto (2 quadros por vídeo)
    for nome, c in CASOS.items():
        res = {}
        for texto in ("smoke", "plume", "steam"):
            det.texto = texto
            ious = []
            for q in c["escolha"]:
                f = vid.read_frame(c["video"], q)
                d, dt = chamar(det, f)
                m = np.zeros_like(c["refs"][q]) if d is None else d.mask
                ious.append(mask_scores(m, c["refs"][q])["IoU"])
                linhas.append(dict(etapa="escolha do texto", video=nome, quadro=q, texto=texto, IoU=ious[-1], detectou=d is not None, tempo_s=dt))
                print(nome, texto, q, round(ious[-1], 3), f"{dt:.0f}s", flush=True)
            res[texto] = float(np.mean(ious))
        textos[nome] = max(res, key=res.get)
        registro["etapas"][f"texto_{nome}"] = dict(iou_medio=res, escolhido=textos[nome])
        salvar()
    registro["carga_e_escolha_s"] = time.time() - t0
    # 2. (i) detector quadro a quadro e 3. (iv) Joinville com SwinIR
    yolo, _ = seg.build_detector(cj["deteccao"], api_key=os.environ.get("ROBOFLOW_API_KEY"))
    swin = sr.carregar("swinir", root / "modelos")
    for nome, c in CASOS.items():
        det.texto = textos[nome]
        for q in c["quadros"]:
            f = vid.read_frame(c["video"], q)
            d, dt = chamar(det, f)
            m = np.zeros_like(c["refs"][q]) if d is None else d.mask
            cv2.imwrite(str(OUT / f"i_{nome}_{q:06d}.png"), m.astype(np.uint8) * 255)
            linhas.append(dict(etapa="(i) detector", video=nome, quadro=q, texto=textos[nome], detectou=d is not None, tempo_s=dt,
                               conf=None if d is None else d.conf, **mask_scores(m, c["refs"][q])))
            print("(i)", nome, q, round(linhas[-1]["IoU"], 3), f"{dt:.0f}s", flush=True)
            if nome == "Joinville":
                ds = yolo.detect_all(f)
                caixa = max(ds, key=lambda x: x.conf).box if ds else (d.box if d is not None else (0, 0, f.shape[1], f.shape[0]))
                x1, y1, x2, y2 = sr.regiao(caixa, f.shape, margem=0.10, multiplo=1)
                img = sr.ampliar(f, "bicubico", escala=4)
                img[y1 * 4:y2 * 4, x1 * 4:x2 * 4] = sr.ampliar(f[y1:y2, x1:x2], "swinir", swin, 4)
                d2, dt2 = chamar(det, img)
                m2 = np.zeros_like(c["refs"][q]) if d2 is None else cv2.resize(d2.mask.astype(np.uint8), c["refs"][q].shape[::-1], interpolation=cv2.INTER_AREA) > 0
                cv2.imwrite(str(OUT / f"iv_{nome}_{q:06d}.png"), m2.astype(np.uint8) * 255)
                linhas.append(dict(etapa="(iv) detector + SwinIR", video=nome, quadro=q, texto=textos[nome], detectou=d2 is not None,
                                   tempo_s=dt2, conf=None if d2 is None else d2.conf, **mask_scores(m2, c["refs"][q])))
                print("(iv)", q, round(linhas[-1]["IoU"], 3), f"{dt2:.0f}s", flush=True)
        salvar()
    # 4. falsos positivos em nuvens
    negs = [n for n in ng.carregar(root / "data/negativos/moorburg") if n["tipo"] == "nuvem"][:5] + \
           [n for n in ng.carregar(root / "data/negativos/joinville") if n["tipo"] == "nuvem"][:5]
    for n in negs:
        det.texto = textos["Moorburg" if "moorburg" in n["video"] else "Joinville"]
        d, dt = chamar(det, n["rgb"])
        linhas.append(dict(etapa="falso positivo (nuvem)", video=Path(n["video"]).stem, quadro=n["quadro"], texto=det.texto,
                           detectou=d is not None, tempo_s=dt, conf=None if d is None else d.conf, arquivo=n["arquivo"]))
    salvar()
    # 5. (ii) sementes (1 quadro por trecho, parte ligada à chaminé, validada)
    sem = {}
    for nome, c in CASOS.items():
        det.texto = textos[nome]
        for trecho, q in c["sementes"]:
            f = vid.read_frame(c["video"], q)
            d, dt = chamar(det, f)
            topo = (float(c["base"].fonte_x[q]), float(c["base"].fonte_y[q]))
            z = float(c["base"].zoom[q]) if "zoom" in c["base"] else 1.0
            ok, motivo = False, "SAM 3 não detectou nada"
            if d is not None:
                m = sm.componente_da_chamine(d.mask, topo, 8.0 * z)
                ok, motivo = sm.validar(m, topo, z, 0.35, cobertura_min=0.3, raio=8.0)
                np.save(OUT / f"semente_{nome}_t{trecho}_{q:06d}.npy", m)
            sem[f"{nome}_t{trecho}"] = dict(quadro=q, aceita=bool(ok), motivo=motivo, tempo_s=dt, area_frac=float(m.mean()) if d is not None else 0)
            linhas.append(dict(etapa="(ii) semente", video=nome, quadro=q, texto=textos[nome], detectou=d is not None, tempo_s=dt,
                               aceita=bool(ok), motivo=motivo))
            print("(ii) semente", nome, trecho, q, ok, motivo, f"{dt:.0f}s", flush=True)
    registro["etapas"]["sementes"] = sem
except Parar as e:
    print("PARADO:", e, flush=True)
finally:
    pd.DataFrame(linhas).to_csv(OUT / "etapa_a.csv", index=False)
    registro["textos"] = textos
    registro["fim"] = time.strftime("%H:%M:%S")
    salvar()
    print("pico de memória:", pico, "| textos:", textos, flush=True)
