"""Teste do SAM 3, etapa B (SÓ TESTE): variante (ii), SAM 3 como semente + propagação com o SAM 2 normal.
Roda DEPOIS da etapa A (sementes em results/sam3_teste/semente_*.npy), num processo sem o SAM 3 carregado.
Usa os MESMOS trechos, quadros e passo da execução-base (pipeline atual) e compara quadro a quadro:
IoU contra as referências, fração de quadros com máscara, tempo por quadro, IoU entre os dois métodos.
Saídas em results/sam3_teste/: lado_a_lado_<video>.mp4 (esquerda: atual; direita: semente SAM 3),
piores_<video>.png (8 piores quadros de cada método pela consistência temporal) e etapa_b.csv/json.
"""
import json
import threading
import time

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pluma import anotacao, config, metodos_seg as ms, paths, video as vid
from pluma.plume_metrics import mask_scores
from pluma.saida_video import GravadorVideo

root = paths.project_root()
OUT = root / "results" / "sam3_teste"
pico = {"tot": 0}


def _amostra():
    while True:
        d = {k: int(v.split()[0]) // 1024 for k, v in (ln.split(":") for ln in open("/proc/self/status") if ln.startswith(("VmRSS:", "VmSwap:")))}
        pico["tot"] = max(pico["tot"], sum(d.values()))
        time.sleep(0.2)


threading.Thread(target=_amostra, daemon=True).start()
cm, cj = config.carregar("config/teste_moorburg.yaml"), config.carregar("config/exemplo.yaml")
CASOS = {
    "Moorburg": dict(video=cm["video"]["arquivo"], ref=cm["analise"]["referencia_dir"], base="results/pluma-20261124T024150Z",
                     passo=30, fps_saida=2, largura=960),
    "Joinville": dict(video=cj["video"]["arquivo"], ref=cj["analise"]["referencia_dir"], base="results/pluma-20261124T110531Z",
                      passo=3, fps_saida=5, largura=848),
}
pesos = root / "modelos" / "sam2.1_b.pt"


def iou(a, b):
    if a is None and b is None:
        return np.nan
    a = np.zeros_like(b) if a is None else a
    b = np.zeros_like(a) if b is None else b
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else np.nan


def painel(rgb, m, cor, titulo, largura):
    img = rgb.copy()
    if m is not None:
        img[m] = (0.55 * img[m] + 0.45 * np.array(cor)).astype(np.uint8)
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cs, -1, cor, max(2, rgb.shape[1] // 400))
    h = int(round(rgb.shape[0] * largura / rgb.shape[1] / 2) * 2)
    img = cv2.resize(img, (largura, h), interpolation=cv2.INTER_AREA)
    cv2.rectangle(img, (0, 0), (largura, 26), (0, 0, 0), -1)
    cv2.putText(img, titulo, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


reg, linhas = {}, []
for nome, c in CASOS.items():
    base = pd.read_csv(f"{c['base']}/deteccoes.csv").query("pluma == 'C1'").set_index("frame")
    refs = anotacao.carregar_referencias(c["ref"])
    var, tempo, n_q = {}, 0.0, 0
    for tr, g in base.groupby("trecho"):
        arqs = sorted(OUT.glob(f"semente_{nome}_t{tr}_*.npy"))
        if not arqs:
            reg[f"{nome}_t{tr}"] = "sem semente do SAM 3 (etapa A): trecho sem a variante"
            continue
        q0 = int(arqs[0].stem.split("_")[-1])
        sem = np.load(arqs[0])
        qs = sorted(g.index)
        t = time.time()
        prop = ms.sam2_video_bidirectional(c["video"], q0, qs[0], qs[-1], sem, pesos, passo=c["passo"])
        dt = time.time() - t
        tempo += dt
        n_q += (qs[-1] - qs[0]) // c["passo"] + 1
        for q in qs:
            m = sem if q == q0 else prop.get(q)
            var[q] = m if m is not None and m.any() else None
        print(nome, "trecho", tr, "semente", q0, f"{dt:.0f}s", flush=True)
    atual = {q: (vid.load_mask_file(r.arquivo) if r.detected else None) for q, r in base.iterrows()}
    # métricas
    qs = sorted(var)
    for metodo, M in (("atual", atual), ("semente SAM 3", var)):
        r_iou = [mask_scores(M.get(q) if M.get(q) is not None else np.zeros_like(refs[q]), refs[q])["IoU"] for q in sorted(refs) if q in var]
        linhas.append(dict(video=nome, metodo=metodo, quadros=len(qs), frac_com_mascara=np.mean([M.get(q) is not None for q in qs]),
                           IoU_ref_medio=np.mean(r_iou) if r_iou else np.nan, IoU_ref_min=np.min(r_iou) if r_iou else np.nan,
                           n_ref=len(r_iou), **({"tempo_por_quadro_s": tempo / max(n_q, 1)} if metodo != "atual" else {})))
        for q in sorted(refs):
            if q in var:
                m = M.get(q)
                linhas.append(dict(video=nome, metodo=metodo, quadro=q,
                                   IoU_ref=mask_scores(m if m is not None else np.zeros_like(refs[q]), refs[q])["IoU"]))
    entre = {q: iou(atual.get(q), var.get(q)) for q in qs}
    linhas.append(dict(video=nome, metodo="atual x semente SAM 3", quadros=len(qs), IoU_entre_metodos_mediano=np.nanmedian(list(entre.values()))))
    # vídeo lado a lado
    if qs:
        L = c["largura"]
        primeiro = vid.read_frame(c["video"], qs[0])
        h = int(round(primeiro.shape[0] * L / primeiro.shape[1] / 2) * 2)
        g = GravadorVideo(OUT / f"lado_a_lado_{nome}.mp4", c["fps_saida"], 2 * L, h)
        for q in qs:
            f = vid.read_frame(c["video"], q)
            e = painel(f, atual.get(q), (255, 60, 60), f"ATUAL ({base.fonte_semente[q]}) q{q}", L)
            d = painel(f, var.get(q), (60, 200, 255), f"SEMENTE SAM 3 q{q}  IoU entre={entre[q]:.2f}", L)
            g.escrever(np.hstack([e, d]))
        g.fechar()
    # 8 piores quadros de cada método: consistência temporal (IoU com o quadro analisado anterior; sem máscara = 0)
    fig, axes = plt.subplots(2, 8, figsize=(32, 9), squeeze=False)
    for lin, (metodo, M, cor) in enumerate((("atual", atual, "red"), ("semente SAM 3", var, "deepskyblue"))):
        cons = {q: (0.0 if M.get(q) is None else iou(M.get(a), M.get(q)) if M.get(a) is not None else 0.0)
                for a, q in zip(qs[:-1], qs[1:])}
        piores = sorted(cons, key=cons.get)[:8]
        for ax, q in zip(axes[lin], sorted(piores)):
            ax.imshow(vid.read_frame(c["video"], q))
            if M.get(q) is not None:
                ax.contour(M[q], [0.5], colors=cor, linewidths=1.5)
            ax.set_title(f"{metodo} | quadro {q}\nIoU com o anterior = {cons[q]:.2f}", fontsize=10)
            ax.axis("off")
    fig.suptitle(f"{nome}: 8 piores quadros de cada método (consistência temporal); vermelho = atual, azul = semente SAM 3")
    fig.tight_layout()
    fig.savefig(OUT / f"piores_{nome}.png", dpi=70)
    plt.close(fig)
pd.DataFrame(linhas).to_csv(OUT / "etapa_b.csv", index=False)
(OUT / "etapa_b.json").write_text(json.dumps(dict(trechos=reg, pico_memoria_mb=pico["tot"]), indent=1, ensure_ascii=False))
print(pd.DataFrame(linhas).query("quadro.isna()").drop(columns="quadro").to_string(), "\npico de memória (MB):", pico["tot"], flush=True)
