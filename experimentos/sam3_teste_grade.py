"""Teste do SAM 3: grade de imagens da variante (i) (SAM 3 detector quadro a quadro) e da (iv) (Joinville + SwinIR),
com a referência (verde) e a máscara do SAM 3 (azul), IoU no título. Lê as máscaras salvas pela etapa A."""
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from pluma import anotacao, config, paths, video as vid

root = paths.project_root()
OUT = root / "results" / "sam3_teste"
a = pd.read_csv(OUT / "etapa_a.csv")
cm, cj = config.carregar("config/teste_moorburg.yaml"), config.carregar("config/exemplo.yaml")
for nome, c, prefixos in (("Moorburg", cm, ["i"]), ("Joinville", cj, ["i", "iv"])):
    refs = anotacao.carregar_referencias(c["analise"]["referencia_dir"])
    linhas = []
    for p in prefixos:
        etapa = "(i) detector" if p == "i" else "(iv) detector + SwinIR"
        linhas += [(p, etapa, r) for r in a[(a.etapa == etapa) & (a.video == nome)].itertuples()]
    ncol = 4
    nlin = -(-len(linhas) // ncol)
    fig, axes = plt.subplots(nlin, ncol, figsize=(4.5 * ncol, 3.6 * nlin if nome == "Moorburg" else 5.2 * nlin), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (p, etapa, r) in zip(axes.flat, linhas):
        q = int(r.quadro)
        ax.imshow(vid.read_frame(c["video"]["arquivo"], q))
        ax.contour(refs[q], [0.5], colors="lime", linewidths=1.2)
        m = cv2.imread(str(OUT / f"{p}_{nome}_{q:06d}.png"), cv2.IMREAD_GRAYSCALE)
        if m is not None and m.any():
            ax.contour(m > 0, [0.5], colors="deepskyblue", linewidths=1.2)
        ax.set_title(f"{etapa} | quadro {q}\nIoU = {r.IoU:.2f} | conf = {r.conf:.2f} | texto '{r.texto}'", fontsize=9)
    fig.suptitle(f"SAM 3 como detector quadro a quadro, {nome}: verde = referência, azul = SAM 3", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / f"grade_i_{nome}.png", dpi=70)
    plt.close(fig)
    print(OUT / f"grade_i_{nome}.png")
