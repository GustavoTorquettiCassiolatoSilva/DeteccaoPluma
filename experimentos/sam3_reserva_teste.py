"""SAM 3 de RESERVA isolado (24/11/2026): processo filho sob systemd-run (MemoryMax = RAM − 1 GB, MemorySwapMax = swap
livre), textos "smoke" e "steam", escolha pela máscara aceita (ligada ao topo) de maior confiança, como no pipeline
(pluma.sementes.escolher_multi com a ordem só ["sam3_texto"]). Joinville, quadro 60 (quadro da semente do trecho 0).

No pipeline completo, nesta máquina (10 GB de RAM + 4 GB de swap), o SAM 3 normalmente NÃO cabe (o notebook já segura o
SAM 2 e o resto): a reserva pula para a opacidade com aviso. Este script confere o caminho em que ele roda.
Uso: PYTHONPATH=src .venv/bin/python experimentos/sam3_reserva_teste.py
Saída: results/sam3_reserva_teste/isolado/ (sam3_reserva.json, semente.png, resumo.json)
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


from pluma import paths, sam3_reserva as s3r, sementes as sm, video as vid

root = paths.project_root()
OUT = root / "results" / "sam3_reserva_teste" / "isolado"
OUT.mkdir(parents=True, exist_ok=True)
from pluma import config as cfgmod
cfg = cfgmod.carregar(root / "results" / "sam3_reserva_teste" / "exec" / "config_efetiva.yaml", root)
VIDEO = root / cfg["video"]["arquivo"]
Q = 60
# topo REGISTRADO no quadro 60 (a câmera deriva até ~60 px em Joinville), como o fontes_de do pipeline, tirado da
# execução ponta a ponta (results/sam3_reserva_teste/exec -> results/<run_id>/deteccoes.csv)
import pandas as pd
run_id = json.loads((root / "results" / "sam3_reserva_teste" / "exec" / "decisoes.json").read_text()).get("run_id")
d = pd.read_csv(root / "results" / (run_id or "pluma-20261124T234601Z") / "deteccoes.csv")
lin = d[(d.frame == Q) & (d.pluma == "C1")].iloc[0]
topo = (float(lin.fonte_x), float(lin.fonte_y))
RAIO_ASSOC = float(cfg["plumas"]["raio_assoc_px"])
print("memória:", s3r.cabe(root / "modelos" / "sam3.pt"), flush=True)
print("topo registrado:", topo, "| raio de associação:", RAIO_ASSOC, flush=True)
res = s3r.Sam3Reserva(root / "modelos" / "sam3.pt", VIDEO, conf=0.25, cache_dir=OUT / "cache", registro=OUT / "sam3_reserva.json")
r = None
try:
    r = sm.escolher_multi(0, [Q], lambda q: vid.read_frame(VIDEO, q), lambda q: {"C1": topo}, ["C1"], ("sam3_texto",), sam3=res,
                          area_max=float(cfg['segmentacao']['semente_area_max']), cobertura_min=float(cfg['segmentacao']['semente_cobertura_min']),
                          raio_px=float(cfg['segmentacao']['semente_raio_px']), raio_assoc_px=RAIO_ASSOC)
    s = r["sementes"]["C1"]
    print("semente:", s["fonte"], "texto", s["texto"], f"{s['mascara'].mean():.1%} do quadro", flush=True)
    f = vid.read_frame(VIDEO, Q)
    plt.figure(figsize=(8, 5)); plt.imshow(f); plt.contour(s["mascara"], [.5], colors="red"); plt.plot(*topo, "c+", ms=14)
    plt.title(f"SAM 3 de reserva, quadro {Q}: texto '{s['texto']}'"); plt.axis("off"); plt.savefig(OUT / "semente.png", dpi=90, bbox_inches="tight")
except sm.SementeAusente as e:
    print("sem semente:", e.tentativas, flush=True)
tent = (r or {}).get("tentativas") or []
(OUT / "resumo.json").write_text(json.dumps(dict(eventos=res.eventos, tentativas=tent), indent=1, ensure_ascii=False, default=str))
print(json.dumps(res.eventos, indent=1, ensure_ascii=False, default=str))
