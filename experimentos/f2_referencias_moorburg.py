"""F2 da noite: referências PROPOSTAS de Moorburg (a revisar) + folha de revisão + negativos de Moorburg e Joinville.

Uso (da raiz): .venv/bin/python experimentos/f2_referencias_moorburg.py <deteccoes.csv da linha de base de Moorburg>
- 12 quadros espalhados no trecho (1 fps): caixa do YOLO (só para limitar a região), topo da chaminé pelo registro
  da linha de base, máscara de contraste (saturação <= 50, brilho >= 110, ligada ao topo) -> cliques automáticos ->
  SAM 2 (imagem). Saída: data/referencia/moorburg/f<q>.png/.json (status PROPOSTA — REVISAR) + folha_revisao.png.
- Negativos: recortes sem pluma (nuvens primeiro) em 6 quadros de Moorburg e 4 de Joinville -> data/negativos/.
"""
import os
import sys
from pathlib import Path

import pandas as pd

from pluma import anotacao, config, negativos as ng, paths, referencias as rf, segmentation as seg, video as vid

root = paths.project_root()
paths.load_dotenv(root)
cfg = config.carregar("config/teste_moorburg.yaml")
VIDEO = cfg["video"]["arquivo"]
base = pd.read_csv(sys.argv[1])
base = base[base.pluma == "C1"].set_index("frame")
det, _ = seg.build_detector(cfg["deteccao"], video_path=VIDEO, api_key=os.environ.get("ROBOFLOW_API_KEY"))
sam = anotacao.Sam2Interativo(root / "modelos" / cfg["segmentacao"]["pesos_sam"])
sha = vid.cache_identity(VIDEO)["video_sha256"]
PASTA = Path(cfg["analise"]["referencia_dir"])
quadros = [30 * k for k in (4, 11, 19, 26, 34, 41, 49, 56, 64, 71, 79, 86)]
linhas = []
for q in quadros:
    f = vid.read_frame(VIDEO, q)
    ds = det.detect_all(f)
    if not ds:
        linhas.append(dict(quadro=q, ok=False, motivo="YOLO sem caixa"))
        continue
    caixa = max(ds, key=lambda d: d.conf).box
    topo = (float(base.fonte_x[q]), float(base.fonte_y[q]))
    r = rf.propor(f, q, caixa, topo, sam, PASTA, VIDEO, sha, clara=True)
    linhas.append({k: v for k, v in r.items() if k not in ("pontos", "rotulos")})
    print(q, r.get("ok"), r.get("motivo", ""), round(r.get("iou_sam_contraste", float("nan")), 3), flush=True)
    # negativos de Moorburg em metade dos quadros (longe da proposta)
    if r.get("ok") and q in quadros[::2]:
        import cv2
        m = cv2.imread(str(PASTA / f"f{q:06d}.png"), 0) > 0
        ng.salvar(ng.recortes(f, m, 384, n=4, margem_px=60), "data/negativos/moorburg", VIDEO, q, prefixo="moorburg")
tab = pd.DataFrame(linhas)
tab.to_csv(PASTA / "resumo_propostas.csv", index=False)
print(tab.to_string())
rf.folha_revisao(VIDEO, PASTA, PASTA / "folha_revisao.png")
# negativos de Joinville: quadros analisados com máscara do pipeline (results da última execução de Joinville)
cj = config.carregar("config/exemplo.yaml")
ultimo = sorted(Path("results").glob("pluma-*/02_joinville_executado.ipynb"))[-1].parent
dj = pd.read_csv(ultimo / "deteccoes.csv")
for q in (0, 60, 120, 390):
    r = dj[(dj.frame == q) & dj.detected]
    if r.empty:
        continue
    m = vid.load_mask_file(r.arquivo.iloc[0])
    f = vid.read_frame(cj["video"]["arquivo"], q)
    ng.salvar(ng.recortes(f, m, 128, n=4, margem_px=20), "data/negativos/joinville", cj["video"]["arquivo"], q, prefixo="joinville")
negs = ng.carregar("data/negativos/moorburg") + ng.carregar("data/negativos/joinville")
print("negativos:", pd.Series([n["tipo"] for n in negs]).value_counts().to_dict(), "| por vídeo:",
      pd.Series([Path(n["video"]).stem for n in negs]).value_counts().to_dict())
