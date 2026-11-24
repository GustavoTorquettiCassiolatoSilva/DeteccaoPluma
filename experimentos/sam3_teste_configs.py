"""Teste do SAM 3, passo (d): gera configs TEMPORÁRIAS (em results/sam3_teste/, não versionadas) iguais às de
Joinville, só com o SAM 3 como 1ª fonte de semente. As configs do projeto e o padrão NÃO mudam.
Uso: python experimentos/sam3_teste_configs.py <texto>
"""
import sys

import yaml

from pluma import paths

root = paths.project_root()
texto = sys.argv[1]
for nome in ("exemplo", "minimo_joinville_com_topo"):
    c = yaml.safe_load((root / "config" / f"{nome}.yaml").read_text())
    s = c.setdefault("segmentacao", {})
    s["sementes"] = ["sam3_texto"] + [x for x in s.get("sementes", ["deteccao", "cliques", "opacidade"]) if x != "sam3_texto"]
    s["texto_sam3"] = texto
    destino = root / "results" / "sam3_teste" / f"tmp_{nome}_sam3.yaml"
    destino.write_text(f"# TEMPORÁRIA (teste do SAM 3): cópia de config/{nome}.yaml com o SAM 3 como 1ª semente.\n"
                       + yaml.safe_dump(c, allow_unicode=True, sort_keys=False))
    print(destino, s["sementes"], texto)
