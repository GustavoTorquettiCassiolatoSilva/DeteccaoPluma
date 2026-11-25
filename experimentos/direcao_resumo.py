"""Tabela markdown do teste C ponta a ponta (lê results/<pasta>/resumo*.csv, junta e ordena pelos casos).
Uso: PYTHONPATH=src .venv/bin/python experimentos/direcao_resumo.py [pasta]   (padrão: direcao_teste_c)"""
import sys

import pandas as pd

from pluma import paths
from pluma.synthetic import casos_direcao, casos_visada

pasta = paths.project_root() / "results" / (sys.argv[1] if len(sys.argv) > 1 else "direcao_teste_c")
d = pd.concat([pd.read_csv(p) for p in sorted(pasta.glob("resumo*.csv"))]).drop_duplicates("caso", keep="last")
ordem = list(casos_direcao()) + list(casos_visada())
d = d.set_index("caso").loc[[c for c in ordem if c in set(d.caso if "caso" in d else d.index)]].reset_index()


def ok(v):
    return "—" if pd.isna(v) else ("✔" if str(v) in ("True", "true", "1", "1.0") else "✘")


print("| caso | ψ verdade | vento (para) | (c) azimute | erro | (c) ok | (b) lado | ok | (b) profundidade | ok | (a) imagem | ok | alcance (m) | vento × vídeo |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in d.itertuples():
    print(f"| {r.caso} | {r.psi_verdade:+.0f}° | {r.verdade_para:.0f}° | {r.azimute} | {'' if pd.isna(r.erro) else f'{r.erro:+.0f}°'} | {ok(r.c_ok)} | "
          f"{r.b_lado} | {ok(r.b_lado_ok)} | {r.b_prof} | {ok(r.b_prof_ok)} | {r.a_horizontal}, {r.a_vertical} | "
          f"{ok(r.a_h_ok)}{ok(r.a_v_ok)} | {'' if pd.isna(r.alcance_m) else f'{r.alcance_m:.0f}'} | {r.vento} |")
erradas = d[(d.c_ok == False) | (d.b_lado_ok == False) | (d.b_prof_ok == False) | (d.a_h_ok == False) | (d.a_v_ok == False)]  # noqa: E712
print(f"\nrespostas confiantes e ERRADAS: {len(erradas)} ({', '.join(erradas.caso) or 'nenhuma'})")
