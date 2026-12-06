"""Consulta (06/12/2026): vento do ERA5 em NÍVEIS DE PRESSÃO na Revap, 19/07/2021, 17–19 UTC (não muda o pipeline).

Para cada nível (950, 925, 900, 875, 850 hPa) e hora: altitude aproximada (geopotencial / 9,80665, m acima do nível do
mar), velocidade e direção PARA onde vai (norte verdadeiro), por interpolação bilinear no ponto da tocha. Comparação com
o ERA5 de níveis únicos a 100 m acima do solo (arquivo já em data/era5/) e a altura da camada limite (blh).

Baixa reanalysis-era5-pressure-levels com a chave de config/chaves.py (pluma.era5.load_key); cache em data/era5/
(era5pl_<data>_<hash>.nc + .json com o pedido). Saídas: results/era5_niveis_revap/tabela.csv e resumo.md.
Uso: PYTHONPATH=src .venv/bin/python experimentos/era5_niveis_revap.py
"""
import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import xarray as xr

from pluma import era5, paths
from pluma.wind import speed_direction

root = paths.project_root()
TOCHA = (-23.19953, -45.83467)              # Revap, Flare #1 (config/revap_2021-07-19.yaml)
HORAS = ["17:00", "18:00", "19:00"]
NIVEIS = ["850", "875", "900", "925", "950"]
G0 = 9.80665
FONTE_M = 589 + 136                         # altitude da saída da fumaça (base 589 m + 136 m)
PEDIDO = {"product_type": ["reanalysis"], "variable": ["geopotential", "u_component_of_wind", "v_component_of_wind"],
          "year": ["2021"], "month": ["07"], "day": ["19"], "time": HORAS, "pressure_level": NIVEIS,
          "area": [-22.75, -46.25, -23.75, -45.25],          # N, O, S, L: grade de 0,25° com folga para a bilinear
          "data_format": "netcdf", "download_format": "unarchived"}
DATASET = "reanalysis-era5-pressure-levels"
SINGLE = root / "data" / "era5" / "era5_20210719_040708bb605e.nc"   # níveis únicos (u100, v100, blh), 16–20 UTC
OUT = root / "results" / "era5_niveis_revap"


def baixar():
    h = hashlib.sha256(json.dumps(PEDIDO, sort_keys=True).encode()).hexdigest()[:12]
    dest = root / "data" / "era5" / f"era5pl_20210719_{h}.nc"
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    import cdsapi

    url, key = era5.load_key(root)
    tmp = dest.with_suffix(".part")
    cdsapi.Client(url=url, key=key, quiet=True, progress=False).retrieve(DATASET, PEDIDO, str(tmp))
    tmp.replace(dest)
    dest.with_suffix(".json").write_text(json.dumps(dict(produto=DATASET, pedido=PEDIDO, ponto=list(TOCHA),
                                                         baixado_utc=datetime.now(timezone.utc).isoformat(timespec="seconds")),
                                                    indent=1, ensure_ascii=False))
    return dest


def no_ponto(ds):
    """Interpolação bilinear (linear em lat e lon na grade regular) no ponto da tocha."""
    return ds.interp(latitude=TOCHA[0], longitude=TOCHA[1], method="linear")


def eixo_tempo(ds):
    return next(n for n in ("valid_time", "time") if n in ds.coords)


def _md(df):
    """Tabela markdown sem o pacote tabulate."""
    f = lambda v: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)
    return "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
                     + ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    arq = baixar()
    pl = no_ponto(xr.open_dataset(arq))
    t_n, p_n = eixo_tempo(pl), next(n for n in ("pressure_level", "level", "isobaricInhPa") if n in pl.coords)
    sl = no_ponto(xr.open_dataset(SINGLE))
    ts_n = eixo_tempo(sl)
    linhas = []
    for t in pl[t_n].values:
        hora = pd.Timestamp(t).strftime("%H UTC")
        s = sl.sel({ts_n: t})
        U, para, _ = speed_direction(float(s.u100), float(s.v100))
        linhas.append(dict(hora=hora, nivel="100 m (níveis únicos)", altitude_m=None, acima_da_fonte_m=None,
                           velocidade_m_s=round(float(U), 2), para_graus=round(float(para), 1), blh_m=round(float(s.blh)),
                           u=round(float(s.u100), 2), v=round(float(s.v100), 2)))
        for p in sorted(pl[p_n].values, reverse=True):
            x = pl.sel({t_n: t, p_n: p})
            z = float(x.z) / G0
            U, para, _ = speed_direction(float(x.u), float(x.v))
            linhas.append(dict(hora=hora, nivel=f"{int(p)} hPa", altitude_m=round(z), acima_da_fonte_m=round(z - FONTE_M),
                               velocidade_m_s=round(float(U), 2), para_graus=round(float(para), 1), blh_m=None,
                               u=round(float(x.u), 2), v=round(float(x.v), 2)))
    df = pd.DataFrame(linhas)
    df.to_csv(OUT / "tabela.csv", index=False)
    # giro com a altura: diferença de direção (850 hPa − 100 m), positiva = horário (veering), negativa = anti-horário
    giros = []
    for hora, g in df.groupby("hora"):
        d100 = g[g.nivel.str.startswith("100")].para_graus.iloc[0]
        for _, r in g[g.nivel.str.endswith("hPa")].iterrows():
            giros.append(dict(hora=hora, nivel=r.nivel, altitude_m=r.altitude_m,
                              giro_desde_100m_graus=round(float((r.para_graus - d100 + 180) % 360 - 180), 1)))
    gi = pd.DataFrame(giros)
    gi.to_csv(OUT / "giro.csv", index=False)
    md = ["# ERA5 em níveis de pressão na Revap (19/07/2021)", "",
          f"Ponto: tocha {TOCHA} (bilinear). Fonte da fumaça a ~{FONTE_M} m de altitude. Pedido: `{arq.name}` "
          f"({DATASET}); 100 m e blh: `{SINGLE.name}` (níveis únicos; 100 m acima do SOLO do modelo).", "",
          _md(df), "", "Giro da direção em relação aos 100 m (+ = horário, − = anti-horário):", "",
          _md(gi)]
    (OUT / "resumo.md").write_text("\n".join(md) + "\n")
    print(df.to_string(index=False))
    print()
    print(gi.pivot(index="nivel", columns="hora", values="giro_desde_100m_graus").to_string())
    print("\nsaídas:", OUT, "| arquivo ERA5:", arq)


if __name__ == "__main__":
    main()
