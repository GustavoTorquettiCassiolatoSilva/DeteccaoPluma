"""Baixa (com cache) a precipitação total do ERA5 para Joinville (pedido separado). Uso: .venv/bin/python experimentos/f7_era5_precipitacao.py"""
from datetime import datetime, timedelta
from pluma import config, era5, paths, wind
root = paths.project_root()
c = config.carregar("config/exemplo.yaml")
quando = wind.local_to_utc(datetime.fromisoformat(str(c["metadados"]["data_hora_local"])), c["metadados"]["fuso"])
p = era5.fetch_extra(c["chamine"]["lat"], c["chamine"]["lon"], quando, c["vento"]["era5_dir"], root, margem_s=3600)
print("arquivo:", p.name)
h0 = quando.replace(minute=0, second=0, microsecond=0)
print({f"{h:%H} UTC": round(v, 3) for h, v in era5.precipitacao_mm_h(p, c["chamine"]["lat"], c["chamine"]["lon"], [h0 + timedelta(hours=k) for k in (-1, 0, 1)]).items()}, "mm/h")
