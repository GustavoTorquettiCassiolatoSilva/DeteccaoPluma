"""Download do ERA5 (Copernicus CDS) num ponto e intervalo de horas, com cache em disco.

Produto: "reanalysis-era5-single-levels" (horário, grade 0,25° ≈ 28 km). Baixa uma caixa pequena em
volta do ponto (para interpolar e medir a dispersão entre células vizinhas) e as horas que cobrem o
instante do vídeo ± a incerteza do horário, com uma hora a mais de cada lado.

A chave fica SÓ em config/chaves.py (decisão do usuário, ver CLAUDE.md); nunca em notebooks.
O ERA5 sai com ~5 dias de atraso. Requer conta no CDS e aceite da licença do conjunto no site.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

DATASET = "reanalysis-era5-single-levels"
VARIAVEIS = {  # nome no CDS -> nome no netCDF
    "10m_u_component_of_wind": "u10", "10m_v_component_of_wind": "v10",
    "100m_u_component_of_wind": "u100", "100m_v_component_of_wind": "v100",
    "2m_temperature": "t2m", "2m_dewpoint_temperature": "d2m", "surface_pressure": "sp",
    "boundary_layer_height": "blh", "total_cloud_cover": "tcc",
}


def load_key(root):
    """(url, chave) de config/chaves.py na raiz do projeto."""
    p = Path(root) / "config" / "chaves.py"
    if not p.exists():
        raise FileNotFoundError(f"{p} não existe: crie com CDS_URL e CDS_KEY (ver CLAUDE.md).")
    spec = importlib.util.spec_from_file_location("_chaves_pluma", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not getattr(mod, "CDS_KEY", None):
        raise ValueError(f"CDS_KEY vazia em {p}.")
    return getattr(mod, "CDS_URL", "https://cds.climate.copernicus.eu/api"), mod.CDS_KEY


def build_request(lat, lon, when_utc: datetime, margem_s=0.0, meia_caixa_graus=0.5):
    """Pedido ao CDS: caixa de ±meia_caixa_graus e horas inteiras de (t - margem - 1 h) a (t + margem + 1 h).

    Devolve um dicionário só com tipos simples (o hash dele identifica o arquivo em cache).
    """
    ini = when_utc - timedelta(seconds=margem_s) - timedelta(hours=1)
    fim = when_utc + timedelta(seconds=margem_s) + timedelta(hours=1)
    h, horas = ini.replace(minute=0, second=0, microsecond=0), []
    while h <= fim + timedelta(hours=1) - timedelta(seconds=1):
        horas.append(h)
        h += timedelta(hours=1)
    dias = sorted({x.date() for x in horas})
    if len(dias) > 1:
        raise ValueError("intervalo cruza a meia-noite UTC: não suportado (pedir em duas vezes).")

    def r(x):  # grade de 0,25°: arredonda a caixa para fora
        return math.floor(x * 4) / 4

    return {
        "product_type": ["reanalysis"], "variable": sorted(VARIAVEIS),
        "year": [f"{dias[0].year}"], "month": [f"{dias[0].month:02d}"], "day": [f"{dias[0].day:02d}"],
        "time": [f"{x.hour:02d}:00" for x in horas],
        "area": [r(lat + meia_caixa_graus) + 0.25, r(lon - meia_caixa_graus), r(lat - meia_caixa_graus), r(lon + meia_caixa_graus) + 0.25],
        "data_format": "netcdf", "download_format": "unarchived",
    }


def cache_path(pedido, pasta):
    h = hashlib.sha256(json.dumps(pedido, sort_keys=True).encode()).hexdigest()[:12]
    return Path(pasta) / f"era5_{pedido['year'][0]}{pedido['month'][0]}{pedido['day'][0]}_{h}.nc"


def fetch(lat, lon, when_utc, pasta, root, margem_s=0.0, cliente=None):
    """Garante o netCDF do pedido em `pasta` (baixa só se não estiver em cache). Devolve o caminho.

    Junto do .nc grava <nome>.json com o pedido (registro, §9 do guia: produto, variáveis, período).
    `cliente`: para testes; por padrão cdsapi.Client com a chave de config/chaves.py.
    """
    pedido = build_request(lat, lon, when_utc, margem_s)
    dest = cache_path(pedido, pasta)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    if cliente is None:
        import cdsapi

        url, key = load_key(root)
        cliente = cdsapi.Client(url=url, key=key, quiet=True, progress=False)
    tmp = dest.with_suffix(".part")
    cliente.retrieve(DATASET, pedido, str(tmp))
    tmp.replace(dest)
    dest.with_suffix(".json").write_text(json.dumps(dict(produto=DATASET, pedido=pedido, ponto=[lat, lon],
                                                         instante_utc=when_utc.isoformat(), margem_s=margem_s,
                                                         baixado_utc=datetime.now(timezone.utc).isoformat(timespec="seconds")),
                                                    indent=1, ensure_ascii=False))
    return dest


def fetch_extra(lat, lon, when_utc, pasta, root, variaveis=("total_precipitation", "2m_dewpoint_temperature"), margem_s=0.0,
                cliente=None):
    """Pedido SEPARADO (cache próprio) para variáveis que não estão no pedido principal, ex.: precipitação total
    ('tp', m acumulados na hora -> mm/h). Não muda o pedido principal (nem o cache dele)."""
    pedido = build_request(lat, lon, when_utc, margem_s)
    pedido["variable"] = sorted(variaveis)
    dest = cache_path(pedido, pasta)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    if cliente is None:
        import cdsapi

        url, key = load_key(root)
        cliente = cdsapi.Client(url=url, key=key, quiet=True, progress=False)
    tmp = dest.with_suffix(".part")
    cliente.retrieve(DATASET, pedido, str(tmp))
    tmp.replace(dest)
    dest.with_suffix(".json").write_text(json.dumps(dict(produto=DATASET, pedido=pedido, ponto=[lat, lon], instante_utc=when_utc.isoformat(),
                                                         baixado_utc=datetime.now(timezone.utc).isoformat(timespec="seconds")),
                                                    indent=1, ensure_ascii=False))
    return dest


def precipitacao_mm_h(arquivo, lat, lon, horas_utc):
    """Precipitação total do ERA5 (mm na hora que termina em cada instante) no ponto, por interpolação bilinear."""
    import numpy as np
    import xarray as xr

    import zipfile

    arquivo = Path(arquivo)
    if zipfile.is_zipfile(arquivo):   # o CDS devolve ZIP quando o pedido mistura variáveis instantâneas e acumuladas
        acc = arquivo.with_name(arquivo.stem + "_accum.nc")
        if not acc.exists():
            with zipfile.ZipFile(arquivo) as z:
                nome = next(n for n in z.namelist() if "accum" in n)
                acc.write_bytes(z.read(nome))
        arquivo = acc
    ds = xr.open_dataset(arquivo)
    t_n = next(n for n in ("valid_time", "time") if n in ds.coords)
    lat_n = "latitude" if "latitude" in ds.coords else "lat"
    lon_n = "longitude" if "longitude" in ds.coords else "lon"
    ds = ds.sortby(lat_n)
    out = {}
    for h in horas_utc:
        v = ds["tp"].sel({t_n: np.datetime64(h)}, method="nearest").interp({lat_n: lat, lon_n: lon})
        out[h] = float(v) * 1000.0
    return out
