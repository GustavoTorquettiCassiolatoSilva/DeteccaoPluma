"""Vento OBSERVADO para comparar com o ERA5 (E5): estação automática do INMET e METAR de aeroporto.

- INMET: arquivo anual de dados históricos (portal.inmet.gov.br/dadoshistoricos, um ZIP por ano com todas as estações,
  horário em UTC). Baixado uma vez para uma pasta temporária; só o CSV da estação pedida (ex.: Joinville) é guardado.
- METAR: arquivo do Iowa Environmental Mesonet (IEM, mesonet.agron.iastate.edu), relatórios horários do aeroporto
  (ex.: SBJV, Joinville). Vento em nós (convertido para m/s), direção DE ONDE vem.
Nenhum dado do usuário vai nas requisições (User-Agent genérico).

A comparação com o ERA5 é feita NO LOCAL DA ESTAÇÃO e a 10 m (u10, v10), para comparar grandezas equivalentes.
"""
from __future__ import annotations

import io
import re
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

UA = {"User-Agent": "pluma-chamine-academico/0.1"}
URL_INMET = "https://portal.inmet.gov.br/uploads/dadoshistoricos/{ano}.zip"
URL_IEM = ("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station={est}&data=drct&data=sknt&data=gust"
           "&data=tmpf&data=metar&year1={a1}&month1={m1}&day1={d1}&year2={a2}&month2={m2}&day2={d2}"
           "&tz=Etc/UTC&format=onlycomma&latlon=yes&missing=M&trace=T&direct=no&report_type=3&report_type=4")
NO_M_S = 0.514444


def _baixar(url, destino, timeout=600):
    import requests

    destino = Path(destino)
    tmp = destino.with_suffix(destino.suffix + ".part")
    with requests.get(url, headers=UA, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with open(tmp, "wb") as fh:
            for bloco in r.iter_content(1 << 20):
                fh.write(bloco)
    tmp.replace(destino)
    return destino


# ---------------------------------------------------------------- INMET

def extrair_estacao(zip_path, filtro, pasta):
    """Extrai do ZIP anual só os CSVs cujo nome contém `filtro` (ex.: "_SC_A851_" ou "JOINVILLE"). Devolve os caminhos."""
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    out = []
    with zipfile.ZipFile(zip_path) as z:
        for nome in z.namelist():
            if filtro.upper() in Path(nome).name.upper() and nome.upper().endswith(".CSV"):
                alvo = pasta / Path(nome).name
                alvo.write_bytes(z.read(nome))
                out.append(alvo)
    return out


def obter_inmet(ano, filtro, pasta, pasta_tmp, baixar=_baixar):
    """CSV(s) da estação do INMET no ano: usa o que já está em `pasta`; senão baixa o ZIP anual para `pasta_tmp`,
    extrai só a estação e APAGA o ZIP (guarda-se só a estação, decisão do usuário)."""
    pasta = Path(pasta)
    ja = [p for p in pasta.glob("*.CSV") if filtro.upper() in p.name.upper() and f"-{ano}" in p.name] if pasta.exists() else []
    if ja:
        return sorted(ja)
    Path(pasta_tmp).mkdir(parents=True, exist_ok=True)
    zp = baixar(URL_INMET.format(ano=ano), Path(pasta_tmp) / f"inmet_{ano}.zip")
    try:
        out = extrair_estacao(zp, filtro, pasta)
    finally:
        Path(zp).unlink(missing_ok=True)
    if not out:
        raise FileNotFoundError(f"nenhuma estação com '{filtro}' no arquivo anual {ano} do INMET.")
    return out


def _num(s):
    return pd.to_numeric(pd.Series(s).astype(str).str.replace(",", ".", regex=False).str.strip(), errors="coerce")


def ler_inmet(csv):
    """Cabeçalho (estação, código, lat, lon, altitude) e dados horários do CSV do INMET (latin-1, ';', vírgula decimal).
    Devolve (meta, df) com df: instante_utc, dir_de_graus, velocidade_m_s, rajada_m_s, temp_C, umidade_pct.
    -9999 = sem dado (NaN)."""
    raw = Path(csv).read_bytes().decode("latin-1")
    linhas = raw.splitlines()
    meta = {}
    for ln in linhas[:8]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            meta[k.strip().upper()] = v.strip().strip(";").strip()
    for k in ("LATITUDE", "LONGITUDE", "ALTITUDE"):
        if k in meta:
            meta[k] = float(meta[k].replace(",", "."))
    df = pd.read_csv(io.StringIO("\n".join(linhas[8:])), sep=";", dtype=str)
    col = {c: c for c in df.columns}

    def acha(*pal):
        for c in df.columns:
            if all(p in c.upper() for p in pal):
                return c
        return None

    c_data, c_hora = acha("DATA"), acha("HORA")
    hora = df[c_hora].str.extract(r"(\d{2})(\d{2})").astype(float)
    data = pd.to_datetime(df[c_data].str.replace("/", "-"), format="%Y-%m-%d")
    inst = data + pd.to_timedelta(hora[0], unit="h") + pd.to_timedelta(hora[1], unit="m")
    out = pd.DataFrame(dict(instante_utc=inst.dt.tz_localize("UTC"),
                            dir_de_graus=_num(df[acha("VENTO", "DIRE")]).values,
                            velocidade_m_s=_num(df[acha("VENTO", "VELOCIDADE")]).values,
                            rajada_m_s=_num(df[acha("VENTO", "RAJADA")]).values,
                            temp_C=_num(df[acha("TEMPERATURA DO AR")]).values if acha("TEMPERATURA DO AR") else np.nan,
                            umidade_pct=_num(df[acha("UMIDADE RELATIVA DO AR, HORARIA")]).values
                            if acha("UMIDADE RELATIVA DO AR, HORARIA") else np.nan))
    out = out.replace(-9999.0, np.nan)
    meta["arquivo"] = Path(csv).name
    return meta, out


# ---------------------------------------------------------------- METAR (IEM)

def obter_metar(estacao, dia, pasta, baixar=_baixar):
    """CSV do IEM com os METAR da estação no dia (UTC) e no seguinte; cache em `pasta`."""
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    destino = pasta / f"{estacao}_{dia:%Y%m%d}.csv"
    if destino.exists() and destino.stat().st_size > 0:
        return destino
    d2 = dia + timedelta(days=1)
    return baixar(URL_IEM.format(est=estacao, a1=dia.year, m1=dia.month, d1=dia.day, a2=d2.year, m2=d2.month, d2=d2.day), destino)


def ler_metar(csv):
    """(meta, df) do CSV do IEM: instante_utc, dir_de_graus, velocidade_m_s, rajada_m_s, temp_C, metar (texto).
    Vento variável/calmo: direção NaN."""
    df = pd.read_csv(csv, na_values=["M"])
    meta = dict(estacao=str(df.station.iloc[0]), LATITUDE=float(df.lat.iloc[0]), LONGITUDE=float(df.lon.iloc[0]),
                arquivo=Path(csv).name) if len(df) else {}
    out = pd.DataFrame(dict(instante_utc=pd.to_datetime(df.valid).dt.tz_localize("UTC"),
                            dir_de_graus=pd.to_numeric(df.drct, errors="coerce"),
                            velocidade_m_s=pd.to_numeric(df.sknt, errors="coerce") * NO_M_S,
                            rajada_m_s=pd.to_numeric(df.gust, errors="coerce") * NO_M_S,
                            temp_C=(pd.to_numeric(df.tmpf, errors="coerce") - 32) / 1.8,
                            metar=df.metar))
    out.loc[out.velocidade_m_s == 0, "dir_de_graus"] = np.nan
    return meta, out


# ---------------------------------------------------------------- comparação

def dif_angular(a, b):
    """b − a em graus, no intervalo (−180, 180]."""
    return (np.asarray(b, float) - np.asarray(a, float) + 180) % 360 - 180


def distancia_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return float(2 * r * np.arcsin(np.sqrt(a)))


def comparar_com_era5(obs, era_ponto, horas_utc, janela_min=30):
    """Para cada hora: observação mais próxima (até janela_min) e ERA5 a 10 m no local da estação.
    era_ponto(instante_utc) -> dict de wind.load_era5_point. Devolve DataFrame hora_utc, obs_instante,
    obs_vel, obs_dir_de, era5_vel10, era5_dir_de10, dif_vel (obs − ERA5), dif_dir (obs − ERA5, graus)."""
    rows = []
    for h in horas_utc:
        h = pd.Timestamp(h).tz_convert("UTC") if pd.Timestamp(h).tzinfo else pd.Timestamp(h).tz_localize("UTC")
        d = (obs.instante_utc - h).abs()
        i = d.idxmin() if len(d) else None
        o = obs.loc[i] if i is not None and d[i] <= pd.Timedelta(minutes=janela_min) else None
        e = era_ponto(h.to_pydatetime().replace(tzinfo=None))
        r = dict(hora_utc=h, obs_instante=None if o is None else o.instante_utc,
                 obs_vel=np.nan if o is None else o.velocidade_m_s, obs_dir_de=np.nan if o is None else o.dir_de_graus,
                 obs_rajada=np.nan if o is None else o.rajada_m_s,
                 era5_vel10=e.get("speed10", np.nan), era5_dir_de10=e.get("dir_from10", np.nan))
        r["dif_vel"] = r["obs_vel"] - r["era5_vel10"]
        r["dif_dir"] = float(dif_angular(r["era5_dir_de10"], r["obs_dir_de"])) if np.isfinite(r["obs_dir_de"]) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)
