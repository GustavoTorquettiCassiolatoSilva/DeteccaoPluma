"""Vento: componentes u/v -> velocidade e direção; leitura de ERA5; altura e fuso horário."""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

# Expoentes da lei de potência por classe de estabilidade (EPA ISC3).
POWER_LAW_EXP = {
    "rural": dict(A=0.07, B=0.07, C=0.10, D=0.15, E=0.35, F=0.55),
    "urbano": dict(A=0.15, B=0.15, C=0.20, D=0.25, E=0.30, F=0.30),
}


def speed_direction(u, v):
    """u (leste), v (norte) em m/s -> (velocidade, direção PARA onde vai, direção DE onde vem).

    Direções em graus a partir do norte, sentido horário.
    """
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    to_deg = np.degrees(np.arctan2(u, v)) % 360.0
    return np.hypot(u, v), to_deg, (to_deg + 180.0) % 360.0


def scale_to_height(speed, z_from, z_to, p=0.15):
    """Lei de potência: o ERA5 dá vento a 10 m (ou 100 m); a pluma sai no topo da chaminé."""
    return np.asarray(speed, float) * (z_to / z_from) ** p


def local_to_utc(dt: datetime, tz: str = "America/Sao_Paulo") -> datetime:
    """O ERA5 é em UTC; o horário do vídeo é local."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=ZoneInfo(tz))
    return dt.astimezone(ZoneInfo("UTC")).replace(tzinfo=None)


_VARS = ("u10", "v10", "u100", "v100", "t2m", "d2m", "sp", "blh", "tcc")


def _circ_spread(dirs_deg):
    """Maior desvio (graus) das direções em relação à direção média (média vetorial)."""
    r = np.radians(np.asarray(dirs_deg, float))
    mean = np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360
    return float(np.max(np.abs((np.asarray(dirs_deg) - mean + 180) % 360 - 180)))


def load_era5_point(src, lat, lon, when_utc: datetime | None = None) -> dict:
    """Interpola o ERA5 (netCDF ou xarray.Dataset) em (lat, lon) e no instante `when_utc` (UTC).

    Devolve também metadados do produto (grade, passo de tempo, variáveis, unidades) e a dispersão
    entre as 4 células vizinhas: indicador de quanto o vento varia na escala da grade.
    """
    import xarray as xr

    ds = src if isinstance(src, xr.Dataset) else xr.open_dataset(src)
    for d in ("number", "expver"):
        if d in ds.dims:
            ds = ds.mean(d, skipna=True) if ds.sizes[d] > 1 else ds.isel({d: 0}, drop=True)
    lat_n = "latitude" if "latitude" in ds.coords else "lat"
    lon_n = "longitude" if "longitude" in ds.coords else "lon"
    t_n = next((n for n in ("valid_time", "time") if n in ds.coords), None)

    ds = ds.sortby(lat_n)
    lon_q = lon % 360 if float(ds[lon_n].max()) > 180 else lon
    if t_n is not None and t_n in ds.dims:
        if ds.sizes[t_n] == 1:
            dst = ds.isel({t_n: 0})
        elif when_utc is None:
            raise ValueError("O arquivo tem vários instantes: informe when_utc (UTC).")
        else:
            dst = ds.interp({t_n: np.datetime64(when_utc)})
    else:
        dst = ds
    pt = dst.interp({lat_n: lat, lon_n: lon_q})

    raw = {v: float(pt[v]) for v in _VARS if v in pt}
    out = dict(raw)
    for h in ("10", "100"):
        if f"u{h}" in raw and f"v{h}" in raw:
            s, to, fr = speed_direction(raw[f"u{h}"], raw[f"v{h}"])
            out[f"speed{h}"], out[f"dir_to{h}"], out[f"dir_from{h}"] = float(s), float(to), float(fr)
    if "t2m" in raw:
        out["t2m_C"] = raw["t2m"] - 273.15
    if "d2m" in raw:
        out["d2m_C"] = raw["d2m"] - 273.15
    if "sp" in raw:
        out["sp_hPa"] = raw["sp"] / 100.0

    la, lo = dst[lat_n].values, dst[lon_n].values
    dt_h = None
    if t_n is not None and t_n in ds.dims and ds.sizes[t_n] > 1:
        dt_h = float(np.median(np.diff(ds[t_n].values)) / np.timedelta64(1, "h"))
    out["meta"] = dict(
        grade_graus=float(abs(la[1] - la[0])) if len(la) > 1 else None, passo_horas=dt_h,
        variaveis=[v for v in _VARS if v in ds], unidades={v: ds[v].attrs.get("units") for v in _VARS if v in ds},
        metodo="interpolação bilinear em (lat, lon) e linear no tempo",
    )
    if len(la) > 1 and len(lo) > 1:
        i0 = int(np.clip(np.searchsorted(la, lat) - 1, 0, len(la) - 2))
        j0 = int(np.clip(np.searchsorted(lo, lon_q) - 1, 0, len(lo) - 2))
        corners = dst.isel({lat_n: [i0, i0 + 1], lon_n: [j0, j0 + 1]})
        for h in ("10", "100"):
            if f"u{h}" in corners and f"v{h}" in corners:
                sp_, to_, _ = speed_direction(corners[f"u{h}"].values.ravel(), corners[f"v{h}"].values.ravel())
                out[f"speed{h}_faixa"] = (float(sp_.min()), float(sp_.max()))
                out[f"dir_to{h}_dispersao_deg"] = _circ_spread(to_)
    return out


def wind_from_config(vento: dict, lat=None, lon=None, when_utc: datetime | None = None, incerteza_horario_s=None) -> dict:
    """Vento da análise a partir da seção `vento` da config (ERA5 ou manual).

    ERA5: usa 100 m se houver (mais perto do topo de chaminés altas), senão 10 m; a incerteza
    relativa da velocidade é a maior entre `incerteza_rel` e a meia-faixa das 4 células vizinhas
    NO MESMO NÍVEL usado. Devolve u, v, nível (m), incerteza relativa, dispersão de direção (graus),
    t2m/d2m (°C, se houver) e metadados do produto (§9 do guia).
    Com `incerteza_horario_s` (ex.: horário "por volta das 8h" = 3600 s), o vento também é lido em
    t ± incerteza; a meia-faixa de velocidade e de direção nesse intervalo entra nas incertezas.
    """
    rel = float(vento["incerteza_rel"])
    if vento["fonte"] == "era5":
        if not vento["era5_arquivo"]:
            raise ValueError("vento.fonte = era5 exige vento.era5_arquivo (netCDF).")
        if lat is None or lon is None or when_utc is None:
            raise ValueError("ERA5 exige lat/lon (chaminé ou câmera) e data/hora do vídeo.")
        era = load_era5_point(vento["era5_arquivo"], lat, lon, when_utc)
        lvl = "100" if "u100" in era else "10"
        faixa = era.get(f"speed{lvl}_faixa")
        if faixa and era.get(f"speed{lvl}"):
            rel = max(rel, (faixa[1] - faixa[0]) / (2 * era[f"speed{lvl}"]))
        sig_dir = era.get(f"dir_to{lvl}_dispersao_deg", 0.0)
        faixa_t = None
        if incerteza_horario_s:
            from datetime import timedelta

            dt = timedelta(seconds=float(incerteza_horario_s))
            pts = [load_era5_point(vento["era5_arquivo"], lat, lon, w) for w in (when_utc - dt, when_utc + dt)] + [era]
            sp = [p[f"speed{lvl}"] for p in pts]
            dirs = [p[f"dir_to{lvl}"] for p in pts]
            faixa_t = dict(velocidade=(min(sp), max(sp)), direcao_para=dirs[:2], dispersao_direcao_deg=_circ_spread(dirs))
            rel = max(rel, (max(sp) - min(sp)) / (2 * era[f"speed{lvl}"]))
            sig_dir = max(sig_dir, _circ_spread(dirs))
        return dict(fonte="ERA5", u=era[f"u{lvl}"], v=era[f"v{lvl}"], z_ref=float(lvl), rel_u=rel,
                    sig_dir=sig_dir, t2m_C=era.get("t2m_C"), d2m_C=era.get("d2m_C"), era5=era, when_utc=when_utc,
                    faixa_horario=faixa_t)
    if vento["u_m_s"] is None:
        raise ValueError("Informe o vento: vento.fonte = era5 com era5_arquivo, ou u_m_s e v_m_s.")
    return dict(fonte="manual", u=float(vento["u_m_s"]), v=float(vento["v_m_s"]), z_ref=float(vento["altura_ref_m"]),
                rel_u=rel, sig_dir=0.0, t2m_C=None, d2m_C=None, era5=None, when_utc=when_utc, faixa_horario=None)


def era5_horas(src, lat, lon, horas_utc):
    """ERA5 em cada hora pedida (UTC, sem interpolar no tempo se a hora é da grade) no ponto (lat, lon).
    Devolve (tabela, resumo): tabela com velocidade e direção (de onde vem / para onde vai) a 10 m e 100 m, camada limite,
    nuvens e temperatura; resumo com a faixa de velocidade a 100 m e a 10 m e a dispersão da direção entre as horas
    (incerteza do horário 'por volta das 8h' = ±1 h)."""
    import pandas as pd

    rows = []
    for h in horas_utc:
        e = load_era5_point(src, lat, lon, h)
        rows.append(dict(hora_utc=h, vel10=e.get("speed10"), de10=e.get("dir_from10"), para10=e.get("dir_to10"),
                         vel100=e.get("speed100"), de100=e.get("dir_from100"), para100=e.get("dir_to100"),
                         blh_m=e.get("blh"), tcc=e.get("tcc"), t2m_C=e.get("t2m_C"),
                         dispersao_celulas_100_deg=e.get("dir_to100_dispersao_deg")))
    tab = pd.DataFrame(rows)
    res = {}
    for n in ("10", "100"):
        v, d = tab[f"vel{n}"].dropna(), tab[f"para{n}"].dropna()
        if len(v):
            res[f"vel{n}_faixa"] = (float(v.min()), float(v.max()))
            res[f"dir{n}_dispersao_deg"] = _circ_spread(d.values) if len(d) > 1 else 0.0
    return tab, res
