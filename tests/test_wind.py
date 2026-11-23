from datetime import datetime

import numpy as np
import pytest

from pluma import wind


def test_speed_direction_cardeais():
    s, to, fr = wind.speed_direction(1, 0)  # vento de oeste, sopra para leste
    assert (s, to, fr) == pytest.approx((1, 90, 270))
    s, to, fr = wind.speed_direction(0, 1)  # vento de sul, sopra para norte
    assert (s, to, fr) == pytest.approx((1, 0, 180))


def test_speed_direction_quadrante_sw():
    s, to, fr = wind.speed_direction(-3, -4)
    assert s == pytest.approx(5)
    assert to == pytest.approx(216.87, abs=0.01)
    assert fr == pytest.approx(36.87, abs=0.01)


def test_lei_de_potencia():
    assert wind.scale_to_height(5, 10, 100, p=0.15) == pytest.approx(5 * 10**0.15)


def test_fuso_sao_paulo():
    assert wind.local_to_utc(datetime(2026, 1, 15, 10, 0)) == datetime(2026, 1, 15, 13, 0)


def test_era5_interpolacao_exata_em_campo_linear():
    import pandas as pd
    import xarray as xr

    lat = np.array([-22.0, -22.25, -22.5])  # ERA5 vem em latitude decrescente
    lon = np.array([-46.0, -45.75, -45.5]) % 360
    t = pd.date_range("2026-01-15 12:00", periods=2, freq="h")
    LAT, LON, T = np.meshgrid(lat, lon - 360, [0, 1], indexing="ij")
    u = 1.0 + 2 * (LON + 46) + 0.5 * T
    v = -1.0 + 4 * (LAT + 22) - 1.0 * T
    ds = xr.Dataset(
        {"u10": (("latitude", "longitude", "valid_time"), u), "v10": (("latitude", "longitude", "valid_time"), v),
         "t2m": (("latitude", "longitude", "valid_time"), np.full(u.shape, 300.0))},
        coords={"latitude": lat, "longitude": lon, "valid_time": t},
    )
    r = wind.load_era5_point(ds, -22.125, -45.875, datetime(2026, 1, 15, 12, 30))
    assert r["u10"] == pytest.approx(1.0 + 2 * 0.125 + 0.25)
    assert r["v10"] == pytest.approx(-1.0 + 4 * (-0.125) - 0.5)
    assert r["t2m_C"] == pytest.approx(26.85)
    assert r["speed10"] == pytest.approx(np.hypot(r["u10"], r["v10"]))
    with pytest.raises(ValueError):
        wind.load_era5_point(ds, -22.125, -45.875)


def test_era5_dispersao_entre_celulas_e_metadados():
    import pandas as pd
    import xarray as xr

    lat = np.array([-22.0, -22.25, -22.5])
    lon = np.array([-46.0, -45.75, -45.5]) % 360
    LAT, LON = np.meshgrid(lat, lon - 360, indexing="ij")
    u, v = 2.0 + 0 * LAT, 0.0 + 4 * (LON + 46)  # direção varia de leste para nordeste ao longo da longitude
    ds = xr.Dataset({"u10": (("latitude", "longitude"), u, {"units": "m s**-1"}), "v10": (("latitude", "longitude"), v)},
                    coords={"latitude": lat, "longitude": lon})
    r = wind.load_era5_point(ds, -22.1, -45.9)
    assert r["dir_to10_dispersao_deg"] > 5 and r["speed10_faixa"][0] < r["speed10"] < r["speed10_faixa"][1] + 1e-9
    assert r["meta"]["grade_graus"] == pytest.approx(0.25) and r["meta"]["unidades"]["u10"] == "m s**-1"
