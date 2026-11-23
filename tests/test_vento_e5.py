"""E5: vento observado (INMET, METAR) e ERA5 nas horas vizinhas."""
import io
import zipfile
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from pluma import observado as ob

CAB = ("REGIAO:;S\nUF:;SC\nESTACAO:;ITAPOA\nCODIGO (WMO):;A851\nLATITUDE:;-26,08138888\nLONGITUDE:;-48,64166666\n"
       "ALTITUDE:;6,18\nDATA DE FUNDACAO:;06/06/07\n"
       "Data;Hora UTC;PRECIPITAÇÃO TOTAL, HORÁRIO (mm);TEMPERATURA DO AR - BULBO SECO, HORARIA (°C);"
       "UMIDADE RELATIVA DO AR, HORARIA (%);VENTO, DIREÇÃO HORARIA (gr) (° (gr));VENTO, RAJADA MAXIMA (m/s);"
       "VENTO, VELOCIDADE HORARIA (m/s);\n")
LINHAS = ("2025/11/24;1000 UTC;0;18,9;97;344;,9;0;\n2025/11/24;1100 UTC;2;19,3;97;167;,8;,1;\n"
          "2025/11/24;1200 UTC;0;19,6;96;193;2,9;1,2;\n2025/11/24;1300 UTC;0;-9999;-9999;-9999;-9999;-9999;\n")


def csv_inmet(tmp_path, nome="INMET_S_SC_A851_ITAPOA_01-01-2025_A_31-12-2025.CSV"):
    p = tmp_path / nome
    p.write_bytes((CAB + LINHAS).encode("latin-1"))
    return p


def test_ler_inmet(tmp_path):
    meta, df = ob.ler_inmet(csv_inmet(tmp_path))
    assert meta["ESTACAO"] == "ITAPOA" and meta["LATITUDE"] == pytest.approx(-26.0814) and meta["ALTITUDE"] == 6.18
    r = df.set_index("instante_utc").loc[pd.Timestamp("2025-11-24 11:00", tz="UTC")]
    assert (r.dir_de_graus, r.velocidade_m_s, r.rajada_m_s, r.temp_C) == (167, 0.1, 0.8, 19.3)
    assert df.velocidade_m_s.isna().iloc[-1]                  # -9999 = sem dado


def test_obter_inmet_guarda_so_a_estacao_e_apaga_o_zip(tmp_path):
    def baixar(url, destino):
        assert url.endswith("/2025.zip")
        with zipfile.ZipFile(destino, "w") as z:
            z.writestr("2025/INMET_S_SC_A851_ITAPOA_01-01-2025_A_31-12-2025.CSV", (CAB + LINHAS).encode("latin-1"))
            z.writestr("2025/INMET_S_SC_A806_FLORIANOPOLIS_01-01-2025_A_31-12-2025.CSV", b"x")
        return destino
    out = ob.obter_inmet(2025, "_A851_", tmp_path / "inmet", tmp_path / "tmp", baixar=baixar)
    assert [p.name for p in out] == ["INMET_S_SC_A851_ITAPOA_01-01-2025_A_31-12-2025.CSV"]
    assert not list((tmp_path / "tmp").glob("*.zip")) and len(list((tmp_path / "inmet").iterdir())) == 1
    assert ob.obter_inmet(2025, "_A851_", tmp_path / "inmet", tmp_path / "tmp", baixar=None) == out   # cache: não baixa
    with pytest.raises(FileNotFoundError):
        ob.obter_inmet(2025, "_A999_", tmp_path / "x", tmp_path / "tmp", baixar=baixar)


def test_ler_metar_e_calmo(tmp_path):
    p = tmp_path / "SBJV_20251124.csv"
    p.write_text("station,valid,lon,lat,drct,sknt,gust,tmpf,metar\n"
                 "SBJV,2025-11-24 10:00,-48.7974,-26.2245,0.00,0.00,M,66.20,SBJV 241000Z 00000KT\n"
                 "SBJV,2025-11-24 11:00,-48.7974,-26.2245,220.00,3.00,M,66.20,SBJV 241100Z 22003KT\n")
    meta, df = ob.ler_metar(p)
    assert meta["estacao"] == "SBJV" and meta["LATITUDE"] == -26.2245
    assert np.isnan(df.dir_de_graus.iloc[0]) and df.velocidade_m_s.iloc[0] == 0    # calmo: sem direção
    assert df.dir_de_graus.iloc[1] == 220 and df.velocidade_m_s.iloc[1] == pytest.approx(1.543, abs=1e-3)
    assert df.temp_C.iloc[1] == pytest.approx(19.0)
    assert ob.obter_metar("SBJV", date(2025, 11, 24), tmp_path, baixar=None) == p     # cache


def test_comparacao_com_era5_e_geometria():
    obs = pd.DataFrame(dict(instante_utc=pd.to_datetime(["2025-11-24 10:00", "2025-11-24 11:00"]).tz_localize("UTC"),
                            dir_de_graus=[np.nan, 220.0], velocidade_m_s=[0.0, 1.54], rajada_m_s=np.nan))
    era = {10: dict(speed10=1.28, dir_from10=169.0), 11: dict(speed10=0.37, dir_from10=197.0), 12: dict(speed10=0.6, dir_from10=239.0)}
    c = ob.comparar_com_era5(obs, lambda t: era[t.hour], [datetime(2025, 11, 24, h) for h in (10, 11, 12)])
    assert c.dif_vel.iloc[1] == pytest.approx(1.17) and c.dif_dir.iloc[1] == pytest.approx(23)
    assert np.isnan(c.dif_dir.iloc[0]) and np.isnan(c.obs_vel.iloc[2])     # calmo; 12 UTC sem observação a menos de 30 min
    assert ob.dif_angular(350, 10) == 20 and ob.dif_angular(10, 350) == -20
    assert ob.distancia_km(-26.2434, -48.8969, -26.2245, -48.7974) == pytest.approx(10.1, abs=0.2)


def test_era5_horas_tabela(tmp_path):
    xr = pytest.importorskip("xarray")
    t = pd.to_datetime(["2025-11-24 10:00", "2025-11-24 11:00", "2025-11-24 12:00"])
    lat, lon = np.array([-26.5, -26.25, -26.0]), np.array([-49.0, -48.75])
    u = np.zeros((3, 3, 2)); v = np.ones((3, 3, 2)) * np.array([1.0, 2.0, 3.0])[:, None, None]
    ds = xr.Dataset({k: (("valid_time", "latitude", "longitude"), a) for k, a in
                     dict(u10=u, v10=v, u100=u, v100=2 * v, blh=np.full((3, 3, 2), 300.0), tcc=np.ones((3, 3, 2))).items()},
                    coords=dict(valid_time=t, latitude=lat, longitude=lon))
    from pluma import wind
    tab, res = wind.era5_horas(ds, -26.24, -48.9, [datetime(2025, 11, 24, h) for h in (10, 11, 12)])
    assert list(tab.vel10.round(3)) == [1, 2, 3] and list(tab.para10.round()) == [0, 0, 0] and list(tab.de10.round()) == [180] * 3
    assert res["vel10_faixa"] == (1.0, 3.0) and res["dir100_dispersao_deg"] == pytest.approx(0)
