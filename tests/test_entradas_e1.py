"""Etapa E1: entradas geográficas (azimute em texto, declinação WMM, eixo da câmera), movimento da câmera
e trechos, download do ERA5 com cache, incerteza do horário no vento, aplicabilidade do modelo e config."""
import json
import os
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from pluma import camera, era5, paths, wind
from pluma import config as cfgmod
from pluma import diffusion as dif
from pluma import geometry as geo
from pluma import video as vid
from pluma.segmentation import Detection

ROOT = Path(__file__).resolve().parents[1]


# ---------- azimute, declinação e eixo da câmera ----------

@pytest.mark.parametrize("texto, graus, ref", [
    (36, 36.0, None), ("36°", 36.0, None), ("36 graus", 36.0, None),
    ("36° a partir do norte", 36.0, None), ("36,5° magnético", 36.5, "magnetico"),
    ("200 verdadeiro", 200.0, "verdadeiro"), ("-10", 350.0, None),
    ("NE", 45.0, None), ("SSO", 202.5, None), ("L", 90.0, None), ("N36E", 36.0, None),
    ("S20O", 200.0, None), ("N10W", 350.0, None), ("S 30 E", 150.0, None),
])
def test_azimute_em_texto(texto, graus, ref):
    assert geo.parse_azimuth(texto) == (pytest.approx(graus), ref)


@pytest.mark.parametrize("texto", ["nordeste-ish", "N100E", "", "abc"])
def test_azimute_invalido(texto):
    with pytest.raises(ValueError):
        geo.parse_azimuth(texto)


@pytest.mark.parametrize("ano, alt_km, lat, lon, D", [   # WMM2025_TEST_VALUES.txt (NOAA/NCEI)
    (2025.0, 0, 80, 0, 1.28), (2025.0, 0, -80, 240, 68.78), (2025.0, 0, 0, 120, -0.16),
    (2027.5, 100, 80, 0, 2.16), (2027.5, 0, -80, 240, 68.49),
])
def test_declinacao_contra_valores_oficiais_do_wmm2025(ano, alt_km, lat, lon, D):
    assert geo.magnetic_declination(lat, lon, ano, alt_m=alt_km * 1000) == pytest.approx(D, abs=0.01)


def test_declinacao_em_joinville_e_da_ordem_de_menos_20():
    assert -21.5 < geo.magnetic_declination(-26.25, -48.90, datetime(2025, 11, 24, 11)) < -19.0


def test_eixo_da_camera_a_partir_do_alvo():
    assert geo.axis_bearing_from_target(100, 240, 480, 44) == pytest.approx(100)
    assert geo.axis_bearing_from_target(100, 480, 480, 44) == pytest.approx(100 - 22)   # alvo na borda direita
    assert geo.axis_bearing_from_target(10, 0, 480, 44) == pytest.approx(10 + 22)


def test_geometria_por_rumo_da_chamine_e_por_bussola():
    cam = dict(cfgmod.PADRAO["camera"], lat=-26.0, lon=-48.0, incerteza_posicao_m=30, azimute_graus="rumo_chamine", focal_equiv_mm=26)
    ch = dict(cfgmod.PADRAO["chamine"], lat=-26.0 + 300 / 111195, lon=-48.0, incerteza_posicao_m=0)   # 300 m ao norte
    g = geo.camera_geometry(cam, ch, 480, 848, source_xy=(240, 400), rel_escala=0.3)
    assert g["dist_m"] == pytest.approx(300, rel=1e-3) and g["azimute_verdadeiro"] == pytest.approx(0, abs=0.01)
    assert g["hfov_graus"] == pytest.approx(geo.hfov_from_equiv_focal(26, (480, 848)), rel=1e-6)
    assert g["mpp"] == pytest.approx(geo.mpp_from_fov(300, g["hfov_graus"], 480))
    # 30 m de raio (1σ radial) a 300 m: ~21 m por eixo -> rumo ~4°, distância ~7%; escala soma os 30% do campo de visão
    assert g["sigma_azimute_graus"] == pytest.approx(np.degrees(np.arctan(30 / np.sqrt(2) / 300)), rel=0.05)
    assert g["rel_mpp"] == pytest.approx(np.hypot(0.3, 30 / np.sqrt(2) / 300), rel=0.05)
    assert "monte_carlo" in g and g["mpp_ic95"][0] < g["mpp"] < g["mpp_ic95"][1]
    assert not g["avisos"]
    bus = dict(cam, azimute_graus="20° magnético", declinacao_graus="wmm")
    g2 = geo.camera_geometry(bus, ch, 480, 848, (240, 400), when_local=datetime(2025, 11, 24, 8))
    assert g2["azimute_verdadeiro"] == pytest.approx((20 + g2["declinacao"]) % 360) and -22 < g2["declinacao"] < -18
    sem = geo.camera_geometry(dict(cam, lat=None), ch, 480, 848, (240, 400))
    assert sem["azimute_verdadeiro"] is None and sem["mpp"] is None and sem["avisos"]


# ---------- movimento da câmera ----------

def _cena(seed=0, H=240, W=160):
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur((rng.random((H, W)) * 255).astype(np.uint8), (0, 0), 1.5)
    return cv2.cvtColor(cv2.equalizeHist(base), cv2.COLOR_GRAY2RGB)


def _transforma(img, escala=1.0, dx=0.0, dy=0.0, centro=(80, 160)):
    M = cv2.getRotationMatrix2D(centro, 0, escala)
    M[:, 2] += (dx, dy)
    return cv2.warpAffine(img, M, img.shape[1::-1], borderMode=cv2.BORDER_REFLECT), M


def test_similaridade_recupera_zoom_e_translacao():
    a = _cena()
    b, M = _transforma(a, 1.5, 4, -3)
    s = camera.similarity(a, b, y0_frac=0.2)
    assert s["escala"] == pytest.approx(1.5, abs=0.01)
    assert camera.apply(s["M"], (80, 200)) == pytest.approx(tuple(M @ [80, 200, 1]), abs=1.0)


def _video_com_zoom(path):
    """2 s parados, 1 s de zoom até 1,6x com panorâmica, 2 s parados (10 fps)."""
    a = _cena(1)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 240))
    for i in range(50):
        t = i / 10
        z = 1.0 if t < 2 else (1.6 if t >= 3 else 1 + 0.6 * (t - 2))
        f, _ = _transforma(a, z, 0 if t < 2 else 30 * min(t - 2, 1))
        w.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    w.release()
    return path


def test_trechos_parados_e_zoom_entre_trechos(tmp_path):
    p = _video_com_zoom(tmp_path / "z.mp4")
    mov = camera.motion(p, step_s=0.1, y0_frac=0.2)
    segs = camera.stable_segments(mov, min_dur_s=1.0)
    assert len(segs) == 2 and segs[0][1] == pytest.approx(2.0, abs=0.15) and segs[1][0] == pytest.approx(3.0, abs=0.15)
    assert mov.escala_acum.iloc[-1] == pytest.approx(1.6, abs=0.05)
    tr = camera.segment_frames(p, [dict(t0_s=0, t1_s=1.9), dict(t0_s=3.1, t1_s=4.9)], ref_xy=(80, 100), y0_frac=0.2)
    assert tr[0]["zoom"] == 1.0 and tr[1]["zoom"] == pytest.approx(1.6, abs=0.02)
    _, M = _transforma(_cena(1), 1.6, 30)
    assert tr[1]["fonte_xy_px"] == pytest.approx(tuple(M @ [80, 100, 1]), abs=1.5)
    R = camera.register_frames(p, [0, 10, 40], 0, (80, 100), y0_frac=0.2, pontos={"A": (80, 100), "B": (40, 150)})
    assert R.zoom.tolist() == pytest.approx([1.0, 1.0, 1.6], abs=0.02)
    assert (R.fx_A == R.fonte_x).all() and R.fy_B.iloc[2] == pytest.approx((M @ [40, 150, 1])[1], abs=1.5)


def test_process_segments_junta_trechos_com_caches_separados(tmp_path):
    p = _video_com_zoom(tmp_path / "z.mp4")

    class Det:
        def detect_all(self, fr):
            m = fr.mean(axis=2) > 128
            return [Detection((0, 0, 160, 240), 0.9, m)]

    trs = [dict(t0_s=0, t1_s=1.9, zoom=1.0, fonte_xy_px=(80, 100)), dict(t0_s=3.1, t1_s=4.9, zoom=1.6, fonte_xy_px=(90, 110))]
    df, pastas, ev = vid.process_segments(p, trs, Det(), tmp_path / "res", target_fps=5, chamines=["C1"],
                                          assoc=dict(raio_assoc_px=500))
    assert set(df.trecho) == {0, 1} and set(df.pluma) == {"C1"}
    assert df.groupby("trecho").zoom.first().tolist() == [1.0, 1.6]
    assert len(set(pastas.values())) == 2 and all(vid.load_mask_file(a) is not None for a in df.arquivo.dropna())
    assert vid.load_mask(next(iter(pastas.values())), 99999) is None


# ---------- ERA5 ----------

def test_pedido_era5_cobre_o_horario_com_margem():
    r = era5.build_request(-26.2481, -48.9045, datetime(2025, 11, 24, 11, 0), margem_s=3600)
    assert r["time"] == ["09:00", "10:00", "11:00", "12:00", "13:00"]
    assert (r["year"], r["month"], r["day"]) == (["2025"], ["11"], ["24"])
    N, W_, S, E = r["area"]
    assert N > -26.2481 > S and W_ < -48.9045 < E and all(abs(x * 4 - round(x * 4)) < 1e-9 for x in r["area"])
    assert {"10m_u_component_of_wind", "100m_v_component_of_wind", "2m_temperature"} <= set(r["variable"])
    with pytest.raises(ValueError, match="meia-noite"):
        era5.build_request(-26, -48, datetime(2025, 11, 24, 23, 30), margem_s=3600)


class ClienteFalso:
    def __init__(self):
        self.n = 0

    def retrieve(self, dataset, pedido, alvo):
        self.n += 1
        assert dataset == era5.DATASET
        Path(alvo).write_bytes(b"netcdf falso")


def test_download_era5_usa_cache(tmp_path):
    c = ClienteFalso()
    p1 = era5.fetch(-26.25, -48.9, datetime(2025, 11, 24, 11), tmp_path, tmp_path, margem_s=3600, cliente=c)
    p2 = era5.fetch(-26.25, -48.9, datetime(2025, 11, 24, 11), tmp_path, tmp_path, margem_s=3600, cliente=c)
    assert p1 == p2 and c.n == 1 and p1.read_bytes() == b"netcdf falso"
    reg = json.loads(p1.with_suffix(".json").read_text())
    assert reg["produto"] == era5.DATASET and reg["margem_s"] == 3600
    era5.fetch(-26.25, -48.9, datetime(2025, 11, 25, 11), tmp_path, tmp_path, cliente=c)   # outro dia = outro arquivo
    assert c.n == 2


def test_chave_do_cds_so_de_config_chaves(tmp_path):
    with pytest.raises(FileNotFoundError):
        era5.load_key(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "chaves.py").write_text('CDS_URL = "https://x/api"\nCDS_KEY = "abc"\n')
    assert era5.load_key(tmp_path) == ("https://x/api", "abc")


def test_incerteza_do_horario_alarga_o_vento(tmp_path):
    import xarray as xr

    lat, lon = np.array([-26.0, -26.25]), np.array([-49.0, -48.75]) % 360
    t = pd.date_range("2025-11-24 10:00", periods=3, freq="h")
    dims = ("valid_time", "latitude", "longitude")
    u = np.stack([np.full((2, 2), x) for x in (2.0, 2.0, 0.0)])     # vento gira de leste (10-11 h) para norte (12 h)
    v = np.stack([np.full((2, 2), x) for x in (0.0, 0.0, 2.0)])
    ds = xr.Dataset({"u10": (dims, u), "v10": (dims, v)}, coords={"valid_time": t, "latitude": lat, "longitude": lon})
    nc = tmp_path / "e.nc"
    ds.to_netcdf(nc)
    vento = dict(cfgmod.PADRAO["vento"], fonte="era5", era5_arquivo=nc)
    sem = wind.wind_from_config(vento, -26.1, -48.9, datetime(2025, 11, 24, 11))
    com = wind.wind_from_config(vento, -26.1, -48.9, datetime(2025, 11, 24, 11), incerteza_horario_s=3600)
    assert sem["sig_dir"] == pytest.approx(0, abs=1e-6) and sem["faixa_horario"] is None
    assert com["sig_dir"] > 20 and com["faixa_horario"]["direcao_para"] == pytest.approx([90, 0])


# ---------- modelo de difusão: quando se aplica ----------

def test_aplicabilidade_do_modelo():
    assert dif.model_applicability(3.0, 0.87, 4.0) == (True, [])
    ok, motivos = dif.model_applicability(0.99, 1.0, -80.0)
    assert not ok and len(motivos) == 2
    assert not dif.model_applicability(3.0, 0.1, 0.0)[0]
    assert not dif.model_applicability(3.0, 0.9, float("nan"))[0]


# ---------- configuração e .env ----------

def test_config_do_exemplo_de_joinville():
    c = cfgmod.carregar("config/exemplo.yaml", ROOT)
    assert c["modo"] == "video" and len(c["video"]["trechos"]) == 2
    assert c["metadados"]["incerteza_horario_s"] == 3600 and any("recortado" in h for h in c["metadados"]["hipoteses"])
    assert c["camera"]["azimute_graus"] == "rumo_chamine" and c["vento"]["fonte"] == "era5"
    assert c["vento"]["era5_dir"] == ROOT / "data" / "era5"


def _yaml(tmp_path, texto):
    p = tmp_path / "c.yaml"
    p.write_text(texto, encoding="utf-8")
    return p


def test_config_valida_trechos_azimute_e_declinacao(tmp_path):
    for txt, msg in [("video:\n  trechos: [{t0_s: 4, t1_s: 1}]\n", "trecho"),
                     ("video:\n  trechos: [{t0: 0, t1_s: 1}]\n", "trecho"),
                     ("camera:\n  azimute_graus: nordestinho\n", "azimute"),
                     ("camera:\n  declinacao_graus: auto\n", "declinacao")]:
        with pytest.raises(cfgmod.ConfigError, match=msg):
            cfgmod.carregar(_yaml(tmp_path, "modo: demo\n" + txt), ROOT)
    c = cfgmod.carregar(_yaml(tmp_path, "modo: demo\nvideo:\n  trechos: auto\ncamera:\n  azimute_graus: '36° a partir do norte'\n  declinacao_graus: wmm\n"), ROOT)
    assert c["video"]["trechos"] == "auto"


def test_dotenv(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text('# comentário\nexport PLUMA_TESTE_A="1"\nPLUMA_TESTE_B=2\n\nlixo\n')
    monkeypatch.delenv("PLUMA_TESTE_A", raising=False)
    monkeypatch.setenv("PLUMA_TESTE_B", "já definida")
    assert paths.load_dotenv(tmp_path) == ["PLUMA_TESTE_A", "PLUMA_TESTE_B"]
    assert os.environ["PLUMA_TESTE_A"] == "1" and os.environ["PLUMA_TESTE_B"] == "já definida"
    monkeypatch.delenv("PLUMA_TESTE_A")
    assert paths.load_dotenv(tmp_path / "nao_existe") == []


def test_monte_carlo_das_posicoes_joinville():
    cam = dict(lat=-26.2439, lon=-48.8972, incerteza_posicao_m=25)
    ch = dict(lat=-26.2434, lon=-48.8969, incerteza_posicao_m=20)
    hf = geo.hfov_from_equiv_focal(26, (480, 848))
    r = geo.position_monte_carlo(cam, ch, 480, hf, source_x=282, rel_escala=0.0)
    assert r["rumo"]["mediana"] == pytest.approx(28.3, abs=1.5) and 18 < r["rumo"]["sigma"] < 30   # "da ordem de ±25°"
    assert r["eixo_camera"]["mediana"] == pytest.approx(geo.axis_bearing_from_target(28.3, 282, 480, hf), abs=1.5)
    lo, hi = r["distancia_m"]["ic95"]
    assert lo < 63.1 < hi and r["distancia_m"]["mediana"] > 63.1   # ruído de posição puxa a distância para cima
    # longe (erro pequeno perto da distância): Monte Carlo ~ linearização
    longe = geo.position_monte_carlo(dict(cam, incerteza_posicao_m=5), dict(lat=-26.20, lon=-48.8969, incerteza_posicao_m=0), 480, hf)
    d = geo.haversine_m(-26.2439, -48.8972, -26.20, -48.8969)
    assert longe["rumo"]["sigma"] == pytest.approx(np.degrees(5 / np.sqrt(2) / d), rel=0.05)
