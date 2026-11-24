"""Item 5 (24/11/2026): conferência de TODAS as entradas antes de rodar, numa mensagem só (pluma.conferir)."""
import cv2
import numpy as np
import pytest
import yaml

from pluma import conferir, config as cfgmod
from pluma.geometry import axis_bearing_from_target, initial_bearing, magnetic_declination


@pytest.fixture
def video_curto(tmp_path):
    p = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 180))
    for i in range(20):
        f = np.full((180, 320, 3), 120, np.uint8)
        f[60:150, 200:208] = 40           # "chaminé"
        w.write(f)
    w.release()
    return p


def _cfg(tmp_path, arquivo, **secoes):
    c = dict(modo="video", video=dict(arquivo=str(arquivo)), vento=dict(fonte="manual"), deteccao=dict(detector="fundo"))
    for k, v in secoes.items():
        c.setdefault(k, {}).update(v)
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(c, allow_unicode=True))
    return p


def test_varios_erros_numa_mensagem_so(tmp_path, video_curto):
    p = _cfg(tmp_path, video_curto, camera=dict(lat=-48.9, lon=-26.2, azimute_graus="trinta e seis"),
             chamine=dict(topo_xy_px=[900, 50]), deteccao=dict(detector="yolo"), metadados=dict(fuso="America/Joinville"),
             video=dict(trechos=[dict(t0_s=5, t1_s=3)]))
    r = conferir.entradas(p)
    m = conferir.mensagem(r)
    assert len(r["erros"]) >= 4, m
    for trecho in ("detector", "azimute", "trecho inválido", "fuso", "topo_xy_px"):
        assert trecho in m, (trecho, m)


def test_config_coleta_chaves_desconhecidas(tmp_path, video_curto):
    p = _cfg(tmp_path, video_curto, camera=dict(azimutee=30), chamine=dict(topo=[1, 2]))
    cfg, erros = cfgmod.conferir(p)
    assert sum("chave desconhecida" in e for e in erros) == 2
    with pytest.raises(cfgmod.ConfigError):
        cfgmod.carregar(p)


def test_lat_lon_trocadas_e_sinal(tmp_path, video_curto):
    assert "TROCADAS" in conferir.coordenadas("camera", -48.89, -26.24, "America/Sao_Paulo")[0]
    assert "SINAL" in conferir.coordenadas("camera", 26.24, -48.89, "America/Sao_Paulo")[0]
    assert conferir.coordenadas("camera", -26.24, -48.89, "America/Sao_Paulo") == []
    assert conferir.coordenadas("camera", 53.49, 9.95, "Europe/Berlin") == []
    p = _cfg(tmp_path, video_curto, camera=dict(lat=-48.89, lon=-26.24), chamine=dict(lat=-26.2434, lon=-48.8969))
    m = conferir.mensagem(conferir.entradas(p))
    assert "TROCADAS" in m and "km uma da outra" in m


def test_rumo_magnetico_x_verdadeiro(tmp_path, video_curto):
    cam = dict(lat=-23.55, lon=-46.63)
    ch = dict(lat=-23.545, lon=-46.625)          # ~750 m a NE
    W, H, hf = 320, 180, 60.0
    eixo = axis_bearing_from_target(initial_bearing(cam["lat"], cam["lon"], ch["lat"], ch["lon"]), 204, W, hf)
    from datetime import datetime
    dec = magnetic_declination(cam["lat"], cam["lon"], datetime.now())
    # bússola de verdade (magnético = verdadeiro − declinação), mas dita "verdadeiro": a chaminé sai do campo de visão
    p = _cfg(tmp_path, video_curto, camera=dict(cam, azimute_graus=round((eixo - dec) % 360, 1), azimute_referencia="verdadeiro",
                                                hfov_graus=hf / 2.5), chamine=dict(ch, topo_xy_px=[204, 60]))
    m = conferir.mensagem(conferir.entradas(p))
    assert "Provável referência trocada" in m, m
    p = _cfg(tmp_path, video_curto, camera=dict(cam, azimute_graus=round((eixo - dec) % 360, 1), azimute_referencia="magnetico",
                                                hfov_graus=hf / 2.5), chamine=dict(ch, topo_xy_px=[204, 60]))
    assert "INCONSISTÊNCIA de rumo" not in conferir.mensagem(conferir.entradas(p))


def test_metadados_x_video_real(tmp_path, video_curto):
    p = _cfg(tmp_path, video_curto, metadados=dict(resolucao_fps="480x848, 30 fps", camera="celular vertical"))
    m = conferir.mensagem(conferir.entradas(p))
    assert "INCONSISTÊNCIA entre os metadados e o vídeo" in m
    assert "480x848" in m and "vertical" in m and "fps" in m
    p = _cfg(tmp_path, video_curto, metadados=dict(resolucao_fps="320x180, 10 fps"))
    assert "INCONSISTÊNCIA entre os metadados" not in conferir.mensagem(conferir.entradas(p))


def test_video_ilegivel_e_data_no_futuro(tmp_path):
    ruim = tmp_path / "ruim.mp4"
    ruim.write_bytes(b"isto nao e um video")
    p = _cfg(tmp_path, ruim, metadados=dict(data_hora_local="2099-01-01 08:00:00"))
    r = conferir.entradas(p)
    m = conferir.mensagem(r)
    assert "ilegível" in m and "FUTURO" in m


def test_tamanhos_implicitos():
    cfg = cfgmod.PADRAO | dict(camera=dict(cfgmod.PADRAO["camera"], hfov_graus=60.0),
                               chamine=dict(cfgmod.PADRAO["chamine"], distancia_camera_m=400.0, topo_xy_px=[600, 100], base_xy_px=[600, 400]))
    linhas, av = conferir.tamanhos(cfg, 1280, 720)
    h = next(x for x in linhas if x["grandeza"].startswith("altura"))
    assert 100 < h["valor"] < 115 and h["ok"] and not av      # 400 m × (260 + 40) px / 1108,5 px
    cfg["chamine"]["distancia_camera_m"] = 5000.0
    linhas, av = conferir.tamanhos(cfg, 1280, 720)
    assert any("INCONSISTÊNCIA de tamanho" in a for a in av)
