"""Etapa E0: caminhos a partir da raiz, configuração YAML, cache identificado, prompt do SAM, fluxo
óptico no vídeo inteiro e correções menores (consistência no 1º quadro, incerteza do vento por nível)."""
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from pluma import config as cfgmod
from pluma import flow, paths, tracking, wind
from pluma import segmentation as seg
from pluma import video as vid
from pluma.segmentation import Detection

ROOT = Path(__file__).resolve().parents[1]


# ---------- caminhos e configuração ----------

def test_raiz_do_projeto_independe_do_diretorio_atual(monkeypatch):
    monkeypatch.chdir(ROOT / "notebooks")
    assert paths.project_root() == ROOT
    assert paths.resolve("data/x.mp4") == ROOT / "data" / "x.mp4"
    assert paths.resolve("/abs/x.mp4") == Path("/abs/x.mp4")
    assert paths.resolve(None) is None


@pytest.mark.parametrize("nome", ["demo.yaml", "meu_video.yaml"])
def test_configs_do_repositorio_carregam(nome):
    c = cfgmod.carregar(f"config/{nome}", ROOT)
    assert set(cfgmod.PADRAO) <= set(c)
    if c["modo"] == "video":
        assert c["video"]["arquivo"].is_absolute() and c["video"]["arquivo"].parent == ROOT / "data"


def test_config_demo_reproduz_o_demo_antigo():
    c = cfgmod.carregar("config/demo.yaml", ROOT)
    assert c["modo"] == "demo" and c["metadados"]["data_hora_local"] == datetime(2026, 1, 15, 10, 0)
    assert (c["vento"]["u_m_s"], c["vento"]["v_m_s"]) == (1.5, -2.598)
    assert c["camera"]["azimute_graus"] + c["camera"]["declinacao_graus"] == pytest.approx(90.0)


def _yaml(tmp_path, texto):
    p = tmp_path / "c.yaml"
    p.write_text(texto, encoding="utf-8")
    return p


def test_config_rejeita_chave_desconhecida_e_opcao_invalida(tmp_path):
    with pytest.raises(cfgmod.ConfigError, match="camera.azimut"):
        cfgmod.carregar(_yaml(tmp_path, "modo: demo\ncamera:\n  azimut: 30\n"), ROOT)
    with pytest.raises(cfgmod.ConfigError, match="prompt"):
        cfgmod.carregar(_yaml(tmp_path, "modo: demo\nsegmentacao:\n  prompt: meio\n"), ROOT)
    with pytest.raises(cfgmod.ConfigError, match="video.arquivo"):
        cfgmod.carregar(_yaml(tmp_path, "modo: video\n"), ROOT)
    with pytest.raises(cfgmod.ConfigError, match="data_hora"):
        cfgmod.carregar(_yaml(tmp_path, "modo: demo\nmetadados:\n  data_hora_local: ontem\n"), ROOT)


def test_hash_da_config_nao_depende_da_maquina(tmp_path):
    p = _yaml(tmp_path, "modo: video\nvideo:\n  arquivo: data/a.mp4\n")
    a, b = cfgmod.carregar(p, ROOT), cfgmod.carregar(p, tmp_path)
    assert a["video"]["arquivo"] != b["video"]["arquivo"]
    assert a["_origem"]["sha256_12"] == b["_origem"]["sha256_12"]


# ---------- cache identificado ----------

def _video(path, n=12, shift=0):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (64, 48))
    for i in range(n):
        f = np.full((48, 64, 3), 40, np.uint8)
        cv2.rectangle(f, (10 + shift, 10), (30 + shift, 30), (230, 230, 230), -1)
        w.write(f)
    w.release()
    return path


class Contador:
    """Detector falso: caixa fixa + máscara do retângulo claro; conta as chamadas."""

    def __init__(self):
        self.n = 0

    def __call__(self, fr):
        self.n += 1
        m = fr.mean(axis=2) > 128
        return Detection((0, 0, 64, 48), 0.9, m) if m.any() else None


def test_cache_separa_videos_diferentes(tmp_path):
    a, b = _video(tmp_path / "a.mp4"), _video(tmp_path / "b.mp4", shift=20)
    ia, ib = vid.cache_identity(a, fps_analise=4), vid.cache_identity(b, fps_analise=4)
    assert vid.cache_dir(tmp_path, ia) != vid.cache_dir(tmp_path, ib)
    assert vid.cache_dir(tmp_path, ia) != vid.cache_dir(tmp_path, vid.cache_identity(a, fps_analise=2))
    # mesmo nome de arquivo, conteúdo diferente -> outra identidade
    b.replace(a)
    assert vid.cache_identity(a, fps_analise=4)["video_sha256"] == ib["video_sha256"]


def test_cache_retoma_mesmo_video_e_recusa_outro(tmp_path):
    a, b = _video(tmp_path / "a.mp4"), _video(tmp_path / "b.mp4", shift=20)
    ia = vid.cache_identity(a, fps_analise=4)
    d = vid.cache_dir(tmp_path, ia)
    det = Contador()
    df1 = vid.process_video(a, det, d, target_fps=4, ident=ia)
    n1 = det.n
    df2 = vid.process_video(a, det, d, target_fps=4, ident=ia)
    assert n1 == len(df1) > 0 and det.n == n1  # 2ª execução não chama o detector
    pd.testing.assert_frame_equal(df1, df2)
    with pytest.raises(ValueError, match="outro vídeo"):
        vid.process_video(b, det, d, target_fps=4, ident=vid.cache_identity(b, fps_analise=4))
    with pytest.raises(ValueError, match="exige ident"):
        vid.process_video(a, det, d, target_fps=4)


def test_cache_tolera_queda_no_meio_da_escrita_e_apaga_mascaras_orfas(tmp_path):
    a = _video(tmp_path / "a.mp4")
    ia = vid.cache_identity(a, fps_analise=4)
    d = vid.cache_dir(tmp_path, ia)
    det = Contador()
    ref = vid.process_video(a, det, d, target_fps=4, ident=ia)
    linhas = (d / "frames.jsonl").read_text().splitlines()
    (d / "frames.jsonl").write_text("\n".join(linhas[:5]) + "\n" + linhas[5][:10])  # última linha truncada
    (d / "masks" / "f000999.png").write_bytes(b"lixo")  # máscara sem linha no cache
    det.n = 0
    df = vid.process_video(a, det, d, target_fps=4, ident=ia)
    assert det.n == len(ref) - 5
    pd.testing.assert_frame_equal(df, ref)
    assert not (d / "masks" / "f000999.png").exists()
    assert all(json.loads(l) for l in (d / "frames.jsonl").read_text().splitlines())


def test_sem_retomada_nao_sobram_mascaras_antigas(tmp_path):
    a = _video(tmp_path / "a.mp4")
    d = tmp_path / "c"
    vid.process_video(a, Contador(), d, target_fps=4, resume=False)
    df = vid.process_video(a, lambda fr: None, d, target_fps=4, resume=False)
    assert not df.detected.any() and not list((d / "masks").glob("*.png"))
    assert vid.load_mask(d, 0) is None


# ---------- prompt do SAM 2 (bug 5) ----------

def _pluma_em_L(H=200, W=200):
    m = np.zeros((H, W), bool)
    m[20:190, 10:40] = True    # sobe pela esquerda
    m[20:50, 10:190] = True    # e dobra para a direita no alto
    return m


class SamFalso:
    """Imita o SAM: sem ponto devolve a pluma; com ponto devolve a região (pluma ou céu) que contém o ponto."""

    def __init__(self, pluma):
        self.pluma = pluma

    def __call__(self, frame, box, pts, labels):
        if not len(pts):
            return self.pluma.copy()
        x, y = (int(round(c)) for c in pts[0])
        return self.pluma.copy() if self.pluma[y, x] else ~self.pluma


def test_prompt_interior_evita_ponto_no_ceu():
    m = _pluma_em_L()
    sam, box, fr = SamFalso(m), (10, 20, 190, 190), np.zeros((*m.shape, 3), np.uint8)
    assert not m[105, 100]  # o centro da caixa está no céu
    centro = seg.segment_in_box(fr, box, sam, "centro")
    interior = seg.segment_in_box(fr, box, sam, "interior")
    iou = lambda p: (p & m).sum() / (p | m).sum()
    assert iou(centro) < 0.2 and iou(interior) == 1.0
    x, y = seg.interior_point(m)
    assert m[int(y), int(x)]
    with pytest.raises(ValueError):
        seg.segment_in_box(fr, box, sam, "meio")


# ---------- fluxo óptico no vídeo inteiro (bug 6) ----------

def test_fluxo_optico_usa_todos_os_pares(tmp_path):
    rng = np.random.default_rng(0)
    tex = cv2.GaussianBlur((rng.random((60, 400)) * 255).astype(np.uint8), (0, 0), 2)
    n = 60  # mais que os 41 quadros do código antigo
    frames = [(i, i / 2.0, np.repeat(tex[:, 2 * i: 2 * i + 120, None], 3, axis=2)) for i in range(n)]
    sem = {7, 30}  # quadros sem detecção: o par que começa neles fica de fora
    F = flow.advection_series(iter(frames), lambda i: None if i in sem else np.ones((60, 120), bool), mpp=0.5)
    assert len(F) == n - 1 - len(sem) and not set(F.frame0) & sem
    # a textura anda 2 px PARA A ESQUERDA a cada quadro (0,5 s) -> -4 px/s, 2 m/s com 0,5 m/px
    assert F.vx_px_s.median() == pytest.approx(-4.0, abs=0.3)
    assert F.speed_m_s.median() == pytest.approx(2.0, abs=0.15)


# ---------- correções menores (bug 7) ----------

def test_consistencia_indefinida_no_primeiro_quadro():
    m = np.zeros((20, 20), bool)
    m[5:10, 5:10] = True
    ok = pd.DataFrame(dict(frame=[0, 1, 2], t_s=[0.0, 1.0, 2.0]))
    T = tracking.consecutive_table(ok, lambda f: m)
    assert pd.isna(T.consistente.iloc[0]) and T.consistente.iloc[1:].all()
    assert int((T.consistente == False).sum()) == 0  # noqa: E712


def test_incerteza_do_vento_usa_o_nivel_escolhido(tmp_path):
    import xarray as xr

    lat, lon = np.array([-22.0, -22.25]), np.array([-46.0, -45.75]) % 360
    dims = ("latitude", "longitude")
    ds = xr.Dataset({"u10": (dims, np.array([[2.0, 2.0], [2.0, 2.0]])), "v10": (dims, np.zeros((2, 2))),
                     "u100": (dims, np.array([[2.0, 6.0], [2.0, 6.0]])), "v100": (dims, np.zeros((2, 2)))},
                    coords={"latitude": lat, "longitude": lon})
    nc = tmp_path / "era5.nc"
    ds.to_netcdf(nc)
    vento = dict(cfgmod.PADRAO["vento"], fonte="era5", era5_arquivo=nc)
    W = wind.wind_from_config(vento, -22.125, -45.875, datetime(2026, 1, 15, 12))
    assert W["z_ref"] == 100 and W["u"] == pytest.approx(4.0)
    assert W["rel_u"] == pytest.approx(0.5)  # (6 - 2) / (2 * 4); a faixa de 10 m daria 0 -> 0,30
    M = wind.wind_from_config(dict(cfgmod.PADRAO["vento"], u_m_s=1.0, v_m_s=0.0))
    assert M["fonte"] == "manual" and M["rel_u"] == 0.30
    with pytest.raises(ValueError):
        wind.wind_from_config(cfgmod.PADRAO["vento"])
