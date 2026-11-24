"""Semente automática do SAM 2 em vídeo (ordem, validação contra o céu, registro) e processamento por trecho."""
import json

import cv2
import numpy as np
import pytest

from pluma import config as cfgmod
from pluma import metodos_seg as ms
from pluma import sementes as sm
from pluma import video as vid
from pluma.segmentation import Detection

H, W, FONTE = 120, 100, (50, 100)


def pluma():
    m = np.zeros((H, W), bool)
    m[40:100, 40:60] = True   # sobe da chaminé (50, 100)
    return m


def ceu():
    m = np.zeros((H, W), bool)
    m[:100] = True
    m[40:100, 40:60] = False  # a pluma vira buraco (caso de Joinville)
    return m


def test_validacao_rejeita_ceu_vazio_e_mascara_solta():
    assert sm.validar(pluma(), FONTE)[0]
    ok, motivo = sm.validar(ceu(), FONTE, area_max=1.0)
    assert not ok and "chaminé" in motivo
    assert not sm.validar(ceu(), FONTE)[0]
    assert not sm.validar(np.zeros((H, W), bool), FONTE)[0]
    solta = np.zeros((H, W), bool); solta[5:20, 5:20] = True
    assert not sm.validar(solta, FONTE)[0]
    junto = pluma() | solta
    assert (sm.componente_da_chamine(junto, FONTE) == pluma()).all()


class Det:
    def __init__(self, m):
        self.m, self.n = m, 0

    def __call__(self, fr):
        self.n += 1
        return None if self.m is None else Detection((0, 0, W, H), 0.6, self.m)


class Sam2Cliques:
    def set_image(self, fr, chave=None):
        pass

    def __call__(self, pontos, rotulos):
        return pluma()


def _escolher(tmp_path, **kw):
    base = dict(trecho=0, quadros=[0, 6, 12], ler_quadro=lambda q: np.zeros((H, W, 3), np.uint8), fonte_de=lambda q: FONTE)
    base.update(kw)
    return sm.escolher(**base)


def test_ordem_das_sementes_e_registro(tmp_path):
    s = _escolher(tmp_path, sam3=Det(pluma()), detector=Det(pluma()))
    assert s["fonte"] == "sam3_texto" and s["quadro"] == 0 and len(s["tentativas"]) == 1
    det = Det(pluma())
    s = _escolher(tmp_path, sam3=None, detector=det)
    assert s["fonte"] == "deteccao" and det.n == 1
    assert s["tentativas"][0]["motivo"].startswith("SAM 3 indisponível") and s["tentativas"][1]["aceita"]
    (tmp_path / "f000006.json").write_text(json.dumps(dict(pontos=[[50, 80]], rotulos=[1])))
    s = _escolher(tmp_path, sam3=Det(ceu()), detector=Det(None), pasta_cliques=tmp_path, sam2_cliques=Sam2Cliques())
    assert s["fonte"] == "cliques" and s["quadro"] == 6 and s["cliques"]["pontos"] == [(50, 80)]
    assert [t["fonte"] for t in s["tentativas"]] == ["sam3_texto", "deteccao", "cliques"]
    assert "céu" in s["tentativas"][0]["motivo"] and s["tentativas"][1]["motivo"] == "nada detectado"
    with pytest.raises(sm.SementeAusente) as e:
        _escolher(tmp_path / "vazia", detector=Det(ceu()), pasta_cliques=tmp_path / "vazia", sam2_cliques=Sam2Cliques())
    assert len(e.value.tentativas) == 3 and "cliques" in str(e.value)


def _video(path, n=40):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (W, H))
    for i in range(n):
        w.write(np.full((H, W, 3), 100, np.uint8))
    w.release()
    return path


def test_quadros_amostrados_iguais_aos_de_iter_frames(tmp_path):
    p = _video(tmp_path / "v.mp4")
    q, step = vid.sampled_indices(p, 5, 0.1, 1.0)
    assert step == 6 and q == [i for i, _, _ in vid.iter_frames(p, 5, 0.1, 1.0)]


def test_processamento_em_modo_video_grava_cache_e_registra_origem(tmp_path, monkeypatch):
    p = _video(tmp_path / "v.mp4")
    chamadas = []

    def falso(video, s, ini, fim, mascara, pesos, passo=3, imgsz=1024):
        chamadas.append((s, ini, fim, passo, mascara.ndim))
        return {q: mascara for q in range(ini, fim + 1, passo)} | {s: mascara}

    monkeypatch.setattr(ms, "sam2_video_bidirectional", falso)
    tr = [dict(t0_s=0.0, t1_s=1.2, zoom=1.0, fonte_xy_px=FONTE)]
    sem = [dict(trecho=0, quadro=12, mascara=pluma(), fonte="cliques")]          # forma antiga: uma semente
    df, pastas, ev = ms.process_segments_sam2video(p, tr, sem, tmp_path / "res", "sam2.1_b.pt", target_fps=5, passo=3)
    assert chamadas == [(12, 0, 36, 3, 2)] and df.detected.all() and set(df.pluma) == {"C1"}
    assert df.set_index("frame").origem.to_dict() == {0: "propagada", 6: "propagada", 12: "semente", 18: "propagada",
                                                       24: "propagada", 30: "propagada", 36: "propagada"}
    assert df.dist_semente.tolist() == [-12, -6, 0, 6, 12, 18, 24] and set(df.fonte_semente) == {"cliques"}
    assert (vid.load_mask_file(df.set_index("frame").arquivo[24]) == pluma()).all() and ev.empty
    df2, _, _ = ms.process_segments_sam2video(p, tr, sem, tmp_path / "res", "sam2.1_b.pt", target_fps=5, passo=3)
    assert len(chamadas) == 1 and df2.frame.tolist() == df.frame.tolist()   # cache
    outra = [dict(sem[0], mascara=~pluma() & (np.arange(H)[:, None] < 100))]
    _, pastas3, _ = ms.process_segments_sam2video(p, tr, outra, tmp_path / "res", "sam2.1_b.pt", target_fps=5, passo=3)
    assert len(chamadas) == 2 and pastas3[0] != pastas[0]                    # outra semente = outro cache
    with pytest.raises(ValueError, match="dividir"):
        ms.process_segments_sam2video(p, tr, sem, tmp_path / "res", "x", target_fps=5, passo=4)
    with pytest.raises(ValueError, match="fora dos quadros"):
        ms.process_segments_sam2video(p, tr, [dict(sem[0], quadro=13)], tmp_path / "res", "x", target_fps=5)


def test_modo_video_com_duas_plumas(tmp_path, monkeypatch):
    p = _video(tmp_path / "v.mp4")
    chamadas = []

    def falso(video, s, ini, fim, mascara, pesos, passo=3, imgsz=1024):
        chamadas.append((s, mascara.shape))
        return {q: mascara for q in range(ini, fim + 1, passo)} | {s: mascara}

    monkeypatch.setattr(ms, "sam2_video_bidirectional", falso)
    a = pluma()
    b = np.zeros((H, W), bool); b[40:100, 60:80] = True                        # encosta em A (contato)
    tr = [dict(t0_s=0.0, t1_s=1.2, zoom=1.0)]
    juntas = [dict(sementes={"A": dict(quadro=18, mascara=a, fonte="deteccao"), "B": dict(quadro=18, mascara=b, fonte="deteccao")})]
    df, _, ev = ms.process_segments_sam2video(p, tr, juntas, tmp_path / "r1", "w", target_fps=5, chamines=["A", "B"],
                                              fontes_de=lambda q: {"A": FONTE, "B": (70, 100)})
    assert chamadas == [(18, (2, H, W))]                                       # mesmo quadro: uma rodada multiobjeto
    assert set(df.pluma) == {"A", "B"} and df.detected.all() and (ev.ids == "A+B").all() and len(ev) == 7
    assert (df[df.pluma == "B"].fonte_x == 70).all()
    sep = [dict(sementes={"A": dict(quadro=0, mascara=a, fonte="cliques"), "B": dict(quadro=36, mascara=b, fonte="deteccao")})]
    df, _, _ = ms.process_segments_sam2video(p, tr, sep, tmp_path / "r2", "w", target_fps=5, chamines=["A", "B"])
    assert chamadas[1:] == [(0, (H, W)), (36, (H, W))]                         # quadros diferentes: rodadas separadas
    assert df[df.pluma == "B"].set_index("frame").dist_semente[0] == -36


def test_propagacao_reordena_objetos_pelo_indice(tmp_path, monkeypatch):
    """O ultralytics descarta objetos vazios; sem reordenar pelo índice, B viraria A no quadro em que A some."""
    import types

    import ultralytics.models.sam as sam_mod

    a = np.zeros((H, W), bool); a[10:20, 10:20] = True
    b = np.zeros((H, W), bool); b[50:60, 50:60] = True

    class R:
        def __init__(self, ms_, cls):
            import torch

            self.masks = types.SimpleNamespace(data=torch.tensor(np.array(ms_)))
            self.boxes = types.SimpleNamespace(cls=torch.tensor(cls))

    class PredFalso:
        def __init__(self, overrides):
            pass

        def __call__(self, source, masks, stream):
            yield R([a, b], [0, 1])
            yield R([b], [1])           # A sumiu neste quadro
            yield R([a, b], [0, 1])

    monkeypatch.setattr(sam_mod, "SAM2VideoPredictor", PredFalso)
    v = _video(tmp_path / "v.mp4")
    out = ms.sam2_video_propagate(v, 0, 6, np.stack([a, b]), "w", passo=3)
    assert sorted(out) == [0, 3, 6]
    assert not out[3][0].any() and (out[3][1] == b).all() and (out[6][0] == a).all()


def test_config_de_sementes(tmp_path):
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    assert cfgmod.PADRAO["segmentacao"]["modo"] == "video"
    y = tmp_path / "c.yaml"
    y.write_text("modo: demo\nsegmentacao:\n  sementes: [deteccao, palpite]\n")
    with pytest.raises(cfgmod.ConfigError, match="palpite"):
        cfgmod.carregar(y, root)
    y.write_text("modo: demo\nsegmentacao:\n  modo: filme\n")
    with pytest.raises(cfgmod.ConfigError, match="modo"):
        cfgmod.carregar(y, root)


def test_criterios_de_validacao_vem_da_config(tmp_path):
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    c = cfgmod.carregar("config/exemplo.yaml", root)["segmentacao"]
    assert (c["semente_area_max"], c["semente_cobertura_min"], c["semente_raio_px"]) == (0.35, 0.3, 8.0)
    grande = np.zeros((H, W), bool); grande[10:100, 10:90] = True       # pluma de perto: 60% do quadro
    det = Det(grande)
    with pytest.raises(sm.SementeAusente):
        _escolher(tmp_path, detector=det)
    assert _escolher(tmp_path, detector=det, area_max=0.7)["fonte"] == "deteccao"
    solta = np.zeros((H, W), bool); solta[5:40, 5:40] = True
    assert _escolher(tmp_path, detector=Det(solta), cobertura_min=0.0)["fonte"] == "deteccao"   # critério desligado
    y = tmp_path / "c.yaml"
    y.write_text("modo: demo\nsegmentacao:\n  semente_area_max: 1.5\n")
    with pytest.raises(cfgmod.ConfigError, match="semente_area_max"):
        cfgmod.carregar(y, root)


def test_semente_por_opacidade_fumaca_escura_e_recusa_clara():
    from pluma import sementes as sm
    H, W = 120, 160
    yy, xx = np.mgrid[:H, :W]

    def quadro(escura=True):
        f = np.full((H, W, 3), 200, np.uint8)
        pl = ((xx - 80) ** 2 / 30 ** 2 + (yy - 50) ** 2 / 25 ** 2) < 1
        pl |= (abs(xx - 80) < 4) & (yy >= 50) & (yy <= 80)
        f[pl] = 60 if escura else 250
        f[85:] = 90                                          # prédio embaixo da chaminé
        return f, pl
    f, pl = quadro()
    r = sm.escolher_multi(0, [0], lambda q: f, lambda q: {"C1": (80.0, 80.0)}, ["C1"], ordem=("opacidade",), area_max=0.6)
    m = r["sementes"]["C1"]["mascara"]
    assert r["sementes"]["C1"]["fonte"] == "opacidade" and (m & pl).sum() / (m | pl).sum() > 0.8
    fc, _ = quadro(escura=False)
    with pytest.raises(sm.SementeAusente) as e:
        sm.escolher_multi(0, [0], lambda q: fc, lambda q: {"C1": (80.0, 80.0)}, ["C1"], ordem=("opacidade",))
    assert not e.value.tentativas[0]["aceita"]
