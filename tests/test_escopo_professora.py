"""Itens do guia da professora: atributos aparentes, rastreio, lacunas, divisão por grupo, registro, incerteza, SR."""
import json

import cv2
import numpy as np
import pandas as pd
import pytest

from pluma import evaluation as ev
from pluma import plume_metrics as pm
from pluma import registry, splits, superres as sr, tracking, uncertainty as unc, video as vid
from pluma.segmentation import Detection


def _retangulo(x0, y0, w, h, shape=(100, 200)):
    m = np.zeros(shape, bool)
    m[y0 : y0 + h, x0 : x0 + w] = True
    return m


def test_atributos_aparentes():
    a = pm.apparent_attributes(_retangulo(20, 30, 60, 20))
    assert a["area_px"] == 1200 and a["largura_px"] == 60 and a["altura_px"] == 20
    assert a["razao_l_a"] == 3 and a["area_frac"] == pytest.approx(1200 / 20000)
    assert a["cx"] == pytest.approx(49.5) and abs(a["angle_deg"]) < 1
    assert pm.apparent_attributes(np.zeros((5, 5), bool)) is None


def test_rastreio_desloca_centroide_e_nao_cruza_lacunas():
    t = [0, 1, 2, 10, 11]  # lacuna de 8 s entre o 3º e o 4º
    ok = pd.DataFrame(dict(frame=range(5), t_s=t))
    masks = {i: _retangulo(20 + 5 * i, 30, 60, 20) for i in range(5)}
    tab = tracking.consecutive_table(ok, lambda f: masks[f])
    assert tab.dcx_px.iloc[1] == pytest.approx(5) and tab.iou_anterior.iloc[1] > 0.8
    assert bool(tab.apos_lacuna.iloc[3]) and np.isnan(tab.dcx_px.iloc[3])  # sem deslocamento através da lacuna
    assert tab.dcx_px.iloc[4] == pytest.approx(5)
    df = pd.DataFrame(dict(t_s=t, detected=[True, True, True, True, True]))
    g = tracking.detection_gaps(df, 3)
    assert len(g) == 1 and g.lacuna_s.iloc[0] == 8


def test_divisao_por_grupo_nao_vaza():
    items = [(f"video{v}", i) for v in range(8) for i in range(10 + v)]
    out = splits.group_split(items, lambda it: it[0], seed=1)
    assert splits.assert_no_leakage(out, lambda it: it[0])
    assert sum(map(len, out.values())) == len(items) and all(out.values())
    with pytest.raises(ValueError):
        splits.group_split(items[:5], lambda it: it[0])  # 1 grupo só
    out["val"].append(out["train"][0])  # contaminação deliberada
    with pytest.raises(AssertionError):
        splits.assert_no_leakage(out, lambda it: it[0])


def test_registro_sementes_e_impressao_digital(tmp_path):
    registry.set_seed(7)
    a = np.random.rand(3)
    registry.set_seed(7)
    assert np.allclose(a, np.random.rand(3))
    (tmp_path / "a.txt").write_text("x")
    f1 = registry.data_fingerprint(tmp_path)
    (tmp_path / "b.txt").write_text("yy")
    assert registry.data_fingerprint(tmp_path)["sha256_12"] != f1["sha256_12"]
    rec = registry.log_run("t1", path=tmp_path / "reg.jsonl", seed=7, metricas=dict(iou=0.8))
    linha = json.loads((tmp_path / "reg.jsonl").read_text().splitlines()[0])
    assert linha["run_id"] == "t1" and linha["seed"] == 7 and "numpy" in linha["versoes"] and rec["ts_utc"]


def test_incerteza_de_K_analitica_vs_monte_carlo():
    rng = np.random.default_rng(0)
    U0, m0, d0, sU, sm, sd = 3.0, 0.25, 70.0, 0.3, 0.05, 6.0
    U = rng.normal(U0, sU * U0, 200000); m = rng.normal(m0, sm * m0, 200000); d = rng.normal(d0, sd, 200000)
    K = U * m * np.abs(np.sin(np.radians(d)))
    mc = K.std() / K.mean()
    assert unc.k_rel_uncertainty(sU, sm, d0, sd) == pytest.approx(mc, rel=0.1)
    assert unc.azimuth_sigma(5, 1) == pytest.approx(np.hypot(5, 1))
    r = unc.direction_check(355, 5, 6)
    assert r["diferenca_deg"] == pytest.approx(-10) and not r["em_1_sigma"] and r["em_2_sigma"]


def test_exportar_quadros_e_indice(tmp_path):
    w = cv2.VideoWriter(str(tmp_path / "v.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(40):
        w.write(np.full((48, 64, 3), i * 5, np.uint8))
    w.release()
    idx = vid.export_frames(tmp_path / "v.mp4", tmp_path / "q", every_s=1.0, video_id="seqA")
    assert list(idx.frame) == [0, 10, 20, 30] and (tmp_path / "q" / "seqA_f000010.jpg").exists()
    assert (tmp_path / "q" / "indice_quadros.csv").exists()


def test_avaliacao_do_detector_com_negativos(tmp_path):
    for n in ("pos", "neg"):
        cv2.imwrite(str(tmp_path / f"{n}.png"), np.zeros((40, 40, 3), np.uint8))
    chamadas = iter([Detection((5, 5, 25, 25), 0.9), Detection((0, 0, 10, 10), 0.4)])  # 2ª é falso positivo no negativo
    items = [dict(path=tmp_path / "pos.png", box=(5, 5, 25, 25), iluminacao="sol"),
             dict(path=tmp_path / "neg.png", box=None, iluminacao="nublado")]
    df = ev.evaluate_detector(lambda img: next(chamadas), items)
    s = ev.summarize(df)
    assert s.recall == 1 and s.precisao == 0.5 and s.fp_em_negativos == 1
    assert set(ev.summarize(df, by="iluminacao").index) == {"sol", "nublado"}


def test_efeito_da_sr_na_segmentacao():
    from pluma import segmentation as seg, synthetic as syn

    p = syn.SyntheticPlume(duration=1, fps=1, width=320, height=180, mpp=0.75, source_xy=(25, 110), turb=0.0)
    bg = syn.background(p)
    hr = syn.render(p, 0.0, bg, syn._noise(p))
    tau = syn.detection_threshold(bg)

    def segment(f):
        det = seg.BackgroundDiffDetector(cv2.resize(bg, (f.shape[1], f.shape[0])), tau=tau)(f)
        return None if det is None else det.mask

    ref = segment(hr)
    df = sr.evaluate_sr_effect([hr], [ref], segment, sr.Upscaler(lambda f: sr.upscale_bicubic(f, 2), 2), 2)
    assert list(df.variante) == ["alta resolução", "baixa resolução", "baixa + bicúbico", "baixa + SR"]
    assert df.IoU.iloc[0] == pytest.approx(1.0) and (df.IoU > 0.5).all()
    assert df.diferenca_vs_bicubico.dropna().iloc[0] == pytest.approx(0)  # SR = bicúbico -> nenhuma mudança


def test_fundo_com_quadro_ampliado_pela_superresolucao():
    from pluma import segmentation as seg

    """Detector 'fundo' com a SR ligada: o fundo fica na resolução original e o quadro chega ampliado (×4). A
    comparação é feita na resolução do fundo e a máscara volta ampliada (antes: erro de forma no broadcast)."""
    rng = np.random.default_rng(0)
    bg = np.full((60, 80, 3), 180, np.uint8) + rng.integers(0, 4, (60, 80, 3), dtype=np.uint8)
    f = bg.copy()
    f[20:35, 30:50] = 60                                            # pluma escura
    grande = cv2.resize(f, (320, 240), interpolation=cv2.INTER_CUBIC)
    det = seg.BackgroundDiffDetector(bg, tau=30)
    d = det(grande)
    assert d is not None and d.mask.shape == (240, 320)
    x0, y0, x1, y1 = d.box
    assert abs(x0 - 120) <= 12 and abs(y0 - 80) <= 12 and abs(x1 - 200) <= 12 and abs(y1 - 140) <= 12
    assert det(cv2.resize(bg, (320, 240), interpolation=cv2.INTER_CUBIC)) is None     # sem pluma: nada
