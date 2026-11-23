import cv2
import numpy as np
import pytest

from pluma import flow, plume_metrics as pm, superres as sr


def _cunha(H=100, W=200, sx=20):
    m = np.zeros((H, W), bool)
    for x in range(sx, W):  # espessura cresce 0,1 px por coluna
        h = int(0.1 * (x - sx))
        m[50 - h : 50 + h + 1, x] = True
    return m


def test_perfil_por_coluna_e_direcao():
    m = _cunha()
    prof, d = pm.column_profile(m, 20, bin_px=10)
    assert d == 1
    assert prof.thickness_px.iloc[-1] > prof.thickness_px.iloc[0]
    prof2, d2 = pm.column_profile(m[:, ::-1], 199 - 20, bin_px=10)
    assert d2 == -1 and np.allclose(prof.thickness_px, prof2.thickness_px)
    assert pm.visible_length_px(m, 20, 1) == pytest.approx(179)


def test_zonas_somam_a_area_total():
    m = _cunha()
    prof, _ = pm.column_profile(m, 20, 1, bin_px=10)
    zonas = pm.zone_areas(prof, [0, 60, 120, 400])
    assert sum(zonas) == pytest.approx(m[:, 20:].sum())


def test_eixo_principal_e_scores():
    m = np.zeros((100, 200), bool)
    m[45:55, 20:180] = True
    ax = pm.principal_axis(m)
    assert abs(ax["angle_deg"]) < 1 and ax["elongation"] > 5
    assert pm.mask_scores(m, m) == dict(IoU=1.0, precisao=1.0, recall=1.0)


def test_fluxo_optico_recupera_deslocamento():
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur((rng.random((200, 300)) * 255).astype(np.float32), (0, 0), 3)
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    shifted = np.roll(img, 3, axis=1)
    f = flow.farneback(img, shifted)
    mask = np.zeros(img.shape, bool)
    mask[50:150, 60:240] = True
    a = flow.advection(f, mask, fps=10, mpp=0.5)
    assert a["vx_px_frame"] == pytest.approx(3, abs=0.4)
    assert a["speed_m_s"] == pytest.approx(3 * 10 * 0.5, rel=0.15)


def test_vorticidade_de_rotacao_solida():
    Om = 0.02
    y, x = np.mgrid[0:100, 0:100].astype(float)
    f = np.dstack([-Om * (y - 50), Om * (x - 50)]).astype(np.float32)
    assert flow.vorticity(f, fps=10)[50, 50] == pytest.approx(2 * Om * 10, rel=1e-3)


def test_superresolucao_metricas():
    rng = np.random.default_rng(0)
    hr = cv2.GaussianBlur((rng.random((128, 128, 3)) * 255).astype(np.float32), (0, 0), 1.2).astype(np.uint8)
    lr = cv2.resize(hr, (64, 64), interpolation=cv2.INTER_AREA)
    bic = sr.upscale_bicubic(lr, 2)
    detalhe = np.clip(bic.astype(float) + 25 * rng.normal(size=bic.shape), 0, 255).astype(np.uint8)  # "detalhe novo"
    g = lambda a: cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    assert sr.energy_above_nyquist(g(detalhe), 2) > 2 * sr.energy_above_nyquist(g(bic), 2)
    assert sr.laplacian_var(g(detalhe)) > sr.laplacian_var(g(bic))
    fid = sr.sr_fidelity(hr, sr.Upscaler(lambda f: sr.upscale_bicubic(f, 2), 2), 2)
    assert fid["psnr_sr"] == pytest.approx(fid["psnr_bicubico"])
    with pytest.raises(ValueError):
        sr.Upscaler(lambda f: f, 2)(lr)
