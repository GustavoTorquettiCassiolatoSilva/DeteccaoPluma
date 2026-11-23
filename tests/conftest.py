import numpy as np
import pytest

from pluma import diffusion as dif
from pluma import plume_metrics as pm
from pluma import segmentation as seg
from pluma import synthetic as syn
from pluma import video as vid

SRC = (50, 220)


def run_pipeline(path, p, fps=5):
    """Pipeline completo com o detector de subtração de fundo; devolve DataFrame por quadro."""
    bg = syn.background(p)
    det = seg.BackgroundDiffDetector(bg, tau=syn.detection_threshold(bg))
    rows = []
    for idx, t, fr in vid.iter_frames(path, fps):
        m = det(fr).mask
        prof, _ = pm.column_profile(m, SRC[0], 1, bin_px=8)
        L = pm.visible_length_px(m, SRC[0], 1) * p.mpp / p.sin_delta
        wpk, _ = pm.peak_thickness(prof)
        wpk *= p.mpp
        A = m.sum() * p.mpp**2 / p.sin_delta
        fit = dif.fit_visible_plume(prof.x_px.values * p.mpp / p.sin_delta, prof.thickness_px.values * p.mpp, p.U)
        rows.append(dict(t=t, L=L, A=A, K_peak=dif.K_from_peak(wpk, L, p.U), K_area=dif.K_from_area(A, L, p.U), K_fit=fit["K"]))
    import pandas as pd

    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def synth_runs(tmp_path_factory):
    out = {}
    for name, kw in dict(
        limpo=dict(turb=0.0),
        turbulento=dict(turb=0.08),
        oblíquo=dict(turb=0.0, delta_deg=60.0),
        encolhendo=dict(turb=0.08, trend=-0.25, duration=300.0, fps=1.0),
        estavel=dict(turb=0.08, duration=300.0, fps=1.0),
        curto=dict(turb=0.08, duration=60.0),
    ).items():
        base = dict(duration=40.0, fps=5.0, width=640, height=360, mpp=0.375, source_xy=SRC)
        base.update(kw)
        p = syn.SyntheticPlume(**base)
        path = tmp_path_factory.mktemp(name) / "v.mp4"
        syn.make_video(path, p)
        out[name] = (p, run_pipeline(path, p))
    return out
