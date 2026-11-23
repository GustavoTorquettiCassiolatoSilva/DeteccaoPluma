"""Pluma sintética com solução conhecida: serve para testar o pipeline e para o modo DEMO.

ATENÇÃO: valida a implementação (geometria, escala, estimadores), NÃO o modelo físico em plumas
reais — isso só é possível com o vídeo de campo.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

from .diffusion import area_model

A_MAX = 0.9
PLUME_RGB = np.array([235, 235, 240], np.float32)


@dataclass
class SyntheticPlume:
    U: float = 3.0  # vento (m/s)
    K: float = 2.0  # difusividade vertical (m²/s)
    L0: float = 120.0  # comprimento visível inicial (m)
    mpp: float = 0.25  # m/px
    width: int = 960
    height: int = 540
    fps: float = 10.0
    duration: float = 60.0
    source_xy: tuple = (80, 330)
    direction: int = 1
    delta_deg: float = 90.0  # ângulo vento-câmera
    tilt_deg: float = 4.0  # inclinação da pluma na imagem
    trend: float = 0.0  # variação relativa de L ao longo do vídeo
    turb: float = 0.08  # intensidade da turbulência nas bordas
    seed: int = 0

    @property
    def sin_delta(self):
        return abs(math.sin(math.radians(self.delta_deg)))

    def L_at(self, t):
        return self.L0 * (1 + self.trend * t / self.duration)


def background(p: SyntheticPlume):
    top, bot = np.array([120, 160, 225], np.float32), np.array([140, 175, 230], np.float32)
    g = np.linspace(0, 1, p.height, dtype=np.float32)[:, None, None]
    return np.repeat((top * (1 - g) + bot * g), p.width, axis=1).astype(np.uint8)


def detection_threshold(bg):
    """Limiar de diferença (níveis de cinza) correspondente à borda visível do modelo."""
    return (A_MAX / 2) * float(np.abs(PLUME_RGB - bg.reshape(-1, 3).mean(0)).mean())


def _noise(p: SyntheticPlume):
    rng = np.random.default_rng(p.seed)
    n = cv2.GaussianBlur(rng.normal(size=(p.height, 2 * p.width)).astype(np.float32), (0, 0), 6)
    return n / n.std()


def alpha(p: SyntheticPlume, t, noise):
    """Opacidade (H, W) da pluma no instante t (0 = céu, A_MAX = núcleo)."""
    H, W = p.height, p.width
    sx, sy = p.source_xy
    X, Y = np.meshgrid(np.arange(W), np.arange(H))
    dx = (X - sx) * p.direction
    x_m = dx * p.mpp / p.sin_delta
    yc = sy - math.tan(math.radians(p.tilt_deg)) * dx
    z = (Y - yc) * p.mpp
    ratio = np.zeros((H, W), np.float32)
    m = x_m > 0
    ratio[m] = np.sqrt(p.L_at(t) / x_m[m]) * np.exp(-(z[m] ** 2) * p.U / (4 * p.K * x_m[m]))
    shift = int(p.U * p.sin_delta * t / p.mpp) % W
    field = np.roll(noise, shift * p.direction, axis=1)[:, :W]
    ratio = np.clip(ratio * (1 + p.turb * field), 0, None)
    return A_MAX / (1 + np.exp(-6 * (ratio - 1)))  # borda nítida em ratio = 1


def render(p: SyntheticPlume, t, bg, noise):
    return render_multi([p], t, bg, [noise])


def render_multi(ps, t, bg, noises):
    """Várias plumas sobre o mesmo fundo: opacidade total = 1 - prod(1 - a_i) (igual a `render` com uma só)."""
    if len(ps) == 1:   # uma pluma: exatamente a conta antiga (DEMO idêntico bit a bit)
        a = alpha(ps[0], t, noises[0])
    else:
        a = (1 - np.prod([1 - alpha(p, t, n) for p, n in zip(ps, noises)], axis=0)).astype(np.float32)
    a = a[..., None]
    H, W = ps[0].height, ps[0].width
    rng = np.random.default_rng(ps[0].seed + int(t * 1000))
    frame = bg * (1 - a) + PLUME_RGB * a + rng.normal(0, 1.2, (H, W, 3))
    return np.clip(frame, 0, 255).astype(np.uint8)


def make_video(path, p: SyntheticPlume, extras=()):
    """Grava o vídeo e devolve (fundo, limiar, tabela de verdade). `extras`: outras plumas (SyntheticPlume) no
    mesmo quadro; a tabela de verdade é da principal (`p`)."""
    ps = [p, *extras]
    bg, noises = background(p), [_noise(q) for q in ps]
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), p.fps, (p.width, p.height))
    rows = []
    for i in range(int(p.duration * p.fps)):
        t = i / p.fps
        w.write(cv2.cvtColor(render_multi(ps, t, bg, noises), cv2.COLOR_RGB2BGR))
        L = p.L_at(t)
        rows.append(dict(t_s=t, L_true=L, A_true_m2=area_model(p.K, L, p.U)))
    w.release()
    return bg, detection_threshold(bg), pd.DataFrame(rows)


def truth_mask(p: SyntheticPlume, t, noise=None):
    """Máscara verdadeira da pluma (opacidade acima da metade, a borda visível do modelo)."""
    return alpha(p, t, _noise(p) if noise is None else noise) > A_MAX / 2


def from_config(demo: dict) -> SyntheticPlume:
    """SyntheticPlume a partir da seção `demo` da config."""
    return SyntheticPlume(duration=float(demo["duracao_s"]), fps=float(demo["fps"]), width=int(demo["largura_px"]),
                          height=int(demo["altura_px"]), mpp=float(demo["m_por_px"]),
                          source_xy=tuple(int(v) for v in demo["fonte_xy_px"]), delta_deg=float(demo["delta_graus"]),
                          trend=float(demo["tendencia"]))


def extras_from_config(demo: dict, base: SyntheticPlume):
    """Plumas extras do DEMO (seção demo.plumas_extras): mesma câmera e vento, outra fonte e outro L."""
    out = []
    for i, e in enumerate(demo.get("plumas_extras") or []):
        out.append(SyntheticPlume(**{**base.__dict__, "source_xy": tuple(int(v) for v in e["fonte_xy_px"]),
                                     "L0": base.L0 * float(e.get("L0_fator", 1.0)), "seed": base.seed + 101 * (i + 1)}))
    return out
