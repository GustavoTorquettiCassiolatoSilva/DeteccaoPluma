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


# ======================================================================================================================
# Cena 3D com verdade conhecida (validação da DIREÇÃO, teste C de 24/11/2026): câmera pinhole sem rolagem na origem
# (E, N, Z), chão plano a −h_cam, chaminé cilíndrica a `dist` m no rumo eixo + off_chamine, pluma de "puffs" soltos do
# topo, levados pelo vento (`vento_para`, U) e subindo Δz = a·s^(2/3) (limitado a subida_max), com raio crescendo com a
# distância s e desvios fixos por puff (textura que anda com o vento: o fluxo óptico mede). Deriva opcional da câmera
# (panorâmica e inclinação senoidais). Valida a GEOMETRIA da direção; não é um modelo físico de pluma.
# ======================================================================================================================
def _normal_hash(js, seed, k=3):
    """k normais padrão por inteiro de `js` (hash determinístico: o mesmo puff tem o mesmo desvio em todo quadro)."""
    js = np.asarray(js, np.float64)[:, None]
    c = np.arange(1, 2 * k + 1, dtype=np.float64)[None, :]
    u = np.modf(np.abs(np.sin(js * 12.9898 + c * 78.233 + seed * 37.719)) * 43758.5453)[0]
    u = np.clip(u, 1e-9, 1 - 1e-9)
    return np.sqrt(-2 * np.log(u[:, :k])) * np.cos(2 * np.pi * u[:, k:])


@dataclass
class Cena3D:
    W: int = 960
    H: int = 540
    fps: float = 10.0
    duracao_s: float = 20.0
    hfov: float = 60.0              # graus
    eixo: float = 0.0               # azimute VERDADEIRO do eixo (graus)
    inclinacao: float = 6.0         # graus (+ = para cima)
    h_cam: float = 1.5              # câmera acima do chão da chaminé (m)
    dist: float = 400.0             # distância horizontal câmera -> chaminé (m)
    off_chamine: float = 8.0        # rumo da chaminé − eixo (graus; + = à direita)
    altura: float = 80.0            # altura da chaminé (m)
    diametro: float = 6.0
    vento_para: float = 90.0        # para onde o vento vai (graus, verdadeiro)
    U: float = 5.0
    subida_a: float = 1.0           # Δz = a·s^(2/3) (m)
    subida_max: float = 45.0
    sigma0: float = 2.5             # raio inicial do puff (m)
    cresc: float = 0.10             # crescimento do raio por metro percorrido
    s_max: float = 450.0            # comprimento máximo da pluma simulada (m)
    deriva_graus: float = 0.0       # amplitude da deriva da câmera (panorâmica; a inclinação deriva 1/3 disso)
    deriva_periodo_s: float = 15.0
    escura: bool = True             # fumaça escura (True) ou vapor branco
    textura: float = 1.0            # σ do log do peso de cada puff (manchas que andam com o vento)
    seed: int = 0

    @property
    def f(self):
        return (self.W / 2) / math.tan(math.radians(self.hfov) / 2)

    def camera(self, t):
        """(eixo, inclinação) em graus no instante t (com a deriva)."""
        a = self.deriva_graus * math.sin(2 * math.pi * t / self.deriva_periodo_s)
        b = self.deriva_graus / 3 * math.sin(2 * math.pi * t / (1.7 * self.deriva_periodo_s) + 1.0)
        return self.eixo + a, self.inclinacao + b

    @property
    def rumo_chamine(self):
        return self.eixo + self.off_chamine

    def topo_mundo(self):
        b = math.radians(self.rumo_chamine)
        return np.array([self.dist * math.sin(b), self.dist * math.cos(b), self.altura - self.h_cam])

    def base_mundo(self):
        return self.topo_mundo() - np.array([0, 0, self.altura])

    def projetar(self, P, t):
        """Pixel(s) (x, y) e profundidade de pontos P (..., 3) no instante t."""
        az, p = (math.radians(v) for v in self.camera(t))
        sa, ca, sp, cp = math.sin(az), math.cos(az), math.sin(p), math.cos(p)
        F = np.array([sa * cp, ca * cp, sp]); R = np.array([ca, -sa, 0.0]); Up = np.array([-sa * sp, -ca * sp, cp])
        P = np.asarray(P, float)
        z = P @ F
        return self.W / 2 + self.f * (P @ R) / z, self.H / 2 - self.f * (P @ Up) / z, z

    def puffs(self, t):
        """Centros (n, 3), raios (m) e pesos dos puffs no instante t. Puffs nascem a cada dt0 = 1 m / U; os velhos
        (grandes) ficam de 2^k em 2^k (peso × 2^k), para o custo não explodir."""
        dt0 = 1.0 / self.U
        idade_max = self.s_max / self.U
        j1 = int(math.floor(t / dt0))
        j0 = int(math.ceil((t - idade_max) / dt0))
        js = np.arange(j0, j1 + 1)
        idade = t - js * dt0
        s = self.U * idade
        sig = self.sigma0 + self.cresc * s
        passo = 2 ** np.clip(np.floor(np.log2(np.maximum(0.5 * sig, 1.0))), 0, 8).astype(int)
        sel = (js % passo) == 0
        js, s, sig, passo = js[sel], s[sel], sig[sel], passo[sel]
        # desvios fixos por puff (hash do índice): reprodutíveis entre quadros, sem estado
        ruido = _normal_hash(js, self.seed)
        b = math.radians(self.vento_para)
        dirh = np.array([math.sin(b), math.cos(b), 0.0])
        lat = np.array([math.cos(b), -math.sin(b), 0.0])
        dz = np.minimum(self.subida_a * s ** (2 / 3), self.subida_max)
        P = (self.topo_mundo()[None, :] + s[:, None] * dirh[None, :] + dz[:, None] * np.array([0, 0, 1.0])[None, :]
             + 0.6 * sig[:, None] * (ruido[:, :1] * lat[None, :] + ruido[:, 1:2] * np.array([0, 0, 1.0])[None, :] + 0.5 * ruido[:, 2:3] * dirh[None, :]))
        peso = passo * (1.0 / self.U) * self.U          # metros de pluma representados pelo puff
        # textura que anda com o vento (o fluxo óptico precisa dela): cada puff vira 4 sub-manchas de raio 0,45σ em
        # posições fixas dentro dele, com pesos lognormais fixos (média 1)
        if self.textura > 0 and len(js):
            k = 4
            jj = np.repeat(js, k) * k + np.tile(np.arange(k), len(js))
            off = _normal_hash(jj, self.seed + 11, k=3) * 0.6
            P = np.repeat(P, k, axis=0) + np.repeat(sig, k)[:, None] * off
            sig = np.repeat(sig, k) * 0.45
            peso = np.repeat(peso, k) / (k * 0.45) * np.exp(   # massa conservada (amplitude ∝ peso/raio, área ∝ raio²)
                self.textura * _normal_hash(jj, self.seed + 7, k=1)[:, 0] - self.textura ** 2 / 2)
        return P, sig, peso.astype(float)

    def opacidade(self, t):
        """Opacidade (H, W) da pluma no instante t (0 = céu; ~1 = núcleo)."""
        P, sig, peso = self.puffs(t)
        x, y, z = self.projetar(P, t)
        dens = np.zeros((self.H, self.W), np.float32)
        for xi, yi, zi, si, wi in zip(x, y, z, sig, peso):
            if zi <= 1.0:
                continue
            r = self.f * si / zi
            x0, x1 = int(max(0, xi - 3 * r)), int(min(self.W, xi + 3 * r + 1))
            y0, y1 = int(max(0, yi - 3 * r)), int(min(self.H, yi + 3 * r + 1))
            if x0 >= x1 or y0 >= y1:
                continue
            gx = np.exp(-0.5 * ((np.arange(x0, x1) - xi) / r) ** 2)
            gy = np.exp(-0.5 * ((np.arange(y0, y1) - yi) / r) ** 2)
            dens[y0:y1, x0:x1] += (0.9 * wi / (si * math.sqrt(2 * math.pi))) * np.outer(gy, gx)   # integral na visada ~ 1/σ
        return (1 - np.exp(-1.6 * dens)).astype(np.float32)

    def _angulos(self, t):
        az, p = (math.radians(v) for v in self.camera(t))
        X, Y = np.meshgrid(np.arange(self.W, dtype=np.float32), np.arange(self.H, dtype=np.float32))
        rx, uy = (X - self.W / 2) / self.f, (self.H / 2 - Y) / self.f
        sa, ca, sp, cp = math.sin(az), math.cos(az), math.sin(p), math.cos(p)
        E = sa * cp + rx * ca - uy * sa * sp
        N = ca * cp - rx * sa - uy * ca * sp
        Z = sp + uy * cp
        h = np.hypot(E, N)
        return np.degrees(np.arctan2(E, N)), np.degrees(np.arctan2(Z, h))

    def fundo(self, t):
        """Céu (gradiente + textura suave) e chão (textura) em coordenadas ANGULARES fixas no mundo + chaminé desenhada."""
        rumo, elev = self._angulos(t)
        if not hasattr(self, "_tex"):
            rng = np.random.default_rng(self.seed + 17)
            import cv2 as _cv
            self._tex = _cv.GaussianBlur(rng.standard_normal((1800, 3600)).astype(np.float32), (0, 0), 3)
            self._tex /= self._tex.std()
        import cv2 as _cv
        mx = ((rumo - self.eixo + 90) / 180 * 3599).astype(np.float32)
        my = ((elev + 90) / 180 * 1799).astype(np.float32)
        tex = _cv.remap(self._tex, mx, my, _cv.INTER_LINEAR, borderMode=_cv.BORDER_REFLECT)
        ceu = np.stack([150 + 0.8 * elev, 185 + 0.4 * elev, 235 + 0.1 * elev], -1) + 3 * tex[..., None]
        chao = np.array([95, 120, 70], np.float32) + 14 * tex[..., None]
        img = np.where((elev < 0)[..., None], chao, ceu)
        # chaminé: rumo dentro de ± meio diâmetro angular e elevação entre a base e o topo (no mundo)
        S, B = self.topo_mundo(), self.base_mundo()
        meia = math.degrees(math.atan2(self.diametro / 2, self.dist))
        e_top, e_base = math.degrees(math.atan2(S[2], self.dist)), math.degrees(math.atan2(B[2], self.dist))
        dr = (rumo - self.rumo_chamine + 180) % 360 - 180
        ch = (np.abs(dr) < meia) & (elev <= e_top) & (elev >= e_base)
        img[ch] = (70, 70, 78)
        return np.clip(img, 0, 255).astype(np.float32)

    def quadro(self, t, rng=None):
        a = self.opacidade(t)[..., None]
        cor = np.array([70, 70, 75], np.float32) if self.escura else np.array([240, 240, 245], np.float32)
        img = self.fundo(t) * (1 - a) + cor * a
        if rng is not None:
            img = img + rng.normal(0, 1.5, img.shape)
        return np.clip(img, 0, 255).astype(np.uint8)

    def mascara(self, t, limiar=0.3):
        return self.opacidade(t) > limiar

    def topo_px(self, t):
        x, y, _ = self.projetar(self.topo_mundo()[None, :], t)
        return float(x[0]), float(y[0])

    def base_px(self, t):
        x, y, _ = self.projetar(self.base_mundo()[None, :], t)
        return float(x[0]), float(y[0])


def perturbar_mascara(m, rng, nivel=1.0):
    """Ruído de máscara (erros típicos de segmentação): borda dilatada/erodida ao acaso, buracos e um pedaço solto."""
    from scipy import ndimage as _ndi

    m = m.copy()
    k = int(rng.integers(1, 1 + max(1, round(3 * nivel))))
    m = _ndi.binary_dilation(m, iterations=k) if rng.random() < 0.5 else _ndi.binary_erosion(m, iterations=k)
    H, W = m.shape
    for _ in range(int(3 * nivel)):
        y, x = rng.integers(0, H), rng.integers(0, W)
        r = int(rng.integers(3, 10))
        m[max(0, y - r):y + r, max(0, x - r):x + r] = rng.random() < 0.3
    return m


def grava_cena(path, cena: Cena3D, passo=1):
    """Grava o vídeo da cena (H.264 se houver ffmpeg, senão mp4v). Devolve a lista de instantes gravados."""
    rng = np.random.default_rng(cena.seed)
    ts = [i / cena.fps for i in range(0, int(cena.duracao_s * cena.fps), passo)]
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), cena.fps / passo, (cena.W, cena.H))
    for t in ts:
        w.write(cv2.cvtColor(cena.quadro(t, rng), cv2.COLOR_RGB2BGR))
    w.release()
    return ts


EIXO_CASOS, OFF_CASOS = 30.0, 8.0      # eixo da câmera (verdadeiro) e chaminé 8° à direita -> rumo câmera->chaminé 38°


def casos_direcao(W=960, H=540, **kw):
    """Casos de verdade conhecida da DIREÇÃO (teste C): {nome: (cena, extras)}. `rel` = vento − rumo câmera->chaminé
    (+ = para a direita da visada; |rel| < 90° = afastando-se). Usados pelo pytest (tests/test_direcao_3d.py) e pelo
    ponta a ponta (experimentos/direcao_teste_c.py)."""
    base = dict(W=W, H=H, eixo=EIXO_CASOS, off_chamine=OFF_CASOS, **kw)
    rumo = EIXO_CASOS + OFF_CASOS
    c = {}
    for nome, rel in (("perp_direita", 90), ("perp_esquerda", -90), ("obliquo_afasta_dir", 45), ("obliquo_afasta_esq", -45),
                      ("obliquo_aproxima_dir", 135), ("obliquo_aproxima_esq", -135), ("visada_afasta", 3), ("visada_aproxima", 177)):
        c[nome] = (Cena3D(vento_para=(rumo + rel) % 360, seed=len(c), **base), dict(rel=rel))
    c["deriva_ruido_obliquo"] = (Cena3D(vento_para=(rumo + 60) % 360, deriva_graus=1.5, seed=21, **base), dict(rel=60, ruido_mascara=1.0))
    c["rumo_magnetico"] = (Cena3D(vento_para=(rumo - 70) % 360, seed=22, **base), dict(rel=-70, magnetico=True))
    return c


FORMAS_VISADA = {"curta": dict(s_max=150.0, cresc=0.10),    # curta e larga (150 m, raio cresce 0,10 m/m)
                 "longa": dict(s_max=350.0, cresc=0.05)}    # longa e fina (350 m < 400 m até a câmera; parece comprida)


def casos_visada(W=960, H=540, **kw):
    """Casos PERTO da linha de visada (pedido do usuário, 24/11/2026): 10°, 20°, 30° e 45° da visada, afastando-se e
    aproximando-se, com plumas curtas e longas (16 casos; o lado alterna com o ângulo: 10° e 30° à direita, 20° e 45° à
    esquerda). Uma pluma quase na visada que PAREÇA comprida passa do limite de alongamento: não pode dar número errado."""
    base = dict(W=W, H=H, eixo=EIXO_CASOS, off_chamine=OFF_CASOS, **kw)
    rumo = EIXO_CASOS + OFF_CASOS
    c = {}
    for forma, fk in FORMAS_VISADA.items():
        for a in (10, 20, 30, 45):
            lado = 1 if a in (10, 30) else -1
            for sentido, rel in (("afasta", lado * a), ("aproxima", lado * (180 - a))):
                c[f"visada{a}_{sentido}_{forma}"] = (Cena3D(vento_para=(rumo + rel) % 360, seed=100 + a + len(c), **fk, **base),
                                                    dict(rel=rel))
    return c
