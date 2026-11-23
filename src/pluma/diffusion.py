"""Difusão da pluma visível: modelo advecção-difusão, estimadores de K e tendência da área.

Modelo (vista lateral, vento perpendicular à linha de visada): a câmera enxerga a concentração
integrada ao longo da visada, que obedece a solução 2D (x, z) da equação de advecção-difusão
(aproximação de pluma esbelta: sem difusão na direção do vento):

    C(x,z) = Q / sqrt(4 pi K x U) * exp(-U z² / (4 K x))

A borda visível é onde C = C_lim. Com L = Q² / (4 pi K U C_lim²) (comprimento visível):

    meia-largura  h(x) = sqrt( (2K/U) x ln(L/x) ),   0 < x < L

A forma é universal: máximo em x = L/e e fecha em x = L (a pluma visível "encolhe" porque a
concentração cai abaixo do limiar, mesmo com a massa conservada).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats
from scipy.optimize import least_squares

_I = math.gamma(1.5) / 1.5**1.5  # integral de sqrt(xi ln(1/xi)) em [0, 1]
C_AREA = 8 * _I**2  # A² = C_AREA K L³ / U
_trapz = getattr(np, "trapezoid", None) or np.trapz


def halfwidth(x, K, L, U):
    x = np.asarray(x, float)
    out = np.zeros_like(x)
    m = (x > 0) & (x < L)
    out[m] = np.sqrt(2 * K / U * x[m] * np.log(L / x[m]))
    return out


def width(x, K, L, U):
    return 2 * halfwidth(x, K, L, U)


def collapse_curve(xi):
    """w/w_max em função de xi = x/L. Máximo (=1) em xi = 1/e. Teste da forma do modelo."""
    xi = np.asarray(xi, float)
    out = np.zeros_like(xi)
    m = (xi > 0) & (xi < 1)
    out[m] = np.sqrt(math.e * xi[m] * np.log(1 / xi[m]))
    return out


def K_from_peak(w_peak, L, U):
    """K (m²/s) pela espessura máxima e comprimento visível: K = e U w² / (8 L)."""
    return math.e * U * w_peak**2 / (8 * L)


def K_from_area(A, L, U):
    """K (m²/s) pela área visível no plano (x,z) e comprimento visível: K = U A² / (C L³)."""
    return U * A**2 / (C_AREA * L**3)


def area_model(K, L, U):
    return math.sqrt(C_AREA * K * L**3 / U)


def fit_visible_plume(x_m, w_m, U):
    """Ajusta (K, L) ao perfil de espessura medido. Retorna dict ou None se não houver dados."""
    x, w = np.asarray(x_m, float), np.asarray(w_m, float)
    ok = np.isfinite(x) & np.isfinite(w) & (x > 0)
    x, w = x[ok], w[ok]
    if x.size < 5 or w.max() <= 0:
        return None
    x_max = x[w > 0.05 * w.max()].max()
    xp = x_max * np.linspace(1.05, 1.3, 4)  # cauda sem pluma: ancora L perto do fim observado
    xs, ws = np.r_[x, xp], np.r_[w, np.zeros(4)]
    L0 = 1.1 * x_max
    K0 = K_from_peak(w.max(), L0, U)
    sol = least_squares(
        lambda p: width(xs, p[0], p[1], U) - ws,
        [K0, L0],
        bounds=([1e-6, 0.3 * x_max], [1e6, 10 * x_max]),
        x_scale=[K0, L0],
    )
    dof = max(len(ws) - 2, 1)
    try:
        cov = 2 * sol.cost / dof * np.linalg.inv(sol.jac.T @ sol.jac)
        K_se, L_se = float(np.sqrt(cov[0, 0])), float(np.sqrt(cov[1, 1]))
    except np.linalg.LinAlgError:
        K_se = L_se = float("nan")
    rmse = float(np.sqrt(np.mean(sol.fun**2)))
    return dict(K=float(sol.x[0]), L=float(sol.x[1]), K_se=K_se, L_se=L_se, rmse_m=rmse,
                nrmse=rmse / float(w.max()), success=bool(sol.success))


def renewal_time(L, U):
    """Tempo (s) que o ar leva para atravessar a pluma visível: L / U."""
    return L / U


def trend_summary(t_s, y, tau_s=None, min_renewals=5, n_boot=300, seed=0):
    """Tendência de uma série (Theil-Sen) com IC por bootstrap em blocos.

    Estruturas turbulentas levam ~L/U para atravessar a pluma; em gravações curtas a série tem
    poucas amostras independentes e flutuação vira "tendência". Em simulação sintética, 60 s
    (1,5 L/U) deu falso positivo em 5 de 6 casos; 300 s (7,5 L/U), em 0 de 6. Por isso, se
    `tau_s` (= L/U) for informado, exige-se duração >= min_renewals * tau_s para afirmar algo.
    """
    t, y = np.asarray(t_s, float), np.asarray(y, float)
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    stride = max(1, len(t) // 500)
    t, y = t[::stride], y[::stride]
    n = len(t)
    if n < 8:
        return dict(n=n, verdict="amostra insuficiente")
    slope, icpt, _, _ = stats.theilslopes(y, t)
    fit = icpt + slope * t
    resid = y - fit
    r0 = resid - resid.mean()
    acf = np.correlate(r0, r0, "full")[n - 1 :] / max(float(r0 @ r0), 1e-12)
    neg = np.nonzero(acf < 0)[0]
    k0 = int(neg[0]) if neg.size else n - 1
    int_scale = max(1.0, 1 + 2 * float(acf[1:k0].sum())) if k0 > 1 else 1.0  # escala integral (amostras)
    block = int(np.clip(round(2 * int_scale), 1, max(n // 3, 1)))
    rng = np.random.default_rng(seed)
    nb = int(math.ceil(n / block))
    boots = np.empty(n_boot)
    for b in range(n_boot):
        r = np.concatenate([resid[s : s + block] for s in rng.integers(0, n - block + 1, nb)])[:n]
        boots[b] = stats.theilslopes(fit + r, t)[0]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    ref = float(np.mean(y))
    verdict = "diminuindo" if hi < 0 else "aumentando" if lo > 0 else "sem tendência significativa"
    dur = float(t.max() - t.min())
    if tau_s is not None and dur < min_renewals * tau_s:
        verdict = f"inconclusivo (gravação de {dur:.0f} s < {min_renewals} L/U = {min_renewals * tau_s:.0f} s)"
    return dict(
        n=n, slope_per_min=float(slope * 60), ci_per_min=(float(lo * 60), float(hi * 60)),
        rel_pct_per_min=float(100 * slope * 60 / ref) if ref else float("nan"),
        ci_rel_pct_per_min=(float(100 * lo * 60 / ref), float(100 * hi * 60 / ref)) if ref else (float("nan"),) * 2,
        n_eff=float(n / int_scale), block=block, duration_s=dur, verdict=verdict,
    )


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def predicted_mask(shape, source_xy, direction, K, L, U, mpp, sin_delta, tilt_deg=0.0):
    """Máscara da pluma visível prevista pelo modelo, no plano da imagem (para comparar por IoU)."""
    H, W = shape
    sx, sy = source_xy
    X, Y = np.meshgrid(np.arange(W), np.arange(H))
    dx = (X - sx) * direction
    x_m = dx * mpp / max(sin_delta, 1e-6)
    h_m = halfwidth(x_m, K, L, U)
    yc = sy - np.tan(np.radians(tilt_deg)) * dx
    return (x_m > 0) & (h_m > 0) & (np.abs(Y - yc) * mpp <= h_m)


# Briggs (1973), campo aberto: sigma_z = a x (1 + b x)^c, 100 < x < 10 000 m. Ordem de grandeza.
_BRIGGS_Z = {
    "A": (0.20, 0.0, 0.0), "B": (0.12, 0.0, 0.0), "C": (0.08, 0.0002, -0.5),
    "D": (0.06, 0.0015, -0.5), "E": (0.03, 0.0003, -1.0), "F": (0.016, 0.0003, -1.0),
}


def briggs_sigma_z(x, stability="D"):
    a, b, c = _BRIGGS_Z[stability]
    x = np.asarray(x, float)
    return a * x * (1 + b * x) ** c


def K_equiv_briggs(x_m, U, stability="D"):
    """K equivalente (m²/s) de Briggs em x_m: (U/2) d(sigma_z²)/dx. Referência para o K medido."""
    x = np.asarray(x_m, float)
    return U / 2 * np.gradient(briggs_sigma_z(x, stability) ** 2, x)


def model_applicability(U, sin_delta, axis_angle_deg, U_min=1.0, sin_min=0.26, angle_max=30.0):
    """O modelo de pluma esbelta advectada pelo vento se aplica a este vídeo?

    Exige: vento >= U_min (senão a pluma sobe na vertical, dominada pelo empuxo); vento não alinhado
    com a visada (|sen Δ| >= sin_min); eixo principal da pluma na imagem perto da horizontal
    (|ângulo| mediano <= angle_max). Devolve (aplica: bool, motivos: lista de textos).
    Não aplicar = não calcular K por este modelo (um número sem sentido físico seria pior que nenhum).
    """
    motivos = []
    if U is None or not np.isfinite(U) or U < U_min:
        motivos.append(f"vento U = {U if U is None else round(float(U), 2)} m/s < {U_min} m/s: pluma dominada pelo empuxo, não pela advecção")
    if sin_delta < sin_min:
        motivos.append(f"|sen Δ| = {sin_delta:.2f} < {sin_min}: vento quase na linha de visada")
    if axis_angle_deg is None or not np.isfinite(axis_angle_deg):
        motivos.append("orientação do eixo da pluma indefinida")
    elif abs(axis_angle_deg) > angle_max:
        motivos.append(f"eixo da pluma a {round(float(axis_angle_deg))}° da horizontal (> {angle_max}°): pluma subindo, não deitada pelo vento")
    return not motivos, motivos
