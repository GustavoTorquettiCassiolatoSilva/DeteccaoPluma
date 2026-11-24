"""K pelos PERFIS de opacidade (E6, extra da noite; não exigido pelo guia).

Em vez da borda visível (que depende do limiar de visibilidade), usa a LARGURA do perfil transversal da pluma:
- peso do perfil: τ = −ln(I/I_céu) se Beer-Lambert vale (fumaça escura); senão o contraste |I − I_céu|/I_céu
  (proxy de concentração integrada, válido só para pluma opticamente fina: hipótese);
- em faixas ao longo do eixo da pluma (direção do movimento medido pelo fluxo, E4), σ² = segundo momento transversal;
- a distância x ao longo do eixo vira tempo pela velocidade aparente medida: t = x / v (px e px/s: não depende da escala);
- difusão turbulenta: σ² = σ0² + 2 K t  ->  K = (inclinação de σ² × t) / 2, em m²/s com a escala m/px;
- Monte Carlo: escala (log-normal), velocidade (erro padrão) e inclinação (bootstrap sobre os quadros).
Hipóteses: K constante na pluma, advecção uniforme v ao longo do eixo, perfil transversal ~gaussiano, câmera vendo a
pluma de lado (perspectiva ignorada). Limitações: gama/exposição automática, compressão, céu não uniforme, plumas
brancas (espalhamento), empuxo perto da chaminé (excluído por x_min).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy import ndimage as ndi


def perfis(peso, mascara, topo_xy, direcao_xy, faixa_px=8.0, banda_px=15, x_min_px=0.0, frac_min=0.02):
    """σ² transversal por faixa ao longo do eixo. direcao_xy = (vx, vy) na imagem (vy > 0 = para baixo).
    A banda é a máscara dilatada de banda_px (inclui as caudas do perfil que o limiar cortou). Devolve DataFrame
    x_px (distância ao topo ao longo do eixo), sigma2_px2, soma_peso, n."""
    d = np.asarray(direcao_xy, float)
    n = np.hypot(*d)
    if not n or not np.isfinite(n):
        return pd.DataFrame(columns=["x_px", "sigma2_px2", "soma_peso", "n"])
    d = d / n
    p = np.array([-d[1], d[0]])
    banda = ndi.binary_dilation(mascara, iterations=banda_px)
    ys, xs = np.nonzero(banda)
    w = np.nan_to_num(peso[ys, xs]).clip(min=0)
    X = (xs - topo_xy[0]) * d[0] + (ys - topo_xy[1]) * d[1]
    A = (xs - topo_xy[0]) * p[0] + (ys - topo_xy[1]) * p[1]
    rows = []
    for k in np.arange(max(0.0, x_min_px), X.max() if X.size else 0, faixa_px):
        f = (X >= k) & (X < k + faixa_px)
        if f.sum() < 10:
            continue
        s = f & (w > frac_min * w[f].max())       # limiar relativo à FAIXA: um limiar global cortaria as caudas longe da fonte
        if s.sum() < 10 or w[s].sum() <= 0:
            continue
        a, ww = A[s], w[s]
        mu = (ww * a).sum() / ww.sum()
        rows.append(dict(x_px=k + faixa_px / 2, sigma2_px2=float((ww * (a - mu) ** 2).sum() / ww.sum()), soma_peso=float(ww.sum()), n=int(s.sum())))
    return pd.DataFrame(rows)


def inclinacao(tab, v_px_s, x_max_px=None):
    """Theil-Sen de σ² (px²) × t = x/v (s). Devolve inclinação (px²/s) e n."""
    t = tab.x_px.values / v_px_s
    y = tab.sigma2_px2.values
    if x_max_px is not None:
        s = tab.x_px.values <= x_max_px
        t, y = t[s], y[s]
    if len(t) < 4:
        return np.nan, len(t)
    return float(stats.theilslopes(y, t)[0]), len(t)


def k_monte_carlo(inclinacoes_px2_s, mpp, sigma_log_mpp, v_px_s, ep_v_px_s, n=5000, seed=0):
    """K (m²/s) = inclinação/2 × mpp², com: inclinação por bootstrap sobre os quadros (já em px²/s para a velocidade
    nominal; reescalada pela velocidade sorteada), mpp log-normal, v normal. Devolve dict(mediana, ic95, amostras)."""
    rng = np.random.default_rng(seed)
    inc = np.asarray([x for x in inclinacoes_px2_s if np.isfinite(x)])
    if inc.size == 0 or not np.isfinite(mpp) or not np.isfinite(v_px_s) or v_px_s <= 0:
        return dict(mediana=np.nan, ic95=(np.nan, np.nan), n_quadros=int(inc.size))
    boot = np.array([rng.choice(inc, inc.size).mean() for _ in range(n)])
    vs = np.clip(v_px_s + ep_v_px_s * rng.standard_normal(n), 1e-6, None)
    boot = boot * vs / v_px_s                    # σ² × t: inclinação ∝ v (t = x/v)
    m = mpp * np.exp(sigma_log_mpp * rng.standard_normal(n))
    K = boot / 2 * m ** 2
    return dict(mediana=float(np.median(K)), ic95=(float(np.percentile(K, 2.5)), float(np.percentile(K, 97.5))),
                n_quadros=int(inc.size), amostras=K)
