"""Trechos de câmera parada como JANELAS INDEPENDENTES (E4).

Tendência, velocidade, fluxo e K são calculados DENTRO de cada trecho. Entre trechos (separados por câmera em
movimento, com zoom e posição diferentes) não se ajusta reta nem se interpola (§8 do guia): só se comparam dois
momentos (diferença com incerteza, intervalo de tempo e diferença de zoom). O resultado geral é a lista por trecho
mais uma combinação DECLARADA: média ponderada pelo inverso da variância, com teste de compatibilidade (qui-quadrado).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .diffusion import trend_summary


def n_efetivo(y):
    """Número de amostras independentes: n / escala integral (autocorrelação somada até o 1º valor negativo)."""
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    n = len(y)
    if n < 3:
        return float(n)
    r0 = y - y.mean()
    den = float(r0 @ r0)
    if den <= 0:
        return float(n)
    acf = np.correlate(r0, r0, "full")[n - 1:] / den
    neg = np.nonzero(acf < 0)[0]
    k0 = int(neg[0]) if neg.size else n - 1
    escala = max(1.0, 1 + 2 * float(acf[1:k0].sum())) if k0 > 1 else 1.0
    return n / escala


def media_janela(y):
    """Média, erro padrão (com n efetivo), mediana e n de uma série dentro de UM trecho."""
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    n = len(y)
    if n == 0:
        return dict(n=0, n_eff=0.0, media=np.nan, ep=np.nan, mediana=np.nan)
    ne = n_efetivo(y)
    ep = float(np.std(y, ddof=1) / np.sqrt(ne)) if n >= 2 and ne >= 1 else np.nan
    return dict(n=n, n_eff=round(ne, 2), media=float(y.mean()), ep=ep, mediana=float(np.median(y)))


def resumo_por_trecho(df, col, trecho_col="trecho", t_col="t_s", extras=()):
    """Média ± erro padrão de `col` em cada trecho, com o intervalo de tempo do trecho. Uma linha por trecho."""
    rows = []
    for k, g in df.groupby(trecho_col, sort=True):
        r = dict(trecho=int(k), t0_s=float(g[t_col].min()), t1_s=float(g[t_col].max()), **media_janela(g[col]))
        for e in extras:
            r[e] = float(g[e].median())
        rows.append(r)
    return pd.DataFrame(rows)


def tendencia_por_trecho(df, col, trecho_col="trecho", t_col="t_s", tau_s=None):
    """Tendência (Theil-Sen + bootstrap em blocos, diffusion.trend_summary) DENTRO de cada trecho."""
    rows = []
    for k, g in df.groupby(trecho_col, sort=True):
        tr = trend_summary(g[t_col], g[col], tau_s=tau_s)
        lo, hi = tr.get("ci_rel_pct_per_min", (np.nan, np.nan))
        rows.append(dict(trecho=int(k), t0_s=float(g[t_col].min()), t1_s=float(g[t_col].max()), n=tr["n"],
                         variacao_pct_por_min=tr.get("rel_pct_per_min", np.nan), ic95_lo=lo, ic95_hi=hi,
                         veredito=tr["verdict"]))
    return pd.DataFrame(rows)


def comparar_momentos(a, b, zoom_a=None, zoom_b=None):
    """Dois momentos (resumos de trechos, com media/ep/t0_s/t1_s): diferença b − a com incerteza, intervalo entre os
    centros dos trechos e razão de zoom. NÃO é tendência: entre os trechos a câmera se moveu e nada foi observado."""
    d = b["media"] - a["media"]
    s = float(np.hypot(a["ep"], b["ep"]))
    z = d / s if s > 0 else np.nan
    return dict(trecho_a=int(a["trecho"]), trecho_b=int(b["trecho"]), diferenca=float(d), sigma=s, z=float(z),
                compativel_2sigma=bool(abs(z) <= 2) if np.isfinite(z) else None,
                intervalo_s=float((b["t0_s"] + b["t1_s"]) / 2 - (a["t0_s"] + a["t1_s"]) / 2),
                razao_zoom=None if zoom_a is None or zoom_b is None else float(zoom_b / zoom_a),
                nota="comparação de dois momentos; não é tendência nem interpolação")


def combinar(valores, sigmas, alfa=0.05):
    """Média ponderada pelo inverso da variância + teste de compatibilidade (qui-quadrado com n−1 graus de liberdade).
    Valores sem sigma finito e positivo ficam de fora (e são contados). Se p < alfa, os trechos discordam e a
    combinação é só indicativa."""
    v, s = np.asarray(valores, float), np.asarray(sigmas, float)
    ok = np.isfinite(v) & np.isfinite(s) & (s > 0)
    n = int(ok.sum())
    if n == 0:
        return dict(media=np.nan, sigma=np.nan, n=0, excluidos=int(len(v)), chi2=np.nan, gl=0, p=np.nan,
                    compativeis=None, nota="sem trecho com incerteza: não combinado")
    w = 1 / s[ok] ** 2
    m = float((w * v[ok]).sum() / w.sum())
    sig = float(1 / np.sqrt(w.sum()))
    if n == 1:
        return dict(media=m, sigma=sig, n=1, excluidos=int(len(v) - 1), chi2=np.nan, gl=0, p=np.nan, compativeis=None,
                    nota="um trecho só: a 'combinação' é o próprio trecho")
    chi2 = float((w * (v[ok] - m) ** 2).sum())
    p = float(stats.chi2.sf(chi2, n - 1))
    comp = p >= alfa
    return dict(media=m, sigma=sig, n=n, excluidos=int(len(v) - n), chi2=chi2, gl=n - 1, p=p, compativeis=comp,
                nota="média ponderada pelo inverso da variância" + ("" if comp else
                     f"; trechos INCOMPATÍVEIS (p = {p:.3g} < {alfa}): combinação só indicativa"))


def resultado_geral(resumo, zooms=None):
    """Por trecho + comparação entre trechos consecutivos + combinação declarada, a partir de resumo_por_trecho."""
    comps = []
    rs = resumo.to_dict("records")
    for a, b in zip(rs, rs[1:]):
        za = None if zooms is None else zooms.get(a["trecho"])
        zb = None if zooms is None else zooms.get(b["trecho"])
        comps.append(comparar_momentos(a, b, za, zb))
    return dict(por_trecho=resumo, comparacoes=pd.DataFrame(comps), combinacao=combinar(resumo.media, resumo.ep))
