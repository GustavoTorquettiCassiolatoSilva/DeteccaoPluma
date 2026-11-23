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


def tendencia_por_trecho(df, col, trecho_col="trecho", t_col="t_s", tau_s=None, min_n_eff=8.0):
    """tau_s: tempo de renovação (s), um número ou {trecho: τ}; exige duração >= 5 τ para afirmar tendência."""
    return _tendencia_por_trecho(df, col, trecho_col, t_col, tau_s, min_n_eff)


def _tendencia_por_trecho(df, col, trecho_col, t_col, tau_s, min_n_eff):
    """Tendência (Theil-Sen + bootstrap em blocos, diffusion.trend_summary) DENTRO de cada trecho.

    Com menos de `min_n_eff` amostras INDEPENDENTES (n efetivo dos resíduos) o veredito é "amostra insuficiente":
    quadros vizinhos de um trecho curto são quase a mesma medida, e o bootstrap daria um IC estreito demais
    (Joinville, 2º trecho: 9 quadros em 1,6 s, n efetivo ~3, saía 'aumentando' +336%/min)."""
    rows = []
    for k, g in df.groupby(trecho_col, sort=True):
        tau = tau_s.get(k) if isinstance(tau_s, dict) else tau_s
        tr = trend_summary(g[t_col], g[col], tau_s=tau if tau is not None and np.isfinite(tau) else None)
        lo, hi = tr.get("ci_rel_pct_per_min", (np.nan, np.nan))
        ne = tr.get("n_eff", np.nan)
        ver = tr["verdict"]
        if np.isfinite(ne) and ne < min_n_eff and not ver.startswith("amostra"):
            ver = f"amostra insuficiente (n efetivo {ne:.1f} < {min_n_eff:g})"
        rows.append(dict(trecho=int(k), t0_s=float(g[t_col].min()), t1_s=float(g[t_col].max()), n=tr["n"],
                         n_eff=round(float(ne), 1) if np.isfinite(ne) else np.nan,
                         tau_s=float(tau) if tau is not None and np.isfinite(tau) else np.nan,
                         variacao_pct_por_min=tr.get("rel_pct_per_min", np.nan), ic95_lo=lo, ic95_hi=hi,
                         veredito=ver))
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


def relatorio(res, nome, nd=2, unidade=""):
    """Texto do resultado geral: valores por trecho, comparação de dois momentos e combinação declarada."""
    u = f" {unidade}" if unidade else ""
    ls = [f"{nome} — por trecho (janelas independentes):"]
    for r in res["por_trecho"].itertuples():
        ls.append(f"  trecho {r.trecho} ({r.t0_s:.1f}–{r.t1_s:.1f} s; n = {r.n}, n efetivo = {r.n_eff:.1f}): "
                  f"{r.media:.{nd}f} ± {r.ep:.{nd}f}{u}")
    for c in res["comparacoes"].itertuples():
        zt = "" if c.razao_zoom is None or c.razao_zoom != c.razao_zoom else f", zoom ×{c.razao_zoom:.2f}"
        comp = "compatíveis" if c.compativel_2sigma else ("diferentes" if c.compativel_2sigma is False else "sem incerteza")
        ls.append(f"  trecho {c.trecho_a} → {c.trecho_b} (dois momentos, {c.intervalo_s:.1f} s depois{zt}): "
                  f"diferença {c.diferenca:+.{nd}f} ± {c.sigma:.{nd}f}{u} ({comp} em 2σ; não é tendência)")
    cb = res["combinacao"]
    if cb["n"]:
        ls.append(f"  combinação: {cb['media']:.{nd}f} ± {cb['sigma']:.{nd}f}{u} ({cb['nota']}"
                  + (f"; χ² = {cb['chi2']:.2f} com {cb['gl']} g.l." + (f", p = {cb['p']:.3g}" if cb["compativeis"] else "")
                     if cb["gl"] else "") + ")")
    else:
        ls.append(f"  combinação: {cb['nota']}")
    return "\n".join(ls)


def concordancia(res_a, res_b, nome_a="A", nome_b="B"):
    """Dois estimadores da mesma grandeza, trecho a trecho: diferença em unidades de σ (|z| > 2 = discordam)."""
    a, b = res_a["por_trecho"].set_index("trecho"), res_b["por_trecho"].set_index("trecho")
    rows = []
    for k in a.index.intersection(b.index):
        d = b.media[k] - a.media[k]
        s = float(np.hypot(a.ep[k], b.ep[k]))
        z = d / s if s > 0 else np.nan
        rows.append({"trecho": int(k), nome_a: a.media[k], nome_b: b.media[k], "diferenca": d, "z": z,
                     "concordam": bool(abs(z) <= 2) if np.isfinite(z) else None})
    return pd.DataFrame(rows)
