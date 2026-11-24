"""Direção da pluma e verificação contra o vento (F7 da noite; guia §8 e §9).

- `lado_por_trecho`: lado para onde a pluma anda na imagem só é AFIRMADO se |v_lateral| > 2 × incerteza E os dois
  estimadores (Farnebäck e Lucas-Kanade) concordam no sinal; senão "inconclusivo".
- `lado_esperado`: lado esperado pelo vento; "inconclusivo" se o vento é calmo (< 0,5 m/s: direção sem sentido, vale
  para o ERA5 e para estações) ou se o intervalo Δ ± 2σ cruza 0° ou 180° (vento quase na linha de visada).
- `ressecao_rumo`: eixo da câmera a partir de 1 a 3 marcos de coordenadas conhecidas vistos no quadro.
- `azimute_pluma`: direção da pluma em GRAUS a partir do vídeo: os pixels da pluma são projetados num plano horizontal
  na altura estimada da pluma; o azimute fonte -> parte distante da pluma, com Monte Carlo em rumo, campo de visão,
  inclinação da câmera e altura. Hipótese declarada: a pluma está num plano horizontal (pluma deitada); para pluma
  quase vertical ou indo na linha de visada a direção fica mal definida e o resultado sai "inconclusivo".
Compatibilidade de direção é evidência de associação possível, não prova de causa (guia §9).
"""
from __future__ import annotations

import numpy as np

CALMO_M_S = 0.5


def lado_por_trecho(v_fb, ep_fb, v_lk=None, ep_lk=None, k=2.0):
    """'direita'/'esquerda' se |v_fb| > k·ep_fb e (sem LK ou LK com o mesmo sinal e também significativo); senão
    'inconclusivo' (com o motivo)."""
    if v_fb is None or not np.isfinite(v_fb) or not np.isfinite(ep_fb):
        return "inconclusivo", "sem medida"
    if abs(v_fb) <= k * ep_fb:
        return "inconclusivo", f"|{v_fb:.1f}| <= {k:g}×{ep_fb:.1f} px/s (dentro da incerteza)"
    if v_lk is not None and np.isfinite(v_lk):
        if np.sign(v_lk) != np.sign(v_fb):
            return "inconclusivo", f"Farnebäck ({v_fb:+.1f}) e Lucas-Kanade ({v_lk:+.1f}) discordam no sinal"
        if ep_lk is not None and np.isfinite(ep_lk) and abs(v_lk) <= k * ep_lk:
            return "inconclusivo", f"Lucas-Kanade dentro da incerteza ({v_lk:+.1f} ± {ep_lk:.1f})"
    return ("direita" if v_fb > 0 else "esquerda"), "significativo e os dois estimadores concordam"


def lado_esperado(vento_para_graus, velocidade_m_s, azimute_camera, sigma_dir_graus=0.0, sigma_az_graus=0.0, k=2.0):
    """Lado da imagem para onde o vento leva a pluma. Δ = vento − eixo da câmera; direita se sen Δ > 0.
    Devolve (lado, Δ, σΔ, motivo)."""
    if velocidade_m_s is None or not np.isfinite(velocidade_m_s) or not np.isfinite(vento_para_graus):
        return "inconclusivo", np.nan, np.nan, "sem vento (não calculado)"
    if velocidade_m_s < CALMO_M_S:
        return "inconclusivo", np.nan, np.nan, f"calmo ({velocidade_m_s:.2f} m/s < {CALMO_M_S} m/s): direção sem sentido"
    d = (vento_para_graus - azimute_camera + 180) % 360 - 180
    s = float(np.hypot(sigma_dir_graus, sigma_az_graus))
    lo, hi = d - k * s, d + k * s
    cruza = any(lo <= c <= hi for c in (-360, -180, 0, 180, 360))
    if cruza:
        return "inconclusivo", float(d), s, f"Δ = {d:+.0f}° ± {k:g}×{s:.0f}° cruza 0° ou 180° (vento ~na linha de visada)"
    return ("direita" if np.sin(np.radians(d)) > 0 else "esquerda"), float(d), s, "definido"


def compara(observado, esperado):
    """'compatível', 'oposto' ou 'inconclusivo'."""
    if "inconclusivo" in (observado, esperado):
        return "inconclusivo"
    return "compatível" if observado == esperado else "oposto"


def _rumo(lat1, lon1, lat2, lon2):
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    return float(np.degrees(np.arctan2(np.sin(dl) * np.cos(p2), np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl))) % 360)


def ressecao_rumo(cam_lat, cam_lon, marcos, largura_px, hfov_graus, sigma_px=5.0, sigma_hfov_graus=5.0, n=2000, seed=0,
                  sigma_pos_m=0.0):
    """Eixo da câmera (graus, norte verdadeiro) a partir de marcos [(lat, lon, x_px)]: eixo = rumo(câmera->marco) −
    atan((x − cx)/f). Monte Carlo em pixel, HFOV e POSIÇÃO DA CÂMERA (sigma_pos_m por eixo); com 2+ marcos a
    dispersão entre eles entra na incerteza. Devolve dict(azimute, sigma, por_marco)."""
    rng = np.random.default_rng(seed)
    cx = largura_px / 2
    amostras, por = [], []
    m_lat = 111195.0
    m_lon = m_lat * np.cos(np.radians(cam_lat))
    for lat, lon, x in marcos:
        la = cam_lat + sigma_pos_m * rng.standard_normal(n) / m_lat
        lo = cam_lon + sigma_pos_m * rng.standard_normal(n) / m_lon
        b = np.array([_rumo(a1, o1, lat, lon) for a1, o1 in zip(la, lo)])
        hf = np.radians(hfov_graus + sigma_hfov_graus * rng.standard_normal(n))
        f = cx / np.tan(hf / 2)
        xs = x + sigma_px * rng.standard_normal(n)
        eixo = b - np.degrees(np.arctan((xs - cx) / f))
        amostras.append(eixo)
        por.append(dict(rumo_marco=float(_rumo(cam_lat, cam_lon, lat, lon)), eixo=float(np.mean(eixo))))
    a = np.concatenate(amostras)
    m = float(np.degrees(np.arctan2(np.sin(np.radians(a)).mean(), np.cos(np.radians(a)).mean())) % 360)
    dev = (a - m + 180) % 360 - 180
    return dict(azimute=m, sigma=float(np.std(dev)), por_marco=por, n_marcos=len(marcos))


def azimute_pluma(mascara, fonte_xy_px, dist_fonte_m, altura_fonte_m, azimute_camera, hfov_graus, sigma_az=5.0,
                  sigma_hfov=5.0, sigma_altura_rel=0.3, sigma_pitch_graus=2.0, n=500, seed=0, frac_distante=0.25):
    """Azimute (graus, para onde a pluma vai) por projeção num plano horizontal na altura da pluma.

    A câmera fica na origem, com eixo `azimute_camera`; a fonte está na distância `dist_fonte_m` no rumo do pixel
    `fonte_xy_px`. Para cada sorteio (rumo, HFOV, inclinação da câmera, altura da pluma = altura da fonte ×
    (1 ± σ)), os pixels da parte da pluma mais distante da fonte (fração `frac_distante` na imagem) são projetados no
    plano z = altura; o azimute é fonte -> centroide projetado. Devolve dict(azimute, sigma, n_validos, motivo); sigma
    circular > 60° ou poucos sorteios válidos = "inconclusivo"."""
    rng = np.random.default_rng(seed)
    H, W = mascara.shape
    ys, xs = np.nonzero(mascara)
    if xs.size < 20 or not np.isfinite(dist_fonte_m) or not np.isfinite(altura_fonte_m):
        return dict(azimute=np.nan, sigma=np.nan, n_validos=0, motivo="faltam máscara, distância ou altura da fonte")
    fx, fy = fonte_xy_px
    dpx = np.hypot(xs - fx, ys - fy)
    sel = dpx >= np.quantile(dpx, 1 - frac_distante)
    xs, ys = xs[sel].astype(float), ys[sel].astype(float)
    az = []
    for _ in range(n):
        hf = np.radians(hfov_graus + sigma_hfov * rng.standard_normal())
        f = (W / 2) / np.tan(hf / 2)
        eixo = azimute_camera + sigma_az * rng.standard_normal()
        pitch = np.radians(sigma_pitch_graus * rng.standard_normal())
        h = altura_fonte_m * (1 + sigma_altura_rel * rng.standard_normal())
        # fonte no chão a dist_fonte_m no rumo do seu pixel; câmera na altura 0 (diferença de terreno ignorada)
        a_f = np.radians(eixo) + np.arctan((fx - W / 2) / f)
        sx, sy = dist_fonte_m * np.sin(a_f), dist_fonte_m * np.cos(a_f)
        el = np.arctan((H / 2 - ys) / f) + pitch
        ok = el > np.radians(0.5)
        if ok.sum() < 10 or h <= 0:
            continue
        a_p = np.radians(eixo) + np.arctan((xs[ok] - W / 2) / f)
        d = h / np.tan(el[ok])
        px, py = np.median(d * np.sin(a_p)), np.median(d * np.cos(a_p))
        az.append(np.degrees(np.arctan2(px - sx, py - sy)) % 360)
    if len(az) < n / 2:
        return dict(azimute=np.nan, sigma=np.nan, n_validos=len(az), motivo="poucos raios acima do horizonte")
    a = np.radians(az)
    m = float(np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) % 360)
    s = float(np.degrees(np.sqrt(-2 * np.log(max(np.hypot(np.sin(a).mean(), np.cos(a).mean()), 1e-9)))))
    return dict(azimute=m, sigma=s, n_validos=len(az),
                motivo="definido" if s <= 60 else f"inconclusivo: dispersão circular {s:.0f}° > 60° (pluma vertical ou na linha de visada)")
