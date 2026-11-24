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


# ======================================================================================================================
# Direção da fumaça em 3D a partir do vídeo (pedido de 24/11/2026): (a) na imagem, (b) em relação à câmera,
# (c) azimute verdadeiro com direção cardeal, (d) alcance observado. Sempre a MELHOR ESTIMATIVA com a margem de erro;
# "inconclusivo" só quando os dados não permitem decidir, com o motivo e o que fazer no próximo vídeo.
#
# Geometria (docs/metodologia.md, "Direção da fumaça em 3D"): câmera pinhole sem rolagem na origem; eixo E (leste),
# N (norte), Z (para cima). O topo da chaminé S é um ponto FIXO no mundo: rumo (eixo + coluna do topo no quadro de
# referência), distância horizontal D, altura S_z = D·tan(elevação do topo), com a inclinação da câmera dada pela base
# (linha do chão sob a chaminé), por `chamine.topo_m` ou pela hipótese 0° ± 5°. Em cada quadro, eixo e inclinação são
# os que põem S no pixel registrado do topo (deriva e zoom da câmera entram aqui). A parte distante da pluma (25% dos
# pixels mais longe do topo, na imagem) define um raio; o ponto da pluma é a interseção desse raio com o cone de subida
# z − S_z = tan β · (distância horizontal a S), β sorteado em [subida_min, subida_max] (uma câmera só não separa
# "subir" de "vir na minha direção": β é a hipótese que fecha a conta e a sua faixa vira incerteza). Monte Carlo em
# rumo, campo de visão, distância, inclinação, β e quadro.
# ======================================================================================================================
PONTOS_PT = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSO", "SO", "OSO", "O", "ONO", "NO", "NNO"]
PROB_DECIDE = 0.95          # um lado é afirmado quando >= 95% dos sorteios concordam (~2σ)
SIGMA_AZ_MAX = 45.0         # dispersão circular acima disso: azimute inconclusivo (teste C: "SE ± 57°" com verdade NE não ajuda)
SEN_TRANSVERSAL = 0.34      # |cos ψ| < sen 20°: "transversal à visada"; |sen ψ| < sen 20°: "na linha de visada"
HFOV_SUPOSTO = (65.0, 15.0)  # campo de visão suposto (celular) quando falta: média, σ
FAIXA_DIST_SEM_DADO = (50.0, 2000.0)
FRAC_LARGURA = 0.5         # incerteza do ponto distante = 0,5 × largura (σ perpendicular) da parte distante, em px
FRAC_VALIDOS_MIN = 0.05     # prior="subida": sorteios sem solução = subidas que a imagem exclui; < 5% válidos = inconsistência
FRAC_VALIDOS_MIN_DIRECAO = 0.005  # prior="direcao": fração do círculo de direções compatível com a imagem e a subida; < 0,5%
                            # (< ~2°) = nenhuma direção fecha = inconsistência (uma faixa estreita é informação, não erro)
PSI_POR_SORTEIO = 6         # direções candidatas por sorteio (prior uniforme na direção, aceitas pela subida)
ALONGAMENTO_MIN = 4.5       # comprimento aparente da parte distante / largura dela abaixo disso: pluma vista de frente ou
                            # de costas (na linha de visada). Teste C: linha de visada 2,1–2,3 (máscara verdadeira) e
                            # 2,2–3,7 (máscara do SAM 2, ponta a ponta); demais casos >= 5,4; Moorburg real 9,5.
                            # Sem este critério o ponto "mais distante" vira a largura da pluma e o azimute sai puxado para
                            # a perpendicular com margem estreita demais (visada_afasta: 120° ± 40° com verdade 41°).

DICAS = {
    "fixa": "câmera parada (tripé ou apoiada)",
    "lado": "filmar de lado em relação ao vento (fumaça atravessando a imagem)",
    "base": "base e topo da chaminé visíveis no quadro",
    "longo": "vídeo de pelo menos 30 s",
}


def cardeal(graus):
    """Direção cardeal de 16 pontos em português (N, NNE, ..., SSO, SO, OSO, O, ONO, NO, NNO)."""
    return PONTOS_PT[int(((float(graus) % 360) + 11.25) // 22.5) % 16]


def _circ(a_graus):
    """(média, σ circular, intervalo 95%) de ângulos em graus."""
    a = np.radians(np.asarray(a_graus, float))
    C, S = np.cos(a).mean(), np.sin(a).mean()
    m = float(np.degrees(np.arctan2(S, C)) % 360)
    s = float(np.degrees(np.sqrt(-2 * np.log(max(np.hypot(C, S), 1e-12)))))
    dev = (np.asarray(a_graus, float) - m + 180) % 360 - 180
    return m, s, (float((m + np.percentile(dev, 2.5)) % 360), float((m + np.percentile(dev, 97.5)) % 360))


def _raio(x, y, W, H, f, az, p):
    """Direção (E, N, Z) do raio do pixel (x, y); câmera com eixo no azimute az e inclinação p (radianos), sem rolagem."""
    rx, uy = (x - W / 2) / f, (H / 2 - y) / f
    sa, ca, sp, cp = np.sin(az), np.cos(az), np.sin(p), np.cos(p)
    return sa * cp + rx * ca - uy * sa * sp, ca * cp - rx * sa - uy * ca * sp, sp + uy * cp


def _inclinacao_para(x, y, W, H, f, rho, it=60):
    """Inclinação p (rad) da câmera que dá ao raio do pixel (x, y) a razão altura/distância horizontal `rho`
    (bisseção vetorizada; a razão cresce com p dentro do intervalo em que o raio não passa do zênite)."""
    rx, uy = (x - W / 2) / f, (H / 2 - y) / f
    rx, uy, rho = np.broadcast_arrays(np.asarray(rx, float), np.asarray(uy, float), np.asarray(rho, float))
    lo = np.maximum(-1.45, -np.pi / 2 - np.arctan(uy) + 1e-3)
    hi = np.minimum(1.45, np.pi / 2 - np.arctan(uy) - 1e-3)
    for _ in range(it):
        m = (lo + hi) / 2
        g = (np.sin(m) + uy * np.cos(m)) / np.hypot(rx, np.cos(m) - uy * np.sin(m)) - rho
        lo, hi = np.where(g < 0, m, lo), np.where(g >= 0, m, hi)
    return (lo + hi) / 2


def _cone(r, S, k, rng):
    """Interseção do raio t·r (t > 0) com o cone de subida a partir de S: z − S_z = k·|P_xy − S_xy|, z >= S_z.
    Duas soluções válidas (o raio corta o cone na frente e atrás): uma delas, sorteada. Devolve t (nan = nenhuma)."""
    aE, aN, rz = r
    cE, cN, Sz = S
    aa, ac, cc = aE ** 2 + aN ** 2, aE * cE + aN * cN, cE ** 2 + cN ** 2
    k2 = k ** 2
    A = rz ** 2 - k2 * aa
    B = -2 * (rz * Sz - k2 * ac)
    C = Sz ** 2 - k2 * cc
    disc = B ** 2 - 4 * A * C
    disc = np.where((disc < 0) & (disc > -1e-9 * np.maximum(B ** 2, 1e-12)), 0.0, disc)
    with np.errstate(invalid="ignore", divide="ignore"):
        sq = np.sqrt(disc)
        lin = np.abs(A) < 1e-12 * np.maximum(aa * k2 + rz ** 2, 1e-12)
        t1 = np.where(lin, -C / B, (-B - sq) / (2 * A))
        t2 = np.where(lin, np.nan, (-B + sq) / (2 * A))
    escala = np.sqrt(cc + Sz ** 2)

    def ok(t):
        dz = t * rz - Sz
        s = np.hypot(t * aE - cE, t * aN - cN)
        return np.isfinite(t) & (t > 0) & (dz >= -1e-6 * escala) & (s > 1e-4 * escala)

    o1, o2 = ok(t1), ok(t2)
    escolhe2 = o2 & (~o1 | (rng.random(np.shape(t1)) < 0.5))
    t = np.where(escolhe2, t2, np.where(o1, t1, np.nan))
    return t, (o1 & o2)


def _plano(r, S, phi):
    """Interseção do raio t·r (t > 0) com o semiplano VERTICAL que sai de S na direção horizontal phi (rad, a partir do
    norte). Devolve (t, s, β): s = distância horizontal de S ao ponto (> 0 = na direção phi) e β = elevação do ponto
    visto de S (atan((z − S_z)/s)). Sem solução (raio paralelo ao plano): nan."""
    aE, aN, rz = r
    cE, cN, Sz = S
    uE, uN = np.sin(phi), np.cos(phi)
    det = uE * aN - aE * uN
    with np.errstate(invalid="ignore", divide="ignore"):
        t = (uE * cN - uN * cE) / det
        s = (aE * cN - aN * cE) / det
        bt = np.arctan2(t * rz - Sz, s)
    bad = np.abs(det) < 1e-12
    return np.where(bad, np.nan, t), np.where(bad, np.nan, s), np.where(bad, np.nan, bt)


def pontos_da_mascara(mascara, fonte_xy, frac_distante=0.25, frac_alcance=0.05):
    """Pixel representativo da parte distante da pluma (mediana dos `frac_distante` mais longe do topo, na imagem) e o
    do alcance (mediana dos `frac_alcance` mais longe). None se a máscara tem < 30 pixels."""
    ys, xs = np.nonzero(mascara)
    if xs.size < 30:
        return None
    d = np.hypot(xs - fonte_xy[0], ys - fonte_xy[1])
    q1, q2 = np.quantile(d, 1 - frac_distante), np.quantile(d, 1 - frac_alcance)
    a, b = d >= q1, d >= q2
    lx, ly = float(np.median(xs[a])), float(np.median(ys[a]))
    # largura da parte distante, perpendicular à direção topo -> parte distante (pluma larga e curta na imagem, como a
    # que se afasta na linha de visada, tem direção na imagem mal definida: vira incerteza do ponto)
    u = np.array([lx - fonte_xy[0], ly - fonte_xy[1]])
    u = u / max(np.hypot(*u), 1e-9)
    perp = float(np.std((xs[a] - lx) * -u[1] + (ys[a] - ly) * u[0]))
    return dict(longe=(lx, ly), alcance=(float(np.median(xs[b])), float(np.median(ys[b]))), d_px=float(np.median(d[a])),
                largura_px=perp, n=int(xs.size))


def _decide_sinal(v, s, v2=None, s2=None, pos="positivo", neg="negativo", k=2.0, nome="", unidade="px/s"):
    """Lado pelo sinal de v (± s); com o 2º estimador (v2 ± s2), os dois precisam concordar."""
    if v is None or not np.isfinite(v) or s is None or not np.isfinite(s):
        return dict(lado="inconclusivo", valor=None, sigma=None, motivo="sem medida")
    out = dict(valor=float(v), sigma=float(s), unidade=unidade)
    if abs(v) <= k * s:
        return dict(out, lado="inconclusivo", motivo=f"{nome} {v:+.1f} ± {s:.1f} {unidade}: dentro de {k:g}σ (movimento pequeno demais)")
    if v2 is not None and np.isfinite(v2):
        if np.sign(v2) != np.sign(v):
            return dict(out, lado="inconclusivo", motivo=f"os dois estimadores discordam no sinal ({v:+.1f} × {v2:+.1f} {unidade})")
        if s2 is not None and np.isfinite(s2) and abs(v2) <= k * s2:
            return dict(out, lado="inconclusivo", motivo=f"2º estimador dentro da incerteza ({v2:+.1f} ± {s2:.1f} {unidade})")
    return dict(out, lado=pos if v > 0 else neg, motivo="significativo" + (" e os dois estimadores concordam" if v2 is not None else ""))


def _imagem(pts, fluxo):
    """(a) Na imagem: horizontal (esquerda/direita) e vertical (subindo/descendo). Fonte principal = fluxo óptico
    (movimento da fumaça), conferido pela forma da máscara (lado da parte distante em relação ao topo); se os dois
    estão decididos e discordam, inconclusivo."""
    dx = np.array([(p["longe"][0] - p["fonte"][0]) / p["zoom"] for p in pts])
    dy = np.array([(p["fonte"][1] - p["longe"][1]) / p["zoom"] for p in pts])
    n = len(pts)
    ep = (lambda v: float(np.std(v, ddof=1) / np.sqrt(n)) if n > 1 else np.inf)
    forma_h = _decide_sinal(float(np.mean(dx)), ep(dx), pos="direita", neg="esquerda", nome="forma", unidade="px")
    forma_v = _decide_sinal(float(np.mean(dy)), ep(dy), pos="subindo", neg="descendo", nome="forma", unidade="px")
    out = {}
    for eixo, forma, chave, pos, neg in (("horizontal", forma_h, "lateral", "direita", "esquerda"),
                                         ("vertical", forma_v, "subida", "subindo", "descendo")):
        f = (fluxo or {}).get(chave)
        if f:
            fl = _decide_sinal(*f, *(fluxo.get(chave + "_lk") or (None, None)), pos=pos, neg=neg, nome="fluxo")
            r = dict(fl, fonte="fluxo óptico (Farnebäck + Lucas-Kanade), conferido pela forma da máscara", forma=forma)
            if fl["lado"] != "inconclusivo" and forma["lado"] != "inconclusivo" and fl["lado"] != forma["lado"]:
                r.update(lado="inconclusivo", motivo=f"o fluxo diz {fl['lado']} e a forma da máscara diz {forma['lado']}")
            elif fl["lado"] == "inconclusivo" and forma["lado"] != "inconclusivo" and eixo == "horizontal":
                r.update(lado=forma["lado"], motivo=f"pela forma da máscara ({forma['motivo']}); fluxo: {fl['motivo']}")
        else:
            r = dict(forma, fonte="forma da máscara (parte distante × topo), sem fluxo óptico")
        out[eixo] = r
    return out


def estimar_direcao(quadros, W, H, eixo_graus=None, sigma_eixo=5.0, hfov_graus=None, sigma_hfov=5.0, dist_m=None,
                    sigma_dist_rel=0.0, faixa_dist_m=None, topo_m=None, sigma_topo_m=None, base_xy=None, sigma_base_px=None,
                    ref_xy=None, inclinacao_graus=None, sigma_inclinacao=5.0, altura_camera_m=1.5, sigma_altura_camera_m=None,
                    subida_graus=(0.0, 30.0), fluxo=None, n=4000, seed=0, fixar_dist=None, prior="subida",
                    sensibilidade=True):
    """Direção da fumaça (a)–(d) com incertezas. Ver o bloco de comentários acima.

    quadros: lista de dict(mascara (bool HxW), fonte_xy (topo registrado no quadro), zoom (1 = quadro de referência)).
    ref_xy: topo no quadro de referência (onde o eixo `eixo_graus` e a base valem; padrão: o do 1º quadro).
    eixo_graus: azimute VERDADEIRO do eixo no quadro de referência (None: (c) e (d) no mapa não são calculados; (b) sai
    igual, pois só depende de ângulos relativos). Distância: `dist_m` (± sigma_dist_rel, log-normal) ou `faixa_dist_m`
    [a, b] (log-uniforme) ou nada (faixa 50–2000 m; o alcance fica sem metros). Inclinação da câmera: pela base
    (`base_xy`, chão a −altura_camera_m da câmera), por `topo_m` ou `inclinacao_graus` ± `sigma_inclinacao`.
    fluxo: dict(lateral=(média, σ), lateral_lk=..., subida=..., subida_lk=...) em px/s (opcional).
    Devolve dict com imagem, camera, azimute, alcance, geometria, faltas, avisos, motivos e sugestões."""
    rng = np.random.default_rng(seed)
    faltas, avisos = [], []
    pts = []
    for q in quadros:
        p = pontos_da_mascara(q["mascara"], q["fonte_xy"]) if q.get("mascara") is not None and q.get("fonte_xy") is not None else None
        if p is not None and np.all(np.isfinite(q["fonte_xy"])):
            pts.append(dict(p, fonte=tuple(map(float, q["fonte_xy"])), zoom=float(q.get("zoom") or 1.0)))
    res = dict(n_quadros=len(pts), faltas=faltas, avisos=avisos, imagem=None, camera=None, azimute=None, alcance=None, geometria={})
    if len(pts) < 3:
        motivo = f"só {len(pts)} quadro(s) com máscara e topo: poucos para decidir"
        res.update(imagem=dict(horizontal=dict(lado="inconclusivo", motivo=motivo), vertical=dict(lado="inconclusivo", motivo=motivo)),
                   camera=dict(lateral=dict(lado="inconclusivo", motivo=motivo), profundidade=dict(sentido="inconclusivo", motivo=motivo)),
                   azimute=dict(decidido=False, motivo=motivo, sugestao=f"{DICAS['longo']}; {DICAS['fixa']}"),
                   alcance=dict(m=None, motivo=motivo))
        return res
    res["imagem"] = _imagem(pts, fluxo)
    # ---------- entradas e hipóteses
    if hfov_graus is None:
        hfov_graus, sigma_hfov = HFOV_SUPOSTO
        faltas.append(("campo de visão", "camera.hfov_graus ou camera.focal_equiv_mm",
                       f"suposto {HFOV_SUPOSTO[0]:.0f}° ± {HFOV_SUPOSTO[1]:.0f}° (celular comum): incerteza maior"))
    sem_escala = False
    if fixar_dist is not None:
        D = np.full(n, float(fixar_dist))
        fonte_D = f"fixada em {fixar_dist:.0f} m (tabela por distância)"
    elif dist_m:
        D = float(dist_m) * np.exp(sigma_dist_rel * rng.standard_normal(n))
        fonte_D = f"{dist_m:.0f} m (± {sigma_dist_rel:.0%})"
    elif faixa_dist_m:
        a, b = sorted(map(float, faixa_dist_m))
        D = np.exp(rng.uniform(np.log(a), np.log(b), n))
        fonte_D = f"faixa {a:.0f}–{b:.0f} m (chaminé sem posição medida; log-uniforme)"
    else:
        a, b = FAIXA_DIST_SEM_DADO
        D = np.exp(rng.uniform(np.log(a), np.log(b), n))
        sem_escala = True
        fonte_D = f"DESCONHECIDA (faixa ampla {a:.0f}–{b:.0f} m só para os ângulos)"
        faltas.append(("distância câmera-chaminé", "chamine.lat/lon, chamine.distancia_camera_m ou chamine.distancia_faixa_m",
                       "alcance (d) sem metros e chaminé sem posição no mapa"))
    sem_eixo = eixo_graus is None
    if sem_eixo:
        faltas.append(("azimute da câmera", "camera.azimute_graus (+ camera.azimute_referencia) ou coordenadas da chaminé com "
                       "azimute_graus: rumo_chamine", "sem azimute em graus (c) nem seta no mapa (d); (a) e (b) calculados"))
    hf = np.radians(np.clip(hfov_graus + sigma_hfov * rng.standard_normal(n), 5, 170))
    f0 = (W / 2) / np.tan(hf / 2)
    az0 = np.radians((0.0 if sem_eixo else eixo_graus) + (0.0 if sem_eixo else sigma_eixo) * rng.standard_normal(n))
    rx_ref = ref_xy if ref_xy is not None else pts[0]["fonte"]
    hcam = altura_camera_m + (sigma_altura_camera_m if sigma_altura_camera_m is not None else 1.0) * rng.standard_normal(n)
    # inclinação da câmera no quadro de referência
    if base_xy is not None:
        sb = sigma_base_px if sigma_base_px is not None else 0.015 * H     # borda do chão borrada
        bx = base_xy[0] + sb * rng.standard_normal(n)
        by = base_xy[1] + sb * rng.standard_normal(n)
        # chão na base a −h da câmera; incerteza do desnível entre câmera e base: max(3 m, 3% de D)
        dz = np.maximum(3.0, 0.03 * D) * rng.standard_normal(n) if sigma_altura_camera_m is None else 0.0
        p0 = _inclinacao_para(bx, by, W, H, f0, (-hcam + dz) / D)
        metodo = "base da chaminé no quadro (topo e base: a inclinação da câmera sai da linha do chão)"
    elif topo_m:
        zt = float(topo_m) + (sigma_topo_m if sigma_topo_m is not None else 0.1 * float(topo_m)) * rng.standard_normal(n) - hcam
        p0 = _inclinacao_para(rx_ref[0], rx_ref[1], W, H, f0, zt / D)
        metodo = "altura do topo informada (chamine.topo_m)"
    elif inclinacao_graus is not None:
        p0 = np.radians(inclinacao_graus + sigma_inclinacao * rng.standard_normal(n))
        metodo = f"inclinação da câmera informada (camera.inclinacao_graus = {inclinacao_graus:.0f}° ± {sigma_inclinacao:.0f}°)"
    else:
        p0 = np.radians(sigma_inclinacao * rng.standard_normal(n))
        metodo = f"inclinação da câmera SUPOSTA 0° ± {sigma_inclinacao:.0f}° (sem base visível nem topo_m)"
        faltas.append(("altura da chaminé / inclinação da câmera", "chamine.base_xy_px (base visível) ou chamine.topo_m",
                       f"{metodo}: a componente afastando/aproximando e o azimute ficam mais incertos"))
    sE, sN, sZ = _raio(rx_ref[0], rx_ref[1], W, H, f0, az0, p0)
    h = np.hypot(sE, sN)
    S = (sE * D / h, sN * D / h, sZ * D / h)
    rumo_S = np.arctan2(S[0], S[1])
    altura_ch = S[2] + hcam
    # ---------- sorteio do quadro e da subida; eixo e inclinação do quadro sorteado
    k = rng.integers(0, len(pts), n)
    fx = np.array([pts[i]["fonte"][0] for i in k]); fy = np.array([pts[i]["fonte"][1] for i in k])
    zq = np.array([pts[i]["zoom"] for i in k])
    f = f0 * zq
    pq = _inclinacao_para(fx, fy, W, H, f, S[2] / D)
    rx_, uy_ = (fx - W / 2) / f, (H / 2 - fy) / f
    azq = rumo_S - np.arctan2(rx_, np.cos(pq) - uy_ * np.sin(pq))
    b0, b1 = np.radians(subida_graus)
    larg = np.array([pts[i]["largura_px"] for i in k])
    raios = {}
    for nome in ("longe", "alcance"):
        xs = np.array([pts[i][nome][0] for i in k]); ys = np.array([pts[i][nome][1] for i in k])
        xs = xs + FRAC_LARGURA * larg * rng.standard_normal(n)
        ys = ys + FRAC_LARGURA * larg * rng.standard_normal(n)
        raios[nome] = _raio(xs, ys, W, H, f, azq, pq)
    duas = None
    if prior == "direcao":
        # PRIOR UNIFORME NA DIREÇÃO (padrão desde 24/11/2026, noite): nenhuma direção do vento é preferida a priori; a subida
        # β só RESTRINGE (o ponto da pluma tem de ficar entre subida_min e subida_max acima do topo). Sortear β uniforme
        # (forma antiga, prior="subida") equivale a um prior NÃO uniforme na direção, ∝ |dβ/dψ|, que quase zera as direções
        # "afastando-se" (onde muitos ψ têm quase o mesmo β, perto da tangência do raio com o cone) e puxava os oblíquos
        # 30–40° para a perpendicular (teste C).
        m_ = PSI_POR_SORTEIO
        psi_c = rng.uniform(-np.pi, np.pi, (m_, n))
        phi_c = rumo_S[None, :] + psi_c
        t, s_, bt = _plano(raios["longe"], S, phi_c)
        val = (t > 0) & (s_ > 1e-6 * D) & (bt >= b0) & (bt <= b1)
        ii, jj = np.nonzero(val)
        frac_ok = float(val.mean())
        ta, sa, _ = _plano(tuple(x[jj] for x in raios["alcance"]), tuple(np.broadcast_to(x, (n,))[jj] for x in S), phi_c[ii, jj])
        phi = np.full(n * m_, np.nan)
        phi[:jj.size] = np.degrees(phi_c[ii, jj]) % 360
        s_alc = np.full(n * m_, np.nan)
        s_alc[:jj.size] = np.where((ta > 0) & (sa > 0), sa, np.nan)
        sel = jj                                          # sorteio de origem de cada solução (para D e rumo_S)
        ok = np.isfinite(phi)
        rumo_ok = np.degrees(rumo_S[sel])
        phi, s_alc = phi[ok], s_alc[ok]
    else:
        kb = np.tan(rng.uniform(b0, b1, n))
        out = {}
        for nome in ("longe", "alcance"):
            r = raios[nome]
            t, duas_ = _cone(r, S, kb, rng)
            PE, PN = t * r[0], t * r[1]
            out[nome] = dict(phi=np.degrees(np.arctan2(PE - S[0], PN - S[1])) % 360, s=np.hypot(PE - S[0], PN - S[1]), duas=duas_)
        phi, s_alc = out["longe"]["phi"], out["alcance"]["s"]
        ok = np.isfinite(phi)       # sem solução: a subida sorteada é incompatível com o raio observado (descartado)
        frac_ok = float(ok.mean())
        rumo_ok = np.degrees(rumo_S[ok])
        duas = round(float(out["longe"]["duas"][ok].mean()), 3) if ok.any() else None
        phi, s_alc = phi[ok], s_alc[ok]
    psi = ((phi - rumo_ok) + 180) % 360 - 180                     # ângulo relativo à linha câmera -> chaminé
    geo_ = dict(metodo_altura=metodo, distancia=fonte_D, frac_sorteios_validos=round(frac_ok, 3),
                inclinacao_camera_graus=_resumo(np.degrees(p0)), altura_chamine_m=None if sem_escala else _resumo(altura_ch),
                altura_chamine_rel_dist=_resumo(altura_ch / D), rumo_chamine_graus=None if sem_eixo else _circ(np.degrees(rumo_S))[0],
                hfov_graus=float(hfov_graus), subida_graus=list(subida_graus), prior=prior,
                frac_duas_solucoes=duas)
    res["geometria"] = geo_
    if frac_ok < (FRAC_VALIDOS_MIN_DIRECAO if prior == "direcao" else FRAC_VALIDOS_MIN):
        motivo = (f"a geometria informada não fecha com a imagem: só {frac_ok:.1%} dos sorteios acham a pluma acima do topo com "
                  f"subida entre {subida_graus[0]:.0f}° e {subida_graus[1]:.0f}° (topo perto do horizonte, inclinação, campo de "
                  "visão ou distância incompatíveis)")
        sug = f"{DICAS['base']}, ou informe chamine.topo_m; confira campo de visão e distância"
        res.update(camera=dict(lateral=dict(lado=_lado_img(res), motivo="só pela imagem (lado da imagem = lado da visada)"),
                               profundidade=dict(sentido="inconclusivo", motivo=motivo, sugestao=sug)),
                   azimute=dict(decidido=False, motivo=motivo, sugestao=sug), alcance=dict(m=None, motivo=motivo))
        avisos.append("INCONSISTÊNCIA: " + motivo)
        return res
    s_alc = s_alc[np.isfinite(s_alc)]
    # ---------- (b) em relação à câmera
    pd_ = float((np.sin(np.radians(psi)) > 0).mean())
    pf = float((np.cos(np.radians(psi)) > 0).mean())
    ptr = float((np.abs(np.cos(np.radians(psi))) < SEN_TRANSVERSAL).mean())
    plv = float((np.abs(np.sin(np.radians(psi))) < SEN_TRANSVERSAL).mean())
    m_psi, s_psi, ic_psi = _circ(psi)
    m_psi = (m_psi + 180) % 360 - 180
    lat = dict(prob_direita=round(pd_, 3))
    # pluma vista de frente ou de costas: curta e larga na imagem (o comprimento está escondido pela perspectiva)
    alonga = float(np.median([p["d_px"] / max(p["largura_px"], 1.0) for p in pts]))
    geo_["alongamento_aparente"] = round(alonga, 2)
    na_visada = alonga < ALONGAMENTO_MIN
    if na_visada:
        lat.update(lado="na linha de visada", motivo=(f"pluma curta e larga na imagem (comprimento aparente {alonga:.1f}× a largura "
                                                      f"< {ALONGAMENTO_MIN:.1f}): vista de frente ou de costas"))
    elif plv >= 0.9:
        lat.update(lado="na linha de visada", motivo=f"{plv:.0%} dos sorteios com |ψ| < 20° ou > 160°")
    elif pd_ >= PROB_DECIDE:
        lat.update(lado="direita", motivo=f"{pd_:.0%} dos sorteios")
    elif pd_ <= 1 - PROB_DECIDE:
        lat.update(lado="esquerda", motivo=f"{1 - pd_:.0%} dos sorteios")
    else:
        lat.update(lado="inconclusivo", motivo=f"só {max(pd_, 1 - pd_):.0%} dos sorteios de um lado (< {PROB_DECIDE:.0%})",
                   sugestao=DICAS["lado"])
    # conflitos: fluxo × forma na imagem, ou lado da imagem × geometria -> lado e azimute inconclusivos
    li, mi = res["imagem"]["horizontal"]["lado"], res["imagem"]["horizontal"].get("motivo", "")
    conflito = None
    if li == "inconclusivo" and mi.startswith("o fluxo diz"):
        conflito = "na imagem, " + mi
    elif li in ("direita", "esquerda") and lat["lado"] in ("direita", "esquerda") and li != lat["lado"]:
        conflito = f"a imagem diz {li} e a geometria diz {lat['lado']}"
    if na_visada:
        conflito = None         # o lado da imagem é pequeno e não contradiz "na linha de visada"
    if conflito:
        lat.update(lado="inconclusivo", motivo=conflito, sugestao=f"{DICAS['fixa']}; {DICAS['longo']}")
    prof = dict(prob_afastando=round(pf, 3))
    if ptr >= 0.9:
        prof.update(sentido="transversal à visada", motivo=f"{ptr:.0%} dos sorteios com ψ entre 70° e 110° (nem afasta nem aproxima de forma mensurável)")
    elif pf >= PROB_DECIDE:
        prof.update(sentido="afastando-se (para frente)", motivo=f"{pf:.0%} dos sorteios")
    elif pf <= 1 - PROB_DECIDE:
        prof.update(sentido="aproximando-se (para trás)", motivo=f"{1 - pf:.0%} dos sorteios")
    else:
        prof.update(sentido="inconclusivo", motivo=(f"{pf:.0%} dos sorteios afastando: com uma câmera só, subir e vir na direção da "
                                                    "câmera aparecem iguais (a pluma sobe na imagem nos dois casos)"),
                    sugestao=f"{DICAS['lado']}; {DICAS['base']}")
    res["camera"] = dict(lateral=lat, profundidade=prof, angulo_relativo_graus=round(m_psi, 1), sigma_graus=round(s_psi, 1),
                         ic95_graus=[round((x + 180) % 360 - 180, 1) for x in ic_psi],
                         nota="ψ = direção da fumaça − rumo câmera->chaminé; ψ > 0 = para a direita da visada; |ψ| < 90° = afastando-se")
    # ---------- (c) azimute
    m, s, ic = _circ(phi)
    az = dict(graus=round(m, 1), sigma=round(s, 1), ic95=[round(ic[0], 1), round(ic[1], 1)], cardeal=cardeal(m),
              referencia="norte verdadeiro")
    if sem_eixo:
        az.update(decidido=False, motivo="falta o azimute da câmera", sugestao="informe camera.azimute_graus (bússola ou rumo)")
        az.pop("graus"); az.pop("cardeal"); az.pop("ic95")
    elif na_visada:
        r0 = geo_["rumo_chamine_graus"]
        az.update(decidido=False, candidatos=[round(r0, 1), round((r0 + 180) % 360, 1)],
                  motivo=(f"fumaça na linha de visada (comprimento aparente {alonga:.1f}× a largura): {r0:.0f}° ({cardeal(r0)}, "
                          f"afastando-se) ou {(r0 + 180) % 360:.0f}° ({cardeal(r0 + 180)}, vindo na direção da câmera), ± ~20°; "
                          "uma câmera só não separa os dois"),
                  sugestao=f"{DICAS['lado']} (outra posição de câmera, a ~90° desta)")
        for k_ in ("graus", "sigma", "ic95", "cardeal"):
            az.pop(k_, None)
    elif conflito:
        az.update(decidido=False, motivo="lado da fumaça em conflito: " + conflito, sugestao=f"{DICAS['fixa']}; {DICAS['longo']}")
    elif s > SIGMA_AZ_MAX:
        quase_vertical = res["imagem"]["horizontal"]["lado"] == "inconclusivo"
        motivo = (f"dispersão {s:.0f}° > {SIGMA_AZ_MAX:.0f}°: " + ("a fumaça quase não anda para os lados na imagem (vai na linha de "
                  "visada ou sobe na vertical) e subir × vir na direção da câmera não se separam" if quase_vertical else
                  "as soluções se dividem (frente × trás) ou variam muito entre quadros"))
        az.update(decidido=False, motivo=motivo, sugestao=f"{DICAS['lado']}; {DICAS['longo']}")
    else:
        az.update(decidido=True, motivo="definido")
    res["azimute"] = az
    # sensibilidade à hipótese sobre a subida (item 4, 24/11/2026): a subida β não é observável com uma câmera só, e a
    # forma de sorteá-la decide para onde vai o erro. Padrão "subida" (β uniforme): oblíquos AFASTANDO-SE puxados para a
    # perpendicular; "direcao" (direção uniforme, β só restringe): oblíquos APROXIMANDO-SE puxados para a linha de visada.
    # O relatório mostra os dois; diferença grande = resposta dominada pela hipótese, não pelos dados.
    if sensibilidade and az.get("graus") is not None and not sem_eixo:
        alt = estimar_direcao(quadros, W, H, eixo_graus=eixo_graus, sigma_eixo=sigma_eixo, hfov_graus=hfov_graus, sigma_hfov=sigma_hfov,
                              dist_m=dist_m, sigma_dist_rel=sigma_dist_rel, faixa_dist_m=faixa_dist_m, topo_m=topo_m, sigma_topo_m=sigma_topo_m,
                              base_xy=base_xy, sigma_base_px=sigma_base_px, ref_xy=ref_xy, inclinacao_graus=inclinacao_graus,
                              sigma_inclinacao=sigma_inclinacao, altura_camera_m=altura_camera_m, sigma_altura_camera_m=sigma_altura_camera_m,
                              subida_graus=subida_graus, fluxo=fluxo, n=min(n, 2000), seed=seed + 1, fixar_dist=fixar_dist,
                              prior="subida" if prior == "direcao" else "direcao", sensibilidade=False)
        a2 = alt.get("azimute") or {}
        if a2.get("graus") is not None:
            dif = (a2["graus"] - az["graus"] + 180) % 360 - 180
            az["outra_hipotese"] = dict(prior=alt["geometria"].get("prior"), graus=a2["graus"], sigma=a2["sigma"], cardeal=a2.get("cardeal"),
                                        diferenca_graus=round(dif, 1))
    # ---------- (d) alcance
    if na_visada:
        res["alcance"] = dict(m=None, motivo="pluma na linha de visada: o comprimento fica escondido pela perspectiva (não se mede)")
    elif sem_escala or not s_alc.size:
        res["alcance"] = dict(m=None, rel_dist=_resumo(s_alc / np.median(D)) if s_alc.size else None,
                              motivo="sem distância câmera-chaminé: alcance só relativo")
    else:
        res["alcance"] = dict(m=round(float(np.median(s_alc)), 0), ic68=[round(float(x), 0) for x in np.percentile(s_alc, [16, 84])],
                              motivo="horizontal, do topo da chaminé até a parte mais distante da pluma visível (5% dos pixels mais longe)")
    return res


def _resumo(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not x.size:
        return None
    return dict(mediana=round(float(np.median(x)), 2), ic68=[round(float(v), 2) for v in np.percentile(x, [16, 84])])


def _lado_img(res):
    li = (res.get("imagem") or {}).get("horizontal", {}).get("lado", "inconclusivo")
    return li if li in ("direita", "esquerda") else "inconclusivo"


def tabela_por_distancia(distancias, **kw):
    """Azimute e alcance para cada distância fixa (chaminé sem posição medida): mostra quanto o resultado depende dela."""
    linhas = []
    for d in distancias:
        r = estimar_direcao(fixar_dist=float(d), **kw)
        az, al = r.get("azimute") or {}, r.get("alcance") or {}
        linhas.append(dict(distancia_m=float(d), azimute=az.get("graus"), sigma=az.get("sigma"), cardeal=az.get("cardeal"),
                           decidido=az.get("decidido"), lateral=(r.get("camera") or {}).get("lateral", {}).get("lado"),
                           profundidade=(r.get("camera") or {}).get("profundidade", {}).get("sentido"), alcance_m=al.get("m"),
                           altura_chamine_m=((r.get("geometria") or {}).get("altura_chamine_m") or {}).get("mediana")))
    return linhas


def comparar_com_vento(res, vento_para, sigma_vento, U=None):
    """(observado no vídeo) × (vento ERA5/manual): diferença e compatibilidade dentro de 2σ combinados."""
    az = (res or {}).get("azimute") or {}
    if vento_para is None or not np.isfinite(vento_para):
        return dict(resultado="não calculado", motivo="sem vento (falta data/hora para o ERA5 ou vento manual)")
    if U is not None and np.isfinite(U) and U < CALMO_M_S:
        return dict(resultado="inconclusivo", motivo=f"vento calmo ({U:.2f} m/s): direção sem sentido")
    if not az.get("decidido"):
        return dict(resultado="inconclusivo", motivo="azimute do vídeo inconclusivo: " + str(az.get("motivo")))
    d = float((az["graus"] - vento_para + 180) % 360 - 180)
    s = float(np.hypot(az["sigma"], sigma_vento if sigma_vento is not None and np.isfinite(sigma_vento) else 0.0))
    return dict(resultado="compatível" if abs(d) <= 2 * s else "incompatível", diferenca_graus=round(d, 1), sigma_graus=round(s, 1),
                motivo=f"diferença {d:+.0f}° com 2σ = {2 * s:.0f}°")


def texto_azimute(res):
    az = (res or {}).get("azimute") or {}
    if az.get("decidido"):
        return f"{az['graus']:.0f}° ± {az['sigma']:.0f}°, {az['cardeal']}"
    if az.get("candidatos"):
        a, b = az["candidatos"]
        return f"inconclusivo ({a:.0f}° {cardeal(a)} ou {b:.0f}° {cardeal(b)}: linha de visada)"
    return "inconclusivo"


def texto_curto(res):
    """Uma linha para o vídeo de saída."""
    if not res or not res.get("imagem"):
        return "direção da fumaça: não calculada"
    im, cam = res["imagem"], res.get("camera") or {}
    abrev = {"direita": "dir.", "esquerda": "esq.", "subindo": "sobe", "descendo": "desce", "inconclusivo": "?"}
    az_ = res.get("azimute") or {}
    t = f"Fumaça → {texto_azimute(res)}" if "graus" in az_ or az_.get("decidido") or az_.get("candidatos") else "Fumaça →"
    t += f" | imagem: {abrev.get(im['horizontal']['lado'], '?')}, {abrev.get(im['vertical']['lado'], '?')}"
    if cam:
        pf = cam["profundidade"]["sentido"].split(" ")[0].replace("afastando-se", "afasta").replace("aproximando-se", "aproxima")
        t += f" | câmera: {abrev.get(cam['lateral']['lado'], cam['lateral']['lado'])}, {pf}"
    al = (res.get("alcance") or {}).get("m")
    if al:
        t += f" | alcance ~{al:.0f} m"
    return t


def _fmt_lado(r, unidade_pad="px/s"):
    if not r:
        return "não calculado"
    t = r.get("lado") or r.get("sentido") or "—"
    t = t.upper() if t != "inconclusivo" else "inconclusivo"
    det = []
    if r.get("valor") is not None:
        det.append(f"{r['valor']:+.1f} ± {r['sigma']:.1f} {r.get('unidade', unidade_pad)}")
    if r.get("motivo"):
        det.append(r["motivo"])
    if r.get("sugestao") and "inconclusivo" in t:
        det.append("próximo vídeo: " + r["sugestao"])
    return t + (f" ({'; '.join(det)})" if det else "")


def linhas_texto(res):
    """Linhas (a)–(d) + geometria + comparação com o vento, para o relatório e o notebook."""
    if not res:
        return ["Direção da fumaça: não calculada."]
    L = []
    im, cam, az, al, g = res.get("imagem") or {}, res.get("camera") or {}, res.get("azimute") or {}, res.get("alcance") or {}, res.get("geometria") or {}
    L.append(f"(a) Na imagem: horizontal {_fmt_lado(im.get('horizontal'))}; vertical {_fmt_lado(im.get('vertical'))}.")
    if cam:
        ang = (f" Ângulo em relação à linha câmera→chaminé ψ = {cam['angulo_relativo_graus']:+.0f}° ± {cam['sigma_graus']:.0f}° "
               f"(IC95 {cam['ic95_graus'][0]:+.0f}° a {cam['ic95_graus'][1]:+.0f}°; ψ > 0 = para a direita, |ψ| < 90° = afastando-se).") if "angulo_relativo_graus" in cam else ""
        L.append(f"(b) Em relação à câmera: lado da visada {_fmt_lado(cam.get('lateral'))}; profundidade {_fmt_lado(cam.get('profundidade'))}.{ang}")
    if az.get("decidido"):
        oh = az.get("outra_hipotese")
        L.append(f"(c) Azimute (norte verdadeiro): **{az['graus']:.0f}° ± {az['sigma']:.0f}°, {az['cardeal']}** (IC95 {az['ic95'][0]:.0f}°–{az['ic95'][1]:.0f}°; "
                 f"± = 1σ circular)." + (f" Sensibilidade à hipótese sobre a subida: com direção a priori uniforme sai {oh['graus']:.0f}° ± "
                                         f"{oh['sigma']:.0f}° ({oh['diferenca_graus']:+.0f}°)" + ("; diferença maior que 1σ: a resposta depende da "
                                         "hipótese, não só dos dados" if abs(oh['diferenca_graus']) > az['sigma'] else "") + "." if oh else ""))
    else:
        mel = f" Melhor palpite: {az['graus']:.0f}° ± {az['sigma']:.0f}° ({az['cardeal']}), sem valor de decisão." if az.get("graus") is not None else ""
        L.append(f"(c) Azimute: **inconclusivo** — {az.get('motivo', '—')}.{mel}" + (f" Próximo vídeo: {az['sugestao']}." if az.get("sugestao") else ""))
    if al.get("m"):
        L.append(f"(d) Alcance observado: ~{al['m']:.0f} m a partir da chaminé (16–84%: {al['ic68'][0]:.0f}–{al['ic68'][1]:.0f} m; {al['motivo']}).")
    else:
        L.append(f"(d) Alcance: sem metros — {al.get('motivo', 'não calculado')}.")
    if g:
        hc = g.get("altura_chamine_m") or {}
        inc = g.get("inclinacao_camera_graus") or {}
        L.append(f"Geometria: {g.get('metodo_altura', '—')}; distância {g.get('distancia', '—')}; campo de visão {g.get('hfov_graus', 0):.0f}°; "
                 f"subida da pluma suposta entre {g['subida_graus'][0]:.0f}° e {g['subida_graus'][1]:.0f}°"
                 + (f"; altura implícita da chaminé {hc['mediana']:.0f} m (16–84%: {hc['ic68'][0]:.0f}–{hc['ic68'][1]:.0f} m)" if hc else "")
                 + (f"; inclinação da câmera {inc['mediana']:+.1f}°" if inc else "")
                 + f"; {100 * g.get('frac_sorteios_validos', 0):.0f}% dos sorteios compatíveis com a imagem.")
    for t in res.get("avisos") or []:
        L.append(f"AVISO: {t}")
    cv = res.get("comparacao_vento")
    if cv:
        L.append(f"Verificação com o vento: **{cv['resultado']}**" + (f" — {cv['motivo']}" if cv.get("motivo") else "") + ".")
    return L
