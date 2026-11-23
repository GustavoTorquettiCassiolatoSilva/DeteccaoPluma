"""Geometria: azimutes, declinação magnética, ângulo câmera-vento e escala (m/px)."""
from __future__ import annotations

import math

import numpy as np

R_TERRA = 6371008.8


def wrap180(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def to_true_bearing(magnetic_deg, declination_deg):
    """Azimute da bússola (magnético) -> verdadeiro. Declinação: leste positivo.

    O ERA5 usa norte verdadeiro; a bússola usa o magnético. No Sudeste do Brasil a
    diferença é da ordem de 20° (oeste): calcule o valor exato (NOAA WMM / Observatório Nacional).
    """
    return (np.asarray(magnetic_deg, float) + declination_deg) % 360.0


def view_factor(wind_to_deg, camera_bearing_deg):
    """(|sen Δ|, Δ), com Δ = direção do vento - azimute da câmera, em (-180, 180].

    |sen Δ| é a fração do deslocamento horizontal da pluma visível no plano da imagem:
    comprimento real = comprimento na imagem / |sen Δ|. Δ > 0: a pluma anda para a direita.
    """
    d = float(wrap180(float(wind_to_deg) - float(camera_bearing_deg)))
    return abs(math.sin(math.radians(d))), d


def scale_drift(length_m, delta_deg, distance_m):
    """Erro relativo de escala por a pluma se aproximar/afastar da câmera (cos Δ)."""
    return abs(length_m * math.cos(math.radians(delta_deg)) / distance_m)


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R_TERRA * math.asin(math.sqrt(a))


def initial_bearing(lat1, lon1, lat2, lon2):
    p1, p2, dl = math.radians(lat1), math.radians(lat2), math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return math.degrees(math.atan2(y, x)) % 360.0


def mpp_from_reference(length_m, length_px):
    """Escala por objeto de tamanho conhecido (ex.: altura da chaminé) no plano da pluma."""
    return length_m / length_px


def hfov_from_equiv_focal(f_eq_mm, aspect=(16, 9)):
    """FOV horizontal a partir da focal equivalente 35 mm (definida pela diagonal, 43,27 mm)."""
    w = 43.267 * aspect[0] / math.hypot(*aspect)
    return math.degrees(2 * math.atan(w / (2 * f_eq_mm)))


def mpp_from_fov(distance_m, hfov_deg, width_px):
    return 2 * distance_m * math.tan(math.radians(hfov_deg) / 2) / width_px


# ---------- azimute em texto e declinação magnética (E1) ----------

_PONTOS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
_PT_PARA_EN = str.maketrans({"L": "E", "O": "W"})  # leste/oeste em português


def parse_azimuth(texto):
    """Azimute em texto -> (graus a partir do norte, sentido horário; referência ou None).

    Aceita: 36, "36°", "36 graus", "36° a partir do norte", "36° magnético", "36 verdadeiro",
    pontos cardeais ("NE", "SSO") e rumos de quadrante ("N36E", "S20O" = 200°).
    Referência: "magnetico", "verdadeiro" ou None (não dita no texto).
    """
    import re
    import unicodedata

    if isinstance(texto, (int, float)):
        return float(texto) % 360.0, None
    s = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode().lower().strip()
    ref = "magnetico" if re.search(r"magnet", s) else ("verdadeiro" if re.search(r"verdadeir|geografic", s) else None)
    corpo = re.sub(r"a partir do norte|do norte|magnetico|verdadeiro|geografico|graus?|deg|[°º]", " ", s).strip()
    q = re.fullmatch(r"([ns])\s*(\d+(?:[.,]\d+)?)\s*([elow])", corpo)
    if q:  # rumo de quadrante
        a = float(q.group(2).replace(",", "."))
        ns, ew = q.group(1), q.group(3).upper().translate(_PT_PARA_EN)
        if a > 90:
            raise ValueError(f"rumo de quadrante acima de 90°: {texto!r}")
        return {("n", "E"): a, ("s", "E"): 180 - a, ("s", "W"): 180 + a, ("n", "W"): (360 - a) % 360}[(ns, ew)], ref
    num = re.fullmatch(r"(-?\d+(?:[.,]\d+)?)", corpo)
    if num:
        return float(num.group(1).replace(",", ".")) % 360.0, ref
    card = corpo.upper().replace(" ", "").translate(_PT_PARA_EN)
    if card in _PONTOS:
        return _PONTOS.index(card) * 22.5, ref
    raise ValueError(f"azimute não reconhecido: {texto!r} (ex.: '36° a partir do norte', 'NE', 'N36E')")


def magnetic_declination(lat, lon, when, alt_m=0.0):
    """Declinação magnética (graus, leste positivo) pelo WMM2025 (NOAA/BGS), via pygeomag.

    Validade do WMM2025: 2025,0-2030,0. Erro típico do modelo ~0,3-0,5°, menor que o da bússola
    (o campo local de prédios/carros pode desviar a bússola vários graus).
    """
    from datetime import datetime

    from pygeomag import GeoMag

    if isinstance(when, datetime):
        ini = datetime(when.year, 1, 1)
        ano = when.year + (when - ini).total_seconds() / (datetime(when.year + 1, 1, 1) - ini).total_seconds()
    else:
        ano = float(when)
    gm = GeoMag(coefficients_file="wmm/WMM_2025.COF")
    return float(gm.calculate(glat=lat, glon=lon, alt=alt_m / 1000.0, time=ano).d)


def axis_bearing_from_target(bearing_to_target, x_px, width_px, hfov_deg):
    """Azimute do EIXO da câmera sabendo o rumo até um alvo visto na coluna x_px (câmera pinhole).

    Alvo à direita do centro -> o eixo aponta à esquerda do alvo.
    """
    off = math.degrees(math.atan((x_px - width_px / 2) / (width_px / 2) * math.tan(math.radians(hfov_deg) / 2)))
    return (bearing_to_target - off) % 360.0


def camera_geometry(cam, ch, width_px, height_px, source_xy=None, when_local=None, fuso="America/Sao_Paulo",
                    rel_escala=0.0):
    """Resolve as entradas geográficas da config (seções `camera` e `chamine`).

    Devolve dict com: hfov_graus, dist_m (câmera->chaminé, horizontal), azimute_verdadeiro (eixo da
    câmera), declinacao, sigma_azimute_graus, mpp (m/px no plano da chaminé), rel_mpp, e `fontes`
    (de onde veio cada número) e `avisos`. Campos que não dá para obter ficam None.
    """
    from .wind import local_to_utc

    out = dict(hfov_graus=None, dist_m=None, azimute_verdadeiro=None, declinacao=None, sigma_azimute_graus=None,
               mpp=None, rel_mpp=None, fontes={}, avisos=[])
    F, A = out["fontes"], out["avisos"]
    # campo de visão
    if cam.get("hfov_graus"):
        out["hfov_graus"], F["hfov"] = float(cam["hfov_graus"]), "config"
    elif cam.get("focal_equiv_mm"):
        g = math.gcd(int(width_px), int(height_px))
        out["hfov_graus"] = hfov_from_equiv_focal(float(cam["focal_equiv_mm"]), (width_px / g, height_px / g))
        F["hfov"] = f"focal equivalente {cam['focal_equiv_mm']} mm, quadro {width_px}x{height_px} = sensor inteiro (hipótese)"
    # distância e incerteza de posição
    tem_gps = None not in (cam.get("lat"), cam.get("lon"), ch.get("lat"), ch.get("lon"))
    sig_pos = math.hypot(cam.get("incerteza_posicao_m") or 0.0, ch.get("incerteza_posicao_m") or 0.0)
    if ch.get("distancia_camera_m"):
        out["dist_m"], F["distancia"] = float(ch["distancia_camera_m"]), "config"
    elif tem_gps:
        out["dist_m"] = haversine_m(cam["lat"], cam["lon"], ch["lat"], ch["lon"])
        F["distancia"] = "haversine câmera->chaminé"
    # azimute do eixo da câmera
    az = cam.get("azimute_graus")
    decl_cfg = cam.get("declinacao_graus")
    if decl_cfg == "wmm":
        if cam.get("lat") is None or when_local is None:
            A.append("declinação 'wmm' exige camera.lat/lon e metadados.data_hora_local.")
        else:
            out["declinacao"] = magnetic_declination(cam["lat"], cam["lon"], local_to_utc(when_local, fuso))
            F["declinacao"] = "WMM2025 (pygeomag)"
    elif decl_cfg is not None:
        out["declinacao"], F["declinacao"] = float(decl_cfg), "config"
    if az == "rumo_chamine":
        if not tem_gps or out["hfov_graus"] is None or source_xy is None:
            A.append("azimute 'rumo_chamine' exige coordenadas da câmera e da chaminé, hfov (ou focal) e o topo da chaminé no quadro.")
        else:
            b = initial_bearing(cam["lat"], cam["lon"], ch["lat"], ch["lon"])
            out["azimute_verdadeiro"] = axis_bearing_from_target(b, source_xy[0], width_px, out["hfov_graus"])
            out["rumo_chamine"] = b
            out["sigma_azimute_graus"] = math.degrees(math.atan2(sig_pos, out["dist_m"])) if sig_pos else 1.0
            F["azimute"] = f"rumo câmera->chaminé {b:.1f}° corrigido pela coluna da chaminé no quadro (norte verdadeiro)"
    elif az is not None:
        graus, ref = parse_azimuth(az)
        ref = ref or cam.get("azimute_referencia", "magnetico")
        sig = float(cam.get("sigma_azimute_graus") or 0.0)
        if ref == "magnetico":
            if out["declinacao"] is None:
                A.append("declinação magnética não informada: azimute tratado como verdadeiro (erro de ~20° no Sul/Sudeste).")
            out["azimute_verdadeiro"] = float(to_true_bearing(graus, out["declinacao"] or 0.0))
            sig = math.hypot(sig, float(cam.get("sigma_declinacao_graus") or 0.0))
        else:
            out["azimute_verdadeiro"] = graus
        out["sigma_azimute_graus"] = sig
        F["azimute"] = f"config ({az!r}, {ref})"
    # escala no plano da chaminé
    if ch.get("altura_m") and ch.get("altura_px"):
        out["mpp"], F["escala"] = mpp_from_reference(ch["altura_m"], ch["altura_px"]), "altura da chaminé"
        out["rel_mpp"] = rel_escala
    elif out["dist_m"] and out["hfov_graus"]:
        out["mpp"] = mpp_from_fov(out["dist_m"], out["hfov_graus"], width_px)
        rel_d = sig_pos / out["dist_m"] if sig_pos else 0.0
        out["rel_mpp"] = math.hypot(rel_escala, rel_d)
        F["escala"] = f"distância x campo de visão (incerteza: {rel_escala:.0%} campo de visão/recorte, {rel_d:.0%} distância)"
    # incerteza das posições por Monte Carlo (a linearização falha quando o erro é da ordem da distância)
    if tem_gps and sig_pos and not ch.get("distancia_camera_m"):
        mc = position_monte_carlo(cam, ch, width_px, out["hfov_graus"], None if source_xy is None else source_xy[0], rel_escala)
        out["monte_carlo"] = mc
        if cam.get("azimute_graus") == "rumo_chamine" and "eixo_camera" in mc:
            out["sigma_azimute_graus"] = mc["eixo_camera"]["sigma"]
            F["sigma_azimute"] = "Monte Carlo das posições (câmera e chaminé)"
        if F.get("escala", "").startswith("distância") and "mpp" in mc:
            out["rel_mpp"] = mc["mpp"]["sigma_rel"]
            out["mpp_ic95"] = mc["mpp"]["ic95"]
            F["escala"] = (f"distância x campo de visão; incerteza por Monte Carlo das posições + {rel_escala:.0%} de campo de "
                           f"visão/recorte: σ(log) = {mc['mpp']['sigma_rel']:.0%}, IC95 {mc['mpp']['ic95'][0]:.3f}-{mc['mpp']['ic95'][1]:.3f} m/px")
        if mc["distancia_m"]["sigma_rel"] > 0.25:
            A.append(f"posições incertas para a distância ({out['dist_m']:.0f} m): azimute ±{mc['rumo']['sigma']:.0f}° e escala "
                     f"±{mc['distancia_m']['sigma_rel']:.0%} só pela posição; medidas em metros são ordem de grandeza.")
    if out["dist_m"] and out["hfov_graus"] and out["azimute_verdadeiro"] is not None and tem_gps:
        if abs(float(wrap180(out.get("rumo_chamine", initial_bearing(cam["lat"], cam["lon"], ch["lat"], ch["lon"]))
                               - out["azimute_verdadeiro"]))) > out["hfov_graus"] / 2:
            A.append("o rumo câmera->chaminé está fora do campo de visão: revisar azimute, declinação ou coordenadas.")
    return out


def position_monte_carlo(cam, ch, width_px, hfov_deg, source_x=None, rel_escala=0.0, n=20000, seed=0):
    """Propaga a incerteza das POSIÇÕES (câmera e chaminé) por Monte Carlo para rumo, eixo da câmera,
    distância e escala m/px (necessário quando a incerteza é da ordem da distância e a linearização falha).

    "±r m" é lido como raio de 1σ (erro radial RMS = r): desvio r/√2 em cada eixo (norte e leste), a leitura
    usual de uma posição marcada no mapa. A escala ainda leva um fator multiplicativo do campo de visão/recorte,
    lognormal com desvio relativo `rel_escala`. Devolve dict com mediana, desvio (circular para ângulos)
    e intervalo de 95% de cada grandeza, e a fração de sorteios com distância < 10 m.
    """
    rng = np.random.default_rng(seed)
    k_lat = 111_195.0
    k_lon = k_lat * math.cos(math.radians(cam["lat"]))
    sc = float(cam.get("incerteza_posicao_m") or 0.0) / math.sqrt(2)
    ss = float(ch.get("incerteza_posicao_m") or 0.0) / math.sqrt(2)
    # deslocamento chaminé - câmera em metros (leste, norte), mais o ruído das duas posições
    e0, n0 = (ch["lon"] - cam["lon"]) * k_lon, (ch["lat"] - cam["lat"]) * k_lat
    e = e0 + rng.normal(0, sc, n) + rng.normal(0, ss, n)    # ruído da câmera e da chaminé (independentes)
    nn = n0 + rng.normal(0, sc, n) + rng.normal(0, ss, n)
    d = np.hypot(e, nn)
    rumo = np.degrees(np.arctan2(e, nn)) % 360
    out = dict(n=n, frac_dist_menor_10m=float((d < 10).mean()))

    def circ(a):
        r = np.radians(a)
        m = math.degrees(math.atan2(np.sin(r).mean(), np.cos(r).mean())) % 360
        dev = (a - m + 180) % 360 - 180
        return dict(mediana=float((m + np.median(dev)) % 360), sigma=float(np.std(dev)),
                    ic95=(float((m + np.percentile(dev, 2.5)) % 360), float((m + np.percentile(dev, 97.5)) % 360)))

    def lin(x):  # sigma_rel = desvio do log (≈ desvio relativo quando pequeno; soma em quadratura em produtos)
        x = x[x > 0]
        return dict(mediana=float(np.median(x)), sigma_rel=float(np.std(np.log(x))),
                    ic95=(float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))))

    out["rumo"] = circ(rumo)
    out["distancia_m"] = lin(d)
    if hfov_deg:
        if source_x is not None:
            off = math.degrees(math.atan((source_x - width_px / 2) / (width_px / 2) * math.tan(math.radians(hfov_deg) / 2)))
            out["eixo_camera"] = circ((rumo - off) % 360)
        fator = np.exp(rng.normal(0, rel_escala, n)) if rel_escala else 1.0
        out["mpp"] = lin(2 * d * math.tan(math.radians(hfov_deg) / 2) / width_px * fator)
    return out
