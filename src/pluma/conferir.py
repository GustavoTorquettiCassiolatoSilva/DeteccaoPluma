"""Conferência de TODAS as entradas antes de rodar (item 5 do pedido de 24/11/2026): `pluma.rodar` chama `entradas`
antes de qualquer etapa pesada e mostra UMA mensagem com tudo o que falta ou está inconsistente, em vez de quebrar no
meio. ERRO = não dá para rodar com isso (para e lista tudo); AVISO = roda, mas o resultado afetado fica marcado.

O que é conferido: a config inteira (chaves, opções, formatos), o vídeo (abre, tem quadros e fps), coordenadas
(lat/lon trocadas ou com o sinal errado, pelo fuso; câmera e chaminé longe demais), fuso e data/hora (formato, futuro,
período do ERA5), rumo magnético × verdadeiro (a chaminé cai no campo de visão com a referência dada ou só com a
outra?), pixels do topo/base dentro do quadro, campo de visão e focal plausíveis, trechos dentro da duração, chaves e
pesos presentes (sem nunca mostrar as chaves) e os metadados declarados × o vídeo real (resolução, orientação, fps).
`tamanhos` (depois do topo e da base estimados): tamanhos que as entradas implicam (altura e diâmetro da chaminé) e
se são plausíveis. Tudo o que pode ser estimado (trechos, fps, topo, base, SR, declinação) NÃO é erro: é estimado.
"""
from __future__ import annotations

import math
import os
import re
from datetime import datetime, timedelta
from pathlib import Path

from . import config as cfgmod, paths

BRASIL = ((-34.0, 6.0), (-75.0, -28.0))
FUSOS_BRASIL = {"Sao_Paulo", "Manaus", "Belem", "Fortaleza", "Recife", "Bahia", "Cuiaba", "Campo_Grande", "Porto_Velho",
                "Boa_Vista", "Rio_Branco", "Noronha", "Araguaina", "Maceio", "Santarem", "Eirunepe"}
REGIOES = {"America": ((-56.0, 72.0), (-170.0, -25.0)), "Europe": ((34.0, 72.0), (-32.0, 45.0)),
           "Africa": ((-36.0, 38.0), (-26.0, 56.0)), "Asia": ((-11.0, 78.0), (25.0, 180.0)),
           "Australia": ((-45.0, -9.0), (110.0, 155.0))}
ERA5_ATRASO_DIAS = 6          # o ERA5 sai com ~5 dias de atraso (ERA5T)
DIST_MAX_M, DIST_MIN_M = 50_000.0, 5.0
HFOV_PLAUSIVEL = (15.0, 130.0)
FOCAL_PLAUSIVEL = (10.0, 300.0)
ALTURA_CHAMINE_PLAUSIVEL = (5.0, 350.0)
DIAMETRO_PLAUSIVEL = (0.3, 30.0)


def _regiao(fuso):
    if not fuso or "/" not in fuso:
        return None
    cont, cidade = fuso.split("/", 1)
    if cont == "America" and cidade in FUSOS_BRASIL:
        return BRASIL, "Brasil"
    return (REGIOES[cont], cont) if cont in REGIOES else None


def _dentro(lat, lon, reg):
    (a, b), (c, d) = reg
    return a <= lat <= b and c <= lon <= d


def coordenadas(lado, lat, lon, fuso):
    """Erros de lat/lon pelo fuso: trocadas, sinal trocado ou fora da região."""
    if lat is None or lon is None:
        return []
    r = _regiao(fuso)
    if r is None:
        return []
    reg, nome = r
    if _dentro(lat, lon, reg):
        return []
    if _dentro(lon, lat, reg):
        return [f"{lado}: lat {lat} e lon {lon} parecem TROCADAS (com o fuso {fuso}, o ponto deveria estar em {nome}; "
                f"invertendo dá lat {lon}, lon {lat})."]
    for la, lo in ((-lat, lon), (lat, -lon), (-lat, -lon)):
        if _dentro(la, lo, reg):
            return [f"{lado}: SINAL trocado em lat/lon ({lat}, {lon}); com o fuso {fuso} seria ({la}, {lo})"
                    + (" — no Brasil lat e lon são negativas" if nome == "Brasil" else "") + "."]
    return [f"{lado}: ({lat}, {lon}) fica fora de {nome}, mas o fuso é {fuso}: confira as coordenadas ou metadados.fuso."]


def _metadados_video(meta_txt):
    """(largura, altura, orientação, fps) declarados em texto livre ('480x848, 30 fps', 'vertical')."""
    t = " ".join(str(x) for x in meta_txt if x)
    r = re.search(r"(\d{3,5})\s*[x×]\s*(\d{3,5})", t)
    fr = re.search(r"(\d+)\s*/\s*(\d+)\s*fps", t, re.I)                  # fração (ex.: 359/12 fps)
    f = None if fr else re.search(r"(\d+(?:[.,]\d+)?)\s*fps", t, re.I)
    o = "vertical" if re.search(r"\bvertical\b|retrato", t, re.I) else ("horizontal" if re.search(r"\bhorizontal\b|paisagem", t, re.I) else None)
    fps = int(fr.group(1)) / int(fr.group(2)) if fr else (float(f.group(1).replace(",", ".")) if f else None)
    return ((int(r.group(1)), int(r.group(2))) if r else None, o, fps)


def video(caminho):
    """(meta ou None, erros)."""
    import cv2

    p = Path(caminho)
    if not p.is_file():
        return None, [f"vídeo não encontrado: {p} (video.arquivo é relativo à raiz do projeto)."]
    cap = cv2.VideoCapture(str(p))
    try:
        if not cap.isOpened():
            return None, [f"vídeo ilegível: {p.name} (o OpenCV não abre; converta para MP4 H.264, ex.: ffmpeg -i entrada -c:v libx264 saida.mp4)."]
        ok, _ = cap.read()
        fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if not ok:
        return None, [f"vídeo ilegível: {p.name} (abre, mas o 1º quadro não decodifica; converta para MP4 H.264)."]
    if not fps or fps <= 0 or fps > 1000 or n <= 1:
        return None, [f"vídeo sem fps/quadros válidos ({fps} fps, {n} quadros): {p.name}; converta para MP4 H.264."]
    return dict(width=W, height=H, fps=float(fps), n_frames=n, duration_s=n / fps), []


def _hfov(cam, W, H):
    from .geometry import hfov_from_equiv_focal

    if cam.get("hfov_graus"):
        return float(cam["hfov_graus"])
    if cam.get("focal_equiv_mm") and W and H:
        g = math.gcd(int(W), int(H))
        return hfov_from_equiv_focal(float(cam["focal_equiv_mm"]), (W / g, H / g))
    return None


def rumo(cfg, W, H):
    """Rumo magnético × verdadeiro: com coordenadas da câmera e da chaminé, o topo no quadro e o campo de visão, o eixo
    dado precisa pôr a chaminé dentro do campo de visão. Devolve (erros, avisos)."""
    from .geometry import axis_bearing_from_target, initial_bearing, magnetic_declination, parse_azimuth, wrap180

    cam, ch = cfg["camera"], cfg["chamine"]
    az = cam.get("azimute_graus")
    erros, avisos = [], []
    if az is None:
        avisos.append("camera.azimute_graus não informado: sem azimute da fumaça em graus (c) nem seta no mapa; (a) e (b) saem.")
        return erros, avisos
    if az == "rumo_chamine":
        if None in (cam.get("lat"), cam.get("lon"), ch.get("lat"), ch.get("lon")):
            erros.append("camera.azimute_graus = rumo_chamine exige camera.lat/lon E chamine.lat/lon.")
        return erros, avisos
    graus, ref = parse_azimuth(az)
    ref = ref or cam.get("azimute_referencia") or "magnetico"
    dec = cam.get("declinacao_graus")
    if ref == "magnetico" and dec is None and cam.get("lat") is None:
        avisos.append("rumo MAGNÉTICO sem declinação e sem lat/lon da câmera: não dá para converter para norte verdadeiro "
                      "(erro de ~20° no Sul/Sudeste). Informe camera.lat/lon (declinação pelo WMM) ou camera.declinacao_graus.")
    topo = ch.get("topo_xy_px")
    hf = _hfov(cam, W, H)
    if None in (cam.get("lat"), cam.get("lon"), ch.get("lat"), ch.get("lon")) or topo is None or not hf or not W:
        return erros, avisos
    if dec == "wmm" or dec is None:
        quando = cfg["metadados"]["data_hora_local"] or datetime.now()
        dec = magnetic_declination(float(cam["lat"]), float(cam["lon"]), quando)
    eixo_coord = axis_bearing_from_target(initial_bearing(cam["lat"], cam["lon"], ch["lat"], ch["lon"]), topo[0], W, hf)
    eixo_mag, eixo_ver = (graus + float(dec)) % 360, graus
    d_dado = abs(float(wrap180((eixo_mag if ref == "magnetico" else eixo_ver) - eixo_coord)))
    d_outro = abs(float(wrap180((eixo_ver if ref == "magnetico" else eixo_mag) - eixo_coord)))
    folga = hf / 2
    if d_dado > folga and d_outro <= folga:
        outro = "verdadeiro" if ref == "magnetico" else "magnético"
        avisos.append(f"INCONSISTÊNCIA de rumo: com o rumo {graus:.0f}° lido como {ref} a chaminé fica FORA do campo de visão "
                      f"({d_dado:.0f}° do eixo esperado pelas coordenadas, campo ±{folga:.0f}°); lido como {outro} fica dentro "
                      f"({d_outro:.0f}°). Provável referência trocada: confira camera.azimute_referencia.")
    elif d_dado > folga:
        avisos.append(f"INCONSISTÊNCIA de rumo: o eixo {graus:.0f}° ({ref}) põe a chaminé {d_dado:.0f}° fora do esperado pelas "
                      f"coordenadas (campo ±{folga:.0f}°): revisar rumo, coordenadas ou topo_xy_px.")
    elif d_dado > 10:
        avisos.append(f"rumo {graus:.0f}° ({ref}) e coordenadas discordam em {d_dado:.0f}° (dentro do campo de visão): "
                      "considere azimute_graus: rumo_chamine.")
    return erros, avisos


def entradas(caminho, root=None):
    """Confere tudo antes de rodar. Devolve dict(erros, avisos, cfg, video) — a mensagem única é `mensagem(r)`."""
    root = Path(root) if root else paths.project_root()
    paths.load_dotenv(root)
    cfg, erros = cfgmod.conferir(caminho, root)
    avisos = []
    r = dict(erros=erros, avisos=avisos, cfg=cfg, video=None, config=str(caminho))
    if cfg is None:
        return r
    m, cam, ch = cfg["metadados"], cfg["camera"], cfg["chamine"]
    demo = cfg["modo"] == "demo"
    # vídeo
    meta = None
    if not demo and cfg["video"]["arquivo"]:
        meta, e = video(cfg["video"]["arquivo"])
        erros += e
        r["video"] = meta
    W, H = (meta["width"], meta["height"]) if meta else (None, None)
    # fuso e data/hora
    try:
        from zoneinfo import ZoneInfo

        ZoneInfo(m["fuso"])
    except Exception:
        erros.append(f"metadados.fuso = {m['fuso']!r} não é um fuso válido (ex.: America/Sao_Paulo, Europe/Berlin).")
    dh = m["data_hora_local"]
    if dh is not None:
        if dh > datetime.now() + timedelta(days=1):
            erros.append(f"metadados.data_hora_local {dh} está no FUTURO: confira o ano/mês (formato AAAA-MM-DD HH:MM:SS, horário local).")
        elif dh.year < 1940:
            erros.append(f"metadados.data_hora_local {dh}: antes de 1940, fora do ERA5.")
        elif cfg["vento"]["fonte"] == "era5" and dh > datetime.now() - timedelta(days=ERA5_ATRASO_DIAS):
            avisos.append(f"data {dh:%Y-%m-%d} tem menos de {ERA5_ATRASO_DIAS} dias: o ERA5 pode ainda não estar publicado (vento pode faltar).")
    elif not demo and cfg["vento"]["fonte"] == "era5":
        avisos.append("sem metadados.data_hora_local: vento ERA5, horas vizinhas e verificação da direção com o vento NÃO serão calculados.")
    if not demo and cfg["vento"]["fonte"] == "manual" and cfg["vento"]["u_m_s"] is None:
        avisos.append("vento manual sem u_m_s/v_m_s: sem vento (verificação da direção com o vento não calculada).")
    # coordenadas
    for lado, d in (("camera", cam), ("chamine", ch)):
        erros += coordenadas(lado, d.get("lat"), d.get("lon"), m["fuso"])
    if None not in (cam["lat"], cam["lon"], ch["lat"], ch["lon"]):
        from .geometry import haversine_m

        dist = haversine_m(cam["lat"], cam["lon"], ch["lat"], ch["lon"])
        if dist > DIST_MAX_M:
            erros.append(f"câmera e chaminé a {dist / 1000:.0f} km uma da outra (> {DIST_MAX_M / 1000:.0f} km): coordenadas erradas ou trocadas.")
        elif dist < DIST_MIN_M:
            avisos.append(f"câmera e chaminé a só {dist:.1f} m: confira as coordenadas (escala e direção ficam muito incertas).")
    elif not demo and cam["lat"] is None:
        avisos.append("sem camera.lat/lon: sem mapa e sem ERA5.")
    # campo de visão e focal
    if cam["hfov_graus"] is not None and not HFOV_PLAUSIVEL[0] <= float(cam["hfov_graus"]) <= HFOV_PLAUSIVEL[1]:
        avisos.append(f"camera.hfov_graus = {cam['hfov_graus']} fora do plausível ({HFOV_PLAUSIVEL[0]:.0f}–{HFOV_PLAUSIVEL[1]:.0f}°).")
    if cam["focal_equiv_mm"] is not None and not FOCAL_PLAUSIVEL[0] <= float(cam["focal_equiv_mm"]) <= FOCAL_PLAUSIVEL[1]:
        avisos.append(f"camera.focal_equiv_mm = {cam['focal_equiv_mm']} fora do plausível ({FOCAL_PLAUSIVEL[0]:.0f}–{FOCAL_PLAUSIVEL[1]:.0f} mm, equivalente 35 mm).")
    if not demo and cam["hfov_graus"] is None and cam["focal_equiv_mm"] is None:
        avisos.append("sem camera.hfov_graus nem focal_equiv_mm: campo de visão suposto 65° ± 15° na direção; sem escala em metros pela distância.")
    # pixels dentro do quadro
    if W:
        for c in cfg["chamines"]:
            for k in ("topo_xy_px", "base_xy_px"):
                xy = c.get(k)
                if xy is not None and not (0 <= float(xy[0]) < W and 0 <= float(xy[1]) < H):
                    erros.append(f"chaminé {c['id']}: {k} = {list(xy)} fora do quadro ({W}x{H}).")
            if c.get("topo_xy_px") and c.get("base_xy_px") and float(c["base_xy_px"][1]) <= float(c["topo_xy_px"][1]):
                erros.append(f"chaminé {c['id']}: base_xy_px está ACIMA do topo no quadro (y da base deve ser maior que o do topo).")
    # trechos dentro da duração
    tr = cfg["video"]["trechos"]
    if meta and isinstance(tr, list):
        for t in tr:
            if isinstance(t, dict) and isinstance(t.get("t0_s"), (int, float)) and t["t0_s"] >= meta["duration_s"]:
                erros.append(f"trecho {t}: começa depois do fim do vídeo ({meta['duration_s']:.1f} s).")
            elif isinstance(t, dict) and isinstance(t.get("t1_s"), (int, float)) and t["t1_s"] > meta["duration_s"] + 0.5:
                avisos.append(f"trecho {t}: termina depois do fim do vídeo ({meta['duration_s']:.1f} s); será cortado no fim.")
    # rumo magnético × verdadeiro
    try:
        e, a = rumo(cfg, W, H)
        erros += e
        avisos += a
    except Exception as ex:      # conferência não pode derrubar a execução
        avisos.append(f"conferência do rumo não feita ({type(ex).__name__}: {ex}).")
    # metadados declarados × vídeo real
    if meta:
        decl, ori, fps = _metadados_video([m.get("resolucao_fps"), m.get("camera")])
        real_ori = "vertical" if meta["height"] > meta["width"] else "horizontal"
        prob = []
        if decl and sorted(decl) != sorted((meta["width"], meta["height"])):
            prob.append(f"resolução declarada {decl[0]}x{decl[1]} × real {meta['width']}x{meta['height']}")
        if ori and ori != real_ori:
            prob.append(f"orientação declarada {ori} × real {real_ori}")
        if fps and abs(fps - meta["fps"]) > 0.05 * meta["fps"]:
            prob.append(f"fps declarado {fps:g} × real {meta['fps']:.2f}")
        if prob:
            avisos.append("INCONSISTÊNCIA entre os metadados e o vídeo (" + "; ".join(prob) + "): vídeo trocado ou metadados de outro "
                          "vídeo. Campo de visão (focal), topo/base no quadro e coordenadas podem não corresponder a ESTE vídeo.")
    # combinação com erro conhecido (não corrigido: detecção congelada, decisão do usuário de 24/11/2026)
    if cfg["deteccao"]["detector"] == "fundo" and cfg["superres"]["modo"] != "nunca" and not demo:
        avisos.append("detector 'fundo' com superres.modo != nunca: se a super-resolução for ligada, o fundo (resolução original) "
                      "e o quadro ampliado não batem e o notebook para (erro conhecido, não corrigido). Use superres.modo: nunca.")
    # chaves e pesos (nunca mostrar as chaves)
    if not demo and cfg["deteccao"]["detector"] == "roboflow" and not os.environ.get("ROBOFLOW_API_KEY"):
        avisos.append("ROBOFLOW_API_KEY não definida (.env ou variável): sem detector; as sementes vêm dos cliques ou da opacidade.")
    if (not demo and cfg["vento"]["fonte"] == "era5" and dh is not None and not cfg["vento"]["era5_arquivo"]):
        from .era5 import load_key

        try:
            load_key(root)
        except Exception as ex:
            avisos.append(f"chave do Copernicus CDS indisponível ({type(ex).__name__}): o ERA5 não será baixado (config/chaves.py).")
    if cfg["segmentacao"]["segmentador"] == "sam2":
        w = Path(cfg["segmentacao"]["pesos_sam"])
        w = w if w.is_absolute() else root / "modelos" / w
        if not w.is_file():
            avisos.append(f"pesos do SAM 2 ausentes ({w.name} em modelos/): serão baixados na 1ª vez (precisa de internet).")
    return r


def tamanhos(cfg, W, H, quadro=None):
    """Tamanhos que as entradas implicam (com o topo e a base já estimados) e se são plausíveis.
    Devolve (linhas [dict(grandeza, valor, faixa, ok)], avisos)."""
    from .geometry import haversine_m

    cam, ch = cfg["camera"], cfg["chamine"]
    hf = _hfov(cam, W, H)
    D = ch.get("distancia_camera_m")
    if not D and None not in (cam["lat"], cam["lon"], ch["lat"], ch["lon"]):
        D = haversine_m(cam["lat"], cam["lon"], ch["lat"], ch["lon"])
    topo, base = ch.get("topo_xy_px"), ch.get("base_xy_px")
    linhas, avisos = [], []
    if not hf or not D or topo is None:
        return linhas, avisos
    f = (W / 2) / math.tan(math.radians(hf) / 2)
    linhas.append(dict(grandeza="distância câmera-chaminé (m)", valor=round(D, 1), faixa=f"{DIST_MIN_M:.0f}–{DIST_MAX_M:.0f}", ok=True))
    if base is not None:
        h = D * (math.tan(math.atan((H / 2 - topo[1]) / f)) - math.tan(math.atan((H / 2 - base[1]) / f)))
        fonte = "topo e base no quadro"
    else:
        inc = math.radians(cam.get("inclinacao_graus") or 0.0)
        h = D * math.tan(math.atan((H / 2 - topo[1]) / f) + inc) + float(cam.get("altura_solo_m") or 1.5)
        fonte = f"elevação do topo com inclinação {math.degrees(inc):.0f}° (hipótese)"
    ok = ALTURA_CHAMINE_PLAUSIVEL[0] <= h <= ALTURA_CHAMINE_PLAUSIVEL[1]
    linhas.append(dict(grandeza=f"altura implícita da chaminé (m; {fonte})", valor=round(h, 1),
                       faixa=f"{ALTURA_CHAMINE_PLAUSIVEL[0]:.0f}–{ALTURA_CHAMINE_PLAUSIVEL[1]:.0f}", ok=ok))
    if not ok:
        avisos.append(f"INCONSISTÊNCIA de tamanho: com distância {D:.0f} m e campo de visão {hf:.0f}°, a chaminé teria {h:.0f} m "
                      f"(plausível {ALTURA_CHAMINE_PLAUSIVEL[0]:.0f}–{ALTURA_CHAMINE_PLAUSIVEL[1]:.0f} m): distância, campo de visão ou "
                      "topo/base não correspondem a este vídeo.")
    if quadro is not None:
        lpx = largura_chamine_px(quadro, topo)
        if lpx:
            d = lpx * D / f
            ok = DIAMETRO_PLAUSIVEL[0] <= d <= DIAMETRO_PLAUSIVEL[1]
            linhas.append(dict(grandeza=f"diâmetro implícito do topo (m; {lpx:.0f} px no quadro)", valor=round(d, 2),
                               faixa=f"{DIAMETRO_PLAUSIVEL[0]}–{DIAMETRO_PLAUSIVEL[1]:.0f}", ok=ok))
            if not ok:
                avisos.append(f"INCONSISTÊNCIA de tamanho: a chaminé tem {lpx:.0f} px de largura no quadro; a {D:.0f} m isso dá "
                              f"{d:.1f} m de diâmetro (plausível {DIAMETRO_PLAUSIVEL[0]}–{DIAMETRO_PLAUSIVEL[1]:.0f} m): tamanho aparente "
                              "incompatível com a distância (coordenadas/campo de visão de outro vídeo?).")
    return linhas, avisos


def largura_chamine_px(quadro, topo, folga_frac=0.04):
    """Largura (px) da chaminé logo abaixo do topo: distância entre as duas bordas verticais mais fortes, uma de cada lado
    da coluna do topo, mediana de várias linhas. None se não achar as duas bordas."""
    import cv2
    import numpy as np

    H, W = quadro.shape[:2]
    x0, y0 = int(round(topo[0])), int(round(topo[1]))
    g = cv2.GaussianBlur(cv2.cvtColor(quadro, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.0)
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
    fo = max(6, int(folga_frac * max(W, H)))
    larg = []
    for y in range(min(H - 1, y0 + max(2, int(0.01 * H))), min(H, y0 + max(6, int(0.04 * H)))):
        e = gx[y, max(0, x0 - fo):x0]
        d = gx[y, x0 + 1:min(W, x0 + fo + 1)]
        if e.size and d.size and e.max() > 15 and d.max() > 15:
            larg.append((x0 + 1 + int(np.argmax(d))) - (max(0, x0 - fo) + int(np.argmax(e))))
    return float(np.median(larg)) if len(larg) >= 3 else None


def mensagem(r):
    """Mensagem ÚNICA com tudo o que falta ou está inconsistente."""
    L = [f"Conferência das entradas ({r.get('config')}): {len(r['erros'])} erro(s), {len(r['avisos'])} aviso(s)."]
    if r["erros"]:
        L.append("ERROS (corrigir antes de rodar):")
        L += [f"  - {e}" for e in r["erros"]]
    if r["avisos"]:
        L.append("AVISOS (roda; o que depende disso fica marcado no relatório):")
        L += [f"  - {a}" for a in r["avisos"]]
    if not r["erros"] and not r["avisos"]:
        L.append("Tudo certo.")
    return "\n".join(L)
