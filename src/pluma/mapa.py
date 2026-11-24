"""Mapa HTML estático (E7, extra da noite): câmera, cone de visão, fonte, anéis de distância, vento e direção observada.

Arquivo .html único (abre no navegador; sem servidor). Fundo de satélite gratuito da Esri (World Imagery; atribuição no
mapa), não Google. Tudo o que é modelo vem rotulado "estimativa de modelo": o setor a favor do vento é uma área de
INFLUÊNCIA RELATIVA (para onde o vento leva a pluma), não um mapa de concentração; em calmaria (< 0,5 m/s) um círculo
em volta da fonte (dispersão sem direção preferencial).
"""
from __future__ import annotations

import math

import numpy as np

ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
ESRI_ATTR = "Tiles &copy; Esri &mdash; Esri, Maxar, Earthstar Geographics, GIS User Community"


def destino(lat, lon, rumo_graus, dist_m):
    """Ponto a dist_m no rumo dado (aproximação plana local, boa para poucos km)."""
    r = math.radians(rumo_graus)
    return (lat + dist_m * math.cos(r) / 111195.0, lon + dist_m * math.sin(r) / (111195.0 * math.cos(math.radians(lat))))


def _seta(m, folium, ini, rumo, dist, cor, texto):
    fim = destino(*ini, rumo, dist)
    folium.PolyLine([ini, fim], color=cor, weight=5, opacity=0.9, tooltip=texto).add_to(m)
    for lado in (-150, 150):
        folium.PolyLine([fim, destino(*fim, rumo + lado, dist * 0.18)], color=cor, weight=5, opacity=0.9).add_to(m)


def gerar(caminho, cam_lat, cam_lon, azimute=None, hfov=None, fonte=None, fonte_incerta=False, vento_para=None,
          vento_u=None, sigma_dir=None, obs_azimute=None, obs_sigma=None, vizinhos=None, titulo="", alcance_m=None,
          obs_alcance_m=None, obs_texto=None, faixa_fonte=None, nota=None, origem_seta=None):
    """Grava o mapa em `caminho`. fonte = (lat, lon) da chaminé (None: só câmera e cone). vizinhos: lista de
    (lat, lon, para_graus, U) do ERA5 nas células vizinhas. obs_*: direção da fumaça pelo vídeo (azimute verdadeiro, σ,
    alcance em m: seta a partir da chaminé com o comprimento do alcance observado e um leque de ±σ; sem alcance, seta de
    300 m marcada como ilustrativa). faixa_fonte: [(lat, lon), ...] posições possíveis da chaminé (posição não medida).
    nota: texto extra na legenda (ex.: direção inconclusiva e o motivo). Devolve o caminho."""
    import folium

    centro = fonte or (cam_lat, cam_lon)
    m = folium.Map(location=centro, zoom_start=16, tiles=None, control_scale=True)
    folium.TileLayer(ESRI, attr=ESRI_ATTR, name="Satélite (Esri)").add_to(m)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)
    d_fonte = None
    if fonte:
        d_fonte = 111195.0 * math.hypot(fonte[0] - cam_lat, (fonte[1] - cam_lon) * math.cos(math.radians(cam_lat)))
    alc = alcance_m or max(300.0, 1.6 * (d_fonte or 250.0))
    folium.Marker((cam_lat, cam_lon), tooltip="câmera", icon=folium.Icon(color="blue", icon="camera", prefix="fa")).add_to(m)
    if azimute is not None and hfov:
        cone = [(cam_lat, cam_lon)] + [destino(cam_lat, cam_lon, azimute + a, alc) for a in np.linspace(-hfov / 2, hfov / 2, 12)]
        folium.Polygon(cone, color="#4aa3ff", weight=1, fill=True, fill_opacity=0.12,
                       tooltip=f"cone de visão (eixo {azimute:.0f}°, HFOV {hfov:.0f}°)").add_to(m)
    if faixa_fonte and len(faixa_fonte) >= 2:
        folium.PolyLine(faixa_fonte, color="#ff5252", weight=3, dash_array="6 6", opacity=0.9,
                        tooltip="posições possíveis da chaminé (rumo do topo no quadro × faixa de distância)").add_to(m)
    if fonte:
        folium.Marker(fonte, tooltip="chaminé (fonte)" + (" — posição ESTIMADA" if fonte_incerta else ""),
                      icon=folium.Icon(color="red", icon="industry", prefix="fa")).add_to(m)
        for r in (100, 250, 500, 1000):
            folium.Circle(fonte, radius=r, color="white", weight=1, fill=False, dash_array="4 6", tooltip=f"{r} m da fonte").add_to(m)
        if vento_u is not None and np.isfinite(vento_u) and vento_para is not None and np.isfinite(vento_para):
            if vento_u < 0.5:
                folium.Circle(fonte, radius=300, color="#ffcc00", weight=2, fill=True, fill_opacity=0.15,
                              tooltip=f"CALMARIA ({vento_u:.2f} m/s): dispersão sem direção preferencial — estimativa de modelo").add_to(m)
            else:
                s = sigma_dir if sigma_dir is not None and np.isfinite(sigma_dir) else 20.0
                s = float(np.clip(s, 10, 90))
                setor = [fonte] + [destino(*fonte, vento_para + a, 1000) for a in np.linspace(-s, s, 16)]
                folium.Polygon(setor, color="#ff7f0e", weight=1, fill=True, fill_opacity=0.18,
                               tooltip=f"área de influência relativa a favor do vento (±{s:.0f}°, 1 km) — ESTIMATIVA DE MODELO, não concentração").add_to(m)
                _seta(m, folium, fonte, vento_para, min(600, 120 + 150 * vento_u), "#ff7f0e", f"vento ERA5: para {vento_para:.0f}°, {vento_u:.1f} m/s (dado)")
        if obs_azimute is not None and np.isfinite(obs_azimute):
            comp = float(obs_alcance_m) if obs_alcance_m else 300.0
            texto = obs_texto or (f"direção da fumaça pelo vídeo: {obs_azimute:.0f}°" + (f" ± {obs_sigma:.0f}°" if obs_sigma else ""))
            texto += (f"; alcance observado ~{comp:.0f} m" if obs_alcance_m else "; comprimento ILUSTRATIVO (sem escala)") + " (medido, com hipóteses)"
            if obs_sigma and np.isfinite(obs_sigma):
                sg = float(np.clip(obs_sigma, 2, 90))
                leque = [fonte] + [destino(*fonte, obs_azimute + a, comp) for a in np.linspace(-sg, sg, 16)]
                folium.Polygon(leque, color="#00e676", weight=1, fill=True, fill_opacity=0.18, tooltip=texto + f" — leque = ±{sg:.0f}° (1σ)").add_to(m)
            _seta(m, folium, fonte, obs_azimute, comp, "#00e676", texto)
    if not fonte and origem_seta and obs_azimute is not None and np.isfinite(obs_azimute):   # chaminé sem posição: só a direção
        _seta(m, folium, origem_seta, obs_azimute, 300.0, "#00e676",
              (obs_texto or f"direção da fumaça pelo vídeo: {obs_azimute:.0f}°") + " — desenhada a partir da CÂMERA (chaminé sem posição); comprimento ilustrativo")
    for la, lo, para, u in (vizinhos or []):
        if np.isfinite(para) and np.isfinite(u):
            _seta(m, folium, (la, lo), para, 120 + 100 * u, "#ffd54f", f"ERA5 célula ({la:.2f}, {lo:.2f}): para {para:.0f}°, {u:.1f} m/s")
    legenda = (f"<div style='position: fixed; bottom: 20px; left: 20px; z-index: 9999; background: white; padding: 8px; "
               f"font-size: 12px; border-radius: 4px; max-width: 320px'><b>{titulo}</b><br>azul = câmera e cone de visão; vermelho = "
               f"chaminé{' (posição estimada)' if fonte_incerta else ''}; anéis = 100/250/500/1000 m; laranja = vento ERA5 (dado) e setor "
               f"a favor do vento (<i>estimativa de modelo</i>); verde = direção da fumaça medida no vídeo (seta = alcance observado, leque = ±1σ); "
               f"vermelho tracejado = posições possíveis da chaminé; amarelo = vento nas células "
               f"vizinhas do ERA5 / calmaria.{('<br>' + nota) if nota else ''}</div>")
    m.get_root().html.add_child(folium.Element(legenda))
    folium.LayerControl().add_to(m)
    m.save(str(caminho))
    return caminho
