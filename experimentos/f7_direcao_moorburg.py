"""F7: rumo da câmera por ressecção (marco: torre 50Hertz nº 490, OSM) e direção da pluma em graus em Moorburg,
com sensibilidade à distância da chaminé (NÃO medida: 230, 330 e 1000 m) e altura 137 m (hipótese da tarefa).
Uso: .venv/bin/python experimentos/f7_direcao_moorburg.py <deteccoes.csv da linha de base de Moorburg>"""
import sys
import pandas as pd
from pluma import config, direcao as dr, video as vid

c = config.carregar("config/teste_moorburg.yaml")
r = dr.ressecao_rumo(c["camera"]["lat"], c["camera"]["lon"], [(53.49028, 9.94755, 1132.0)], 1920, 63.0, sigma_px=8, sigma_hfov_graus=8,
                     sigma_pos_m=50 / 2 ** 0.5)   # ±50 m radial (Commons) -> ~35 m por eixo
print(f"ressecção (1 marco, HFOV 63 ± 8°, pixel ± 8, câmera ± 50 m): eixo = {r['azimute']:.1f}° ± {r['sigma']:.1f}° (config: {c['camera']['azimute_graus']})")
d = pd.read_csv(sys.argv[1]).query("pluma == 'C1'").set_index("frame")
linhas = []
for q in (300, 1350, 2400):
    m = vid.load_mask_file(d.arquivo[q])
    for dist in (230.0, 330.0, 1000.0):
        a = dr.azimute_pluma(m, (float(d.fonte_x[q]), float(d.fonte_y[q])), dist, 137.0, r["azimute"], 63.0,
                             sigma_az=r["sigma"], sigma_hfov=8, sigma_altura_rel=0.3, sigma_pitch_graus=2)
        linhas.append(dict(quadro=q, dist_fonte_m=dist, azimute=round(a["azimute"], 1), sigma=round(a["sigma"], 1), motivo=a["motivo"]))
T = pd.DataFrame(linhas)
print(T.to_string(index=False))
print("pluma vai para (média por distância):", T.groupby("dist_fonte_m").azimute.mean().round(0).to_dict())
