"""Teste C PONTA A PONTA (24/11/2026): vídeo sintético 3D com verdade conhecida -> `python -m pluma.rodar` (o comando
único, sem mudar a detecção: detector `fundo` + SAM 2 em vídeo + sementes) -> direção (a)–(c) comparada com a verdade.

Casos: pluma.synthetic.casos_direcao (os mesmos do pytest tests/test_direcao_3d.py): perpendicular esquerda/direita,
oblíquos ±45° afastando e aproximando, quase na linha de visada afastando e aproximando, deriva da câmera + ruído (a
máscara aqui é a do SAM 2, o ruído é o real do pipeline) e rumo MAGNÉTICO (declinação pelo WMM, automática).
Geometria dada na config como um usuário daria: câmera e chaminé por lat/lon (±5 m), rumo do eixo, HFOV, topo no
quadro, data/hora e vento manual (u, v); a base da chaminé fica null (estimada pelo comando).

Saídas (não versionadas): results/direcao_teste_c/<caso>.mp4, <caso>.yaml, exec_<caso>/ e resumo.csv/.md.
Uso: PYTHONPATH=src .venv/bin/python experimentos/direcao_teste_c.py [casos...]
     (DIRECAO_C_CASOS=visada: os 16 casos perto da linha de visada, pluma.synthetic.casos_visada)
     (DIRECAO_C_OUT=<nome> muda a pasta de saída em results/, para não sobrescrever uma rodada anterior)
"""
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from pluma import paths
from pluma.geometry import magnetic_declination
from pluma.mapa import destino
from pluma.synthetic import casos_direcao, casos_visada, grava_cena

root = paths.project_root()
OUT = root / "results" / os.environ.get("DIRECAO_C_OUT", "direcao_teste_c")
OUT.mkdir(parents=True, exist_ok=True)
CAM = (-23.55, -46.63)                          # câmera (São Paulo); o resto da geometria é relativa
QUANDO = datetime(2026, 11, 24, 8, 0)


def config_do_caso(nome, c, ex, video):
    lat_ch, lon_ch = destino(*CAM, c.rumo_chamine, c.dist)
    eixo = c.camera(0)[0]
    if ex.get("magnetico"):
        dec = magnetic_declination(*CAM, QUANDO)
        cam_az = dict(azimute_graus=round(float((eixo - dec) % 360), 2), azimute_referencia="magnetico", declinacao_graus=None)
    else:
        cam_az = dict(azimute_graus=round(eixo, 2), azimute_referencia="verdadeiro")
    b = np.radians(c.vento_para)
    x, y = c.topo_px(0.0)
    return dict(
        modo="video",
        video=dict(arquivo=str(video.relative_to(root)), fps_analise=2, trechos=None),
        metadados=dict(fonte="sintético 3D (teste C da direção, verdade conhecida)", local="cena sintética",
                       camera=f"sintética {c.W}x{c.H}, {c.fps:g} fps", resolucao_fps=f"{c.W}x{c.H}, {c.fps:g} fps",
                       data_hora_local=QUANDO.strftime("%Y-%m-%d %H:%M:%S"), fuso="America/Sao_Paulo"),
        camera=dict(lat=CAM[0], lon=CAM[1], incerteza_posicao_m=5, hfov_graus=c.hfov, sigma_azimute_graus=2.0, **cam_az),
        chamine=dict(lat=round(float(lat_ch), 7), lon=round(float(lon_ch), 7), incerteza_posicao_m=5, topo_xy_px=[round(float(x), 1), round(float(y), 1)]),
        vento=dict(fonte="manual", u_m_s=round(float(c.U * np.sin(b)), 3), v_m_s=round(float(c.U * np.cos(b)), 3), incerteza_rel=0.2),
        deteccao=dict(detector="fundo"),
        superres=dict(modo="nunca"),    # a cena já tem resolução suficiente; mantém as rodadas comparáveis
        analise=dict(referencia_dir=str((OUT / "sem_referencias").relative_to(root))),
        # vento constante: a pluma junto da chaminé está em todos os quadros e entra no fundo (mediana) do detector
        # 'fundo'; a semente sai pela opacidade, que cobre só 10–20% do disco logo acima do topo (padrão 30%)
        segmentacao=dict(sementes_dir=str((OUT / "sem_cliques").relative_to(root)), semente_cobertura_min=0.05,
                         sementes=["deteccao", "cliques", "opacidade"]),     # sem SAM 3 (reserva pesada; não é o que se testa)
    )


def avaliar(nome, c, ex, est):
    """Mesmos critérios do pytest: nunca confiante e errado. Devolve dict com o veredito de cada parte."""
    rel = ex["rel"]
    sen, cos = np.sin(np.radians(rel)), np.cos(np.radians(rel))
    az, cam, im = est.get("azimute") or {}, est.get("camera") or {}, est.get("imagem") or {}
    out = dict(caso=nome, verdade_para=round(c.vento_para, 1), psi_verdade=rel)
    if az.get("decidido"):
        err = (az["graus"] - c.vento_para + 180) % 360 - 180
        a0, a1 = az["ic95"]
        out.update(azimute=f"{az['graus']:.0f}° ± {az['sigma']:.0f}°, {az['cardeal']}", erro=round(err, 1),
                   c_ok=bool(abs(err) <= 2 * az["sigma"] and ((c.vento_para - a0) % 360) <= ((a1 - a0) % 360)))
    else:
        out.update(azimute="inconclusivo" + (f" ({' ou '.join(f'{a:.0f}°' for a in az['candidatos'])})" if az.get("candidatos") else ""),
                   erro=None, c_ok=None, motivo_c=az.get("motivo"))
    lado = (cam.get("lateral") or {}).get("lado")
    out["b_lado"] = lado
    out["b_lado_ok"] = (None if lado in (None, "inconclusivo") else
                        bool(abs(sen) <= 0.51) if lado == "na linha de visada" else bool((lado == "direita") == (sen > 0)))
    prof = (cam.get("profundidade") or {}).get("sentido") or ""
    out["b_prof"] = prof
    out["b_prof_ok"] = (None if prof in ("", "inconclusivo") else bool(cos > 0) if prof.startswith("afastando") else
                        bool(cos < 0) if prof.startswith("aproximando") else bool(abs(cos) < 0.5))
    bb = np.radians(c.vento_para)
    P = c.topo_mundo() + np.array([150 * np.sin(bb), 150 * np.cos(bb), min(c.subida_a * 150 ** (2 / 3), c.subida_max)])
    x, y, _ = c.projetar(P[None, :], 10.0)
    x0, y0 = c.topo_px(10.0)
    h = (im.get("horizontal") or {}).get("lado")
    v = (im.get("vertical") or {}).get("lado")
    out.update(a_horizontal=h, a_vertical=v,
               a_h_ok=None if h in (None, "inconclusivo") else bool((h == "direita") == (x[0] > x0)),
               a_v_ok=None if v in (None, "inconclusivo") or abs(y0 - y[0]) < 10 else bool((v == "subindo") == (y0 > y[0])))
    out["alcance_m"] = (est.get("alcance") or {}).get("m")
    out["metodo_altura"] = (est.get("geometria") or {}).get("metodo_altura", "")[:40]
    out["vento"] = (est.get("comparacao_vento") or {}).get("resultado")
    return out


def main(sel):
    casos = casos_visada() if os.environ.get("DIRECAO_C_CASOS") == "visada" else casos_direcao()
    linhas = []
    for nome, (c, ex) in casos.items():
        if sel and nome not in sel:
            continue
        video = OUT / f"{nome}.mp4"
        if not video.exists():
            t = time.time()
            grava_cena(video, c)
            print(nome, f"vídeo gerado em {time.time() - t:.0f} s", flush=True)
        cfgp = OUT / f"{nome}.yaml"
        cfgp.write_text("# Teste C da direção (gerada por experimentos/direcao_teste_c.py; verdade em verdade.json)\n"
                        + yaml.safe_dump(config_do_caso(nome, c, ex, video), allow_unicode=True, sort_keys=False))
        pasta = OUT / f"exec_{nome}"
        t = time.time()
        r = subprocess.run([sys.executable, "-m", "pluma.rodar", str(cfgp), "--saida", str(pasta), "--sem-referencias"],
                           cwd=root, capture_output=True, text=True)
        (OUT / f"log_{nome}.txt").write_text(r.stdout + "\n" + r.stderr)
        print(nome, f"pluma.rodar em {time.time() - t:.0f} s, código {r.returncode}", flush=True)
        rid = next((ln.split("execução:")[1].split("|")[0].strip() for ln in r.stdout.splitlines() if ln.startswith("execução:")), None)
        est = {}
        for ln in reversed((root / "results" / "registro.jsonl").read_text().splitlines()):
            d = json.loads(ln)
            if d.get("run_id") == rid:
                est = (d.get("direcao_pluma") or {}).get("estimativa") or {}
                break
        aval = avaliar(nome, c, ex, est)
        aval.update(run_id=rid, execucao=str(pasta.relative_to(root)), segundos=round(time.time() - t))
        linhas.append(aval)
        print(json.dumps(aval, ensure_ascii=False, default=str), flush=True)
        # sempre resumo.csv: com casos selecionados (retomada), acrescenta às linhas que já estão lá (o caso refeito substitui)
        arq = OUT / "resumo.csv"
        df = pd.DataFrame(linhas)
        if sel and arq.exists():
            antigo = pd.read_csv(arq)
            df = pd.concat([antigo[~antigo.caso.isin(df.caso)], df], ignore_index=True)
        df.to_csv(arq, index=False)
    (OUT / "verdade.json").write_text(json.dumps({n: dict(vento_para=c.vento_para, U=c.U, eixo=c.eixo, rumo_chamine=c.rumo_chamine,
                                                          dist=c.dist, altura=c.altura, inclinacao=c.inclinacao, rel=ex["rel"])
                                                  for n, (c, ex) in casos.items()}, indent=1))
    return linhas


if __name__ == "__main__":
    main(sys.argv[1:])
