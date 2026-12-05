"""Ponto de entrada ÚNICO (F9): o usuário troca o vídeo, preenche config/meu_video.yaml e roda

    .venv/bin/python -m pluma.rodar config/meu_video.yaml

Etapas:
1. Diagnóstico de entrada e config EFETIVA (o arquivo do usuário não é alterado): trechos de câmera parada medidos
   (se faltarem), fps de análise, parâmetros em pixels escalados pela resolução (referência: 848 px, Joinville),
   topo da chaminé ESTIMADO se faltar (`fonte_auto`, figura para conferir; se falhar ou sair INCERTO, MARCADO PELO
   USUÁRIO numa janela e guardado em data/sementes/<vídeo>/topo.json, `topo_interativo`), decisão da super-resolução (`auto` ->
   `sempre`/`nunca`). Cada decisão vai para `decisoes.json`.
2. Pipeline escolhido (notebook 02, executado com nbconvert, sem servidor): SAM 2 em vídeo + semente (detecção ->
   cliques -> opacidade), atributos §7, temporal §8, movimento, vento/ERA5 (se houver data/hora), direção, K (se o
   modelo se aplicar), vídeo de saída.
3. Validação com o vídeo do usuário (§3.1): referências PROPOSTAS (a revisar) + folha de revisão + comando de recálculo.
4. `results/<execução>/relatorio.md`: cada exigência do guia e as perguntas 1–5, com números, incertezas e limitações,
   separando (i) deslocamento aparente, (ii) vento e (iii) o que é modelo.
Faltou uma entrada opcional: a parte correspondente sai "não calculado: falta X" e o resto roda.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import yaml

from . import config as cfgmod, direcao as dr, paths, topo_interativo as ti

REF_PX = 848     # maior lado do vídeo em que os parâmetros em pixels foram ajustados (Joinville, 480x848)
CHAVES_PX = [("segmentacao", "semente_raio_px"), ("plumas", "raio_assoc_px"), ("plumas", "dist_max_px"),
             ("plumas", "dist_fragmento_px"), ("fluxo", "passa_alta_px"), ("fluxo", "faixa_altura_px")]


def _get(raw, sec, k):
    return (raw.get(sec) or {}).get(k)


def _set(raw, sec, k, v):
    raw.setdefault(sec, {})
    if raw[sec] is None:
        raw[sec] = {}
    raw[sec][k] = v


def _py(v):
    """Tipos numpy -> Python (para YAML/JSON)."""
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def preparar(caminho, saida=None, detector=True, conferencia=None, interativo="auto"):
    """Lê a config do usuário, mede/estima o que falta e grava a config efetiva. Devolve (efetiva, pasta, decisoes).
    `conferencia`: resultado de pluma.conferir.entradas (avisos vão para decisoes.json e o relatório).
    `interativo`: o que fazer se o topo da chaminé não sair (falha ou INCERTO) — "auto" abre a janela para marcar se houver
    tela; "notebook" levanta topo_interativo.TopoAusente (o notebook 00 abre o widget); False não pergunta (como antes)."""
    from . import camera, video as vid

    root = paths.project_root()
    paths.load_dotenv(root)
    caminho = Path(caminho)
    raw = yaml.safe_load(caminho.read_text()) or {}
    cfg = cfgmod.carregar(caminho, root)
    pasta = Path(saida) if saida else root / "results" / f"execucao-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    pasta.mkdir(parents=True, exist_ok=True)
    dec = dict(config_usuario=str(caminho), inicio_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), decisoes=[], avisos=[],
               conferencia=dict(erros=list((conferencia or {}).get("erros", [])), avisos=list((conferencia or {}).get("avisos", []))))
    if cfg["modo"] == "demo":
        dec["decisoes"].append("modo DEMO: config usada como está")
    else:
        video = cfg["video"]["arquivo"]
        meta = vid.video_meta(video)
        W, H, fps, dur = meta["width"], meta["height"], meta["fps"], meta["duration_s"]
        f = max(W, H) / REF_PX
        dec["diagnostico"] = dict(largura_px=W, altura_px=H, fps=fps, duracao_s=round(dur, 2), quadros=meta["n_frames"], fator_px=round(f, 3))
        # 1. trechos de câmera parada
        if cfg["video"]["trechos"] in (None, "auto"):
            mov = camera.motion(video, step_s=0.5, y0_frac=cfg["video"]["regiao_fixa_y0_frac"])
            mov.to_csv(pasta / "movimento_camera_0.5s.csv", index=False)
            tol = 30.0 * f      # critério de Joinville (6 px por 0,1 s) na escala do vídeo
            segs = camera.stable_segments(mov, tol_escala=0.01, tol_px=tol, min_dur_s=1.0)
            if not segs:
                segs = [(0.0, round(dur, 2))]
                dec["avisos"].append("nenhum trecho estável detectado: vídeo inteiro usado (câmera em movimento: medidas pouco confiáveis)")
            _set(raw, "video", "trechos", [dict(t0_s=float(a), t1_s=float(b)) for a, b in segs])
            dec["decisoes"].append(f"trechos de câmera parada medidos (movimento a cada 0,5 s; tolerância {tol:.0f} px por passo): {segs}")
        trechos = _get(raw, "video", "trechos") or [dict(t0_s=0.0, t1_s=dur)]
        dur_tr = sum(t["t1_s"] - t["t0_s"] for t in trechos)
        # 2. fps de análise e passo do SAM 2 (só se o usuário não fixou)
        if _get(raw, "video", "fps_analise") is None:
            fa = float(np.clip(60.0 / max(dur_tr, 1e-6), 0.5, 5.0))
            fa = fps / max(1, round(fps / fa))
            _set(raw, "video", "fps_analise", round(fa, 4))
            dec["decisoes"].append(f"fps de análise = {fa:.3g} (~60 quadros nos trechos)")
        step = max(1, int(round(fps / float(_get(raw, "video", "fps_analise")))))
        if _get(raw, "segmentacao", "passo_video") is None or step % int(_get(raw, "segmentacao", "passo_video")):
            pv = step // 2 if step >= 4 and step % 2 == 0 else step
            _set(raw, "segmentacao", "passo_video", int(pv))
            dec["decisoes"].append(f"passo do SAM 2 em vídeo = {pv} quadros (divide o passo da análise, {step})")
        # 3. parâmetros em pixels escalados pela resolução
        for sec, k in CHAVES_PX:
            if _get(raw, sec, k) is None and abs(f - 1) > 0.1:
                v = float(cfgmod.PADRAO[sec][k]) * f
                _set(raw, sec, k, round(v, 1))
                dec["decisoes"].append(f"{sec}.{k} = {v:.1f} px (padrão × {f:.2f}, escala da resolução)")
        # 4. topo da chaminé
        topo_cfg = (raw.get("chamine") or {}).get("topo_xy_px") if not raw.get("chamines") else "lista"
        q_topo = int(round(trechos[0]["t0_s"] * fps))          # 1º quadro do 1º trecho (onde o topo é marcado)
        if topo_cfg is None:
            # 4a. topo já MARCADO PELO USUÁRIO numa execução anterior (data/sementes/<vídeo>/topo.json): não pergunta de novo
            from .registry import file_sha256

            sha_v = file_sha256(Path(video))
            salvo, motivo_s = ti.ler(root, video, W, H, q_topo, sha_v)
            if salvo is not None:
                topo_cfg = salvo["topo_xy_px"]
                _set(raw, "chamine", "topo_xy_px", [round(v, 1) for v in topo_cfg])
                rotulo = "MARCADO PELO USUÁRIO" if salvo["origem"] == ti.ORIGEM else salvo["origem"]   # rótulo do arquivo
                dec["topo"] = dict(origem=salvo["origem"], xy=raw["chamine"]["topo_xy_px"], marcado_em=salvo.get("marcado_em"), arquivo=salvo["arquivo"])
                if salvo["origem"] != ti.ORIGEM:
                    dec["avisos"].append(f"topo da chaminé {rotulo} ({os.path.relpath(salvo['arquivo'], root)}): apague o arquivo e marque o topo")
                dec["decisoes"].append(f"topo da chaminé {rotulo} em {raw['chamine']['topo_xy_px']} (gravado em "
                                       f"{salvo.get('marcado_em')}; {os.path.relpath(salvo['arquivo'], root)}; apague o arquivo para marcar de novo)")
                ti.figura(vid.read_frame(video, q_topo), topo_cfg, salvo.get("candidatos_automaticos"), pasta / "topo_marcado.png",
                          salvo.get("marcado_em") or "", salvo["origem"])
            elif motivo_s != "não há topo marcado":
                dec["avisos"].append(motivo_s)
        if topo_cfg is None:
            from . import fonte_auto as fa_
            from . import segmentation as seg

            det = seg_ = None
            if detector:
                try:
                    det, _ = seg.build_detector(cfg["deteccao"], video_path=video, api_key=os.environ.get("ROBOFLOW_API_KEY"))
                    seg_ = seg.build_segmenter(cfg["segmentacao"], root / "modelos")
                except Exception as e:      # sem chave/rede: só a opacidade
                    dec["avisos"].append(f"detector indisponível para estimar o topo ({type(e).__name__}): usada só a opacidade")
            t0, t1 = trechos[0]["t0_s"], min(trechos[0]["t1_s"], trechos[0]["t0_s"] + 4.0)
            qs = [int(round((t0 + k * (t1 - t0) / 5) * fps)) for k in range(6)]
            fr = [vid.read_frame(video, q) for q in qs]
            xy, info = fa_.estimar_topo(fr, det, seg_)
            # conferência cruzada por um 2º método independente (movimento: a fumaça se afasta da fonte)
            dq = max(1, int(round(0.2 * fps)))
            pares = [(vid.read_frame(video, q), vid.read_frame(video, q + dq)) for q in qs]
            xy2, info2 = fa_.estimar_topo_fluxo(pares)
            if xy is not None and xy2 is not None:
                dist = float(np.hypot(xy[0] - xy2[0], xy[1] - xy2[1]))
                info["conferencia_fluxo"] = dict(xy=[round(v, 1) for v in xy2], distancia_px=round(dist, 1))
                if dist > 0.1 * max(W, H):
                    info["incerto"] = True
                    dec["avisos"].append(f"topo da chaminé INCERTO: os dois métodos discordam ({tuple(round(v) for v in xy)} pela forma × "
                                         f"{tuple(round(v) for v in xy2)} pelo movimento, {dist:.0f} px). Preencha chamine.topo_xy_px "
                                         "(x, y do topo no 1º quadro) na config e rode de novo.")
            fa_.figura(fr[0], xy, info, pasta / "topo_estimado.png")
            # 4b'. estimativa falhou ou INCERTA: o usuário marca o topo (janela, ou widget no notebook 00); sem tela ou
            # cancelado, o comportamento de antes (para com a mensagem, ou segue com o aviso INCERTO)
            marcado = None
            if xy is None or info.get("incerto"):
                cands = [c for c in (xy, xy2) if c is not None]
                motivo_m = (f"estimativa automática falhou: {info.get('motivo')}" if xy is None else
                            f"estimativa automática INCERTA (forma × movimento a {info['conferencia_fluxo']['distancia_px']:.0f} px)")
                mensagem = (f"não foi possível estimar o topo da chaminé: {info.get('motivo')}. Veja {pasta / 'topo_estimado.png'} "
                            "e preencha chamine.topo_xy_px (x, y no 1º quadro do 1º trecho) na config.")

                def _gravar(p, _c=cands, _m=motivo_m):
                    return ti.salvar(root, video, p, W, H, q_topo, fps, sha_v, _c, _m)

                if interativo == "notebook":
                    raise ti.TopoAusente(mensagem if xy is None else "topo da chaminé INCERTO: marque-o no widget",
                                         fr[0], cands, _gravar, motivo_m)
                backend, sem_tela = ti.tem_tela() if interativo else (None, "janela desligada (--sem-janela)")
                if backend:
                    print(f"topo da chaminé: {motivo_m}. Abrindo a janela para marcar (backend {backend})...", flush=True)
                    marcado = ti.marcar_janela(fr[0], cands, Path(video).name, backend)
                    if marcado is None:
                        dec["avisos"].append("marcação do topo CANCELADA pelo usuário")
                else:
                    dec["avisos"].append(f"topo não marcado à mão: {sem_tela}")
                if marcado is not None:
                    arq = _gravar(marcado)
                    salvo = json.loads(arq.read_text())
                    xy = marcado
                    dec["avisos"] = [a for a in dec["avisos"] if not a.startswith("topo da chaminé INCERTO")]
                    dec["topo"] = dict(origem=ti.ORIGEM, xy=salvo["topo_xy_px"], marcado_em=salvo["marcado_em"], arquivo=str(arq),
                                       automatico=info.get("motivo") or info.get("metodo"), candidatos_automaticos=salvo["candidatos_automaticos"])
                    ti.figura(fr[0], xy, cands, pasta / "topo_marcado.png", salvo["marcado_em"])
                elif xy is None:
                    nao = "marcação cancelada" if backend else f"janela não aberta: {sem_tela}"
                    raise ti.TopoAusente(f"{mensagem} ({nao})", fr[0], cands, _gravar, motivo_m)
            raw.setdefault("chamine", {})
            raw["chamine"]["topo_xy_px"] = [round(float(xy[0]), 1), round(float(xy[1]), 1)]
            if marcado is not None:
                dec["decisoes"].append(f"topo da chaminé MARCADO PELO USUÁRIO em {raw['chamine']['topo_xy_px']} ({motivo_m}; gravado em "
                                       f"{os.path.relpath(dec['topo']['arquivo'], root)}, as próximas execuções usam este ponto)")
            else:
                dec["decisoes"].append(f"topo da chaminé ESTIMADO em {raw['chamine']['topo_xy_px']} ({info.get('metodo')}; fontes {info.get('fontes')}): "
                                       f"CONFERIR em topo_estimado.png")
        # 4b. base da chaminé (pé): pela linha do chão sob o topo, se visível (votação nos 6 quadros do 1º trecho)
        topo_ef = (raw.get("chamine") or {}).get("topo_xy_px") if not raw.get("chamines") else None
        if topo_ef is not None and (raw.get("chamine") or {}).get("base_xy_px") is None:
            from . import fonte_auto as fa_

            t0, t1 = trechos[0]["t0_s"], min(trechos[0]["t1_s"], trechos[0]["t0_s"] + 4.0)
            frb = [vid.read_frame(video, int(round((t0 + k * (t1 - t0) / 5) * fps))) for k in range(6)]
            res_b = [fa_.estimar_base(fr_, topo_ef) for fr_ in frb]
            ok_b = [b for b, _ in res_b if b is not None]
            base = None
            if len(ok_b) >= 4 and np.ptp([b[1] for b in ok_b]) <= 0.03 * H:
                base = [round(float(np.median([b[0] for b in ok_b])), 1), round(float(np.median([b[1] for b in ok_b])), 1)]
                raw["chamine"]["base_xy_px"] = base
                dec["decisoes"].append(f"base da chaminé ESTIMADA em {base} (linha do chão sob o topo, {len(ok_b)}/6 quadros): "
                                       "CONFERIR em base_estimada.png; a inclinação da câmera sai dela")
            else:
                motivos = sorted({i.get("motivo") for b, i in res_b if b is None})
                dec["decisoes"].append(f"base da chaminé NÃO estimada ({len(ok_b)}/6 quadros; {'; '.join(m for m in motivos if m)}): "
                                       "inclinação da câmera pela hipótese 0° ± 5° (ou chamine.topo_m / camera.inclinacao_graus)")
            fa_.figura_base(frb[0], topo_ef, base, res_b[0][1] if base is None else dict(), pasta / "base_estimada.png")
        # 4c. declinação magnética pelo WMM quando o rumo é magnético e a declinação não foi dada
        cam_r = raw.get("camera") or {}
        az_txt = cam_r.get("azimute_graus")
        if az_txt not in (None, "rumo_chamine") and cam_r.get("declinacao_graus") is None and cam_r.get("lat") is not None:
            from .geometry import magnetic_declination, parse_azimuth

            ref = parse_azimuth(az_txt)[1] or cam_r.get("azimute_referencia") or cfgmod.PADRAO["camera"]["azimute_referencia"]
            if ref == "magnetico":
                quando = cfg["metadados"]["data_hora_local"] or datetime.now()
                dcl = magnetic_declination(float(cam_r["lat"]), float(cam_r["lon"]), quando)
                _set(raw, "camera", "declinacao_graus", round(dcl, 2))
                dec["decisoes"].append(f"declinação magnética = {dcl:+.2f}° (WMM2025 em {quando:%Y-%m-%d}"
                                       + ("" if cfg["metadados"]["data_hora_local"] else ", data de hoje: o vídeo não tem data; muda ~0,1°/ano")
                                       + "): o rumo da bússola foi convertido para norte verdadeiro")
        # 5. super-resolução (auto -> sempre/nunca): o tamanho da pluma é medido SEMPRE (com ou sem topo dado)
        if cfg["superres"]["modo"] == "auto":
            from . import fonte_auto as fa_
            from . import segmentation as seg
            from .superres import decidir

            det = seg_ = None
            if detector:
                try:
                    det, _ = seg.build_detector(cfg["deteccao"], video_path=video, api_key=os.environ.get("ROBOFLOW_API_KEY"))
                    seg_ = seg.build_segmenter(cfg["segmentacao"], root / "modelos")
                except Exception as e:
                    dec["avisos"].append(f"detector indisponível para medir a pluma ({type(e).__name__}): usada só a opacidade")
            t0, t1 = trechos[0]["t0_s"], min(trechos[0]["t1_s"], trechos[0]["t0_s"] + 4.0)
            fr = [vid.read_frame(video, int(round((t0 + k * (t1 - t0) / 5) * fps))) for k in range(6)]
            topo = (raw.get("chamine") or {}).get("topo_xy_px") if not raw.get("chamines") else None
            lado_pluma, info_l = fa_.medir_pluma(fr, det, seg_, topo)
            dec["tamanho_pluma"] = dict(lado_menor_px=lado_pluma, **{k: v for k, v in info_l.items() if k != "lados_px"})
            aplica, motivo = decidir("auto", lado_pluma, int(cfg["superres"]["limiar_pluma_px"]))
            if lado_pluma is None:
                motivo += f" [{info_l.get('motivo')}]"
            else:
                motivo += f" [mediana de {info_l['n_mascaras']} quadros do 1º trecho; máscaras por {', '.join(info_l['fontes'])}]"
            _set(raw, "superres", "modo", "sempre" if aplica else "nunca")
            dec["decisoes"].append(f"super-resolução: {'APLICADA' if aplica else 'não aplicada'} ({motivo})")
    efetiva = pasta / "config_efetiva.yaml"
    efetiva.write_text("# Config EFETIVA gerada por pluma.rodar (não editar; edite a config original)\n"
                       + yaml.safe_dump(raw, allow_unicode=True, sort_keys=False, default_flow_style=None))
    cfg_ef = cfgmod.carregar(efetiva, root)          # valida
    if cfg["modo"] != "demo":     # tamanhos que as entradas implicam (com topo e base já estimados)
        from . import conferir

        try:
            t0 = (_get(raw, "video", "trechos") or [dict(t0_s=0.0)])[0]["t0_s"]
            linhas, av = conferir.tamanhos(cfg_ef, W, H, vid.read_frame(video, int(round(t0 * fps))))
            dec["tamanhos"] = linhas
            dec["conferencia"]["avisos"] += av
        except Exception as e:
            dec["conferencia"]["avisos"].append(f"tamanhos implícitos não conferidos ({type(e).__name__}: {e})")
    (pasta / "decisoes.json").write_text(json.dumps(dec, indent=1, ensure_ascii=False, default=_py))
    return efetiva, pasta, dec


class ExecucaoInvalida(SystemExit):
    """O notebook 02 não rodou (ou não rodou com a config/vídeo desta execução): o comando PARA com a explicação."""


def _limpar_saidas(nb_json):
    """Tira saídas, contadores e metadados de execução de uma cópia do notebook: nada de uma execução antiga (ex.: o DEMO
    salvo em notebooks/02 em 23/11/2026) pode ser lido como se fosse desta."""
    for c in nb_json.get("cells", []):
        if c.get("cell_type") == "code":
            c["outputs"], c["execution_count"] = [], None
            c.get("metadata", {}).pop("execution", None)
    return nb_json


def _hora_do_run_id(run_id):
    m = re.search(r"(\d{8}T\d{6})Z", run_id or "")
    return datetime.strptime(m.group(1), "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc) if m else None


def conferir_execucao(efetiva, run_id, inicio_utc, root=None):
    """Problemas (lista de textos) se a execução `run_id` NÃO é a desta config efetiva: config (caminho e hash), vídeo
    (sha256) e pasta de saída nova (criada depois de `inicio_utc`). Lista vazia = conferida."""
    from .registry import file_sha256

    root = Path(root) if root else paths.project_root()
    probs = []
    reg = _registro(run_id)
    if not reg:
        return [f"execução {run_id} não está em results/registro.jsonl"]
    cfg_ef = cfgmod.carregar(efetiva, root)
    origem = reg.get("config") or {}
    if Path(str(origem.get("arquivo", ""))).resolve() != Path(efetiva).resolve():
        probs.append(f"o notebook usou a config {origem.get('arquivo')}, não a efetiva {Path(efetiva).resolve()}")
    if origem.get("sha256_12") != cfg_ef["_origem"]["sha256_12"]:
        probs.append(f"hash da config no notebook ({origem.get('sha256_12')}) ≠ hash da config efetiva ({cfg_ef['_origem']['sha256_12']})")
    if cfg_ef["modo"] != "demo":
        sha = file_sha256(root / cfg_ef["video"]["arquivo"] if not Path(cfg_ef["video"]["arquivo"]).is_absolute() else Path(cfg_ef["video"]["arquivo"]))
        if (reg.get("video") or {}).get("sha256") != sha:
            probs.append(f"o notebook analisou outro vídeo ({(reg.get('video') or {}).get('arquivo')}, sha256 diferente de {cfg_ef['video']['arquivo']})")
    t = _hora_do_run_id(run_id)
    if t is None or t < inicio_utc.replace(microsecond=0) - timedelta(seconds=1):
        probs.append(f"a pasta de saída results/{run_id} é ANTERIOR a esta execução (início {inicio_utc:%Y-%m-%d %H:%M:%S} UTC)")
    elif not (root / "results" / run_id).is_dir():
        probs.append(f"a pasta de saída results/{run_id} não existe")
    return probs


def executar_notebook(efetiva, pasta, timeout_s=7200):
    """Roda o notebook 02 com a config efetiva (nbconvert, sem servidor). Devolve (notebook executado, run_id, erros).

    Para com ExecucaoInvalida (nunca "erros: nenhum") se o nbconvert falhar (ex.: célula além de `timeout_s`, kernel
    morto) ou se a execução registrada não for desta config efetiva / deste vídeo / nova. A saída do nbconvert fica em
    <pasta>/nbconvert.log."""
    root = paths.project_root()
    nb = Path(pasta) / "02_pipeline_executado.ipynb"
    nb.write_text(json.dumps(_limpar_saidas(json.loads((root / "notebooks" / "02_pipeline_video_pluma.ipynb").read_text())),
                             indent=1, ensure_ascii=False))
    env = dict(os.environ, PLUMA_CONFIG=str(Path(efetiva).resolve()), YOLO_AUTOINSTALL="false")   # absoluto: o notebook roda em notebooks/
    cmd = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", "--allow-errors",
           f"--ExecutePreprocessor.timeout={timeout_s}", str(nb)]
    inicio = datetime.now(timezone.utc)
    r = subprocess.run(cmd, env=env, cwd=root, capture_output=True, text=True)
    log = Path(pasta) / "nbconvert.log"
    log.write_text(f"$ {' '.join(cmd)}\ncódigo de saída: {r.returncode}\n\n--- stdout\n{r.stdout}\n--- stderr\n{r.stderr}")
    if r.returncode != 0:
        cauda = "\n".join(ln for ln in r.stderr.strip().splitlines()[-12:])
        motivo = ("uma célula passou do limite de " + f"{timeout_s} s" if "CellTimeoutError" in r.stderr or "timed out" in r.stderr
                  else "o kernel morreu (memória?)" if "DeadKernelError" in r.stderr or "Kernel died" in r.stderr else "erro do nbconvert")
        raise ExecucaoInvalida(f"o notebook 02 NÃO terminou ({motivo}; código {r.returncode}). Nada desta execução foi "
                               f"registrado. Detalhes: {log}\n{cauda}")
    d = json.loads(nb.read_text())
    run_id, erros = None, []
    for i, c in enumerate(d["cells"]):
        for o in c.get("outputs", []):
            if o.get("output_type") == "error":
                erros.append(dict(celula=i, erro=f"{o['ename']}: {o['evalue']}"[:300]))
            t = "".join(o.get("text", "")) if isinstance(o.get("text"), (list, str)) else ""
            m = re.search(r"Registrado: (pluma-\w+)", t)
            if m:
                run_id = m.group(1)
    if run_id is None and not erros:
        raise ExecucaoInvalida(f"o notebook 02 terminou sem registrar a execução e sem erro nas células: algo está errado. Veja {nb} e {log}")
    if run_id is not None:
        probs = conferir_execucao(efetiva, run_id, inicio, root)
        if probs:
            raise ExecucaoInvalida("a execução do notebook 02 NÃO corresponde a esta config (resultado descartado):\n - "
                                   + "\n - ".join(probs) + f"\nVeja {nb} e {log}")
    return nb, run_id, erros


def _registro(run_id):
    p = paths.project_root() / "results" / "registro.jsonl"
    if not run_id or not p.exists():
        return {}
    for ln in reversed(p.read_text().splitlines()):
        try:
            r = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if r.get("run_id") == run_id:
            return r
    return {}


def propor_referencias(efetiva, run_id, pasta, n=8):
    """Referências PROPOSTAS para o vídeo do usuário (§3.1) a partir das máscaras do pipeline: SAM 2 com caixa + cliques
    automáticos (contraste). Grava em data/referencia/<vídeo>/ só se lá não houver referências; senão em
    <pasta>/referencias_propostas/. Devolve (pasta das propostas, n gravadas)."""
    import pandas as pd

    from . import anotacao, opacidade as op, referencias as rf, video as vid

    root = paths.project_root()
    cfg = cfgmod.carregar(efetiva, root)
    if cfg["modo"] == "demo" or not run_id:
        return None, 0
    out = root / "results" / run_id
    d = pd.read_csv(out / "deteccoes.csv")
    principal = d.pluma.iloc[0]
    d = d[(d.pluma == principal) & d.detected].reset_index(drop=True)
    if d.empty:
        return None, 0
    alvo = root / "data" / "referencia" / Path(cfg["video"]["arquivo"]).stem
    if alvo.exists() and any(alvo.glob("f??????.png")):
        alvo = Path(pasta) / "referencias_propostas"
    sam = anotacao.Sam2Interativo(root / "modelos" / cfg["segmentacao"]["pesos_sam"])
    sha = vid.cache_identity(cfg["video"]["arquivo"])["video_sha256"]
    k = 0
    for r in d.iloc[np.linspace(0, len(d) - 1, min(n, len(d))).round().astype(int)].itertuples():
        f, m = vid.read_frame(cfg["video"]["arquivo"], int(r.frame)), vid.load_mask_file(r.arquivo)
        ys, xs = np.nonzero(m)
        lum = op.luminancia_linear(f)
        ceu, _ = op.ceu_em_volta(lum, m, (4, 30))
        clara = not op.diagnostico(lum, ceu, m)["beer_lambert_valido"]
        res = rf.propor(f, int(r.frame), (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1), (float(r.fonte_x), float(r.fonte_y)),
                        sam, alvo, cfg["video"]["arquivo"], sha, clara=clara)
        k += bool(res.get("ok"))
    if k:
        rf.folha_revisao(cfg["video"]["arquivo"], alvo, alvo / "folha_revisao.png")
    return alvo, k


def _fmt(v, nd=2):
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return "—"


PREENCHER = {   # o que falta -> campo da config a preencher
    "azimute da câmera": "camera.azimute_graus (+ camera.azimute_referencia)",
    "distância câmera-chaminé (lat/lon da chaminé)": "chamine.lat e chamine.lon",
    "altura do topo da chaminé (chamine.topo_m)": "chamine.topo_m (altura do topo acima do solo, m)",
    "campo de visão": "camera.hfov_graus ou camera.focal_equiv_mm",
}


def _rel(c):
    """Caminho relativo à raiz do projeto (se possível)."""
    try:
        return str(Path(c).resolve().relative_to(paths.project_root()))
    except ValueError:
        return str(c)


def _arquivos_principais(pasta, out):
    """(rótulo, caminho) dos arquivos que existem: pasta da execução (results/execucao-*) e do notebook (results/pluma-*)."""
    itens = [("Relatório (este arquivo)", Path(pasta) / "relatorio.md"),
             ("Vídeo de saída (H.264, qualquer player)", out / "saida_sobreposicao.mp4" if out else None),
             ("Vídeo de saída reduzido (GIF)", out / "saida_sobreposicao.gif" if out else None),
             ("Mapa (HTML; abrir no navegador)", Path(pasta) / "mapa.html"),
             ("Topo da chaminé estimado (conferir)", Path(pasta) / "topo_estimado.png"),
             ("Topo da chaminé marcado pelo usuário", Path(pasta) / "topo_marcado.png"),
             ("Base da chaminé estimada (conferir)", Path(pasta) / "base_estimada.png"),
             ("CSV: detecções/máscaras por quadro", out / "deteccoes.csv" if out else None),
             ("CSV: atributos aparentes (área, largura, altura, centroide, orientação, IoU entre quadros)", out / "atributos_aparentes.csv" if out else None),
             ("CSV: fluxo óptico por par", out / "fluxo_optico.csv" if out else None),
             ("CSV: movimento por trecho", out / "movimento_por_trecho.csv" if out else None),
             ("CSV: subida por altura", out / "subida_por_altura.csv" if out else None),
             ("CSV: estado de cada quadro do vídeo de saída", out / "estado_por_quadro.csv" if out else None),
             ("CSV: vento observado × ERA5", out / "vento_observado_x_era5.csv" if out else None),
             ("CSV: métricas físicas (parte C)", out / "metricas_fisicas_por_quadro.csv" if out else None),
             ("Figura: trechos de câmera parada", out / "trechos_camera.png" if out else None),
             ("Figura: sementes", out / "sementes.png" if out else None),
             ("Figura: atributos aparentes", out / "atributos_aparentes.png" if out else None),
             ("Figura: movimento por trecho", out / "movimento.png" if out else None),
             ("Figura: revisão de qualidade (piores quadros)", out / "revisao_qualidade.png" if out else None),
             ("Figura: área no tempo (parte C)", out / "area_tempo.png" if out else None),
             ("Referências PROPOSTAS (folha de revisão)", None),
             ("Notebook executado", Path(pasta) / "02_pipeline_executado.ipynb"),
             ("Config efetiva e decisões automáticas", Path(pasta) / "config_efetiva.yaml"),
             ("Decisões automáticas (JSON)", Path(pasta) / "decisoes.json")]
    return [(r, c) for r, c in itens if c is not None and Path(c).exists()]


def _faltas(cfg, R, dec):
    """Lista (o que não foi calculado, por quê, o que preencher)."""
    root = paths.project_root()
    f = []
    m, ch, cam = cfg["metadados"], cfg["chamine"], cfg["camera"]
    if cfg["modo"] == "demo":
        return f
    if m["data_hora_local"] is None and cfg["vento"]["fonte"] == "era5" or (R.get("vento") or {}).get("fonte") in (None, "ausente"):
        f.append(("vento (ERA5), horas vizinhas, precipitação, estações e comparação de direção",
                  "sem data/hora do vídeo (ou sem vento manual)", "metadados.data_hora_local + metadados.fuso (ou vento.fonte: manual + vento.u_m_s/v_m_s)"))
    if not (R.get("escala") or {}).get("calibrada"):
        falta = []
        if ch["lat"] is None or ch["lon"] is None:
            falta.append("chamine.lat e chamine.lon")
        if cam["hfov_graus"] is None and cam["focal_equiv_mm"] is None:
            falta.append("camera.hfov_graus ou camera.focal_equiv_mm")
        f.append(("medidas em metros (área em m², largura/altura em m, velocidade em m/s) e parte C",
                  "sem escala m/px calibrada (resultados só em pixels)", " + ".join(falta) or "chamine.altura_m + chamine.altura_px (escala pela altura da chaminé)"))
    est = (R.get("direcao_pluma") or {}).get("estimativa") or {}
    for nome, campo, efeito in est.get("faltas") or []:
        f.append((f"direção da fumaça: {efeito}", f"falta {nome}", campo))
    az = est.get("azimute") or {}
    if est and not az.get("decidido") and az.get("motivo") and not str(az.get("motivo")).startswith("falta"):
        f.append(("direção da fumaça em graus (c)", "inconclusivo: " + str(az["motivo"]), "nada a preencher: " + str(az.get("sugestao") or "ver relatório")))
    md = R.get("modelo_difusao") or {}
    if not md.get("aplicado"):
        f.append(("modelo de advecção-difusão (K, área prevista)", "; ".join(md.get("motivos", [])) or "não aplicado",
                  "nada a preencher se o motivo é físico (vento fraco, pluma vertical): o modelo não vale para este vídeo"))
    if (R.get("metricas") or {}).get("iou_manual") is None:
        f.append(("IoU contra referências (pergunta 2)", "sem referências revisadas", "revisar as referências propostas (seção 8) e rodar o comando de recálculo"))
    if cam["lat"] is None:
        f.append(("mapa", "sem coordenadas da câmera", "camera.lat e camera.lon"))
    return f


def relatorio(efetiva, pasta, dec, run_id, erros, refs=None):
    """results/<execução>/relatorio.md: guia item por item e perguntas 1–5, com números do registro desta execução."""
    root = paths.project_root()
    cfg = cfgmod.carregar(efetiva, root)
    R = _registro(run_id)
    out = root / "results" / run_id if run_id else None
    met, mov, vh, vo = R.get("metricas", {}), R.get("movimento", {}), R.get("vento_horas") or {}, R.get("vento_observado") or {}
    vento, dp = R.get("vento", {}), R.get("direcao_pluma") or {}
    nome_video = "DEMO (vídeo sintético, verdade conhecida)" if cfg["modo"] == "demo" else Path(cfg["video"]["arquivo"]).name
    L = [f"# Relatório — {nome_video}", "",
         f"Execução `{run_id}` ({R.get('ts_utc', '?')}); config `{dec['config_usuario']}` → `config_efetiva.yaml`; commit `{R.get('git', '?')}`.",
         "Rótulos: **medido** (do vídeo), **dado** (config/ERA5/estação), **modelo** (depende de hipóteses). Números com incerteza "
         "quando existe; \"inconclusivo\" é resposta válida.", "",
         "## Arquivos principais", f"Pasta da execução: `{_rel(pasta)}`; pasta do notebook (CSVs, figuras, vídeo): `{_rel(out) if out else '—'}`."]
    arqs = _arquivos_principais(pasta, out)
    if refs and refs[1]:
        arqs.insert(-3, ("Referências PROPOSTAS (folha de revisão)", Path(refs[0]) / "folha_revisao.png"))
    L += [f"- {r}: `{_rel(c)}`" for r, c in arqs] + [""]
    faltas = _faltas(cfg, R, dec)
    if faltas:
        L += ["## O que não foi calculado e o que preencher", "| Item | Motivo | O que preencher na config |", "|---|---|---|"]
        L += [f"| {a_} | {b_} | {c_} |" for a_, b_, c_ in faltas] + [""]
    cf = dec.get("conferencia") or {}
    if cf.get("avisos") or dec.get("tamanhos"):
        L += ["## Conferência das entradas (antes de rodar)", "Tudo o que falta ou está inconsistente nas entradas, numa lista só "
              "(`pluma.conferir`). INCONSISTÊNCIA = as entradas não fecham entre si: o resultado afetado não é confiável."]
        L += [f"- {'**' + a + '**' if a.startswith('INCONSISTÊNCIA') else a}" for a in cf.get("avisos", [])]
        if dec.get("tamanhos"):
            L += ["", "| tamanho implícito | valor | plausível | ok? |", "|---|---|---|---|"]
            L += [f"| {t['grandeza']} | {t['valor']} | {t['faixa']} | {'sim' if t['ok'] else '**NÃO**'} |" for t in dec["tamanhos"]]
        L.append("")
    if erros:
        L += ["## ⚠ Erros na execução", "Células do notebook que falharam (o resto rodou):"] + [f"- célula {e['celula']}: `{e['erro']}`" for e in erros[:4]]
        if len(erros) > 4:
            L.append(f"- … e mais {len(erros) - 4} células que dependiam da primeira falha.")
        if any("faltam sementes" in e["erro"] for e in erros):
            L += ["", "**O que fazer:** nenhuma semente automática foi aceita (detecção recusada e opacidade sem região ligada ao topo da "
                  "chaminé). Causa mais provável: topo da chaminé errado — confira `topo_estimado.png` e preencha `chamine.topo_xy_px`; "
                  "ou marque 1–3 cliques na pluma (o notebook 02 abre a ferramenta) e rode de novo."]
        L.append("")
    m = cfg["metadados"]
    L += ["## 1. Entradas e diagnóstico (guia §3)",
          f"- Fonte: {m['fonte'] or 'não informada'}; local: {m['local'] or 'não informado'}; câmera: {m['camera'] or 'não informada'}.",
          f"- Data/hora local: {m['data_hora_local'] or 'NÃO INFORMADA (ERA5 não calculado)'} ({m['fuso']}); incerteza do horário: {m['incerteza_horario_s'] or '—'} s.",
          f"- Câmera: lat {cfg['camera']['lat']}, lon {cfg['camera']['lon']} (± {cfg['camera']['incerteza_posicao_m'] or '?'} m); azimute {cfg['camera']['azimute_graus']} ({cfg['camera']['azimute_referencia']}).",
          f"- Vídeo: {dec.get('diagnostico', {})}.",
          "- Decisões automáticas desta execução:"] + [f"  - {x}" for x in dec["decisoes"]] + [f"  - AVISO: {x}" for x in dec["avisos"]] + [""]
    seg = R.get("segmentacao", {})
    L += ["## 2. Detecção e segmentação (§1, §7) — medido",
          f"- Segmentação: {seg.get('modo', '?')} (detector {seg.get('detector', '?')}; SR {R.get('segmentacao', {}).get('superres', 'não')}).",
          f"- Sementes: " + "; ".join(f"trecho {s['trecho']}: " + ", ".join(f"{c} ← {v['fonte']} (quadro {v['quadro']})" for c, v in s.get("sementes", {}).items())
                                     for s in (R.get("sementes") or [])) if R.get("sementes") else "- Sementes: modo quadro (detector em cada quadro).",
          f"- Fração de quadros analisados com máscara: {_fmt(met.get('deteccao'))}; por trecho: {met.get('deteccao_por_trecho')}.",
          f"- Atributos aparentes por quadro (área, largura, altura, razão, centroide, orientação, fração da imagem): `results/{run_id}/atributos_aparentes.csv`.",
          f"- Vídeo de saída: `{(R.get('saida_video') or {}).get('mp4', '—')}`; revisão de qualidade: {(R.get('revisao_qualidade') or {}).get('nota', '—')}.", ""]
    L += ["## 3. (i) Deslocamento APARENTE na imagem (§8) — medido, em pixels",
          f"- Pares de fluxo óptico: {met.get('pares_fluxo_optico', '—')} (par = {mov.get('dt_s', '—')} s; câmera descontada: {mov.get('camera_descontada')}).",
          "- Velocidade por trecho (px/s na escala do 1º trecho; combinação = média ponderada pelo inverso da variância):"]
    for p, comps in (mov.get("por_pluma") or {}).items():
        for nome in ("subida", "lateral"):
            c = comps.get(nome, {})
            pts = "; ".join(f"trecho {t['trecho']}: {_fmt(t['media'], 1)} ± {_fmt(t['ep'], 1)}" for t in c.get("por_trecho", []))
            cb = c.get("combinacao", {})
            L.append(f"  - {p}, {nome}: {pts} → combinação {_fmt(cb.get('media'), 1)} ± {_fmt(cb.get('sigma'), 1)} ({cb.get('nota', '')})")
    L += [f"- Tendência da área por trecho: " + "; ".join(f"trecho {t['trecho']}: {t['veredito']}" for t in (met.get("tendencia_area_aparente") or [])), ""]
    L += ["## 4. (ii) Vento (§9) — dado (ERA5/estações), NÃO medido no vídeo"]
    if vento.get("fonte") in (None, "ausente"):
        mot = [x for x in (R.get("modelo_difusao") or {}).get("motivos", []) if x.startswith("falta")]
        L += [f"- Não calculado: {mot[0] if mot else 'falta data/hora (ERA5) ou vento manual'}."]
    else:
        L += [f"- Fonte {vento.get('fonte')}: U = {_fmt(vento.get('U_m_s'))} m/s (± {_fmt(100 * (vento.get('incerteza_rel') or np.nan), 0)}%) para {_fmt(vento.get('para_graus'), 0)}°; "
              f"nível {vento.get('nivel_m')} m; dispersão da direção {_fmt(vento.get('dispersao_direcao_graus'), 0)}°; instante {vento.get('instante_utc')} UTC.",
              f"- Horas vizinhas: {vh.get('resumo', '—')}; precipitação (mm/h): {vh.get('precipitacao_mm_h', '—')}.",
              f"- Estações: {list((vo.get('estacoes') or {}).keys()) or 'nenhuma'}."]
    est = dp.get("estimativa") or {}
    L += ["", "## 5. Para onde vai a fumaça (direção) e verificação com o vento (pergunta 4)",
          "Medido no vídeo + geometria da câmera (hipóteses na linha \"Geometria\"). Sempre a melhor estimativa com a margem "
          "de erro; \"inconclusivo\" vem com o motivo e o que fazer no próximo vídeo."]
    if est:
        L += [f"- {x}" for x in dr.linhas_texto(est)]
        if est.get("tabela_distancia"):
            L += ["", "Chaminé sem posição medida: resultado para cada distância da faixa (`chamine.distancia_faixa_m`):", "",
                  "| distância (m) | azimute | lado da visada | profundidade | alcance (m) | altura implícita da chaminé (m) |", "|---|---|---|---|---|---|"]
            for t in est["tabela_distancia"]:
                azs = f"{t['azimute']:.0f}° ± {t['sigma']:.0f}°, {t['cardeal']}" + ("" if t["decidido"] else " (inconclusivo)") if t["azimute"] is not None else "—"
                L.append(f"| {t['distancia_m']:.0f} | {azs} | {t['lateral']} | {t['profundidade']} | {_fmt(t['alcance_m'], 0)} | {_fmt(t['altura_chamine_m'], 0)} |")
            L.append("")
    else:
        L.append("- Direção 3D não calculada nesta execução (registro sem `estimativa`).")
    L += [f"- Lado esperado pelo vento: **{dp.get('lado_esperado', '—')}** ({dp.get('motivo', '—')}).",
          "- Compatibilidade de direções é evidência de associação possível, não prova de causa (§9).", "",
          "## 6. (iii) Modelo físico (trajetória, área, K) — MODELO, com hipóteses"]
    md = R.get("modelo_difusao", {})
    L += [f"- Modelo de advecção-difusão: {'aplicado' if md.get('aplicado') else 'NÃO aplicado'}" + (f" — motivos: {'; '.join(md.get('motivos', []))}" if not md.get("aplicado") else
          f": K = {_fmt(met.get('K_ajuste'))} m²/s (incerteza no notebook)."),
          "- Hipóteses: vista lateral, vento e K constantes, pluma esbelta deitada pelo vento, borda = limiar de concentração (docs/metodologia.md §5).",
          f"- Mapa (E7): {'`mapa.html` nesta pasta' if (Path(pasta) / 'mapa.html').exists() else 'não gerado (ver \"O que não foi calculado\")'}.", ""]
    L += ["## 7. Perguntas de pesquisa (guia §2) para ESTE vídeo",
          f"1. Detector em condições diferentes: neste vídeo, máscara em {_fmt(100 * (met.get('deteccao') or np.nan), 0)}% dos quadros analisados; "
          "comparação entre vídeos (Moorburg × Joinville) em docs/RELATORIO_NOITE.md (F4).",
          f"2. Segmentação consistente: IoU com o quadro anterior em `atributos_aparentes.csv`; IoU contra referências: "
          f"{_fmt(met.get('iou_manual'), 3) if met.get('iou_manual') is not None else 'só depois de revisar as referências propostas (seção 8)'}.",
          "3. Variação de área, orientação e centroide: séries em `atributos_aparentes.csv` e figura `atributos_aparentes.png`; tendência por trecho acima.",
          f"4. Direção × vento: fumaça pelo vídeo {dr.texto_azimute(dp.get('estimativa'))}; verificação com o vento: "
          f"{((dp.get('estimativa') or {}).get('comparacao_vento') or {}).get('resultado', '—')}; lado esperado pelo vento: {dp.get('lado_esperado', '—')} (ver seção 5).",
          "5. Super-resolução: " + (next((x.removeprefix("super-resolução: ") for x in dec["decisoes"] if x.startswith("super-resolução")), None)
                                     or f"superres.modo = {cfg['superres']['modo']} (escolhido na config, não medido)")
          + (f" — lado menor da pluma medido: {_fmt(dec['tamanho_pluma']['lado_menor_px'], 0)} px" if (dec.get("tamanho_pluma") or {}).get("lado_menor_px") else "")
          + ". Nos testes do projeto (docs/metodologia.md §10) a SR (SwinIR) só melhorou plumas pequenas (lado < ~35 px); com pluma "
          "grande não mudou nada; Real-ESRGAN inventa detalhe.", ""]
    L += ["## 8. Validação com este vídeo (§3.1)"]
    if refs and refs[1]:
        L += [f"- {refs[1]} referências PROPOSTAS em `{refs[0]}` (folha `folha_revisao.png`). Revise (corrija com `pluma.anotacao.abrir`) e recalcule:",
              f"  `.venv/bin/python -m pluma.referencias results/{run_id}/deteccoes.csv {refs[0]}`"]
    else:
        L += ["- Sem referências propostas nesta execução."]
    L += ["", "## 9. Limitações", "- Máscara do SAM 2 = proposta a revisar (§7); referências propostas também vêm do SAM (favorecem o SAM).",
          "- Escala m/px só com coordenadas da chaminé e campo de visão; sem elas, medidas em pixels.",
          "- ERA5 = grade de ~28 km, horária; não descreve o microambiente; data/hora aproximada entra como incerteza.",
          "- Câmera: só trechos estáveis; o desconto do movimento usa só a translação no topo da chaminé.",
          "- Topo da chaminé estimado automaticamente (se foi o caso) pode estar errado: conferir `topo_estimado.png` (ou `topo_marcado.png`, se marcado pelo usuário)."]
    (Path(pasta) / "relatorio.md").write_text("\n".join(L) + "\n")
    return Path(pasta) / "relatorio.md"


def refazer_relatorio(pasta):
    """Regenera o relatorio.md de uma execução já feita (results/execucao-*), sem rodar o pipeline de novo."""
    pasta = Path(pasta)
    d = json.loads((pasta / "02_pipeline_executado.ipynb").read_text())
    run_id, erros = None, []
    for i, c in enumerate(d["cells"]):
        for o in c.get("outputs", []):
            if o.get("output_type") == "error":
                erros.append(dict(celula=i, erro=f"{o['ename']}: {o['evalue']}"[:300]))
            t = "".join(o.get("text", "")) if isinstance(o.get("text"), (list, str)) else ""
            m = re.search(r"Registrado: (pluma-\w+)", t)
            if m:
                run_id = m.group(1)
    dec = incorporar_sam3(pasta, json.loads((pasta / "decisoes.json").read_text()))
    refs = None
    for cand in (pasta / "referencias_propostas",):
        if cand.exists():
            refs = (cand, len(list(cand.glob("f??????.png"))))
    return relatorio(pasta / "config_efetiva.yaml", pasta, dec, run_id, erros, refs)


def incorporar_sam3(pasta, dec):
    """SAM 3 de reserva (sam3_reserva.json, escrito pelo notebook): memória, comando e texto escolhido vão para o
    decisoes.json ("sam3_reserva") e viram linhas de decisão/aviso no relatório. Sem o arquivo: nada (SAM 3 não foi preciso)."""
    arq = Path(pasta) / "sam3_reserva.json"
    if not arq.exists() or dec.get("sam3_reserva") is not None:
        return dec
    try:
        ev = json.loads(arq.read_text())
    except (OSError, ValueError):
        return dec
    dec["sam3_reserva"] = ev
    for e in ev:
        if e.get("rodou") is False:
            dec["avisos"].append(f"SAM 3 (semente de reserva) não rodou no quadro {e.get('quadro')}: {e.get('motivo')}; "
                                 "a semente seguiu para a opacidade")
        elif e.get("rodou"):
            mem = e.get("memoria") or {}
            dec["decisoes"].append(f"SAM 3 (semente de reserva) rodou no quadro {e.get('quadro')}"
                                   + (f" em {e['segundos']} s" if e.get("segundos") else " (cache)")
                                   + (f", limite {e['limite_mb']} MB de RAM + swap livre ({mem.get('motivo')})" if e.get("limite_mb") else ""))
        elif "escolha" in e:
            x = e["escolha"]
            conf = "; ".join(f"{t['texto']}: {'aceita' if t['aceita'] else 'recusada'}"
                             + (f" (conf {t['conf']})" if t.get("conf") is not None else "") + f" — {t['motivo']}" for t in x["textos"])
            dec["decisoes"].append(f"SAM 3, trecho {x['trecho']}, chaminé {x['pluma']}: texto escolhido = "
                                   f"{repr(x['texto']) if x['texto'] else 'nenhum (todos recusados)'} [{conf}]")
    (Path(pasta) / "decisoes.json").write_text(json.dumps(dec, indent=1, ensure_ascii=False, default=_py))
    return dec


def executar(caminho, saida=None, referencias=True, interativo="auto", tempo_max_celula_s=7200):
    from . import conferir

    conf = conferir.entradas(caminho)          # TUDO conferido antes de rodar: uma mensagem só
    print(conferir.mensagem(conf), flush=True)
    if conf["erros"]:
        raise SystemExit(conferir.mensagem(conf) + "\nNada foi rodado. Corrija a config e rode de novo.")
    efetiva, pasta, dec = preparar(caminho, saida, conferencia=conf, interativo=interativo)
    for a in dec["conferencia"]["avisos"][len(conf["avisos"]):]:
        print(" - AVISO:", a, flush=True)
    print("config efetiva:", efetiva, flush=True)
    for x in dec["decisoes"]:
        print(" -", x, flush=True)
    try:
        nb, run_id, erros = executar_notebook(efetiva, pasta, tempo_max_celula_s)
    except ExecucaoInvalida as e:     # registra a falha antes de parar (sem relatório de um resultado que não existe)
        dec["erro_execucao"] = str(e.code)
        (Path(pasta) / "decisoes.json").write_text(json.dumps(dec, indent=1, ensure_ascii=False, default=_py))
        raise
    print("execução:", run_id, "| erros:", erros or "nenhum", flush=True)
    dec = incorporar_sam3(pasta, dec)
    refs = propor_referencias(efetiva, run_id, pasta) if referencias and run_id else None
    try:
        mp = fazer_mapa(efetiva, run_id, pasta) if run_id else None
    except Exception as e:      # o mapa é extra: falha não derruba o relatório
        mp = None
        print("mapa não gerado:", type(e).__name__, e, flush=True)
    rel = relatorio(efetiva, pasta, dec, run_id, erros, refs)
    print("relatório:", rel, flush=True)
    return dict(pasta=pasta, run_id=run_id, erros=erros, relatorio=rel, referencias=refs)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m pluma.rodar", description="Roda o projeto inteiro para uma config.")
    ap.add_argument("config", help="arquivo YAML (ex.: config/meu_video.yaml)")
    ap.add_argument("--saida", help="pasta de saída (padrão: results/execucao-<data>)")
    ap.add_argument("--sem-referencias", action="store_true", help="não gerar referências propostas")
    ap.add_argument("--sem-janela", action="store_true", help="não abrir a janela para marcar o topo da chaminé (para, como antes)")
    ap.add_argument("--tempo-max-celula", type=int, default=7200, help="limite (s) de cada célula do notebook 02 (padrão 7200)")
    a = ap.parse_args(argv)
    r = executar(a.config, a.saida, referencias=not a.sem_referencias, interativo=not a.sem_janela and "auto",
                 tempo_max_celula_s=a.tempo_max_celula)
    return 1 if r["run_id"] is None else 0



def _vizinhos_era5(arquivo, lat, lon, instante_utc):
    """(lat, lon, para_graus, U) do vento a 100 m (ou 10 m) nas 4 células do ERA5 em volta do ponto, na hora mais próxima."""
    import xarray as xr

    from .wind import speed_direction

    ds = xr.open_dataset(arquivo)
    t_n = next(n for n in ("valid_time", "time") if n in ds.coords)
    lat_n = "latitude" if "latitude" in ds.coords else "lat"
    lon_n = "longitude" if "longitude" in ds.coords else "lon"
    d = ds.sel({t_n: np.datetime64(str(instante_utc)[:19])}, method="nearest")
    la, lo = np.sort(d[lat_n].values), np.sort(d[lon_n].values)
    i, j = int(np.clip(np.searchsorted(la, lat) - 1, 0, len(la) - 2)), int(np.clip(np.searchsorted(lo, lon) - 1, 0, len(lo) - 2))
    h = "100" if "u100" in d else "10"
    out = []
    for a in la[i:i + 2]:
        for b in lo[j:j + 2]:
            p = d.sel({lat_n: a, lon_n: b})
            U, para, _ = speed_direction(float(p[f"u{h}"]), float(p[f"v{h}"]))
            out.append((float(a), float(b), float(para), float(U)))
    return out


def fazer_mapa(efetiva, run_id, pasta):
    """Mapa HTML (E7) a partir da config e do registro da execução. Devolve o caminho (ou None)."""
    from . import mapa

    root = paths.project_root()
    cfg = cfgmod.carregar(efetiva, root)
    R = _registro(run_id)
    if cfg["modo"] == "demo" or cfg["camera"]["lat"] is None:
        return None
    geo, vento, dp = R.get("geometria") or {}, R.get("vento") or {}, R.get("direcao_pluma") or {}
    ch = cfg["chamine"]
    est = dp.get("estimativa") or {}
    fonte = (ch["lat"], ch["lon"]) if ch["lat"] is not None else None
    fonte_incerta, faixa_fonte, nota = False, None, None
    rumo_ch = (est.get("geometria") or {}).get("rumo_chamine_graus")
    if fonte is None and rumo_ch is not None and (ch["distancia_camera_m"] or ch["distancia_faixa_m"]):
        # posição NÃO medida: rumo do topo no quadro × distância nominal (e a faixa de posições possíveis)
        from .mapa import destino

        fx = sorted(map(float, ch["distancia_faixa_m"])) if ch["distancia_faixa_m"] else None
        d_nom = float(ch["distancia_camera_m"]) if ch["distancia_camera_m"] else (fx[0] * fx[1]) ** 0.5
        fonte, fonte_incerta = destino(cfg["camera"]["lat"], cfg["camera"]["lon"], rumo_ch, d_nom), True
        if fx:
            faixa_fonte = [destino(cfg["camera"]["lat"], cfg["camera"]["lon"], rumo_ch, d) for d in np.linspace(fx[0], fx[1], 12)]
    az_est = est.get("azimute") or {}
    al = (est.get("alcance") or {}).get("m")
    if az_est and not az_est.get("decidido"):
        nota = f"<b>Direção pelo vídeo: inconclusiva</b> — {az_est.get('motivo')}"
    if fonte is None and az_est.get("decidido"):
        nota = (nota or "") + "Posição da chaminé desconhecida (sem coordenadas nem distância): seta desenhada a partir da CÂMERA, só a direção vale."
    az = dict(azimute=az_est.get("graus"), sigma=az_est.get("sigma"), motivo="definido" if az_est.get("decidido") else "inconclusivo") if az_est \
        else (dp.get("azimute_video") or {})
    viz = None
    era = (vento.get("era5") or {}).get("arquivo")
    if era and fonte and vento.get("instante_utc"):
        try:
            viz = _vizinhos_era5(era, fonte[0], fonte[1], vento["instante_utc"])
        except Exception:
            viz = None
    from .direcao import texto_azimute

    obs_az = az.get("azimute") if az.get("motivo") == "definido" else None
    return mapa.gerar(Path(pasta) / "mapa.html", cfg["camera"]["lat"], cfg["camera"]["lon"], geo.get("azimute_verdadeiro"), geo.get("hfov_graus"),
                      fonte, fonte_incerta, vento.get("para_graus"), vento.get("U_m_s"), vento.get("dispersao_direcao_graus"),
                      obs_az, az.get("sigma"), viz, titulo=Path(str(cfg["video"]["arquivo"])).name,
                      obs_alcance_m=al if not fonte_incerta or faixa_fonte or ch["distancia_camera_m"] else None,
                      obs_texto=f"fumaça pelo vídeo: {texto_azimute(est)}" if est else None, faixa_fonte=faixa_fonte, nota=nota,
                      origem_seta=(cfg["camera"]["lat"], cfg["camera"]["lon"]) if fonte is None else None)


if __name__ == "__main__":
    raise SystemExit(main())
