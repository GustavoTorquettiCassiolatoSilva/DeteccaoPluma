"""Leitura de vídeo e processamento quadro a quadro (detecção -> máscara -> área), com retomada."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .segmentation import Detection, box_mask, postprocess, segment_in_box


def video_meta(path):
    cap = cv2.VideoCapture(str(path))
    meta = dict(
        fps=cap.get(cv2.CAP_PROP_FPS) or 30.0,
        n_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    cap.release()
    meta["duration_s"] = meta["n_frames"] / meta["fps"]
    return meta


def iter_frames(path, target_fps=None, t0=0.0, t1=None):
    """Gera (índice, tempo em s, quadro RGB), amostrando em target_fps."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps / target_fps))) if target_fps else 1
    idx = -1
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        idx += 1
        t = idx / fps
        if t < t0:
            continue
        if t1 is not None and t > t1:
            break
        if idx % step == 0:
            yield idx, t, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    cap.release()


def _frame_row(idx, t, frame, detector, segmenter, prompt, mode, mask_path):
    row = dict(frame=idx, t_s=round(float(t), 4), detected=False, conf=None, box_area_px=0, mask_area_px=0)
    det: Detection | None = detector(frame)
    if det is None:
        return row
    mask = det.mask
    if mask is None:
        mask = segment_in_box(frame, det.box, segmenter, prompt) if segmenter is not None else box_mask(frame.shape, det.box)
    if mask is None:
        return row
    mask = postprocess(mask, mode)
    if not mask.any():
        return row
    cv2.imwrite(str(mask_path), mask.astype(np.uint8) * 255)
    x1, y1, x2, y2 = det.box
    row.update(detected=True, conf=float(det.conf), box_area_px=float((x2 - x1) * (y2 - y1)), mask_area_px=int(mask.sum()))
    return row


def cache_identity(video_path, **params):
    """Identidade das máscaras em cache: CONTEÚDO do vídeo + parâmetros que mudam a saída.

    Passe em `params` tudo que altera as máscaras (detector, pesos, prompt, fps, trecho...).
    Limitação: um modelo hospedado (Roboflow) pode mudar no servidor sem mudar a URL.
    """
    from . import __version__
    from .registry import file_sha256

    p = Path(video_path)
    return json.loads(json.dumps(dict(video_sha256=file_sha256(p), video_bytes=p.stat().st_size,
                                      pluma=__version__, **params), sort_keys=True, default=str))


def cache_dir(results_dir, ident):
    """Pasta do cache: results/cache/<hash da identidade>. Outro vídeo ou outra config = outra pasta."""
    key = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:12]
    return Path(results_dir) / "cache" / f"mascaras-{key}"


def _read_cache(cache, mask_dir):
    """Linhas válidas do frames.jsonl (ignora a última se o Colab caiu no meio da escrita)."""
    done = {}
    for line in cache.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("detected") and not (mask_dir / f"f{r['frame']:06d}.png").exists():
            continue  # máscara perdida: refaz o quadro
        done[r["frame"]] = r
    return done


def process_video(path, detector, out_dir, segmenter=None, target_fps=5, t0=0.0, t1=None,
                  prompt="interior", mode="largest", resume=True, ident=None):
    """Roda detector (+ SAM 2) em cada quadro amostrado e salva máscaras PNG + tabela.

    prompt: ver segmentation.segment_in_box ("interior", "centro" ou "caixa").
    Retomada (resume=True, se o Colab cair) exige `ident` (cache_identity): a pasta guarda
    identidade.json e só é reaproveitada se for do MESMO vídeo e da MESMA configuração.
    Máscaras da pasta sem linha válida no cache são apagadas (não sobram máscaras de outra execução).
    """
    out = Path(out_dir)
    mask_dir = out / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    cache, idf = out / "frames.jsonl", out / "identidade.json"
    if resume and ident is None:
        raise ValueError("resume=True exige ident=cache_identity(...): sem ela o cache pode ser de outro vídeo.")
    if ident is not None and idf.exists():
        old = json.loads(idf.read_text())
        if old != ident:
            diff = sorted(k for k in set(old) | set(ident) if old.get(k) != ident.get(k))
            raise ValueError(f"{out} contém máscaras de outro vídeo/configuração (difere em {diff}). "
                             "Use cache_dir(...) para obter a pasta certa ou apague esta.")
    done = _read_cache(cache, mask_dir) if resume and cache.exists() else {}
    keep = {f"f{r['frame']:06d}.png" for r in done.values() if r.get("detected")}
    for f in mask_dir.glob("f*.png"):  # máscara sem linha válida = resto de outra execução ou de uma queda
        if f.name not in keep:
            f.unlink()
    with open(cache, "w") as fh:  # reescreve só as linhas válidas antes de continuar
        for r in done.values():
            fh.write(json.dumps(r) + "\n")
    if ident is not None:
        idf.write_text(json.dumps(ident, indent=1, sort_keys=True))
    rows = []
    with open(cache, "a") as fh:
        for idx, t, frame in iter_frames(path, target_fps, t0, t1):
            if idx in done:
                rows.append(done[idx])
                continue
            row = _frame_row(idx, t, frame, detector, segmenter, prompt, mode, mask_dir / f"f{idx:06d}.png")
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            rows.append(row)
    return pd.DataFrame(rows)


def read_frame(path, frame_idx):
    """Quadro `frame_idx` (RGB) do vídeo, ou None."""
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ok, bgr = cap.read()
    cap.release()
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if ok else None


def load_mask(out_dir, frame_idx):
    """Máscara salva do quadro, ou None (quadro sem detecção)."""
    p = Path(out_dir) / "masks" / f"f{int(frame_idx):06d}.png"
    if not p.exists():
        return None
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    return None if m is None else m > 0


def export_frames(path, out_dir, every_s=2.0, video_id=None, quality=95):
    """Exporta quadros a cada `every_s` s (para anotar/treinar) e um índice que liga cada arquivo ao vídeo e ao tempo."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    vid_id = video_id or Path(path).stem
    rows = []
    for idx, t, frame in iter_frames(path, target_fps=1.0 / every_s):
        fn = f"{vid_id}_f{idx:06d}.jpg"
        cv2.imwrite(str(out / fn), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
        rows.append(dict(arquivo=fn, video=vid_id, frame=idx, t_s=round(float(t), 3)))
    df = pd.DataFrame(rows)
    df.to_csv(out / "indice_quadros.csv", index=False)
    return df


def _frame_rows_multi(idx, t, frame, detector, segmenter, prompt, mode, mask_dir):
    """Todas as detecções do quadro: máscara de cada uma em f<quadro>_d<k>.png; uma linha por quadro.
    `caixas` guarda a caixa e a confiança de TODAS as detecções (também as sem máscara), para o vídeo de saída."""
    dets = detector.detect_all(frame) if hasattr(detector, "detect_all") else [d for d in [detector(frame)] if d is not None]
    lista = []
    for det in dets:
        m = det.mask
        if m is None:
            m = segment_in_box(frame, det.box, segmenter, prompt) if segmenter is not None else box_mask(frame.shape, det.box)
        if m is None:
            continue
        m = postprocess(m, mode)
        if not m.any():
            continue
        k = len(lista)
        cv2.imwrite(str(mask_dir / f"f{idx:06d}_d{k}.png"), m.astype(np.uint8) * 255)
        x1, y1, x2, y2 = det.box
        lista.append(dict(k=k, conf=None if det.conf is None else float(det.conf),
                          box_area_px=float((x2 - x1) * (y2 - y1)), mask_area_px=int(m.sum())))
    caixas = [dict(box=[float(v) for v in d.box], conf=None if d.conf is None else float(d.conf)) for d in dets]
    return dict(frame=idx, t_s=round(float(t), 4), n_det=len(lista), dets=lista, caixas=caixas)


def process_video_multi(path, detector, out_dir, segmenter=None, target_fps=5, t0=0.0, t1=None,
                        prompt="interior", mode="largest", ident=None):
    """Como process_video, mas guarda TODAS as detecções de cada quadro (várias plumas). Cache com identidade."""
    out = Path(out_dir)
    mask_dir = out / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    cache, idf = out / "frames_multi.jsonl", out / "identidade.json"
    if ident is None:
        raise ValueError("process_video_multi exige ident=cache_identity(...).")
    if idf.exists() and json.loads(idf.read_text()) != ident:
        raise ValueError(f"{out} contém máscaras de outro vídeo/configuração.")
    done = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            # "caixas" (todas as detecções, para o vídeo de saída) entrou na E3: linha antiga é refeita
            if "caixas" in r and all((mask_dir / f"f{r['frame']:06d}_d{d['k']}.png").exists() for d in r["dets"]):
                done[r["frame"]] = r
    keep = {f"f{r['frame']:06d}_d{d['k']}.png" for r in done.values() for d in r["dets"]}
    for f in mask_dir.glob("f*.png"):
        if f.name not in keep:
            f.unlink()
    cache.write_text("".join(json.dumps(r) + "\n" for r in done.values()))
    idf.write_text(json.dumps(ident, indent=1, sort_keys=True))
    rows = []
    with open(cache, "a") as fh:
        for idx, t, frame in iter_frames(path, target_fps, t0, t1):
            if idx in done:
                rows.append(done[idx])
                continue
            r = _frame_rows_multi(idx, t, frame, detector, segmenter, prompt, mode, mask_dir)
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            rows.append(r)
    return rows


def _salvar_plumas(mascaras, pastas_por_quadro, ids_chamines, tempos, trecho_de, extras):
    """Grava cada (quadro, pluma) em <cache do trecho>/plumas/f<quadro>_<id>.png e monta a tabela por pluma.

    Chaminés sem máscara num quadro ganham linha detected=False (lacuna visível); plumas sem chaminé (P#)
    só aparecem onde foram vistas.
    """
    for d in set(pastas_por_quadro.values()):
        (d / "plumas").mkdir(parents=True, exist_ok=True)
        for f in (d / "plumas").glob("f*.png"):
            f.unlink()
    rows = []
    quadros = sorted(pastas_por_quadro)
    ids = list(ids_chamines) + sorted({pid for _, pid in mascaras if pid not in ids_chamines},
                                      key=lambda x: (len(x), x))
    for q in quadros:
        for pid in ids:
            m = mascaras.get((q, pid))
            if m is None and pid not in ids_chamines:
                continue
            row = dict(frame=q, t_s=tempos[q], trecho=trecho_de[q], pluma=pid, detected=m is not None,
                       mask_area_px=0, box_area_px=0, arquivo=None, **extras.get((q, pid), {}))
            if m is not None:
                arq = pastas_por_quadro[q] / "plumas" / f"f{q:06d}_{pid}.png"
                cv2.imwrite(str(arq), m.astype(np.uint8) * 255)
                ys, xs = np.nonzero(m)
                row.update(mask_area_px=int(m.sum()), box_area_px=float((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)),
                           arquivo=str(arq))
            rows.append(row)
    return pd.DataFrame(rows)


def process_segments(path, trechos, detector, results_dir, segmenter=None, target_fps=5, prompt="interior",
                     mode="largest", ident_params=None, chamines=None, fontes_de=None, zoom_de=None, assoc=None):
    """Modo quadro a quadro, várias plumas: detecções de cada trecho (cache próprio) + identidade das plumas.

    chamines: lista de ids (a 1ª é a principal); fontes_de(q) -> {id: (x, y)} topo de cada chaminé no quadro q
    (padrão: fonte_xy_px do trecho para a 1ª chaminé); assoc: parâmetros de plumas.identificar.
    Devolve (df, pastas, eventos): df com uma linha por (quadro, pluma) e a coluna `arquivo` da máscara.
    """
    from .plumas import identificar

    chamines = list(chamines or ["C1"])
    dets, pastas, tempos, trecho_de = [], {}, {}, {}
    for i, tr in enumerate(trechos):
        ident = cache_identity(path, fps_analise=target_fps, t0_s=tr["t0_s"], t1_s=tr["t1_s"], multi=True,
                               **(ident_params or {}))
        d = cache_dir(results_dir, ident)
        for r in process_video_multi(path, detector, d, segmenter, target_fps, tr["t0_s"], tr["t1_s"], prompt, mode, ident):
            q = int(r["frame"])
            ms = [load_mask_file(d / "masks" / f"f{q:06d}_d{x['k']}.png") for x in r["dets"]]
            dets.append((q, r["t_s"], ms))
            pastas[q], tempos[q], trecho_de[q] = d, r["t_s"], i
    if fontes_de is None:
        def fontes_de(q):
            fx = trechos[trecho_de[q]].get("fonte_xy_px")
            return {chamines[0]: fx} if fx else {}
    mascaras, eventos = identificar(dets, fontes_de, zoom_de, **(assoc or {}))
    return _salvar_plumas(mascaras, pastas, chamines, tempos, trecho_de,
                          _extras(mascaras, pastas, chamines, trechos, trecho_de, fontes_de, zoom_de)), pastas, eventos


def _extras(mascaras, pastas, chamines, trechos, trecho_de, fontes_de, zoom_de):
    """zoom e topo da chaminé (NaN para plumas sem chaminé) de cada (quadro, pluma)."""
    ids = set(chamines) | {pid for _, pid in mascaras}
    out = {}
    for q in pastas:
        f = fontes_de(q) if fontes_de else {}
        z = zoom_de(q) if zoom_de else float(trechos[trecho_de[q]].get("zoom", 1.0))
        for pid in ids:
            fx, fy = f.get(pid) or (np.nan, np.nan)
            out[(q, pid)] = dict(zoom=z, fonte_x=float(fx), fonte_y=float(fy))
    return out


def load_mask_file(p):
    """Máscara de um arquivo PNG (None se não existir)."""
    p = Path(p)
    if not p.exists():
        return None
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    return None if m is None else m > 0


def sampled_indices(path, target_fps=None, t0=0.0, t1=None):
    """Índices dos quadros que iter_frames(path, target_fps, t0, t1) devolveria, sem decodificar o vídeo."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    step = max(1, int(round(fps / target_fps))) if target_fps else 1
    return [i for i in range(0, n, step) if i / fps >= t0 and (t1 is None or i / fps <= t1)], step
