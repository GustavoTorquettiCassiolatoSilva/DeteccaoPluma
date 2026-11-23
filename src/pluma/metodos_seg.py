"""Métodos alternativos de segmentação, comparados com o pipeline YOLO + SAM 2 quadro a quadro (etapa E2).

- SAM 2 em modo VÍDEO: inicia com uma máscara de referência num quadro-semente e propaga pelo trecho
  (memória temporal do SAM 2). Não usa o YOLO depois da semente.
- SAM 3 com prompt de TEXTO ("smoke"): segmenta sem cliques e sem YOLO; também serve de detector (caixa
  = envoltória da máscara). Pesos sam3.pt vêm do Hugging Face (facebook/sam3, acesso sob licença).
- Limiar de escurecimento: fumaça ESCURA contra céu claro (Otsu acima do topo da chaminé, componente
  ligado à chaminé). Só REFERÊNCIA: falha em pluma branca de vapor (notebook 01) e com objetos escuros.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

from .segmentation import Detection, largest_component


def iou(a, b):
    """IoU entre máscaras; None (sem previsão) conta como máscara vazia."""
    a = np.zeros_like(b, bool) if a is None else a.astype(bool)
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def dark_smoke_mask(frame_rgb, source_xy, raio_semente_px=12, margem_abaixo_px=0):
    """Fumaça mais escura que o céu: limiar de Otsu nas linhas acima do topo da chaminé.

    Fica só o componente escuro que encosta numa semente logo acima da chaminé (exclui árvores, prédios
    e outras regiões escuras desconexas). Devolve a máscara (pode ser vazia).
    """
    from skimage.filters import threshold_otsu

    g = cv2.GaussianBlur(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY), (5, 5), 0).astype(np.float32)
    H, W = g.shape
    sx, sy = (int(round(v)) for v in source_xy)
    y_lim = int(np.clip(sy + margem_abaixo_px, 1, H))
    acima = g[:y_lim]
    thr = float(threshold_otsu(acima))
    escuro = np.zeros((H, W), bool)
    escuro[:y_lim] = acima < thr
    semente = np.zeros((H, W), bool)
    yy, xx = np.ogrid[:H, :W]
    semente[((xx - sx) ** 2 + (yy - (sy - raio_semente_px)) ** 2) <= raio_semente_px**2] = True
    lab, n = ndi.label(escuro)
    ids = np.unique(lab[semente & escuro])
    ids = ids[ids > 0]
    if not len(ids):
        return np.zeros((H, W), bool)
    return largest_component(np.isin(lab, ids))


def _clip(video, quadros, destino, fps_saida=10.0):
    """Grava os `quadros` (lista de índices, em qualquer ordem, inclusive decrescente) num mp4 temporário."""
    cap = cv2.VideoCapture(str(video))
    lo, hi = min(quadros), max(quadros)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(lo))
    precisa, guardados = set(quadros), {}
    for i in range(int(lo), int(hi) + 1):
        ok, bgr = cap.read()
        if not ok:
            break
        if i in precisa:
            guardados[i] = bgr
    cap.release()
    gravados = [q for q in quadros if q in guardados]
    if gravados:
        out = cv2.VideoWriter(str(destino), cv2.VideoWriter_fourcc(*"mp4v"), fps_saida, guardados[gravados[0]].shape[1::-1])
        for q in gravados:
            out.write(guardados[q])
        out.release()
    return gravados


def sam2_video_propagate(video, quadro_semente, quadro_fim, mascara_semente, pesos, imgsz=1024, passo=3):
    """SAM 2 em modo vídeo: máscara no quadro-semente, propagada até `quadro_fim` (inclusive).

    quadro_fim < quadro_semente = propaga PARA TRÁS (clipe em ordem reversa: o SAM 2 do ultralytics só anda
    para frente). passo: 1 a cada `passo` quadros (3 = 10 fps num vídeo de 30 fps; ~6,5 s por quadro na CPU).
    Devolve {quadro: máscara}, incluindo a semente. Avaliar só nos OUTROS quadros.
    """
    from ultralytics.models.sam import SAM2VideoPredictor

    s, f = int(quadro_semente), int(quadro_fim)
    quadros = list(range(s, f + 1, passo)) if f >= s else list(range(s, f - 1, -passo))
    H, W = mascara_semente.shape
    if len(quadros) == 1:
        return {s: mascara_semente.astype(bool)}
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "trecho.mp4"
        idx = _clip(video, quadros, clip)
        pred = SAM2VideoPredictor(overrides=dict(conf=0.25, task="segment", mode="predict", imgsz=imgsz,
                                                 model=str(pesos), save=False, verbose=False))
        out = {}
        for k, r in enumerate(pred(source=str(clip), masks=[mascara_semente.astype(np.uint8)], stream=True)):
            if r.masks is None or len(r.masks.data) == 0:
                m = np.zeros((H, W), bool)
            else:
                m = r.masks.data[0].cpu().numpy()
                if m.shape != (H, W):
                    m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
                m = m.astype(bool)
            out[idx[k]] = m
        assert len(out) == len(idx), (len(out), len(idx))
    return out


def sam2_video_bidirectional(video, quadro_semente, quadro_ini, quadro_fim, mascara_semente, pesos, passo=3, imgsz=1024):
    """Propaga a semente para trás até `quadro_ini` e para frente até `quadro_fim` (a semente pode estar no meio)."""
    out = {}
    if quadro_ini < quadro_semente:
        out.update(sam2_video_propagate(video, quadro_semente, quadro_ini, mascara_semente, pesos, imgsz, passo))
    if quadro_fim > quadro_semente:
        out.update(sam2_video_propagate(video, quadro_semente, quadro_fim, mascara_semente, pesos, imgsz, passo))
    out[int(quadro_semente)] = mascara_semente.astype(bool)
    return out


class Sam3TextDetector:
    """SAM 3 com prompt de texto: devolve Detection(caixa envolvente, confiança máxima, união das máscaras).

    Substitui o YOLO (e o SAM 2) quando não há detector treinado para o caso. conf = limiar das instâncias.
    """

    def __init__(self, pesos, texto="smoke", conf=0.25):
        if not Path(pesos).exists():
            raise FileNotFoundError(f"pesos do SAM 3 não encontrados: {pesos} (baixar de huggingface.co/facebook/sam3).")
        from ultralytics.models.sam import SAM3SemanticPredictor

        self.texto, self.conf = texto, conf
        self.pred = SAM3SemanticPredictor(overrides=dict(conf=conf, task="segment", mode="predict", model=str(pesos),
                                                         half=False, save=False, verbose=False))

    def __call__(self, frame_rgb):
        self.pred.set_image(np.ascontiguousarray(frame_rgb[..., ::-1]))
        r = self.pred(text=[self.texto])[0]
        if r.masks is None or len(r.masks.data) == 0:
            return None
        H, W = frame_rgb.shape[:2]
        ms = r.masks.data.cpu().numpy().astype(bool)
        if ms.shape[1:] != (H, W):
            ms = np.stack([cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0 for m in ms])
        m = ms.any(0)
        ys, xs = np.nonzero(m)
        conf = float(r.boxes.conf.max()) if r.boxes is not None and len(r.boxes) else float("nan")
        return Detection((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1), conf, m)


def process_segments_sam2video(path, trechos, sementes_por_trecho, results_dir, pesos, target_fps=5, passo=3,
                               ident_params=None):
    """Segmentação padrão: SAM 2 em modo vídeo, uma semente por trecho, propagada para trás e para frente.

    sementes_por_trecho: lista (um por trecho) de dicts de sementes.escolher (quadro, mascara, fonte, ...).
    Grava no MESMO formato do modo quadro a quadro (masks/f<quadro>.png + frames.jsonl + identidade.json),
    então o resto do pipeline não muda. Devolve (df, pastas) como video.process_segments, com colunas extras
    origem ("semente" ou "propagada"), fonte_semente e dist_semente (quadros, com sinal).
    """
    import hashlib
    import json

    import pandas as pd

    from .video import cache_dir, cache_identity, sampled_indices

    dfs, pastas = [], {}
    for i, (tr, sem) in enumerate(zip(trechos, sementes_por_trecho)):
        quadros, step = sampled_indices(path, target_fps, tr["t0_s"], tr["t1_s"])
        if step % passo:
            raise ValueError(f"passo do vídeo ({passo}) deve dividir o passo da análise ({step} quadros).")
        s = int(sem["quadro"])
        if s not in quadros:
            raise ValueError(f"semente no quadro {s}, fora dos quadros analisados do trecho {i}.")
        h_sem = hashlib.sha256(np.packbits(sem["mascara"]).tobytes()).hexdigest()[:12]
        ident = cache_identity(path, fps_analise=target_fps, t0_s=tr["t0_s"], t1_s=tr["t1_s"], modo="sam2_video",
                               passo=passo, pesos=Path(pesos).name, semente=dict(quadro=s, fonte=sem["fonte"], mascara=h_sem),
                               **(ident_params or {}))
        d = cache_dir(results_dir, ident)
        cache, idf = d / "frames.jsonl", d / "identidade.json"
        if cache.exists() and idf.exists() and json.loads(idf.read_text()) == ident:
            df = pd.DataFrame([json.loads(x) for x in cache.read_text().splitlines()])
        else:
            (d / "masks").mkdir(parents=True, exist_ok=True)
            for f in (d / "masks").glob("f*.png"):
                f.unlink()
            prop = sam2_video_bidirectional(path, s, quadros[0], quadros[-1], sem["mascara"], pesos, passo=passo)
            fps = cv2.VideoCapture(str(path)).get(cv2.CAP_PROP_FPS) or 30.0
            rows = []
            for q in quadros:
                m = prop.get(q)
                row = dict(frame=q, t_s=round(q / fps, 4), detected=False, conf=None, box_area_px=0, mask_area_px=0,
                           origem="semente" if q == s else "propagada", fonte_semente=sem["fonte"], dist_semente=q - s)
                if m is not None and m.any():
                    cv2.imwrite(str(d / "masks" / f"f{q:06d}.png"), m.astype(np.uint8) * 255)
                    ys, xs = np.nonzero(m)
                    row.update(detected=True, box_area_px=float((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)),
                               mask_area_px=int(m.sum()))
                rows.append(row)
            df = pd.DataFrame(rows)
            cache.write_text("".join(json.dumps(r) + "\n" for r in rows))
            idf.write_text(json.dumps(ident, indent=1, sort_keys=True))
        fx, fy = tr.get("fonte_xy_px") or (np.nan, np.nan)
        df = df.assign(trecho=i, zoom=float(tr.get("zoom", 1.0)), fonte_x=fx, fonte_y=fy)
        pastas.update({int(f): d for f in df.frame})
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True), pastas
