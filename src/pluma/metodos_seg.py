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


def _clip(video, inicio, fim, destino, passo=1):
    """Grava os quadros inicio, inicio+passo, ..., <= fim num mp4 temporário. Devolve os índices gravados."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(inicio))
    out, gravados = None, []
    for i in range(int(inicio), int(fim) + 1):
        ok, bgr = cap.read()
        if not ok:
            break
        if (i - int(inicio)) % passo:
            continue
        if out is None:
            out = cv2.VideoWriter(str(destino), cv2.VideoWriter_fourcc(*"mp4v"), fps / passo, bgr.shape[1::-1])
        out.write(bgr)
        gravados.append(i)
    cap.release()
    if out is not None:
        out.release()
    return gravados


def sam2_video_propagate(video, quadro_semente, quadro_fim, mascara_semente, pesos, imgsz=1024, passo=3):
    """SAM 2 em modo vídeo: máscara no quadro-semente, propagada até `quadro_fim` (inclusive).

    passo: usa 1 a cada `passo` quadros (3 = 10 fps num vídeo de 30 fps; ~6,5 s por quadro na CPU).
    Devolve {quadro: máscara}. A semente é a máscara de referência: avaliar só nos OUTROS quadros.
    """
    from ultralytics.models.sam import SAM2VideoPredictor

    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "trecho.mp4"
        idx = _clip(video, quadro_semente, quadro_fim, clip, passo)
        pred = SAM2VideoPredictor(overrides=dict(conf=0.25, task="segment", mode="predict", imgsz=imgsz,
                                                 model=str(pesos), save=False, verbose=False))
        out = {}
        H, W = mascara_semente.shape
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
