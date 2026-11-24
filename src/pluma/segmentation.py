"""Detecção (YOLO) e segmentação (SAM 2) da pluma, mais um baseline clássico para câmera fixa."""
from __future__ import annotations

import base64
import time
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi


@dataclass
class Detection:
    box: tuple  # x1, y1, x2, y2 (px)
    conf: float
    mask: np.ndarray | None = None  # preenchido se o detector já segmenta (YOLO-seg)


def _extract_predictions(api_result):
    for output in api_result.get("outputs", []):
        block = output.get("predictions", {})
        if isinstance(block, dict):
            preds = block.get("predictions", [])
            if isinstance(preds, list) and preds:
                return preds
    return []


def _melhor(dets):
    """A detecção de maior confiança (ou None): interface antiga de uma pluma só."""
    return max(dets, key=lambda d: d.conf) if dets else None


class RoboflowDetector:
    """YOLO hospedado no Roboflow (workflow). A chave vem de Secrets/variável de ambiente, nunca do código.

    detect_all devolve TODAS as caixas com confiança >= conf_min (várias plumas); __call__, só a melhor.
    """

    def __init__(self, url, api_key, timeout=120, retries=2, conf_min=0.0):
        if not url or not api_key:
            raise ValueError("Defina a URL do workflow e a chave (Secrets do Colab ou ROBOFLOW_API_KEY).")
        self.url, self.api_key, self.timeout, self.retries, self.conf_min = url, api_key, timeout, retries, conf_min

    def __call__(self, frame_rgb):
        return _melhor(self.detect_all(frame_rgb))

    def detect_all(self, frame_rgb):
        import requests

        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
        payload = {"inputs": {"image": {"type": "base64", "value": base64.b64encode(buf).decode()}}}
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        for attempt in range(self.retries + 1):
            try:
                r = requests.post(self.url, json=payload, headers=headers, timeout=self.timeout)
                r.raise_for_status()
                preds = _extract_predictions(r.json())
                break
            except Exception:
                if attempt == self.retries:
                    raise
                time.sleep(2**attempt)
        out = []
        for p in preds:
            c = float(p.get("confidence", 0))
            if c < self.conf_min:
                continue
            xc, yc, w, h = (float(p[k]) for k in ("x", "y", "width", "height"))
            out.append(Detection((xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2), c))
        return sorted(out, key=lambda d: -d.conf)


class RoboflowModeloDetector:
    """Modelo PÚBLICO hospedado no Roboflow Universe (API detect.roboflow.com/<projeto>/<versão>), ex.:
    "chimney-pgkuy/1" ou "smoke-detection-cp8ei/2". Só as classes que contêm `classe` (padrão "smoke") contam
    como pluma; as outras (chaminé, fogo, nuvem) são ignoradas. A chave vem de ROBOFLOW_API_KEY, nunca do código."""

    def __init__(self, modelo_id, api_key, classe="smoke", conf_min=0.0, timeout=120, retries=2):
        if not modelo_id or not api_key:
            raise ValueError("Defina deteccao.roboflow_modelo (projeto/versão) e ROBOFLOW_API_KEY.")
        self.modelo_id, self.api_key, self.classe = modelo_id, api_key, classe.lower()
        self.conf_min, self.timeout, self.retries = conf_min, timeout, retries

    def __call__(self, frame_rgb):
        return _melhor(self.detect_all(frame_rgb))

    def detect_all(self, frame_rgb):
        import requests

        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
        for attempt in range(self.retries + 1):
            try:
                r = requests.post(f"https://detect.roboflow.com/{self.modelo_id}",
                                  params=dict(api_key=self.api_key, confidence=int(round(100 * self.conf_min))),
                                  data=base64.b64encode(buf).decode(), timeout=self.timeout,
                                  headers={"Content-Type": "application/x-www-form-urlencoded"})
                r.raise_for_status()
                preds = r.json().get("predictions", [])
                break
            except Exception:
                if attempt == self.retries:
                    raise
                time.sleep(2**attempt)
        out = []
        for p in preds:
            c = float(p.get("confidence", 0))
            if c < self.conf_min or self.classe not in str(p.get("class", "")).lower():
                continue
            xc, yc, w, h = (float(p[k]) for k in ("x", "y", "width", "height"))
            out.append(Detection((xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2), c))
        return sorted(out, key=lambda d: -d.conf)


class UltralyticsDetector:
    """YOLO local (pesos .pt). Se o modelo for -seg, já devolve a máscara (dispensa o SAM 2)."""

    def __init__(self, weights, conf=0.25, imgsz=960, device=None):
        from ultralytics import YOLO

        self.model, self.conf, self.imgsz, self.device = YOLO(weights), conf, imgsz, device

    def __call__(self, frame_rgb):
        return _melhor(self.detect_all(frame_rgb))

    def detect_all(self, frame_rgb):
        r = self.model.predict(frame_rgb, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        H, W = frame_rgb.shape[:2]
        out = []
        for i in range(len(r.boxes)):
            x1, y1, x2, y2 = r.boxes.xyxy[i].cpu().numpy().tolist()
            mask = None
            if r.masks is not None:
                m = r.masks.data[i].cpu().numpy()
                if m.shape != (H, W):
                    m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
                mask = m.astype(bool)
            out.append(Detection((x1, y1, x2, y2), float(r.boxes.conf[i]), mask))
        return sorted(out, key=lambda d: -d.conf)


class Sam2Segmenter:
    """SAM 2 com caixa (+ pontos opcionais). Mesma chamada validada no notebook 01."""

    def __init__(self, weights="sam2.1_b.pt"):
        from ultralytics import SAM

        self.model = SAM(weights)

    def __call__(self, frame_rgb, box, points=(), labels=()):
        from PIL import Image

        H, W = frame_rgb.shape[:2]
        kw = dict(bboxes=[float(v) for v in box], verbose=False)
        if len(points):
            kw["points"] = [[list(map(float, p)) for p in points]]
            kw["labels"] = [list(labels)]
        res = self.model.predict(source=Image.fromarray(frame_rgb), **kw)
        if not res or res[0].masks is None or len(res[0].masks.data) == 0:
            return None
        m = res[0].masks.data[0].detach().cpu().numpy()
        if m.shape != (H, W):
            m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        return m.astype(bool)


_PROMPTS = {"interior": "interior", "centro": "centro", "center": "centro", "caixa": "caixa", "box": "caixa"}


def interior_point(mask):
    """Ponto mais interno da máscara (máximo da distância à borda): sempre cai DENTRO dela."""
    d = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(d)), d.shape)
    return float(x), float(y)


def segment_in_box(frame_rgb, box, segmenter, prompt="interior"):
    """Máscara do segmentador (SAM 2) dentro da caixa do detector.

    prompt:
      "caixa"    só a caixa;
      "centro"   caixa + 1 ponto positivo no centro da caixa (variante A do notebook 01). Em pluma
                 inclinada ou curva o centro cai no céu e o SAM segmenta o céu;
      "interior" (padrão) 1ª passada só com a caixa; o ponto positivo vai no ponto mais interno da
                 máscara obtida; 2ª passada com caixa + esse ponto. Garante ponto sobre a pluma, ao
                 custo de 2 chamadas. Se a 2ª passada vier vazia, fica a 1ª.
    """
    modo = _PROMPTS.get(prompt)
    if modo is None:
        raise ValueError(f"prompt {prompt!r}; opções: interior, centro, caixa")
    x1, y1, x2, y2 = box
    if modo == "caixa":
        return segmenter(frame_rgb, box, [], [])
    if modo == "centro":
        return segmenter(frame_rgb, box, [((x1 + x2) / 2, (y1 + y2) / 2)], [1])
    m0 = segmenter(frame_rgb, box, [], [])
    if m0 is None or not m0.any():
        return m0
    p = interior_point(largest_component(m0))
    m1 = segmenter(frame_rgb, box, [p], [1])
    return m1 if m1 is not None and m1.any() else m0


def box_mask(shape, box):
    m = np.zeros(shape[:2], bool)
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    m[max(y1, 0) : y2, max(x1, 0) : x2] = True
    return m


def largest_component(mask, min_hole_frac=0.002):
    """Maior componente conexo, com buracos pequenos fechados."""
    lab, n = ndi.label(mask)
    if n == 0:
        return np.zeros_like(mask, bool)
    keep = lab == (1 + int(np.argmax(ndi.sum(mask, lab, range(1, n + 1)))))
    holes = ndi.binary_fill_holes(keep) & ~keep
    hl, hn = ndi.label(holes)
    for i in range(1, hn + 1):
        if (hl == i).sum() < min_hole_frac * mask.size:
            keep |= hl == i
    return keep


def odd_kernel(frac, shape):
    n = max(3, int(round(frac * max(shape[:2]))))
    return n if n % 2 else n + 1


def clean_mask(mask, anchors=None, open_frac=0.0055, min_hole_frac=0.002):
    """Limpeza morfológica do notebook 01 (abertura + fechamento + componente ligado às âncoras).

    Não é o padrão: no notebook 01 ela reduziu o IoU de todas as variantes boas em 0,02-0,03.
    """
    H, W = mask.shape
    k = odd_kernel(open_frac, mask.shape)

    def ell(n):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))

    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, ell(k))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ell(2 * k + 1))
    lab, n = ndi.label(m)
    if n == 0:
        return np.zeros_like(mask, bool)
    keep = np.zeros(m.shape, bool)
    for x, y in anchors or []:
        l = lab[int(np.clip(y, 0, H - 1)), int(np.clip(x, 0, W - 1))]
        if l > 0:
            keep |= lab == l
    if not keep.any():
        keep = lab == (1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1)))))
    return largest_component(keep, min_hole_frac)


def postprocess(mask, mode="largest"):
    if mode == "none":
        return mask
    if mode == "largest":
        return largest_component(mask)
    if mode == "full":
        return clean_mask(mask)
    raise ValueError(mode)


class BackgroundDiffDetector:
    """Baseline clássico (câmera fixa): |quadro - fundo| > limiar. Também serve de detector no modo DEMO."""

    def __init__(self, background_rgb, tau=None, min_area_frac=1e-4):
        self.bg = cv2.GaussianBlur(background_rgb, (5, 5), 0).astype(np.float32)
        self.tau, self.min_area_frac = tau, min_area_frac

    @classmethod
    def from_video(cls, path, n=40, **kw):
        """Fundo = mediana temporal de n quadros (só funciona se a pluma se mover o bastante)."""
        cap = cv2.VideoCapture(str(path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = []
        for i in np.linspace(0, max(total - 1, 0), n).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, f = cap.read()
            if ok:
                frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        cap.release()
        return cls(np.median(np.stack(frames), axis=0).astype(np.uint8), **kw)

    def __call__(self, frame_rgb):
        """Só o maior componente (interface antiga, uma pluma)."""
        d = self._diff(frame_rgb)
        if d is None:
            return None
        m = largest_component(d)
        ys, xs = np.nonzero(m)
        return Detection((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1), 1.0, m)

    def _diff(self, frame_rgb):
        # quadro em outra resolução que o fundo (super-resolução ligada: o fundo é da resolução original): compara na
        # resolução do FUNDO (o quadro é reduzido; os detalhes inventados pela SR não viram "pluma") e amplia a máscara
        Hq, Wq = frame_rgb.shape[:2]
        Hb, Wb = self.bg.shape[:2]
        outra = (Hq, Wq) != (Hb, Wb)
        if outra:
            frame_rgb = cv2.resize(frame_rgb, (Wb, Hb), interpolation=cv2.INTER_AREA)
        d = np.abs(cv2.GaussianBlur(frame_rgb, (5, 5), 0).astype(np.float32) - self.bg).mean(axis=2)
        tau = self.tau
        if tau is None:
            from skimage.filters import threshold_otsu

            tau = max(float(threshold_otsu(d)), 8.0)
        m = d > tau
        if m.sum() < self.min_area_frac * m.size:
            return None
        if outra:
            m = cv2.resize(m.astype(np.uint8), (Wq, Hq), interpolation=cv2.INTER_NEAREST).astype(bool)
        return m

    def detect_all(self, frame_rgb):
        """Cada componente conexo com área >= min_area_frac do quadro é uma detecção (várias plumas)."""
        d = self._diff(frame_rgb)
        if d is None:
            return []
        lab, n = ndi.label(d)
        out = []
        for i in range(1, n + 1):
            m = lab == i
            if m.sum() < self.min_area_frac * m.size:
                continue
            m = largest_component(m)  # fecha buracos pequenos, como no modo antigo
            ys, xs = np.nonzero(m)
            out.append(Detection((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1), 1.0, m))
        return sorted(out, key=lambda x: -int(x.mask.sum()))


def build_detector(det: dict, video_path=None, background=None, tau=None, api_key=None, sam3_cfg=None):
    """Detector a partir da seção `deteccao` da config.

    Devolve (detector, descrição). A descrição entra na identidade do cache e no registro (§10).
    """
    from pathlib import Path

    kind = det["detector"]
    if kind == "roboflow":
        return (RoboflowDetector(det["roboflow_url"], api_key, conf_min=float(det["conf_min"])),
                dict(detector="roboflow", url=det["roboflow_url"], envio="JPEG q=92", conf_min=float(det["conf_min"])))
    if kind == "roboflow_modelo":
        return (RoboflowModeloDetector(det["roboflow_modelo"], api_key, conf_min=float(det["conf_min"])),
                dict(detector="roboflow_modelo", modelo=det["roboflow_modelo"], classe="smoke", envio="JPEG q=92",
                     conf_min=float(det["conf_min"])))
    if kind == "ultralytics":
        w = det["pesos_yolo"]
        if not w or not Path(w).exists():
            raise FileNotFoundError(f"deteccao.pesos_yolo não encontrado: {w}")
        from .registry import file_sha256

        return (UltralyticsDetector(str(w), conf=float(det["conf_min"])),
                dict(detector="ultralytics", pesos=Path(w).name, pesos_sha256_12=file_sha256(w)[:12],
                     conf_min=float(det["conf_min"])))
    if kind == "fundo":
        if background is not None:
            return (BackgroundDiffDetector(background, tau=tau),
                    dict(detector="fundo", fundo="informado", tau=None if tau is None else round(float(tau), 4)))
        return (BackgroundDiffDetector.from_video(video_path, tau=tau),
                dict(detector="fundo", fundo="mediana de 40 quadros", tau=tau))
    if kind == "sam3_texto":
        from pathlib import Path

        from .metodos_seg import Sam3TextDetector
        from .paths import project_root

        w = Path(sam3_cfg["pesos_sam3"]) if sam3_cfg else Path("sam3.pt")
        w = w if w.is_absolute() else project_root() / "modelos" / w
        texto = sam3_cfg["texto_sam3"] if sam3_cfg else "smoke"
        return (Sam3TextDetector(w, texto, conf=float(det["conf_min"])),
                dict(detector="sam3_texto", pesos=w.name, texto=texto, conf_min=float(det["conf_min"])))
    raise ValueError(f"detector desconhecido: {kind}")


def build_segmenter(sc: dict, models_dir=None):
    """Segmentador a partir da seção `segmentacao` (None se 'nenhum').

    Pesos dados só pelo nome (ex.: sam2.1_b.pt) ficam em `models_dir` (padrão: <raiz>/modelos), e não
    na pasta de onde o notebook roda; o ultralytics baixa para lá na 1ª vez.
    """
    if sc["segmentador"] == "nenhum":
        return None
    from pathlib import Path

    w = Path(sc["pesos_sam"])
    if not w.is_absolute() and w.parent == Path("."):
        from .paths import project_root

        d = Path(models_dir) if models_dir else project_root() / "modelos"
        d.mkdir(parents=True, exist_ok=True)
        w = d / w
    return Sam2Segmenter(str(w))
