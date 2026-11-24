"""Super-resolução: adaptador para o código da professora e métricas para avaliar se há mais estrutura real.

Cuidado: redes de super-resolução podem inventar textura. Por isso há (1) comparação com o
bicúbico, (2) teste de fidelidade com referência de alta resolução e (3) vorticidade (flow.py)
medida no vídeo, onde estruturas reais se movem de forma coerente entre quadros.

E5b (noite de 23→24/11/2026), na 2ª metade do arquivo:
Métodos: "bicubico" (base), "swinir" (SwinIR clássico ×4, orientado a fidelidade) e "realesrgan" (Real-ESRGAN ×4plus,
perceptual: pode inventar detalhe). Pesos dos releases oficiais no GitHub, carregados com
torch.load(weights_only=True) e montados pelo pacote spandrel (PyPI); nenhum código baixado é executado.
OpenCV dnn_superres ficou de fora: exige opencv-contrib-python, que conflita com o opencv-python instalado.

Protocolo de avaliação (§5): degradar o original (desfoque leve + redução ×4 + compressão H.264), ampliar e comparar
com o original (PSNR/SSIM no recorte da pluma, mapa de diferença, energia de alta frequência = detalhe inventado);
depois detecção/segmentação com e sem SR nas MESMAS imagens. A imagem original e a ampliada ficam ligadas
(mesmo quadro, mesma caixa, fator e método no registro).
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def upscale_bicubic(img, s):
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)


class Upscaler:
    """Envolve o código da professora: fn(quadro_rgb uint8 HxWx3) -> quadro_rgb uint8 (s*H)x(s*W)x3."""

    def __init__(self, fn, scale):
        self.fn, self.scale = fn, scale

    def __call__(self, frame_rgb):
        out = self.fn(frame_rgb)
        H, W = frame_rgb.shape[:2]
        if out.shape[:2] != (H * self.scale, W * self.scale):
            raise ValueError(f"saída {out.shape[:2]} != {(H * self.scale, W * self.scale)}")
        return out


def energy_above_nyquist(gray, s):
    """Fração da energia espectral acima da frequência de Nyquist da imagem ORIGINAL (antes do ×s).

    Interpolação não cria informação acima dela; o excedente de uma rede de SR sobre o bicúbico
    é o "detalhe novo" (real ou inventado).
    """
    g = gray.astype(float) - gray.mean()
    g = g * np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1]))
    P = np.abs(np.fft.fftshift(np.fft.fft2(g))) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(g.shape[0]))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(g.shape[1]))[None, :]
    fr = np.hypot(fx, fy)
    return float(P[fr > 0.5 / s].sum() / max(P.sum(), 1e-12))


def laplacian_var(gray, mask=None):
    lap = cv2.Laplacian(gray.astype(np.float64), cv2.CV_64F)
    return float(lap[mask].var() if mask is not None else lap.var())


def sr_fidelity(hr_rgb, upscaler, s):
    """Reduz um quadro de alta resolução por s, reconstrói e compara com o original (PSNR/SSIM)."""
    H, W = (hr_rgb.shape[0] // s) * s, (hr_rgb.shape[1] // s) * s
    hr = hr_rgb[:H, :W]
    lr = cv2.resize(hr, (W // s, H // s), interpolation=cv2.INTER_AREA)
    out = {}
    for name, rec in (("sr", upscaler(lr)), ("bicubico", upscale_bicubic(lr, s))):
        out[f"psnr_{name}"] = float(peak_signal_noise_ratio(hr, rec, data_range=255))
        out[f"ssim_{name}"] = float(structural_similarity(hr, rec, channel_axis=2, data_range=255))
    return out


def evaluate_sr_effect(hr_frames, ref_masks, segment_fn, upscaler, s):
    """Mesmo quadro, quatro entradas: alta resolução, baixa (reduzida por s), baixa+bicúbico e baixa+SR.

    `segment_fn(quadro_rgb) -> máscara bool ou None` (YOLO+SAM 2 ou YOLO-seg). Compara com a
    máscara de referência em alta resolução. `diferenca_vs_bicubico` (1 - IoU entre as máscaras
    de SR e bicúbico) indica quanto a SR altera a previsão: se for grande sem ganho de IoU,
    suspeitar de borda/detalhe artificial.
    """
    from .plume_metrics import mask_scores

    rows = []
    for k, (hr, ref) in enumerate(zip(hr_frames, ref_masks)):
        H, W = (hr.shape[0] // s) * s, (hr.shape[1] // s) * s
        hr, ref = hr[:H, :W], ref[:H, :W]
        lr = cv2.resize(hr, (W // s, H // s), interpolation=cv2.INTER_AREA)
        masks = {}
        for name, img in (("alta resolução", hr), ("baixa resolução", lr),
                          ("baixa + bicúbico", upscale_bicubic(lr, s)), ("baixa + SR", upscaler(lr))):
            m = segment_fn(img)
            if m is not None and m.shape != (H, W):
                m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
            masks[name] = m
            sc = mask_scores(m, ref) if m is not None else dict(IoU=0.0, precisao=0.0, recall=0.0)
            rows.append(dict(quadro=k, variante=name, detectou=bool(m is not None and m.any()),
                             area_px=int(m.sum()) if m is not None else 0, **sc))
        a, b = masks["baixa + SR"], masks["baixa + bicúbico"]
        if a is not None and b is not None:
            rows[-1]["diferenca_vs_bicubico"] = 1 - float((a & b).sum() / max((a | b).sum(), 1))
    return pd.DataFrame(rows)


# ======================================================================= E5b: modelos públicos e protocolo
PESOS = {
    "swinir": dict(arquivo="001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth",
                   url="https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth",
                   sha256="4e78e33f22c1aa8a773db0cf4a7381bae97c2362c717f155439ebc690cbd9215"),
    "realesrgan": dict(arquivo="RealESRGAN_x4plus.pth",
                       url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
                       sha256="4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1"),
}
METODOS = ("bicubico", "swinir", "realesrgan")


def carregar(metodo, pasta_modelos):
    """Modelo spandrel (CPU, eval) com o state_dict lido por torch.load(weights_only=True). Confere o SHA-256."""
    import hashlib

    import torch
    from spandrel import ModelLoader

    info = PESOS[metodo]
    p = Path(pasta_modelos) / info["arquivo"]
    if not p.exists():
        raise FileNotFoundError(f"pesos de {metodo} ausentes: baixe {info['url']} para {p}")
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if h != info["sha256"]:
        raise ValueError(f"SHA-256 de {p.name} não confere ({h[:12]}…): arquivo diferente do release oficial.")
    sd = torch.load(p, map_location="cpu", weights_only=True)
    m = ModelLoader().load_from_state_dict(sd)
    m.eval()
    return m


def ampliar(rgb, metodo="bicubico", modelo=None, escala=4, tile=64, sobra=8):
    """Imagem RGB uint8 ampliada ×escala. Modelos em blocos tile×tile com sobreposição `sobra` (memória limitada)."""
    H, W = rgb.shape[:2]
    if metodo == "bicubico":
        return cv2.resize(rgb, (W * escala, H * escala), interpolation=cv2.INTER_CUBIC)
    import torch

    x = torch.from_numpy(rgb.astype(np.float32) / 255).permute(2, 0, 1)[None]
    out = torch.zeros(1, 3, H * escala, W * escala)
    peso = torch.zeros_like(out)
    passo = tile - 2 * sobra
    with torch.no_grad():
        for y0 in range(0, max(H - 2 * sobra, 1), passo):
            for x0 in range(0, max(W - 2 * sobra, 1), passo):
                ya, xa = min(y0, max(H - tile, 0)), min(x0, max(W - tile, 0))
                b = x[..., ya:ya + tile, xa:xa + tile]
                y = modelo(b).clamp(0, 1)
                out[..., ya * escala:(ya + b.shape[2]) * escala, xa * escala:(xa + b.shape[3]) * escala] += y
                peso[..., ya * escala:(ya + b.shape[2]) * escala, xa * escala:(xa + b.shape[3]) * escala] += 1
    return (out / peso.clamp(min=1))[0].permute(1, 2, 0).numpy().__mul__(255).round().clip(0, 255).astype(np.uint8)


def degradar(rgb, fator=4, sigma=0.8):
    """Desfoque gaussiano leve + redução por área (simula captura de baixa resolução)."""
    H, W = rgb.shape[:2]
    b = cv2.GaussianBlur(rgb, (0, 0), sigma) if sigma else rgb
    return cv2.resize(b, (W // fator, H // fator), interpolation=cv2.INTER_AREA)


def comprimir_h264(quadros, crf=28, fps=5):
    """Passa a lista de quadros RGB por H.264 (libx264, yuv420p) e devolve os quadros decodificados (compressão realista)."""
    from .saida_video import ffmpeg_exe

    H, W = quadros[0].shape[:2]
    Hp, Wp = H + H % 2, W + W % 2
    with tempfile.TemporaryDirectory() as d:
        mp4 = Path(d) / "c.mp4"
        cmd = [ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{Wp}x{Hp}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), str(mp4)]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for q in quadros:
            p.stdin.write(np.ascontiguousarray(cv2.copyMakeBorder(q, 0, Hp - H, 0, Wp - W, cv2.BORDER_REPLICATE)).tobytes())
        p.stdin.close()
        if p.wait():
            raise RuntimeError("ffmpeg falhou na compressão H.264")
        cap, out = cv2.VideoCapture(str(mp4)), []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)[:H, :W])
        cap.release()
    return out


def metricas(sr, hr):
    """PSNR e SSIM (luminância) e razão de energia de alta frequência sr/hr (Laplaciano): > 1 = detalhe a mais
    (possível invenção), < 1 = suavizado."""
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    a = cv2.cvtColor(sr, cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(hr, cv2.COLOR_RGB2GRAY)
    ea = float(cv2.Laplacian(a, cv2.CV_32F).var())
    eb = float(cv2.Laplacian(b, cv2.CV_32F).var())
    return dict(psnr=float(peak_signal_noise_ratio(b, a, data_range=255)), ssim=float(structural_similarity(b, a, data_range=255)),
                alta_freq_razao=ea / eb if eb > 0 else np.nan)


def regiao(caixa, shape, margem=0.15, multiplo=4):
    """Caixa dilatada por `margem` (fração), recortada ao quadro e alinhada a `multiplo` px (fator da SR)."""
    H, W = shape[:2]
    x1, y1, x2, y2 = caixa
    dx, dy = margem * (x2 - x1), margem * (y2 - y1)
    x1, y1 = max(0, int(x1 - dx)) // multiplo * multiplo, max(0, int(y1 - dy)) // multiplo * multiplo
    x2, y2 = min(W, int(np.ceil((x2 + dx) / multiplo) * multiplo)), min(H, int(np.ceil((y2 + dy) / multiplo) * multiplo))
    return x1, y1, x2, y2


def precisa_sr(menor_lado_pluma_px, largura_video_px, limiar_pluma_px=64, limiar_video_px=640):
    """Regra do modo `auto`: SR quando a pluma tem menor lado < limiar_pluma_px OU o vídeo tem largura < limiar_video_px.
    Os limiares são declarados na config e justificados pelos testes da F3 (docs/metodologia.md)."""
    return bool(menor_lado_pluma_px < limiar_pluma_px or largura_video_px < limiar_video_px)


class DetectorComSR:
    """Super-resolução ANTES da detecção (E5b), como um detector: (1) bicúbico ×fator do quadro inteiro (barato) para
    achar a região da pluma; (2) SR (`metodo`) só nessa região, colada no bicúbico; (3) detecção e segmentação (SAM 2
    na caixa) na imagem ampliada; (4) caixa e MÁSCARA devolvidas na resolução ORIGINAL (Detection.mask preenchida, que
    o pipeline usa no lugar de segmentar de novo). Sem detecção no passo (1), devolve o detector puro no original.
    `ultimo` guarda a região, o método e o tempo da última chamada (registro: original e ampliada ligadas)."""

    def __init__(self, detector, modelo, segmentador=None, prompt="interior", fator=4, margem=0.10, metodo="swinir"):
        self.det, self.modelo, self.seg, self.prompt = detector, modelo, segmentador, prompt
        self.fator, self.margem, self.metodo = fator, margem, metodo
        self.ultimo = None

    def __call__(self, frame_rgb):
        ds = self.detect_all(frame_rgb)
        return max(ds, key=lambda d: d.conf) if ds else None

    def detect_all(self, frame_rgb):
        import time

        from .segmentation import Detection, segment_in_box

        F = self.fator
        H, W = frame_rgb.shape[:2]
        base = ampliar(frame_rgb, "bicubico", escala=F)
        d0 = self.det.detect_all(base)
        if not d0:
            self.ultimo = dict(aplicado=False, motivo="sem detecção no bicúbico")
            return self.det.detect_all(frame_rgb)
        b = max(d0, key=lambda d: d.conf).box
        x1, y1, x2, y2 = regiao([v / F for v in b], frame_rgb.shape, margem=self.margem, multiplo=1)
        t = time.time()
        img = base.copy()
        img[y1 * F:y2 * F, x1 * F:x2 * F] = ampliar(frame_rgb[y1:y2, x1:x2], self.metodo, self.modelo, F)
        self.ultimo = dict(aplicado=True, metodo=self.metodo, fator=F, regiao_original=[x1, y1, x2, y2], tempo_s=time.time() - t)
        out = []
        for d in self.det.detect_all(img):
            m = None
            if self.seg is not None:
                mm = segment_in_box(img, d.box, self.seg, self.prompt)
                m = None if mm is None else cv2.resize(mm.astype(np.uint8), (W, H), interpolation=cv2.INTER_AREA) > 0
            out.append(Detection(tuple(v / F for v in d.box), d.conf, m))
        return sorted(out, key=lambda d: -d.conf)


def decidir(modo, menor_lado_pluma_px, limiar_pluma_px=64):
    """modo "sempre" | "nunca" | "auto" (SR quando o lado menor da pluma < limiar_pluma_px). Devolve (aplica, motivo)."""
    if modo == "sempre":
        return True, "superres.modo = sempre"
    if modo == "nunca":
        return False, "superres.modo = nunca"
    if menor_lado_pluma_px is None or not np.isfinite(menor_lado_pluma_px):
        return False, "auto: tamanho da pluma desconhecido (sem detecção inicial): sem SR"
    if menor_lado_pluma_px < limiar_pluma_px:
        return True, f"auto: pluma com lado menor {menor_lado_pluma_px:.0f} px < {limiar_pluma_px} px"
    return False, f"auto: pluma com lado menor {menor_lado_pluma_px:.0f} px >= {limiar_pluma_px} px (SR não melhorou nos testes)"
