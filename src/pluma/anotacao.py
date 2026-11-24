"""Anotação de máscaras de referência por cliques: pontos positivos/negativos e o SAM 2 desenha a máscara.

Uso no notebook (VS Code ou Jupyter, com `%matplotlib widget`, pacote ipympl):
    ui = anotacao.abrir(VIDEO, [0, 48, 96], pasta, segmentador=anotacao.Sam2Interativo(pesos))
Clique ESQUERDO = positivo (é pluma); clique DIREITO = negativo (não é pluma). Botões: positivo/negativo
(para touchpad), desfazer, limpar, salvar e seguir. Cada quadro salvo gera f<quadro>.png (máscara) e
f<quadro>.json (cliques, vídeo, data), para refazer a máscara a partir dos mesmos cliques (§10 do guia).

LIMITAÇÃO: a máscara de referência é do SAM 2 guiado por cliques, não um contorno desenhado à mão. Ela tende a
favorecer métodos baseados no SAM na comparação; quem anota deve REJEITAR (mais cliques) qualquer borda errada.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


class Sam2Interativo:
    """SAM 2 com a imagem codificada uma vez (≈5 s na CPU) e cada clique decodificado em ≈0,1 s."""

    def __init__(self, pesos):
        from ultralytics.models.sam import SAM2Predictor

        self.pred = SAM2Predictor(overrides=dict(conf=0.25, task="segment", mode="predict", imgsz=1024,
                                                 model=str(pesos), save=False, verbose=False))
        self._id = None

    def set_image(self, frame_rgb, chave=None):
        if chave is not None and chave == self._id:
            return
        self.pred.set_image(np.ascontiguousarray(frame_rgb[..., ::-1]))  # ultralytics espera BGR
        self._id = chave

    def __call__(self, pontos, rotulos, caixa=None):
        """caixa (opcional): [x1, y1, x2, y2] junto com os pontos (ajuda o SAM a cobrir objetos grandes)."""
        if not pontos:
            return None
        extra = dict(bboxes=[list(map(float, caixa))]) if caixa is not None else {}
        r = self.pred(points=[[list(map(float, p)) for p in pontos]], labels=[list(map(int, rotulos))], **extra)[0]
        if r.masks is None or len(r.masks.data) == 0:
            return None
        return r.masks.data[0].cpu().numpy().astype(bool)


class Anotacao:
    """Estado da anotação de UM quadro: cliques e máscara resultante (independente da interface)."""

    def __init__(self, frame_rgb, segmentador, quadro, chave_img=None):
        self.frame, self.seg, self.quadro = frame_rgb, segmentador, int(quadro)
        if hasattr(segmentador, "set_image"):
            segmentador.set_image(frame_rgb, chave_img)
        self.pontos, self.rotulos, self.mascara = [], [], None

    def _atualiza(self):
        m = self.seg(self.pontos, self.rotulos) if self.pontos else None
        self.mascara = None if m is None else m.astype(bool)
        return self.mascara

    def clique(self, x, y, positivo=True):
        H, W = self.frame.shape[:2]
        if not (0 <= x < W and 0 <= y < H):
            return self.mascara
        self.pontos.append((float(x), float(y)))
        self.rotulos.append(1 if positivo else 0)
        return self._atualiza()

    def desfazer(self):
        if self.pontos:
            self.pontos.pop()
            self.rotulos.pop()
        return self._atualiza()

    def limpar(self):
        self.pontos, self.rotulos = [], []
        return self._atualiza()

    def salvar(self, pasta, video=None, video_sha=None, sufixo=None):
        """Grava f<quadro>.png (máscara branca) e f<quadro>.json (cliques). Exige ao menos 1 positivo.

        sufixo: id da chaminé (semente por cliques de várias plumas) -> f<quadro>_<sufixo>.png/.json.
        """
        if self.mascara is None or not self.mascara.any() or 1 not in self.rotulos:
            raise ValueError("máscara vazia: clique ao menos um ponto positivo sobre a pluma.")
        pasta = Path(pasta)
        pasta.mkdir(parents=True, exist_ok=True)
        nome = f"f{self.quadro:06d}" + (f"_{sufixo}" if sufixo else "")
        cv2.imwrite(str(pasta / f"{nome}.png"), self.mascara.astype(np.uint8) * 255)
        meta = dict(quadro=self.quadro, pluma=sufixo, pontos=self.pontos, rotulos=self.rotulos, video=None if video is None else str(video),
                    video_sha256=video_sha, area_px=int(self.mascara.sum()), metodo="SAM 2 guiado por cliques",
                    salvo_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        (pasta / f"{nome}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
        return pasta / f"{nome}.png"


def carregar_referencias(pasta):
    """{quadro: máscara} das referências salvas em `pasta` (f<quadro>.png; ignora f<quadro>_<id>.png)."""
    import re

    out = {}
    for p in sorted(Path(pasta).glob("f*.png")):
        if re.fullmatch(r"f\d{6}", p.stem):
            out[int(p.stem[1:])] = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 0
    return out


def abrir(video, quadros, pasta, segmentador, video_sha=None, sufixo=None, titulo=None):
    """Interface de cliques (matplotlib + ipywidgets). Devolve o painel; os arquivos vão para `pasta`.

    sufixo: id da chaminé (semente de uma pluma específica) -> arquivos f<quadro>_<sufixo>.*
    """
    import ipywidgets as w
    import matplotlib.pyplot as plt

    from .video import read_frame

    quadros = [int(q) for q in quadros]
    estado = dict(i=0, an=None, positivo=True)
    feitos = ({int(p.stem[1:7]) for p in Path(pasta).glob(f"f*_{sufixo}.png")} if sufixo else
              set(carregar_referencias(pasta))) if Path(pasta).exists() else set()
    fig, ax = plt.subplots(figsize=(5, 8.5))
    fig.canvas.header_visible = False
    info = w.HTML()
    modo = w.ToggleButtons(options=["positivo (+)", "negativo (−)"], value="positivo (+)")
    b_desf, b_limp, b_salv = w.Button(description="desfazer"), w.Button(description="limpar"), w.Button(description="salvar e seguir", button_style="success")
    b_pular = w.Button(description="pular quadro")

    def desenha():
        an = estado["an"]
        ax.clear()
        ax.imshow(an.frame)
        if an.mascara is not None and an.mascara.any():
            ov = np.zeros((*an.mascara.shape, 4))
            ov[an.mascara] = (1, 0, 0, 0.35)
            ax.imshow(ov)
            ax.contour(an.mascara, [0.5], colors="yellow", linewidths=1)
        for (x, y), r in zip(an.pontos, an.rotulos):
            ax.plot(x, y, "o" if r else "X", ms=8, mfc="lime" if r else "red", mec="k")
        ax.set_title((f"{titulo} | " if titulo else "") + f"quadro {an.quadro} ({estado['i'] + 1}/{len(quadros)})", fontsize=10)
        ax.axis("off")
        fig.canvas.draw_idle()
        area = 0 if an.mascara is None else 100 * an.mascara.mean()
        info.value = (f"<b>quadro {an.quadro}</b> | {len(an.pontos)} clique(s) | máscara = {area:.1f}% do quadro | "
                      f"salvos: {sorted(feitos)}")

    def carrega():
        if estado["i"] >= len(quadros):
            info.value = f"<b>Fim.</b> Referências salvas em {pasta}: {sorted(feitos)}"
            return
        q = quadros[estado["i"]]
        info.value = f"codificando o quadro {q} (≈5 s)..."
        estado["an"] = Anotacao(read_frame(video, q), segmentador, q, chave_img=(str(video), q))
        desenha()

    def on_click(ev):
        if ev.inaxes is not ax or estado["an"] is None or ev.xdata is None:
            return
        positivo = (modo.value.startswith("positivo")) if ev.button == 1 else False
        estado["an"].clique(ev.xdata, ev.ydata, positivo)
        desenha()

    def on_desf(_):
        estado["an"].desfazer(); desenha()

    def on_limp(_):
        estado["an"].limpar(); desenha()

    def on_salv(_):
        try:
            estado["an"].salvar(pasta, video, video_sha, sufixo)
        except ValueError as e:
            info.value = f"<b style='color:red'>{e}</b>"
            return
        feitos.add(estado["an"].quadro)
        estado["i"] += 1
        carrega()

    def on_pular(_):
        estado["i"] += 1
        carrega()

    fig.canvas.mpl_connect("button_press_event", on_click)
    b_desf.on_click(on_desf); b_limp.on_click(on_limp); b_salv.on_click(on_salv); b_pular.on_click(on_pular)
    carrega()
    return w.VBox([info, modo, w.HBox([b_desf, b_limp, b_pular, b_salv]), fig.canvas])
