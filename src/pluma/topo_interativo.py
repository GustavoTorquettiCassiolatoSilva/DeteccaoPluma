"""Topo da chaminé MARCADO PELO USUÁRIO quando a estimativa automática falha ou sai INCERTA (05/12/2026).

Fluxo (chamado por `pluma.rodar.preparar`):
1. Se já existe data/sementes/<nome do vídeo>/topo.json para ESTE vídeo (mesmo sha256, resolução e quadro), ele é usado
   e nada é perguntado.
2. Senão, se a estimativa falhar ("região persistente vazia") ou sair INCERTA:
   - com tela (terminal com display e um backend gráfico do matplotlib, ex.: PyQt6): abre uma janela com o 1º quadro do
     1º trecho e os candidatos automáticos; clique onde a fumaça SAI; Enter confirma, Esc cancela; roda do mouse ou a
     caixa de zoom da barra aproximam. Depois do Enter, o ponto aparece ampliado e é preciso confirmar de novo;
   - no notebook 00 (ipympl): o mesmo, num widget, com botões (`widget`);
   - sem tela ou cancelado: comportamento antigo (para com a mensagem do que preencher, ou segue com o aviso INCERTO).
3. O ponto confirmado é gravado em topo.json (data, "marcado pelo usuário") e vira chamine.topo_xy_px só na config
   EFETIVA; o arquivo de config do usuário não é alterado.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ORIGEM = "marcado pelo usuário"
ORIGEM_SIMULADO = "SIMULADO (gravado por teste, NÃO marcado pelo usuário)"
INSTRUCAO = "Clique onde a fumaça SAI (topo da chaminé ou da chama). Enter confirma, Esc cancela."
BACKENDS = ("QtAgg", "TkAgg", "GTK4Agg", "GTK3Agg")
ZOOM_CONFIRMA_PX = 80           # meia-largura da vista ampliada na confirmação


class TopoAusente(SystemExit):
    """O topo não foi estimado e precisa ser marcado. É um SystemExit (o comando para com a mensagem, como antes);
    carrega o que o notebook precisa para abrir o widget (quadro, candidatos, onde gravar)."""

    def __init__(self, mensagem, quadro=None, candidatos=None, salvar=None, motivo=""):
        super().__init__(mensagem)
        self.mensagem, self.quadro, self.candidatos, self.salvar, self.motivo = mensagem, quadro, candidatos or [], salvar, motivo


# ---------------------------------------------------------------------------------------------- arquivo topo.json
def caminho(root, video):
    return Path(root) / "data" / "sementes" / Path(video).stem / "topo.json"


def ler(root, video, W, H, quadro, video_sha=None):
    """(dict, motivo). dict = o topo salvo, se vale para ESTE vídeo; None (e o motivo) se não existe ou não confere."""
    p = caminho(root, video)
    if not p.exists():
        return None, "não há topo marcado"
    try:
        d = json.loads(p.read_text())
        xy = [float(v) for v in d["topo_xy_px"]]
    except (ValueError, KeyError, TypeError) as e:
        return None, f"{p} ilegível ({type(e).__name__}): ignorado"
    if list(d.get("resolucao") or []) != [int(W), int(H)]:
        return None, f"{p} é de outra resolução ({d.get('resolucao')} × {[int(W), int(H)]}): ignorado"
    if video_sha and d.get("video_sha256") and d["video_sha256"] != video_sha:
        return None, f"{p} é de outro vídeo (sha256 diferente): ignorado"
    if d.get("quadro") is not None and int(d["quadro"]) != int(quadro):
        return None, (f"{p} foi marcado no quadro {d['quadro']}, mas o 1º quadro do 1º trecho agora é {quadro} (trechos "
                      "mudaram): ignorado")
    if not (0 <= xy[0] < W and 0 <= xy[1] < H):
        return None, f"{p}: ponto fora do quadro: ignorado"
    return dict(d, topo_xy_px=xy, arquivo=str(p), origem=d.get("origem") or ORIGEM_SIMULADO), "ok"


def salvar(root, video, xy, W, H, quadro, fps=None, video_sha=None, candidatos=None, motivo_automatico=None, simulado=False):
    """Grava topo.json (cria a pasta). Devolve o caminho. `simulado=True` (testes): o rótulo diz SIMULADO, e o relatório também."""
    p = caminho(root, video)
    p.parent.mkdir(parents=True, exist_ok=True)
    d = dict(topo_xy_px=[round(float(xy[0]), 1), round(float(xy[1]), 1)], origem=ORIGEM_SIMULADO if simulado else ORIGEM,
             marcado_em=datetime.now().astimezone().isoformat(timespec="seconds"), video=Path(video).name,
             video_sha256=video_sha, resolucao=[int(W), int(H)], quadro=int(quadro),
             t_s=round(quadro / fps, 3) if fps else None,
             candidatos_automaticos=[[round(float(a), 1), round(float(b), 1)] for a, b in (candidatos or [])],
             motivo_da_marcacao=motivo_automatico,
             nota="1º quadro do 1º trecho; apague este arquivo para marcar de novo")
    p.write_text(json.dumps(d, indent=1, ensure_ascii=False))
    return p


# ---------------------------------------------------------------------------------------------- tela disponível?
def tem_tela():
    """(backend, motivo). backend = nome do backend gráfico do matplotlib que abre janela aqui, ou None."""
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return None, "sem display (DISPLAY/WAYLAND_DISPLAY vazios)"
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return None, "não é um terminal interativo (entrada ou saída redirecionada)"
    mods = {"QtAgg": ("PyQt6", "PySide6", "PyQt5"), "TkAgg": ("tkinter",), "GTK4Agg": ("gi",), "GTK3Agg": ("gi",)}
    import importlib.util

    for b in BACKENDS:
        if any(importlib.util.find_spec(m) is not None for m in mods[b]):
            return b, "ok"
    return None, "sem backend gráfico no .venv (instale PyQt6: .venv/bin/pip install PyQt6==6.7.1)"


# ---------------------------------------------------------------------------------------------- lógica da marcação
class Marcador:
    """Estados: "marcar" (clique define o ponto; Enter vai para a confirmação) -> "confirmar" (vista ampliada do ponto;
    Enter grava, R volta a marcar) ; Esc cancela em qualquer estado. Teclas 1, 2, ... escolhem um candidato automático.
    Roda do mouse aproxima/afasta em volta do cursor. Independente do backend (testável com eventos sintéticos)."""

    def __init__(self, fig, ax, quadro, candidatos=(), ao_terminar=None):
        self.fig, self.ax, self.quadro = fig, ax, quadro
        self.candidatos = [tuple(map(float, c)) for c in candidatos if c is not None]
        self.ponto, self.estado, self.resultado, self.cancelado = None, "marcar", None, False
        self.ao_terminar = ao_terminar
        H, W = quadro.shape[:2]
        self.W, self.H = W, H
        ax.imshow(quadro)
        for i, (x, y) in enumerate(self.candidatos, 1):
            ax.plot(x, y, "x", color="cyan", ms=12, mew=2)
            ax.annotate(f"{i}: automático", (x, y), xytext=(8, -8), textcoords="offset points", color="cyan", fontsize=8)
        (self._marca,) = ax.plot([], [], "+", color="red", ms=22, mew=2.5)
        ax.set_axis_off()
        self._titulo()
        self._cids = [fig.canvas.mpl_connect("button_press_event", self._clique),
                      fig.canvas.mpl_connect("key_press_event", self._tecla),
                      fig.canvas.mpl_connect("scroll_event", self._roda)]

    def _titulo(self):
        if self.estado == "marcar":
            t = INSTRUCAO
            if self.candidatos:
                t += f"\nCruzes azuis = candidatos automáticos (tecla 1–{len(self.candidatos)} escolhe um)."
            t += "\nRoda do mouse ou a lupa da barra = zoom." + (f"  Marcado: ({self.ponto[0]:.0f}, {self.ponto[1]:.0f})" if self.ponto else "")
        else:
            t = (f"CONFIRA: topo em ({self.ponto[0]:.0f}, {self.ponto[1]:.0f}) — a fumaça sai daqui?\n"
                 "Enter = confirmar e gravar | R = marcar de novo | Esc = cancelar")
        self.ax.set_title(t, fontsize=9, color="black" if self.estado == "marcar" else "darkred")
        self.fig.canvas.draw_idle()

    def _modo_barra(self):
        tb = getattr(self.fig.canvas, "toolbar", None)
        return str(getattr(tb, "mode", "") or "") if tb is not None else ""

    def _clique(self, ev):
        if self.estado != "marcar" or ev.inaxes is not self.ax or ev.button != 1 or ev.xdata is None or self._modo_barra():
            return
        self._marcar(ev.xdata, ev.ydata)

    def _marcar(self, x, y):
        self.ponto = (float(np.clip(x, 0, self.W - 1)), float(np.clip(y, 0, self.H - 1)))
        self._marca.set_data([self.ponto[0]], [self.ponto[1]])
        self._titulo()

    def _tecla(self, ev):
        k = (ev.key or "").lower()
        if k == "escape":
            self.cancelado, self.resultado = True, None
            return self._fim()
        if self.estado == "marcar":
            if k.isdigit() and 1 <= int(k) <= len(self.candidatos):
                self._marcar(*self.candidatos[int(k) - 1])
            elif k == "enter" and self.ponto is not None:
                self.estado = "confirmar"
                x, y = self.ponto
                self._vista = (self.ax.get_xlim(), self.ax.get_ylim())
                self.ax.set_xlim(x - ZOOM_CONFIRMA_PX, x + ZOOM_CONFIRMA_PX)
                self.ax.set_ylim(y + ZOOM_CONFIRMA_PX, y - ZOOM_CONFIRMA_PX)
                self._titulo()
        else:
            if k == "enter":
                self.resultado = self.ponto
                return self._fim()
            if k == "r":
                self.estado = "marcar"
                self.ax.set_xlim(*self._vista[0]); self.ax.set_ylim(*self._vista[1])
                self._titulo()

    def _roda(self, ev):
        if ev.inaxes is not self.ax or ev.xdata is None:
            return
        f = 1 / 1.25 if ev.button == "up" else 1.25
        x0, x1 = self.ax.get_xlim(); y0, y1 = self.ax.get_ylim()
        self.ax.set_xlim(ev.xdata + (x0 - ev.xdata) * f, ev.xdata + (x1 - ev.xdata) * f)
        self.ax.set_ylim(ev.ydata + (y0 - ev.ydata) * f, ev.ydata + (y1 - ev.ydata) * f)
        self.fig.canvas.draw_idle()

    def _fim(self):
        for c in self._cids:
            self.fig.canvas.mpl_disconnect(c)
        self.estado = "fim"
        if self.ao_terminar:
            self.ao_terminar(self)


def marcar_janela(quadro, candidatos=(), titulo="topo da chaminé", backend=None):
    """Abre a janela e BLOQUEIA até Enter (confirmado) ou Esc/fechar. Devolve (x, y) ou None."""
    import matplotlib
    import matplotlib.pyplot as plt

    anterior = matplotlib.get_backend()
    plt.switch_backend(backend or tem_tela()[0])
    try:
        H, W = quadro.shape[:2]
        fig, ax = plt.subplots(figsize=(min(14, 11 * W / max(W, H) + 1), min(10, 9 * H / max(W, H) + 1.2)))
        try:
            fig.canvas.manager.set_window_title(f"pluma — {titulo}")
        except Exception:
            pass
        m = Marcador(fig, ax, quadro, candidatos, ao_terminar=lambda m_: plt.close(fig))
        fig.tight_layout()
        plt.show()                       # bloqueia até a janela fechar (Enter final, Esc ou o X da janela)
        return m.resultado
    finally:
        plt.close("all")
        try:
            plt.switch_backend(anterior if anterior.lower() != backend else "Agg")
        except Exception:
            plt.switch_backend("Agg")


def widget(erro: TopoAusente):
    """Notebook (ipympl): mostra o quadro com os candidatos; clique, Enter/botão "Conferir", Enter/botão "Gravar".
    Grava topo.json pela função `erro.salvar`; depois é só rodar a célula de novo."""
    import ipywidgets as w
    import matplotlib.pyplot as plt
    from IPython.display import display

    plt.ioff()
    H, W = erro.quadro.shape[:2]
    fig, ax = plt.subplots(figsize=(8, 8 * H / W + 0.8))
    msg = w.HTML(f"<b>{INSTRUCAO}</b> Motivo: {erro.motivo}")

    def terminou(m):
        if m.resultado is not None:
            p = erro.salvar(m.resultado)
            msg.value = f"<b style='color:green'>Topo gravado em {p} ({m.resultado[0]:.0f}, {m.resultado[1]:.0f}). Rode a célula de novo.</b>"
        else:
            msg.value = "<b style='color:darkred'>Cancelado: nada gravado (preencha chamine.topo_xy_px na config).</b>"

    m = Marcador(fig, ax, erro.quadro, erro.candidatos, ao_terminar=terminou)

    class _Ev:                           # os botões imitam as teclas (o foco do teclado no widget nem sempre funciona)
        def __init__(self, k): self.key = k

    b_ok, b_r, b_esc = w.Button(description="Conferir / Gravar (Enter)"), w.Button(description="Marcar de novo (R)"), w.Button(description="Cancelar (Esc)")
    b_ok.on_click(lambda _: m._tecla(_Ev("enter")))
    b_r.on_click(lambda _: m._tecla(_Ev("r")))
    b_esc.on_click(lambda _: m._tecla(_Ev("escape")))
    display(w.VBox([msg, fig.canvas, w.HBox([b_ok, b_r, b_esc])]))
    return m


def figura(quadro, xy, candidatos, caminho, marcado_em="", origem=ORIGEM):
    """topo_marcado.png: o ponto do usuário (vermelho) e os candidatos automáticos (azul), para o relatório."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 7 * quadro.shape[0] / quadro.shape[1]))
    ax.imshow(quadro)
    for x, y in candidatos or []:
        ax.plot(x, y, "x", color="cyan", ms=12, mew=2)
    ax.plot(*xy, "r+", ms=25, mew=3)
    ax.set_title(f"topo da chaminé {origem.upper() if origem == ORIGEM else origem} {tuple(round(v) for v in xy)} {marcado_em[:16]}\n"
                 "vermelho = ponto usado; azul = candidatos automáticos", fontsize=9)
    ax.axis("off")
    fig.savefig(caminho, dpi=90, bbox_inches="tight")
    plt.close(fig)
    return caminho
