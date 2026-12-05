"""Topo da chaminé marcado pelo usuário (05/12/2026): topo.json, lógica da janela (eventos sintéticos, backend Agg)
e integração em pluma.rodar.preparar (1ª execução marca; 2ª usa o arquivo e não pergunta)."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import yaml
from matplotlib.backend_bases import KeyEvent, MouseEvent

from pluma import topo_interativo as ti


@pytest.fixture
def pasta_topo(tmp_path, monkeypatch):
    """topo.json num diretório temporário (não toca em data/sementes do projeto)."""
    monkeypatch.setattr(ti, "caminho", lambda root, video: tmp_path / "sementes" / f"{__import__('pathlib').Path(video).stem}" / "topo.json")
    return tmp_path


def test_salvar_e_ler(pasta_topo):
    p = ti.salvar("/raiz", "data/v.mp4", (101.26, 50.0), 320, 180, 12, fps=6, video_sha="abc", candidatos=[(90, 40)], motivo_automatico="falhou")
    d = json.loads(p.read_text())
    assert d["origem"] == "marcado pelo usuário" and d["topo_xy_px"] == [101.3, 50.0] and d["quadro"] == 12 and d["t_s"] == 2.0
    assert d["marcado_em"][:4].isdigit() and d["candidatos_automaticos"] == [[90.0, 40.0]]
    salvo, motivo = ti.ler("/raiz", "data/v.mp4", 320, 180, 12, "abc")
    assert motivo == "ok" and salvo["topo_xy_px"] == [101.3, 50.0]


@pytest.mark.parametrize("muda, trecho", [(dict(W=640), "resolução"), (dict(sha="xyz"), "outro vídeo"),
                                          (dict(quadro=30), "trechos mudaram")])
def test_ler_recusa_topo_de_outro_video(pasta_topo, muda, trecho):
    ti.salvar("/raiz", "v.mp4", (100, 50), 320, 180, 12, video_sha="abc")
    a = dict(W=320, sha="abc", quadro=12) | muda
    salvo, motivo = ti.ler("/raiz", "v.mp4", a["W"], 180, a["quadro"], a["sha"])
    assert salvo is None and trecho in motivo


def test_ler_sem_arquivo(pasta_topo):
    assert ti.ler("/raiz", "nada.mp4", 320, 180, 0) == (None, "não há topo marcado")


def test_sem_display_nao_ha_tela(monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    b, motivo = ti.tem_tela()
    assert b is None and "sem display" in motivo


# ----------------------------------------------------------------------------- lógica da janela (eventos sintéticos)
def _marcador(candidatos=()):
    fig, ax = plt.subplots()
    fim = []
    m = ti.Marcador(fig, ax, np.zeros((180, 320, 3), np.uint8), candidatos, ao_terminar=fim.append)
    fig.canvas.draw()
    return fig, ax, m, fim


def _clique(fig, ax, x, y, botao=1):
    X, Y = ax.transData.transform((x, y))
    fig.canvas.callbacks.process("button_press_event", MouseEvent("button_press_event", fig.canvas, X, Y, botao))


def _tecla(fig, k):
    fig.canvas.callbacks.process("key_press_event", KeyEvent("key_press_event", fig.canvas, k, 10, 10))


def test_clique_enter_confirma():
    fig, ax, m, fim = _marcador()
    _clique(fig, ax, 200, 60)
    assert m.ponto == pytest.approx((200, 60), abs=1)
    _tecla(fig, "enter")                       # 1º Enter: mostra o ponto ampliado e pede confirmação
    assert m.estado == "confirmar" and m.resultado is None and not fim
    assert ax.get_xlim()[1] - ax.get_xlim()[0] == pytest.approx(2 * ti.ZOOM_CONFIRMA_PX)
    _clique(fig, ax, 10, 10)                   # na confirmação o clique não muda o ponto
    _tecla(fig, "enter")                       # 2º Enter: confirmado
    assert m.resultado == pytest.approx((200, 60), abs=1) and fim == [m]
    plt.close(fig)


def test_marcar_de_novo_e_cancelar():
    fig, ax, m, fim = _marcador()
    _tecla(fig, "enter")                       # Enter sem ponto: nada
    assert m.estado == "marcar"
    _clique(fig, ax, 50, 50)
    _tecla(fig, "enter")
    _tecla(fig, "r")                           # marcar de novo
    assert m.estado == "marcar" and ax.get_xlim()[1] - ax.get_xlim()[0] > 300
    _clique(fig, ax, 120, 90)
    assert m.ponto == pytest.approx((120, 90), abs=1)
    _tecla(fig, "escape")
    assert m.cancelado and m.resultado is None and fim == [m]
    plt.close(fig)


def test_candidato_pela_tecla_e_clique_direito_ignorado():
    fig, ax, m, _ = _marcador(candidatos=[(30, 40), (250, 100)])
    _clique(fig, ax, 100, 100, botao=3)
    assert m.ponto is None
    _tecla(fig, "2")
    assert m.ponto == (250.0, 100.0)
    plt.close(fig)


def test_roda_do_mouse_aproxima_em_volta_do_cursor():
    fig, ax, m, _ = _marcador()
    w0 = np.diff(ax.get_xlim())[0]
    X, Y = ax.transData.transform((160, 90))
    fig.canvas.callbacks.process("scroll_event", MouseEvent("scroll_event", fig.canvas, X, Y, "up", step=1))
    assert np.diff(ax.get_xlim())[0] == pytest.approx(w0 / 1.25)
    plt.close(fig)


# ----------------------------------------------------------------------------- integração em pluma.rodar.preparar
@pytest.fixture
def video_sem_topo(tmp_path):
    import cv2

    p = tmp_path / "chamine_x.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 5, (320, 180))
    rng = np.random.default_rng(0)
    for _ in range(25):
        w.write(rng.integers(0, 255, (180, 320, 3), dtype=np.uint8))
    w.release()
    cfg = dict(modo="video", video=dict(arquivo=str(p), fps_analise=1, trechos=[dict(t0_s=1.0, t1_s=4.0)]),
               chamine=dict(topo_xy_px=None, base_xy_px=[100, 170]), superres=dict(modo="nunca"),
               deteccao=dict(detector="fundo"))
    c = tmp_path / "cfg.yaml"
    c.write_text(yaml.safe_dump(cfg))
    return c


def test_preparar_marca_grava_e_depois_nao_pergunta(video_sem_topo, pasta_topo, monkeypatch):
    from pluma import fonte_auto, rodar

    monkeypatch.setattr(fonte_auto, "estimar_topo", lambda *a, **k: (None, dict(motivo="região persistente vazia")))
    monkeypatch.setattr(ti, "tem_tela", lambda: ("QtAgg", "ok"))
    perguntas = []
    monkeypatch.setattr(ti, "marcar_janela", lambda q, c, t, b: perguntas.append(q.shape) or (210.0, 33.0))
    texto_cfg = video_sem_topo.read_text()
    ef, pasta, dec = rodar.preparar(video_sem_topo, pasta_topo / "exec1", detector=False)
    assert perguntas == [(180, 320, 3)]                                  # 1º quadro do 1º trecho
    assert yaml.safe_load(ef.read_text())["chamine"]["topo_xy_px"] == [210.0, 33.0]
    assert video_sem_topo.read_text() == texto_cfg                       # config do usuário intacta
    assert any("MARCADO PELO USUÁRIO" in x for x in dec["decisoes"]) and dec["topo"]["origem"] == "marcado pelo usuário"
    assert (pasta / "topo_marcado.png").exists()
    salvo = json.loads(ti.caminho(None, "chamine_x.mp4").read_text())
    assert salvo["quadro"] == 5 and salvo["topo_xy_px"] == [210.0, 33.0]  # t0 = 1 s a 5 fps
    # 2ª execução: usa o topo.json, não estima nem pergunta
    monkeypatch.setattr(fonte_auto, "estimar_topo", lambda *a, **k: pytest.fail("não devia estimar"))
    monkeypatch.setattr(ti, "marcar_janela", lambda *a: pytest.fail("não devia perguntar"))
    ef2, _, dec2 = rodar.preparar(video_sem_topo, pasta_topo / "exec2", detector=False)
    assert yaml.safe_load(ef2.read_text())["chamine"]["topo_xy_px"] == [210.0, 33.0]
    assert any("MARCADO PELO USUÁRIO" in x for x in dec2["decisoes"])
    assert json.loads((pasta_topo / "exec2" / "decisoes.json").read_text())["topo"]["origem"] == "marcado pelo usuário"


def test_preparar_sem_tela_ou_cancelado_para_como_antes(video_sem_topo, pasta_topo, monkeypatch):
    from pluma import fonte_auto, rodar

    monkeypatch.setattr(fonte_auto, "estimar_topo", lambda *a, **k: (None, dict(motivo="região persistente vazia")))
    monkeypatch.setattr(ti, "tem_tela", lambda: (None, "sem display"))
    with pytest.raises(SystemExit, match="preencha chamine.topo_xy_px"):
        rodar.preparar(video_sem_topo, pasta_topo / "e1", detector=False)
    monkeypatch.setattr(ti, "tem_tela", lambda: ("QtAgg", "ok"))
    monkeypatch.setattr(ti, "marcar_janela", lambda *a: None)          # Esc
    with pytest.raises(SystemExit, match="preencha chamine.topo_xy_px"):
        rodar.preparar(video_sem_topo, pasta_topo / "e2", detector=False)
    assert not ti.caminho(None, "chamine_x.mp4").exists()
    with pytest.raises(ti.TopoAusente) as e:                           # notebook: leva o quadro e a função de gravar
        rodar.preparar(video_sem_topo, pasta_topo / "e3", detector=False, interativo="notebook")
    e.value.salvar((5, 6))
    assert json.loads(ti.caminho(None, "chamine_x.mp4").read_text())["topo_xy_px"] == [5.0, 6.0]


def test_topo_simulado_por_teste_nao_vira_marcado_pelo_usuario(video_sem_topo, pasta_topo, monkeypatch):
    from pluma import fonte_auto, rodar

    ti.salvar(None, "chamine_x.mp4", (210, 33), 320, 180, 5, simulado=True)
    assert "SIMULADO" in json.loads(ti.caminho(None, "chamine_x.mp4").read_text())["origem"]
    monkeypatch.setattr(fonte_auto, "estimar_topo", lambda *a, **k: pytest.fail("não devia estimar"))
    _, _, dec = rodar.preparar(video_sem_topo, pasta_topo / "e", detector=False)
    assert not any("MARCADO PELO USUÁRIO" in x for x in dec["decisoes"])
    assert any("SIMULADO" in x for x in dec["decisoes"]) and any("SIMULADO" in a for a in dec["avisos"])
    assert "SIMULADO" in dec["topo"]["origem"]
