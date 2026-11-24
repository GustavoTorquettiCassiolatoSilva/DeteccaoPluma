"""F9 da noite: ponto de entrada único (config efetiva) e estimativa automática do topo da chaminé."""
import numpy as np
import pytest
import yaml

from pluma import fonte_auto as fa


def cone(H=200, W=300, fonte=(250, 150), para_esquerda=True):
    """Pluma em cone: estreita na fonte (direita), larga longe dela (esquerda)."""
    yy, xx = np.mgrid[:H, :W]
    d = (fonte[0] - xx) if para_esquerda else (xx - fonte[0])
    larg = 4 + 0.35 * np.clip(d, 0, None)
    return (d >= 0) & (d <= 220) & (np.abs(yy - (fonte[1] - 0.3 * d)) <= larg)


def test_topo_pelo_eixo_acha_a_ponta_estreita():
    x, y, info = fa.topo_pelo_eixo(cone())                        # fonte em (250, 150)
    assert abs(x - 250) <= 10 and abs(y - 150) <= 10


def test_topo_pluma_vertical():
    m = np.rot90(cone(W=300, H=300, fonte=(250, 150)), -1)       # horário: a fonte vai para (150, 250), embaixo
    x, y, _ = fa.topo_pelo_eixo(m)
    assert abs(x - 150) <= 10 and abs(y - 250) <= 10


def test_preparar_demo_gera_config_efetiva(tmp_path):
    from pluma import config, rodar
    ef, pasta, dec = rodar.preparar("config/demo.yaml", tmp_path / "exec")
    assert ef.exists() and (pasta / "decisoes.json").exists() and "DEMO" in dec["decisoes"][0]
    assert config.carregar(ef)["modo"] == "demo"
    raw = yaml.safe_load(ef.read_text())
    assert raw["modo"] == "demo"


class _DetMascara:
    """Detector falso que já devolve a máscara (como um YOLO-seg)."""
    def __init__(self, m):
        self.m = m

    def detect_all(self, rgb):
        from pluma.segmentation import Detection
        ys, xs = np.nonzero(self.m)
        return [Detection((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1), 0.9, self.m)]


def test_medir_pluma_com_e_sem_topo():
    m = np.zeros((200, 300), bool)
    m[100:140, 50:250] = True                         # pluma: lado menor 40 px
    m[10:20, 10:20] = True                            # mancha solta longe do topo
    fr = [np.zeros((200, 300, 3), np.uint8)] * 3
    lado, info = fa.medir_pluma(fr, _DetMascara(m), None, topo_xy=(250, 140))
    assert lado == 40 and info["n_mascaras"] == 3 and info["fontes"] == ["deteccao"]
    lado2, _ = fa.medir_pluma(fr, _DetMascara(m), None)      # sem topo: caixa inclui a mancha solta
    assert lado2 == 130
    nada, info3 = fa.medir_pluma(fr, None, None, topo_xy=(250, 140))   # quadros pretos: sem máscara
    assert nada is None and "nenhuma máscara" in info3["motivo"]


def test_decisao_sr_mensagens():
    from pluma.superres import decidir
    assert decidir("auto", 434)[1].startswith("auto: pluma com lado menor 434 px >= 64")
    assert decidir("auto", 30)[0] and "30 px < 64" in decidir("auto", 30)[1]
    assert decidir("auto", None) == (False, "auto: tamanho da pluma NÃO medido: sem SR")
