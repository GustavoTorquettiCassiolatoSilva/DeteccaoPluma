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
