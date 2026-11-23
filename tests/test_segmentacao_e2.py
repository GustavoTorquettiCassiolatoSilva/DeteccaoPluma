"""Ferramenta de anotação por cliques, métodos alternativos de segmentação e comparação por IoU."""
import json

import cv2
import numpy as np
import pandas as pd
import pytest

from pluma import anotacao, comparacao
from pluma import config as cfgmod
from pluma import metodos_seg as ms
from pluma import segmentation as seg


class SegFalso:
    """Devolve a união de discos de raio 10 em torno dos pontos positivos, menos os dos negativos."""

    def __init__(self):
        self.imagens = 0

    def set_image(self, frame, chave=None):
        self.imagens += 1
        self.shape = frame.shape[:2]

    def __call__(self, pontos, rotulos):
        H, W = self.shape
        yy, xx = np.ogrid[:H, :W]
        m = np.zeros((H, W), bool)
        for (x, y), r in zip(pontos, rotulos):
            d = (xx - x) ** 2 + (yy - y) ** 2 <= 100
            m = (m | d) if r else (m & ~d)
        return m


def test_anotacao_por_cliques_salva_mascara_e_cliques(tmp_path):
    fr = np.zeros((60, 80, 3), np.uint8)
    s = SegFalso()
    a = anotacao.Anotacao(fr, s, quadro=48)
    assert s.imagens == 1 and a.mascara is None
    with pytest.raises(ValueError):
        a.salvar(tmp_path)
    a.clique(20, 20)
    a.clique(40, 20)
    area2 = a.mascara.sum()
    a.clique(30, 20, positivo=False)
    assert a.mascara.sum() < area2
    a.desfazer()
    assert a.mascara.sum() == area2
    a.clique(500, 500)  # fora da imagem: ignorado
    assert len(a.pontos) == 2
    p = a.salvar(tmp_path, video="v.mp4", video_sha="abc")
    assert p.name == "f000048.png"
    meta = json.loads((tmp_path / "f000048.json").read_text())
    assert meta["rotulos"] == [1, 1] and meta["video_sha256"] == "abc" and meta["area_px"] == int(area2)
    refs = anotacao.carregar_referencias(tmp_path)
    assert list(refs) == [48] and (refs[48] == a.mascara).all()
    a.limpar()
    assert a.mascara is None and not a.pontos


def test_limiar_de_escurecimento_pega_so_a_fumaca_ligada_a_chamine():
    H, W = 200, 160
    fr = np.full((H, W, 3), 200, np.uint8)                       # céu claro
    cv2.circle(fr, (80, 90), 30, (70, 70, 70), -1)                 # fumaça escura acima da chaminé
    cv2.rectangle(fr, (76, 118), (84, 150), (70, 70, 70), -1)      # coluna ligando à chaminé
    cv2.rectangle(fr, (5, 10), (25, 60), (40, 40, 40), -1)         # árvore escura desconexa
    fr[150:] = 60                                                  # prédio abaixo do topo
    m = ms.dark_smoke_mask(fr, (80, 150))
    assert m[90, 80] and m[130, 80] and not m[30, 15] and not m[170:].any()
    assert not ms.dark_smoke_mask(np.full((H, W, 3), 200, np.uint8), (80, 150)).any()


def test_iou_e_comparacao_justa_exclui_sementes():
    ref = np.zeros((10, 10), bool); ref[2:6, 2:6] = True
    meio = np.zeros_like(ref); meio[2:6, 2:4] = True
    assert ms.iou(ref, ref) == 1.0 and ms.iou(None, ref) == 0.0 and ms.iou(meio, ref) == pytest.approx(0.5)
    refs = {0: ref, 10: ref, 20: ref}
    prev = {"video": {0: ref, 10: ref, 20: meio}, "quadro": {0: meio, 10: None, 20: ref}}
    tab = comparacao.avaliar(prev, refs, {"video": {0}})
    assert len(tab) == 6 and tab[(tab.metodo == "quadro") & (tab.quadro == 10)].IoU.iloc[0] == 0.0
    assert not tab[(tab.metodo == "quadro") & (tab.quadro == 10)].detectou.iloc[0]
    res = comparacao.resumo(tab)
    assert res.attrs["quadros_comuns"] == [10, 20]
    assert res.loc["video", "IoU_medio"] == pytest.approx(0.75) and res.loc["quadro", "IoU_medio"] == pytest.approx(0.5)
    assert res.loc["video", "n_quadros"] == 2 and res.loc["quadro", "n_quadros"] == 3


def test_clipe_com_passo(tmp_path):
    src = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (32, 24))
    for i in range(30):
        w.write(np.full((24, 32, 3), i * 8, np.uint8))
    w.release()
    assert ms._clip(src, [4, 7, 10, 13, 16], tmp_path / "c.mp4") == [4, 7, 10, 13, 16]
    assert ms._clip(src, [16, 13, 10], tmp_path / "r.mp4") == [16, 13, 10]
    cap = cv2.VideoCapture(str(tmp_path / "c.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 5 and cap.get(cv2.CAP_PROP_FPS) == pytest.approx(10)


def test_sam3_sem_pesos_avisa(tmp_path):
    with pytest.raises(FileNotFoundError, match="sam3"):
        ms.Sam3TextDetector(tmp_path / "sam3.pt")
    det = dict(cfgmod.PADRAO["deteccao"], detector="sam3_texto")
    with pytest.raises(FileNotFoundError):
        seg.build_detector(det, sam3_cfg=dict(cfgmod.PADRAO["segmentacao"], pesos_sam3=str(tmp_path / "nao.pt")))


def test_config_do_exemplo_tem_quadros_de_referencia():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    c = cfgmod.carregar("config/exemplo.yaml", root)
    assert c["analise"]["quadros_referencia"] == [0, 48, 96, 378, 420]
    assert c["analise"]["referencia_dir"] == root / "data" / "referencia" / "joinville_ure_2025-11-24"
    assert c["segmentacao"]["texto_sam3"] == "smoke"
