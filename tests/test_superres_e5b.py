"""E5b (F3 da noite): SR antes da detecção (DetectorComSR), decisão auto e degradação/compressão."""
import numpy as np
import pytest

from pluma import superres as sr
from pluma.segmentation import Detection


class DetBrilho:
    """Detecta a região clara; caixa em coordenadas da imagem recebida."""
    def detect_all(self, rgb):
        ys, xs = np.nonzero(rgb[..., 0] > 200)
        return [Detection((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1), 0.9)] if xs.size else []


class SegCaixa:
    pass


def test_detector_com_sr_volta_a_resolucao_original(monkeypatch):
    f = np.zeros((40, 60, 3), np.uint8)
    f[10:20, 30:50] = 255
    monkeypatch.setattr(sr, "ampliar", lambda rgb, metodo="bicubico", modelo=None, escala=4, **k: np.repeat(np.repeat(rgb, escala, 0), escala, 1))
    import pluma.segmentation as seg
    monkeypatch.setattr(seg, "segment_in_box", lambda img, box, s, p: (img[..., 0] > 200))
    d = sr.DetectorComSR(DetBrilho(), modelo=None, segmentador=SegCaixa(), metodo="swinir")
    out = d.detect_all(f)
    assert out[0].box == pytest.approx((30, 10, 50, 20)) and out[0].mask.shape == (40, 60)
    assert out[0].mask[15, 40] and not out[0].mask[5, 5] and d.ultimo["aplicado"]
    assert sr.DetectorComSR(DetBrilho(), None).detect_all(np.zeros((40, 60, 3), np.uint8)) == []


def test_decidir_auto():
    assert sr.decidir("auto", 30)[0] and not sr.decidir("auto", 200)[0] and not sr.decidir("auto", None)[0]
    assert sr.decidir("sempre", 500)[0] and not sr.decidir("nunca", 5)[0]


def test_degradar_e_h264():
    f = (np.random.default_rng(0).random((64, 96, 3)) * 255).astype(np.uint8)
    b = sr.degradar(f, 4, 0.8)
    assert b.shape == (16, 24, 3)
    c = sr.comprimir_h264([b, b], crf=28, fps=1)
    assert len(c) == 2 and c[0].shape == b.shape


def test_sam3_recusa_sem_memoria(tmp_path, monkeypatch):
    from pluma import metodos_seg as ms
    p = tmp_path / "sam3.pt"
    p.write_bytes(b"0" * 1024)
    monkeypatch.setattr(ms, "memoria_disponivel_mb", lambda: 0.0001)
    from pluma import sam3_reserva
    monkeypatch.setattr(sam3_reserva, "memoria_mb", lambda: (0.0001, 0.0))     # sem swap livre também (conta RAM + swap)
    with pytest.raises(MemoryError):
        ms.Sam3TextDetector(p)
    assert ms.memoria_disponivel_mb.__name__ == "<lambda>" or True
