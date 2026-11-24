"""F8 da noite: dataset YOLO por pseudo-rótulos, divisão por blocos de tempo e conferência de vazamento."""
import cv2
import numpy as np
import pandas as pd
import pytest

from pluma import dataset_yolo as dy


def test_linha_yolo_e_divisao():
    assert dy.linha_yolo((10, 20, 30, 60), 100, 100) == "0 0.200000 0.400000 0.200000 0.400000"
    b = [("train", 0, 40), ("val", 50, 91)]
    assert dy.atribuir_divisao(10, b) == "train" and dy.atribuir_divisao(45, b) is None and dy.atribuir_divisao(60, b) == "val"


def test_montar_e_vazamento(tmp_path):
    v = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(v), cv2.VideoWriter_fourcc(*"mp4v"), 1.0, (64, 48))
    for k in range(10):
        w.write(np.full((48, 64, 3), 20 * k, np.uint8))
    w.release()
    rows = []
    for q in range(10):
        m = np.zeros((48, 64), np.uint8); m[10:30, 20:50] = 255
        cv2.imwrite(str(tmp_path / f"m{q}.png"), m)
        rows.append(dict(frame=q, t_s=float(q), pluma="C1", detected=True, arquivo=str(tmp_path / f"m{q}.png")))
    pd.DataFrame(rows).to_csv(tmp_path / "d.csv", index=False)
    tab = dy.montar([dict(video=v, deteccoes_csv=tmp_path / "d.csv", pluma="C1", grupo="v", blocos=[("train", 0, 3), ("val", 6, 9)])], tmp_path / "ds")
    assert sorted(tab.divisao.value_counts().to_dict().items()) == [("train", 4), ("val", 4)]
    assert (tmp_path / "ds/labels/train/v_000000.txt").read_text().startswith("0 0.546875 0.416667")
    assert dy.conferir_vazamento(tab, 2.0) == 3.0
    with pytest.raises(AssertionError):
        dy.conferir_vazamento(tab, 5.0)
    y = dy.escrever_yaml(tmp_path / "ds").read_text()
    assert "train: images/train" in y and "val: images/val" in y and "0: pluma" in y
