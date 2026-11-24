"""Referências propostas (F2 da noite): contraste ligado à chaminé, cliques automáticos, status e avaliação."""
import json

import cv2
import numpy as np
import pandas as pd

from pluma import referencias as rf

H, W = 200, 300


def cena():
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (60, 120, 220)                                  # céu azul
    cv2.ellipse(img, (110, 60), (70, 25), 0, 0, 360, (245, 245, 245), -1)   # pluma branca saindo da chaminé (180, 70)
    cv2.rectangle(img, (170, 55), (182, 70), (245, 245, 245), -1)
    cv2.circle(img, (260, 160), 25, (250, 250, 250), -1)     # nuvem solta (negativo)
    return img


class SegFalso:
    def set_image(self, img, chave=None):
        self.img = img

    def __call__(self, pts, rot):
        return rf.mascara_contraste(self.img, (20, 20, 200, 110), (180, 70))


def test_contraste_so_a_parte_ligada_a_chamine():
    m = rf.mascara_contraste(cena(), (20, 20, 290, 195), (180, 70))
    assert m[60, 110] and not m[160, 260]                    # pluma sim; nuvem solta não
    pts, rot = rf.cliques_automaticos(m, (20, 20, 290, 195), n_pos=3, n_neg=3, sep_px=20)
    assert rot.count(1) == 3 and rot.count(0) == 3
    for (x, y), l in zip(pts, rot):
        assert m[int(y), int(x)] == bool(l)


def test_propor_salva_proposta_e_avaliacao_provisoria(tmp_path):
    r = rf.propor(cena(), 30, (20, 20, 200, 110), (180, 70), SegFalso(), tmp_path / "ref")
    assert r["ok"] and r["status"] == rf.STATUS_PROPOSTA and r["iou_sam_contraste"] == 1.0
    assert (tmp_path / "ref" / "f000030.png").exists() and rf.status_referencias(tmp_path / "ref") == {30: rf.STATUS_PROPOSTA}
    m = cv2.imread(str(tmp_path / "ref" / "f000030.png"), 0)
    cv2.imwrite(str(tmp_path / "pred.png"), m)
    pd.DataFrame(dict(frame=[30], pluma="C1", arquivo=str(tmp_path / "pred.png"), origem="propagada")).to_csv(tmp_path / "d.csv", index=False)
    tab, rot = rf.avaliar_execucao(tmp_path / "d.csv", tmp_path / "ref")
    assert tab.IoU.iloc[0] == 1.0 and rot.startswith("provisória")
    j = tmp_path / "ref" / "f000030.json"                    # usuário revisou: status muda
    j.write_text(json.dumps(dict(json.loads(j.read_text()), status="revisada")))
    assert rf.avaliar_execucao(tmp_path / "d.csv", tmp_path / "ref")[1] == "referências revisadas"


def test_contraste_vazio_nao_salva(tmp_path):
    img = np.zeros((H, W, 3), np.uint8); img[:] = (60, 120, 220)
    r = rf.propor(img, 0, (20, 20, 200, 110), (180, 70), SegFalso(), tmp_path / "ref")
    assert not r["ok"] and not (tmp_path / "ref").exists()


def test_negativos_longe_da_pluma_e_falsos_positivos(tmp_path):
    from pluma import negativos as ng
    img = cena()
    m = rf.mascara_contraste(img, (20, 20, 290, 195), (180, 70))
    rs = ng.recortes(img, m, 40, n=4, margem_px=10, passo=20)
    assert rs and rs[0]["tipo"] == "nuvem"                   # a nuvem solta vem primeiro (caso difícil)
    for r in rs:
        x1, y1, x2, y2 = r["box"]
        assert not m[y1:y2, x1:x2].any()
    ng.salvar(rs, tmp_path / "neg", "v.mp4", 12)
    negs = ng.carregar(tmp_path / "neg")
    assert len(negs) == len(rs) and negs[0]["quadro"] == 12

    class D:
        conf = 0.7
    tab, res = ng.falsos_positivos(lambda rgb: [D()] if (rgb > 240).mean() > 0.2 else [], negs)
    assert tab.falso_positivo.sum() >= 1 and res.loc[("v", "nuvem"), "falsos_positivos"] >= 1
