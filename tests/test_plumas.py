"""Várias plumas: associação à chaminé, rastreio húngaro (IDs estáveis, cruzamento, lacuna), fusão."""
import numpy as np
import pytest

from pluma import plumas

H, W = 100, 200


def caixa(x0, y0, x1, y1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


def test_associacao_pela_chamine_mais_proxima_e_fusao_na_saida():
    fontes = {"A": (20, 80), "B": (150, 80)}
    a, b, solta = caixa(15, 40, 30, 78), caixa(140, 30, 160, 79), caixa(80, 5, 100, 15)
    dono, perto = plumas.associar_chamines([a, b, solta], fontes, raio_px=10)
    assert dono == ["A", "B", None] and perto[2] == []
    larga = caixa(15, 40, 160, 79)                       # uma máscara saindo das duas chaminés
    dono, perto = plumas.associar_chamines([larga], fontes, raio_px=10)
    assert dono == ["A"] and perto == [["A", "B"]]


def test_rastreio_mantem_ids_e_nao_atravessa_lacuna():
    itens = []
    for k in range(6):                                   # duas manchas andando para a direita
        itens.append((k, float(k), [caixa(10 + 5 * k, 10, 30 + 5 * k, 30), caixa(10 + 5 * k, 60, 30 + 5 * k, 80)]))
    itens.insert(3, (99, 2.5, []))                       # quadro sem detecção no meio: não quebra (lacuna curta)
    r = plumas.rastrear(itens, max_gap_s=2.0)
    ids = {(q, i): pid for q, i, pid in r}
    assert {ids[(k, 0)] for k in range(6)} == {"P1"} and {ids[(k, 1)] for k in range(6)} == {"P2"}
    # ordem das máscaras trocada num quadro: o ID segue a mancha, não a ordem
    itens2 = [(0, 0.0, [caixa(10, 10, 30, 30), caixa(10, 60, 30, 80)]), (1, 1.0, [caixa(12, 60, 32, 80), caixa(12, 10, 32, 30)])]
    r2 = {(q, i): pid for q, i, pid in plumas.rastrear(itens2)}
    assert r2[(1, 0)] == r2[(0, 1)] and r2[(1, 1)] == r2[(0, 0)]
    # depois de uma lacuna longa, a mesma mancha vira ID novo (não se infere o que não foi visto)
    r3 = plumas.rastrear([(0, 0.0, [caixa(10, 10, 30, 30)]), (1, 10.0, [caixa(10, 10, 30, 30)])], max_gap_s=2.0)
    assert [pid for _, _, pid in r3] == ["P1", "P2"]
    # mancha que pula longe (sem sobreposição e longe) também é nova
    r4 = plumas.rastrear([(0, 0.0, [caixa(0, 0, 10, 10)]), (1, 1.0, [caixa(180, 80, 190, 90)])], dist_max_px=50)
    assert [pid for _, _, pid in r4] == ["P1", "P2"]


def test_identificar_une_pedacos_da_mesma_chamine_descarta_ruido_e_marca_contato():
    fontes = lambda q: {"A": (20, 90), "B": (150, 90)}
    det = []
    for k in range(3):
        a1, a2 = caixa(15, 60, 30, 88), caixa(15, 40, 30, 58)          # A partida: a2 se soltou (longe da chaminé)
        b = caixa(140, 50 - 10 * k, 160, 89)
        solta = caixa(80, 5, 110, 25)                                  # pluma sem chaminé (3% do quadro)
        ruido = caixa(195, 0, 197, 2)                                  # 4 px: descartado
        det.append((k, float(k), [a1, a2, b, solta, ruido]))
    det.append((3, 3.0, [caixa(15, 40, 100, 88), caixa(100, 50, 160, 89)]))   # A e B se tocam
    masks, ev = plumas.identificar(det, fontes, raio_assoc_px=5, area_min_frac=0.002)
    # a2 (2 px acima de A) é FRAGMENTO de A: registrado, fora da máscara; a pluma sem chaminé vira P1 nos 3 quadros
    assert set(pid for q, pid in masks if q == 0) == {"A", "B", "P1"}
    assert masks[(0, "A")].sum() == caixa(15, 60, 30, 88).sum()
    assert all((k, "P1") in masks for k in range(3)) and (masks[(0, "P1")] == caixa(80, 5, 110, 25)).all()
    assert ((ev.tipo == "fragmento") & (ev.ids == "A")).sum() == 3
    assert (ev.tipo == "contato").sum() == 1 and ev[ev.tipo == "contato"].ids.iloc[0] == "A+B"


def test_pluma_sem_chamine_vista_poucas_vezes_e_transitoria():
    det = [(k, float(k), [caixa(80, 5, 110, 25)] if k == 1 else []) for k in range(5)]
    masks, ev = plumas.identificar(det, lambda q: {}, min_obs=3)
    assert not masks and (ev.tipo == "transitoria").sum() == 1
    masks, _ = plumas.identificar(det, lambda q: {}, min_obs=1)
    assert list(masks) == [(1, "P1")]


def test_fusoes():
    a, b, c = caixa(0, 0, 10, 10), caixa(10, 0, 20, 10), caixa(50, 50, 60, 60)
    assert plumas.fusoes({"A": a, "B": b, "C": c}) == [("A", "B")]


def test_duas_plumas_sinteticas_ids_batem_com_a_verdade(tmp_path):
    """Pipeline do modo quadro (subtração de fundo + identidade pela chaminé) contra a verdade do sintético."""
    from pluma import segmentation as seg
    from pluma import synthetic as syn
    from pluma import video as vid

    P = syn.SyntheticPlume(duration=20, fps=1, width=640, height=360, mpp=0.375, source_xy=(50, 220), delta_deg=60)
    E = syn.extras_from_config(dict(plumas_extras=[dict(fonte_xy_px=[60, 120], L0_fator=0.7)]), P)
    v = tmp_path / "duas.mp4"
    bg, tau, _ = syn.make_video(v, P, E)
    det = seg.BackgroundDiffDetector(bg, tau=tau)
    tr = [dict(t0_s=0.0, t1_s=19.0, zoom=1.0)]
    fontes = {"A": P.source_xy, "B": E[0].source_xy}
    df, _, ev = vid.process_segments(v, tr, det, tmp_path / "r", target_fps=1, chamines=["A", "B"],
                                     fontes_de=lambda q: fontes)
    assert set(df.pluma) == {"A", "B"} and df.detected.all()
    nA, nB = syn._noise(P), syn._noise(E[0])
    for r in df.itertuples():
        m = vid.load_mask_file(r.arquivo)
        verdade = {"A": syn.truth_mask(P, r.t_s, nA), "B": syn.truth_mask(E[0], r.t_s, nB)}
        outra = "B" if r.pluma == "A" else "A"
        # identidade: a máscara do ID é da SUA pluma (IoU 0,74-0,95: o detector corta a cauda intermitente,
        # viés já conhecido) e nada da outra
        assert plumas._iou(m, verdade[r.pluma]) > 0.7, (r.frame, r.pluma)
        assert plumas._iou(m, verdade[outra]) < 0.02, (r.frame, r.pluma)
    assert not (ev.tipo == "contato").any()
