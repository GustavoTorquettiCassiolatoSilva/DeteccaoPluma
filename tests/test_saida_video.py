"""E3: vídeo de saída com sobreposição (estado por quadro, caixas, IDs, H.264 + GIF) e revisão de qualidade."""
import cv2
import numpy as np
import pandas as pd
import pytest

from pluma import saida_video as sv
from pluma import video as vid
from pluma.segmentation import Detection

H, W = 120, 160


def caixa(x0, y0, x1, y1, shape=(H, W)):
    m = np.zeros(shape, bool)
    m[y0:y1, x0:x1] = True
    return m


def _df(tmp_path, linhas):
    """Tabela de detecções com as máscaras gravadas em PNG (como _salvar_plumas)."""
    rows = []
    for r in linhas:
        r = dict(r)
        m = r.pop("m", None)
        if m is not None:
            arq = tmp_path / f"f{r['frame']:06d}_{r['pluma']}.png"
            cv2.imwrite(str(arq), m.astype(np.uint8) * 255)
            r.update(detected=True, arquivo=str(arq))
        else:
            r.update(detected=False, arquivo=None)
        rows.append(r)
    return pd.DataFrame(rows)


def test_estado_da_pluma_e_do_quadro(tmp_path):
    assert sv.estado_pluma(dict(detected=True, origem="semente")) == "semente"
    assert sv.estado_pluma(dict(detected=True, origem="propagada")) == "propagado"
    assert sv.estado_pluma(dict(detected=True, origem=np.nan)) == "quadro a quadro"
    assert sv.estado_pluma(dict(detected=False, origem="propagada")) == "sem máscara"
    assert sv.estado_quadro({"propagado", "semente"}) == "semente"
    assert sv.estado_quadro({"sem máscara", "propagado"}) == "propagado"
    assert sv.estado_quadro(set()) == "descartado"
    df = _df(tmp_path, [dict(frame=6, t_s=0.2, trecho=0, pluma="C1", m=caixa(40, 20, 80, 100), fonte_x=60.0, fonte_y=100.0,
                             origem="propagada", fonte_semente="cliques", dist_semente=6),
                        dict(frame=6, t_s=0.2, trecho=0, pluma="C2", m=None, fonte_x=120.0, fonte_y=100.0,
                             origem="propagada", fonte_semente="cliques", dist_semente=6)])
    s = sv.Sobreposicao(df, ["C1", "C2"])
    p = s.plano(6, 0.2)
    assert p["estado"] == "propagado" and [x["estado"] for x in p["plumas"]] == ["propagado", "sem máscara"]
    assert p["plumas"][0]["caixa_origem"] == "mascara" and p["plumas"][1]["caixa"] is None
    assert "+0,2 s da semente (cliques)" in s._texto_pluma(p["plumas"][0])           # 6 quadros a 30 fps
    assert "−0,2 s" in s._texto_pluma(dict(p["plumas"][0], dist_semente=-6))
    assert s.plano(30, 1.0)["estado"] == "descartado"                      # fora dos trechos
    tab = pd.DataFrame(s.linhas_tabela(p) + s.linhas_tabela(s.plano(30, 1.0)))
    assert list(tab.estado_quadro) == ["propagado", "propagado", "descartado"]


def test_caixa_do_detector_ou_retangulo_da_mascara():
    a, b = caixa(10, 10, 40, 60), caixa(100, 10, 140, 60)
    caixas = [dict(box=[5, 5, 45, 65], conf=0.8),           # contém A
              dict(box=[0, 0, 160, 120], conf=0.3),         # contém as duas: fica com quem sobrar (B)
              dict(box=[60, 80, 90, 110], conf=0.9)]        # não contém nenhuma: solta
    por_id, soltas = sv.associar_caixas(caixas, {"A": a, "B": b})
    assert por_id["A"]["conf"] == 0.8 and por_id["B"]["conf"] == 0.3
    assert [c["conf"] for c in soltas] == [0.9]
    por_id, soltas = sv.associar_caixas([dict(box=[30, 30, 50, 50], conf=0.5)], {"A": a}, frac_min=0.3)
    assert por_id == {} and len(soltas) == 1                # caixa com só ~13% da máscara: não é da pluma
    assert sv.retangulo(a) == (10.0, 10.0, 40.0, 60.0)


def test_cor_fixa_por_id_e_sem_reciclar():
    c = sv.cores_por_id([f"C{i}" for i in range(10)])
    assert c["C0"] == (0x2a, 0x78, 0xd6) and c["C8"] == c["C9"] == (0x9c, 0xa3, 0xaf)
    df = pd.DataFrame(dict(frame=[0, 0, 1], t_s=[0, 0, .1], trecho=0, pluma=["A", "B", "B"], detected=False, arquivo=None))
    s = sv.Sobreposicao(df, ["A", "B"])
    assert s.cores["B"] == c["C1"]                          # B mantém a cor mesmo onde A some


def test_desenho_nao_altera_o_quadro_e_tem_dimensoes_pares(tmp_path):
    fr = np.full((H + 1, W + 1, 3), 90, np.uint8)           # dimensões ímpares
    m = caixa(40, 20, 80, 100, fr.shape[:2])
    df = _df(tmp_path, [dict(frame=0, t_s=0.0, trecho=0, pluma="C1", m=m, fonte_x=60.0, fonte_y=100.0,
                             origem="semente", fonte_semente="cliques", dist_semente=0)])
    s = sv.Sobreposicao(df, ["C1"], caixas={0: [dict(box=[35, 15, 85, 105], conf=0.42)]})
    antes = fr.copy()
    img = s.desenhar(fr, s.plano(0, 0.0))
    assert np.array_equal(fr, antes)
    assert img.shape[0] % 2 == 0 and img.shape[1] % 2 == 0
    assert img.shape[0] == H + 2 + s.altura_faixa(W + 1)    # faixa ABAIXO da imagem
    assert not np.array_equal(img[60, 60], antes[60, 60])   # máscara pintada
    assert np.array_equal(img[5, 150], antes[5, 150])       # fora da pluma: intacto
    assert s.plano(0, 0.0)["plumas"][0]["caixa_origem"] == "detector"


@pytest.fixture
def video_curto(tmp_path):
    p = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (W, H))
    for k in range(20):
        fr = np.full((H, W, 3), 100 + 3 * k, np.uint8)
        w.write(fr)
    w.release()
    return p


def test_gera_mp4_h264_e_gif_com_todos_os_quadros(tmp_path, video_curto):
    linhas = [dict(frame=q, t_s=q / 10, trecho=0, pluma="C1", m=caixa(40, 20 + q, 80, 100), fonte_x=60.0, fonte_y=100.0,
                   origem="semente" if q == 4 else "propagada", fonte_semente="cliques", dist_semente=q - 4)
              for q in (0, 2, 4, 6, 8)]
    df = _df(tmp_path, linhas)
    out = sv.Sobreposicao(df, ["C1"], fps_video=10).gerar(video_curto, 5, tmp_path / "saida")
    i_mp4 = sv.info_video(out["mp4"])
    assert (i_mp4["codec"], i_mp4["pix_fmt"], i_mp4["quadros"]) == ("h264", "yuv420p", 10)
    assert i_mp4["fps"] == pytest.approx(5)
    from PIL import Image
    g = Image.open(out["gif"])
    assert g.n_frames == 10 and g.size[0] == 320 and g.info["duration"] == 200   # 5 fps = 200 ms por quadro
    gr = sv.Sobreposicao(df, ["C1"], fps_video=10).gerar(video_curto, 5, tmp_path / "s2", gif_largura=80, gif_max_quadros=4)
    g = Image.open(gr["gif"])                               # 10 quadros > 4: 1 a cada 3, tempo real mantido
    assert (gr["gif_passo"], g.n_frames, g.size[0], g.info["duration"]) == (3, 4, 80, 600)
    assert sv.exibir_gif(gr["gif"]).format == "gif" and sv.exibir_gif(gr["gif"], max_mb=0) is None
    tab = pd.read_csv(out["csv"])
    assert tab.groupby("estado_quadro").frame.nunique().to_dict() == {"descartado": 5, "propagado": 4, "semente": 1}
    with open(out["mp4"], "rb") as fh:                      # +faststart: moov antes de mdat
        cab = fh.read(4096)
    assert cab.find(b"moov") != -1 and (cab.find(b"mdat") == -1 or cab.find(b"moov") < cab.find(b"mdat"))


def test_caixas_por_quadro_com_cache(tmp_path, video_curto):
    chamadas = []

    class Det:
        def detect_all(self, fr):
            chamadas.append(1)
            return [Detection((10, 10, 50, 50), 0.7)]

    ident = dict(video="x", detector="falso")
    c = sv.caixas_por_quadro(video_curto, [0, 2, 4], Det(), tmp_path / "cx", ident)
    assert c[2] == [dict(box=[10.0, 10.0, 50.0, 50.0], conf=0.7)] and len(chamadas) == 3
    sv.caixas_por_quadro(video_curto, [0, 2, 4, 6], Det(), tmp_path / "cx", ident)
    assert len(chamadas) == 4                               # só o quadro novo
    with pytest.raises(ValueError):
        sv.caixas_por_quadro(video_curto, [0], Det(), tmp_path / "cx", dict(ident, detector="outro"))


def test_modo_quadro_guarda_todas_as_caixas(tmp_path, video_curto):
    class Det:
        def detect_all(self, fr):
            return [Detection((10, 10, 50, 50), 0.9, caixa(10, 10, 50, 50)), Detection((60, 60, 70, 70), 0.2, np.zeros((H, W), bool))]

    ident = vid.cache_identity(video_curto, teste=1)
    rows = vid.process_video_multi(video_curto, Det(), tmp_path / "c", target_fps=5, ident=ident, mode="none")
    assert rows[0]["n_det"] == 1 and len(rows[0]["caixas"]) == 2   # a detecção sem máscara também fica para o vídeo
    cx = sv.caixas_modo_quadro({r["frame"]: tmp_path / "c" for r in rows})
    assert cx[0][1] == dict(box=[60.0, 60.0, 70.0, 70.0], conf=0.2)


def test_revisao_de_qualidade_ordena_por_gravidade():
    df = pd.DataFrame(dict(frame=[0, 6, 12, 12], pluma=["C1", "C1", "C1", "C2"], detected=[True, True, True, False]))
    tab = pd.DataFrame(dict(frame=[6, 12], pluma="C1", iou_anterior=[0.3, 0.9], dvar_area_pct=[10.0, -45.0]))
    val = pd.DataFrame(dict(frame=[0, 6], IoU=[1.0, 0.5], semente=[True, False]))
    rev = sv.revisao_qualidade(df, tab, val, "C1")
    assert list(rev.motivo.str.split().str[0]) == ["sem", "IoU", "IoU", "salto"]
    assert list(rev.frame) == [12, 6, 6, 12]
    qs, nota = sv.escolher_quadros_revisao(rev, tab, n=8)
    assert qs == [12, 6]
    rev0 = sv.revisao_qualidade(df[df.detected], tab.assign(iou_anterior=0.9, dvar_area_pct=1.0))
    qs, nota = sv.escolher_quadros_revisao(rev0, tab, n=1)
    assert len(rev0) == 0 and qs == [6] and "nenhum" in nota


def test_seta_de_fluxo_e_linha_do_fluxo(tmp_path):
    fr = np.full((H, W, 3), 200, np.uint8)
    m = caixa(60, 40, 100, 100)
    df = _df(tmp_path, [dict(frame=0, t_s=0.0, trecho=0, pluma="C1", m=m, fonte_x=80.0, fonte_y=100.0,
                             origem="propagada", fonte_semente="cliques", dist_semente=6)])
    vet = {(0, "C1"): dict(vx_px_s=2.0, w_px_s=10.0, x=80.0, y=80.0, w_m_s=1.08, vx_m_s=0.2)}
    s = sv.Sobreposicao(df, ["C1"], vetores=vet)
    sem = sv.Sobreposicao(df, ["C1"])
    assert s.altura_faixa(W) > sem.altura_faixa(W)          # 2ª linha por pluma (fluxo) e item da legenda
    assert s.seta_s == 2                                    # 12% de 160 px / 10,2 px/s ≈ 1,9 s -> 2 s
    img = s.desenhar(fr, s.plano(0, 0.0))
    ponta = img[80 - 18:80 - 8, 82:86]                      # seta sobe ~20 px a partir de (80, 80)
    assert (np.abs(ponta.astype(int) - 200).sum(-1) > 60).any()
    assert "sobe 10,0 px/s (1,08 m/s)" in s._texto_fluxo(s.plano(0, 0.0)["plumas"][0])
    assert s.linhas_tabela(s.plano(0, 0.0))[0]["w_px_s"] == 10.0
    assert "sem medida" in s._texto_fluxo(dict(vetor=None))
