"""SAM 3 como semente de RESERVA (24/11/2026): proteção de memória (RAM + swap), comando com systemd-run, escolha do
texto (máscara aceita, ligada ao topo, de maior confiança) e queda para a opacidade quando não cabe. Sem carregar o SAM 3."""
import json
import os

import numpy as np

import pluma
from pluma import rodar, sementes as sm
from pluma import sam3_reserva as s3r


def test_yolo_autoinstall_desligado():
    assert os.environ["YOLO_AUTOINSTALL"] == "false"


def test_cabe_conta_ram_e_swap(tmp_path):
    p = tmp_path / "pesos.pt"
    with open(p, "wb") as f:
        f.truncate(1000 * 2**20)                              # 1000 MB -> precisa de 2200 MB
    assert not s3r.cabe(p, mem=(2000.0, 0.0))["ok"]           # só RAM: 2000 − 1024 < 2200
    assert s3r.cabe(p, mem=(2000.0, 1500.0))["ok"]            # RAM + swap: 3500 − 1024 >= 2200
    r = s3r.cabe(p, mem=(2000.0, 1000.0))
    assert not r["ok"] and "swap" in r["motivo"]


def test_comando_com_systemd_run():
    cmd, lim = s3r.comando(["python", "-m", "x"], mem=(6000.0, 3000.0), systemd="/usr/bin/systemd-run")
    assert lim == 6000 - 1024
    assert f"MemoryMax={lim}M" in cmd and "MemorySwapMax=3000M" in cmd
    assert "YOLO_AUTOINSTALL=false" in cmd and cmd[-3:] == ["python", "-m", "x"]
    cmd2, lim2 = s3r.comando(["python"], mem=(6000.0, 3000.0), systemd="")
    assert cmd2 == ["python"] and lim2 is None


class _Falso:
    """Imita Sam3Reserva: candidatos por texto (ou indisponível)."""

    def __init__(self, por_texto=None, motivo=None):
        self.por_texto, self.motivo, self.escolhas = por_texto, motivo, []

    def candidatos(self, quadro):
        if self.motivo:
            raise s3r.Sam3Indisponivel(self.motivo)
        return self.por_texto

    def registrar_escolha(self, **kw):
        self.escolhas.append(kw)


def _mascara(H, W, x0, x1, y0, y1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


H, W, TOPO = 120, 160, (80.0, 90.0)


def _escolher(sam3, ordem=("deteccao", "cliques", "sam3_texto", "opacidade"), tmp=None):
    return sm.escolher_multi(0, [10, 20, 30], lambda q: np.full((H, W, 3), 200, np.uint8), lambda q: {"C": TOPO}, ["C"],
                             ordem, sam3=sam3, detector=None, pasta_cliques=tmp, area_max=0.35, cobertura_min=0.3, raio_px=8)


def test_escolhe_texto_aceito_de_maior_confianca(tmp_path):
    pluma_ok = _mascara(H, W, 70, 100, 40, 92)                # sai do topo
    ceu = _mascara(H, W, 0, 160, 0, 80)                       # céu (> 35% do quadro): recusada mesmo com conf alta
    s = _Falso({"smoke": [(pluma_ok, 0.41)], "steam": [(ceu, 0.93)]})
    r = _escolher(s, tmp=tmp_path)
    sem = r["sementes"]["C"]
    assert sem["fonte"] == "sam3_texto" and sem["texto"] == "smoke"
    t = [x for x in r["tentativas"] if x["fonte"] == "sam3_texto"][0]
    assert {a["texto"]: a["aceita"] for a in t["textos"]} == {"smoke": True, "steam": False}
    assert s.escolhas[0]["texto"] == "smoke"
    # as duas aceitas: fica a de maior confiança
    s2 = _Falso({"smoke": [(pluma_ok, 0.41)], "steam": [(_mascara(H, W, 72, 96, 50, 92), 0.77)]})
    assert _escolher(s2, tmp=tmp_path)["sementes"]["C"]["texto"] == "steam"


def test_sem_memoria_pula_para_a_proxima_fonte(tmp_path):
    s = _Falso(motivo="memória insuficiente para o SAM 3: precisa de ~7.4 GB; há 2.0 GB de RAM + 1.0 GB de swap livres")
    try:
        _escolher(s, ordem=("sam3_texto",), tmp=tmp_path)
        assert False, "devia faltar semente"
    except sm.SementeAusente as e:
        t = e.tentativas[0]
        assert t["fonte"] == "sam3_texto" and not t["aceita"] and "memória insuficiente" in t["motivo"]


def test_reserva_sem_pesos_e_sem_memoria(tmp_path):
    r = s3r.Sam3Reserva(tmp_path / "nao_existe.pt", tmp_path / "v.mp4", registro=tmp_path / "sam3_reserva.json")
    try:
        r.candidatos(5)
        assert False
    except s3r.Sam3Indisponivel as e:
        assert "pesos" in str(e)
    assert json.loads((tmp_path / "sam3_reserva.json").read_text())[0]["rodou"] is False
    p = tmp_path / "pesos.pt"
    with open(p, "wb") as f:
        f.truncate(10**12 // 1000)                            # 1 GB: precisa de ~2,2 GB (+1 GB de folga)
    r2 = s3r.Sam3Reserva(p, tmp_path / "v.mp4")
    s3r_mem = s3r.memoria_mb
    try:
        s3r.memoria_mb = lambda: (500.0, 0.0)
        try:
            r2.candidatos(5)
            assert False
        except s3r.Sam3Indisponivel as e:
            assert "memória insuficiente" in str(e)
    finally:
        s3r.memoria_mb = s3r_mem


def test_decisoes_json_recebe_o_sam3(tmp_path):
    ev = [dict(quadro=30, rodou=True, segundos=95.0, limite_mb=5000, memoria=dict(motivo="precisa de ~7.4 GB; há ...")),
          dict(escolha=dict(trecho=0, pluma="C", quadro=30, texto="steam",
                            textos=[dict(texto="smoke", aceita=False, motivo="nada detectado"),
                                    dict(texto="steam", aceita=True, motivo="aceita (3.1% do quadro)", conf=0.62)])),
          dict(quadro=60, rodou=False, motivo="memória insuficiente para o SAM 3")]
    (tmp_path / "sam3_reserva.json").write_text(json.dumps(ev))
    dec = dict(decisoes=[], avisos=[])
    (tmp_path / "decisoes.json").write_text(json.dumps(dec))
    dec = rodar.incorporar_sam3(tmp_path, dec)
    salvo = json.loads((tmp_path / "decisoes.json").read_text())
    assert salvo["sam3_reserva"] == ev
    assert any("texto escolhido = 'steam'" in d for d in dec["decisoes"])
    assert any("não rodou" in a and "opacidade" in a for a in dec["avisos"])


def test_ordem_padrao():
    from pluma.config import PADRAO
    assert PADRAO["segmentacao"]["sementes"] == ["deteccao", "cliques", "sam3_texto", "opacidade"]
    assert PADRAO["segmentacao"]["textos_sam3"] == ["smoke", "steam"]
    assert pluma.__version__
