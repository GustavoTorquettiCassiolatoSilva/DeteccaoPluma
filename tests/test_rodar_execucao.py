"""Bug de 05/12/2026: o notebook 02 do Revap passou do limite de tempo, o nbconvert abortou sem regravar a cópia e o
pluma.rodar leu as saídas do DEMO de 23/11 que estavam salvas em notebooks/02 ("erros: nenhum", pasta de 23/11).
Agora: a cópia é limpa antes, a falha do nbconvert PARA o comando, e a execução registrada é conferida (config, hash,
vídeo, pasta nova)."""
import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
import yaml

from pluma import paths, rodar

ROOT = paths.project_root()


def test_copia_do_notebook_sem_saidas_antigas():
    original = json.loads((ROOT / "notebooks" / "02_pipeline_video_pluma.ipynb").read_text())
    limpo = rodar._limpar_saidas(json.loads(json.dumps(original)))
    codigo = [c for c in limpo["cells"] if c["cell_type"] == "code"]
    assert codigo and all(c["outputs"] == [] and c["execution_count"] is None for c in codigo)
    assert "Registrado: pluma-" not in json.dumps(limpo)
    assert [c["source"] for c in limpo["cells"]] == [c["source"] for c in original["cells"]]      # código intacto


def test_nbconvert_falhou_para_e_nao_le_saidas_antigas(tmp_path, monkeypatch):
    ef = tmp_path / "config_efetiva.yaml"
    ef.write_text("modo: demo\n")

    def falso(cmd, **kw):         # nbconvert abortado por tempo esgotado: não regrava o notebook
        return subprocess.CompletedProcess(cmd, 1, "", "nbclient.exceptions.CellTimeoutError: A cell timed out while it was being executed, after 7200 seconds.")

    monkeypatch.setattr(rodar.subprocess, "run", falso)
    with pytest.raises(rodar.ExecucaoInvalida, match="NÃO terminou .*limite de 7200 s") as e:
        rodar.executar_notebook(ef, tmp_path)
    assert isinstance(e.value, SystemExit)
    nb = json.loads((tmp_path / "02_pipeline_executado.ipynb").read_text())
    assert "Registrado: pluma-20261123" not in json.dumps(nb)
    assert "CellTimeoutError" in (tmp_path / "nbconvert.log").read_text()


def test_conferir_execucao_recusa_execucao_de_outra_config(tmp_path, monkeypatch):
    import cv2

    video = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 5, (64, 48))
    for _ in range(5):
        w.write(np.zeros((48, 64, 3), np.uint8))
    w.release()
    ef = tmp_path / "config_efetiva.yaml"
    ef.write_text(yaml.safe_dump(dict(modo="video", video=dict(arquivo=str(video)))))
    demo = dict(run_id="pluma-20261123T173714Z", config=dict(arquivo=str(ROOT / "config" / "demo.yaml"), sha256_12="be8a6470abc6"),
                video=dict(arquivo="sintetico.mp4", sha256="0" * 64))
    monkeypatch.setattr(rodar, "_registro", lambda rid: demo if rid == demo["run_id"] else {})
    probs = rodar.conferir_execucao(ef, demo["run_id"], datetime(2026, 12, 5, 17, 30, tzinfo=timezone.utc))
    texto = " | ".join(probs)
    assert len(probs) == 4 and "demo.yaml" in texto and "hash" in texto and "outro vídeo" in texto and "ANTERIOR" in texto
    assert rodar.conferir_execucao(ef, "pluma-nao-existe", datetime.now(timezone.utc)) == [
        "execução pluma-nao-existe não está em results/registro.jsonl"]


def _config_real(tmp_path):
    """Config de CAMPO pequena (vídeo sintético 3D, detector 'fundo', sem SAM 2): roda o comando inteiro em ~1 min."""
    from pluma.mapa import destino
    from pluma.synthetic import casos_direcao, grava_cena

    c, _ = casos_direcao(W=480, H=270)["perp_direita"]
    c.duracao_s = 8.0
    video = tmp_path / "campo_regressao.mp4"
    grava_cena(video, c)
    lat, lon = destino(-23.55, -46.63, c.rumo_chamine, c.dist)
    x, y = c.topo_px(0.0)
    b = np.radians(c.vento_para)
    cfg = dict(modo="video", video=dict(arquivo=str(video), fps_analise=1, trechos=None),
               metadados=dict(fonte="regressão (tests/test_rodar_execucao.py)", data_hora_local="2026-11-24 08:00:00", fuso="America/Sao_Paulo"),
               camera=dict(lat=-23.55, lon=-46.63, azimute_graus=round(c.camera(0)[0], 2), azimute_referencia="verdadeiro", hfov_graus=c.hfov),
               chamine=dict(lat=float(lat), lon=float(lon), topo_xy_px=[round(float(x), 1), round(float(y), 1)]),
               vento=dict(fonte="manual", u_m_s=round(float(c.U * np.sin(b)), 3), v_m_s=round(float(c.U * np.cos(b)), 3)),
               deteccao=dict(detector="fundo"), superres=dict(modo="nunca"),
               segmentacao=dict(segmentador="nenhum", modo="quadro", sementes_dir=str(tmp_path / "sem_cliques")),
               analise=dict(referencia_dir=str(tmp_path / "sem_referencias")))
    p = tmp_path / "campo.yaml"
    p.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    return p, video


def test_config_real_depois_do_demo_nao_reaproveita_nada(tmp_path):
    """Regressão (item 4): DEMO e, em seguida, uma config de campo; a 2ª não pode usar nada da 1ª."""
    from pluma.registry import file_sha256

    r1 = rodar.executar("config/demo.yaml", tmp_path / "exec_demo", referencias=False, interativo=False)
    assert r1["run_id"]
    cfgp, video = _config_real(tmp_path)
    inicio = datetime.now(timezone.utc).replace(microsecond=0)
    r2 = rodar.executar(cfgp, tmp_path / "exec_campo", referencias=False, interativo=False)
    assert r2["run_id"] and r2["run_id"] != r1["run_id"]
    reg = rodar._registro(r2["run_id"])
    assert Path(reg["config"]["arquivo"]).resolve() == (tmp_path / "exec_campo" / "config_efetiva.yaml").resolve()
    assert reg["video"]["sha256"] == file_sha256(video) and reg["modo"] == "campo"
    assert rodar._hora_do_run_id(r2["run_id"]) >= inicio - timedelta(seconds=1)
    nb = json.loads((tmp_path / "exec_campo" / "02_pipeline_executado.ipynb").read_text())
    saidas = json.dumps([c.get("outputs", []) for c in nb["cells"] if c["cell_type"] == "code"], ensure_ascii=False)
    assert "demo.yaml" not in saidas and "modo: demo" not in saidas and r1["run_id"] not in saidas
    assert "modo: video" in saidas and r2["run_id"] in saidas
