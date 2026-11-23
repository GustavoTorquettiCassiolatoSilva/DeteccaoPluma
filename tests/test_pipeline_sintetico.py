"""Pipeline completo em vídeo sintético com verdade conhecida (K = 2 m²/s, L = 120 m).

Valida a implementação (geometria, escala, estimadores), não o modelo físico em plumas reais.
Tolerâncias refletem o viés medido: a cauda tênue é intermitente e o detector a corta.
"""
import pytest

from pluma import diffusion as dif

K = 2.0


def test_sem_turbulencia_todos_os_estimadores_acertam(synth_runs):
    p, df = synth_runs["limpo"]
    assert df.K_fit.median() == pytest.approx(K, rel=0.05)
    assert df.K_peak.median() == pytest.approx(K, rel=0.10)
    assert df.K_area.median() == pytest.approx(K, rel=0.10)
    assert df.L.median() == pytest.approx(p.L0, rel=0.10)


def test_com_turbulencia_ajuste_e_o_mais_robusto(synth_runs):
    _, df = synth_runs["turbulento"]
    assert df.K_fit.median() == pytest.approx(K, rel=0.15)
    assert df.K_peak.median() == pytest.approx(K, rel=0.30)
    assert df.K_area.median() == pytest.approx(K, rel=0.30)
    assert df.K_peak.median() > K  # viés para cima (L subestimado)
    assert abs(df.K_fit.median() - K) < abs(df.K_peak.median() - K)


def test_correcao_de_angulo_camera_vento(synth_runs):
    _, df = synth_runs["oblíquo"]  # Δ = 60°, |sen Δ| = 0,866
    assert df.K_fit.median() == pytest.approx(K, rel=0.05)


def test_tendencia_da_area_em_gravacao_longa(synth_runs):
    p, enc = synth_runs["encolhendo"]
    tau = dif.renewal_time(p.L0, p.U)
    assert dif.trend_summary(enc.t, enc.A, tau_s=tau)["verdict"] == "diminuindo"
    est = synth_runs["estavel"][1]
    assert dif.trend_summary(est.t, est.A, tau_s=tau)["verdict"] == "sem tendência significativa"


def test_gravacao_curta_e_inconclusiva(synth_runs):
    p, curto = synth_runs["curto"]
    r = dif.trend_summary(curto.t, curto.A, tau_s=dif.renewal_time(p.L0, p.U))
    assert r["verdict"].startswith("inconclusivo")
