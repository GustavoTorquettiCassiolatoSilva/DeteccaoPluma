import pytest

from pluma import geometry as g
from pluma import thermo as th


def test_bussola_para_verdadeiro():
    assert g.to_true_bearing(100, -21) == pytest.approx(79)
    assert g.to_true_bearing(10, -21) == pytest.approx(349)


def test_fator_de_visada():
    s, d = g.view_factor(90, 0)
    assert (s, d) == pytest.approx((1.0, 90.0))
    assert g.view_factor(0, 0)[0] == pytest.approx(0, abs=1e-12)
    assert g.view_factor(350, 10)[1] == pytest.approx(-20)  # volta pela descontinuidade 0/360


def test_haversine_e_rumo():
    assert g.haversine_m(0, 0, 0, 1) == pytest.approx(111195, rel=1e-3)
    assert g.initial_bearing(0, 0, 0, 1) == pytest.approx(90)
    assert g.initial_bearing(0, 0, 1, 0) == pytest.approx(0)


def test_escala():
    assert 66 < g.hfov_from_equiv_focal(26, (4, 3)) < 69
    assert g.mpp_from_fov(100, 60, 1920) == pytest.approx(2 * 100 * 0.57735 / 1920, rel=1e-3)
    assert g.mpp_from_reference(50, 200) == 0.25


def test_umidade_relativa():
    assert th.relative_humidity(20, 10) == pytest.approx(52.5, abs=0.3)
    assert th.relative_humidity(15, 15) == pytest.approx(100)


def test_empuxo_e_elevacao_de_briggs():
    F = th.buoyancy_flux(10, 2, 400, 300)
    assert F == pytest.approx(24.5, abs=0.1)
    assert th.buoyancy_flux(10, 2, 290, 300) == 0  # mais frio que o ambiente: sem empuxo
    assert th.briggs_final_rise(54.99, 5) == pytest.approx(th.briggs_final_rise(55.0, 5), rel=0.02)  # continuidade
    assert th.briggs_rise(F, 5, 10) < th.briggs_rise(F, 5, 1000) == pytest.approx(th.briggs_final_rise(F, 5), rel=0.02)


def test_difusividade_molecular_cresce_com_t():
    assert th.molecular_diffusivity(298.15, 1013.25) == pytest.approx(2.5e-5)
    assert th.molecular_diffusivity(320, 1013.25) > th.molecular_diffusivity(290, 1013.25)
