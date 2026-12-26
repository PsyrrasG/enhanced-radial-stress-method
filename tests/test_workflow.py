# Copyright (C) 2026 Georgios Psyrras
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Tests of the v1.1.0 additions: the complete workflows, the HMS-limit mode of the
plastic-capacity analysis, the Tee resistance outputs, the elliptical
coordinates and the edge-stress plot.

Run with:  pytest tests/
"""

import numpy as np
import pytest

from enhanced_rsm import (
    run_mode_el1, run_mode_el2, run_mode_plcap, run_mode_given_forces,
    run_elastic_limit, run_elastic_limit_hms, run_plastic_capacity,
    run_given_forces,
)
from enhanced_rsm.plcap_elliptical import run_mode_plcap_elliptical
from enhanced_rsm.given_forces_elliptical import run_mode_given_forces_elliptical
from enhanced_rsm.el2_elliptical import run_mode_el2_elliptical

# UB 457x152x52, S355, opening of 75 per cent of the section depth.
SECTION = dict(h=449.8, h_o=337.35, b_f=152.4, t_w=7.6, t_f=10.9, r=10.2, f_y=355)
RTOL = 1e-9


# --- Elastic limit (HMS) workflow -----------------------------------------

def test_hms_workflow_without_redistribution():
    """Below full LMS yield at EL2, the EL2 result is reported unchanged."""
    wf = run_elastic_limit_hms(**SECTION, M_V_Ratio=1.333)
    el2 = run_mode_el2(**SECTION, M_V_Ratio=1.333)

    assert wf.reported_mode == "el2"
    assert wf.algorithms_run == ("el2",)
    assert wf.warnings == ()
    assert wf.result.V_ed_EL2 == pytest.approx(el2.V_ed_EL2, rel=RTOL)


def test_hms_workflow_redirects_to_plcap():
    """With the LMS fully yielded at EL2, PLCAP runs in HMS-limit mode."""
    wf = run_elastic_limit_hms(**SECTION, M_V_Ratio=2.333)

    assert wf.el2.redistribution_required
    assert wf.reported_mode == "plcap_hms_limit"
    assert wf.algorithms_run == ("el2", "el1", "plcap")
    assert len(wf.warnings) == 1
    assert wf.result.stop_criterion == "Elastic Limit 2."
    # The HMS-limit sweep stops below both the HMS elastic limit and the
    # full plastic capacity.
    assert wf.el1.V_ed_EL1 <= wf.result.V_ed_pl_RE < wf.el2.V_ed_EL2
    full = run_mode_plcap(**SECTION, M_V_Ratio=2.333)
    assert wf.result.V_ed_pl_RE <= full.V_ed_pl_RE


def test_hms_limit_mode_is_opt_in():
    """Without ``Ved_EL2`` the plastic capacity is unchanged by v1.1.0."""
    result = run_mode_plcap(**SECTION, M_V_Ratio=1.333)
    assert result.stop_criterion != "Elastic Limit 2."
    assert result.V_ed_pl_RE == pytest.approx(151.0, abs=1.0)


# --- Plastic capacity and given forces workflows --------------------------

def test_plastic_capacity_workflow_matches_mode():
    wf = run_plastic_capacity(**SECTION, M_V_Ratio=1.333)
    direct = run_mode_plcap(**SECTION, M_V_Ratio=1.333)

    assert wf.algorithms_run == ("el1", "plcap")
    assert wf.result.V_ed_pl_RE == pytest.approx(direct.V_ed_pl_RE, rel=RTOL)


def test_given_forces_below_capacity():
    wf = run_given_forces(**SECTION, Ved=100, Med=133)
    direct = run_mode_given_forces(**SECTION, Ved=100, Med=133)

    assert wf.reported_mode == "given_forces"
    assert wf.algorithms_run == ("el1", "plcap", "given_forces")
    assert wf.warnings == ()
    assert wf.result.pl_ratio_LMS == pytest.approx(direct.pl_ratio_LMS, rel=RTOL)


def test_given_forces_elastic_skips_plcap():
    wf = run_given_forces(**SECTION, Ved=60, Med=80)
    assert wf.algorithms_run == ("el1", "given_forces")
    assert wf.result.elastic


def test_given_forces_beyond_capacity_reports_plcap():
    wf = run_given_forces(**SECTION, Ved=200, Med=267)

    assert wf.reported_mode == "plcap"
    assert wf.algorithms_run == ("el1", "plcap")
    assert len(wf.warnings) == 1
    assert 200 >= wf.result.V_ed_pl_RE


def test_given_forces_at_elastic_limit_returns_el1():
    el1 = run_mode_el1(**SECTION, M_V_Ratio=1.333)
    Ved = el1.V_ed_EL1
    wf = run_given_forces(**SECTION, Ved=Ved, Med=Ved * 1.333)

    assert wf.reported_mode == "el1"
    assert wf.result.V_ed_EL1 == pytest.approx(Ved, rel=RTOL)


def test_given_forces_rejects_non_positive_shear():
    with pytest.raises(ValueError):
        run_given_forces(**SECTION, Ved=0, Med=100)


def test_elastic_limit_workflow():
    wf = run_elastic_limit(**SECTION, M_V_Ratio=1.333)
    assert wf.reported_mode == "el1"
    assert wf.result.V_ed_EL1 == pytest.approx(78.0, abs=1.0)


# --- Tee resistance outputs -----------------------------------------------

def test_plcap_tee_resistance_outputs():
    result = run_mode_plcap(**SECTION, M_V_Ratio=1.333)

    assert result.M_T_Rd > 0
    assert result.redistribution_utilisation == pytest.approx(
        result.DM_T / result.M_T_Rd, rel=1e-6)
    assert result.redistribution_utilisation <= 1.0 + 1e-9


def test_given_forces_tee_resistance_outputs():
    elastic = run_mode_given_forces(**SECTION, Ved=60, Med=80)
    assert elastic.M_T_Rd is None and elastic.redistribution_utilisation is None

    result = run_mode_given_forces_elliptical(
        **SECTION, a_b_ratio=1.5, Ved=90, Med=120)
    if result.redistribution:
        assert result.redistribution_utilisation == pytest.approx(
            result.DM_T / result.M_T_Rd, rel=1e-6)


# --- Elliptical: equivalence at a/b = 1 and coordinates -------------------

@pytest.mark.parametrize("M_V_Ratio", [1.333, 2.333])
def test_hms_workflow_circular_elliptical_equivalence(M_V_Ratio):
    circular = run_elastic_limit_hms(**SECTION, M_V_Ratio=M_V_Ratio)
    elliptical = run_elastic_limit_hms(**SECTION, M_V_Ratio=M_V_Ratio, a_b_ratio=1.0)

    assert elliptical.reported_mode == circular.reported_mode
    np.testing.assert_allclose(elliptical.result.s_edge_360,
                               circular.result.s_edge_360, rtol=0, atol=1e-6)
    if circular.reported_mode == "plcap_hms_limit":
        assert elliptical.result.V_ed_pl_RE == pytest.approx(
            circular.result.V_ed_pl_RE, rel=RTOL)
        assert elliptical.result.M_T_Rd == pytest.approx(circular.result.M_T_Rd, rel=RTOL)
        np.testing.assert_allclose(elliptical.result.s_edge_360_RE,
                                   circular.result.s_edge_360_RE, rtol=0, atol=1e-6)


def _on_ellipse(coords, a_semi, b_semi):
    x, y = coords
    return (x / a_semi) ** 2 + (y / b_semi) ** 2 == pytest.approx(1.0, abs=1e-6)


def test_elliptical_coordinates():
    a_b, b_semi = 1.5, SECTION["h_o"] / 2
    a_semi = a_b * b_semi

    plcap = run_mode_plcap_elliptical(**SECTION, a_b_ratio=a_b, M_V_Ratio=1.333)
    el2 = run_mode_el2_elliptical(**SECTION, a_b_ratio=a_b, M_V_Ratio=1.333)

    assert plcap.ellipse_type == "Horizontal" and plcap.a_b_ratio == a_b
    for coords in (plcap.coords_LMS, plcap.coords_HMS, plcap.coords_HMS_RE,
                   el2.coords_critical_Q1, el2.coords_critical_Q2,
                   el2.coords_critical_Q3, el2.coords_critical_Q4):
        assert _on_ellipse(coords, a_semi, b_semi)
    # Quadrant signs: LMS on the left (x < 0), upper Tee above (y > 0).
    assert plcap.coords_LMS[0] < 0 < plcap.coords_LMS[1]
    assert plcap.coords_HMS[0] > 0 and plcap.coords_HMS[1] > 0
    assert el2.coords_critical_Q3[1] < 0 and el2.coords_critical_Q4[1] < 0
    # The perimeter arrays align with the stress array.
    assert plcap.x_360.shape == plcap.y_360.shape == plcap.s_edge_360.shape


# --- Horizontal ellipses only --------------------------------------------

def test_vertical_ellipses_rejected():
    with pytest.raises(ValueError, match="horizontal"):
        run_elastic_limit(**SECTION, M_V_Ratio=1.333, a_b_ratio=0.9)


# --- Plotting -------------------------------------------------------------

def test_plot_edge_stress():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from enhanced_rsm import plot_edge_stress

    ax = plot_edge_stress(run_plastic_capacity(**SECTION, M_V_Ratio=1.333), f_y=355)
    assert ax.name == "rectilinear" and len(ax.get_lines()) >= 2

    ax = plot_edge_stress(
        run_mode_given_forces_elliptical(**SECTION, a_b_ratio=1.5, Ved=90, Med=120))
    assert ax.name == "3d"

    _, flat_ax = plt.subplots()
    with pytest.raises(ValueError):
        plot_edge_stress(run_mode_given_forces_elliptical(
            **SECTION, a_b_ratio=1.5, Ved=40, Med=53), ax=flat_ax)
    plt.close("all")
