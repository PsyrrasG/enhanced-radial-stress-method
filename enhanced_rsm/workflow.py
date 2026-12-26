# Copyright (C) 2026 Georgios Psyrras
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Complete analysis workflows of the Enhanced Radial Stress Method.

The ``run_mode_*`` functions each run one algorithm. A design check, however,
often needs more than one of them, chained together and with decisions made
between them. This module chains them so that a single call reports the state
a designer would act on:

``run_elastic_limit``
    EL1: the shear at which the lower moment side (LMS) first yields.
``run_elastic_limit_hms``
    EL2: the shear at which the higher moment side (HMS) first yields. If the
    LMS has already fully yielded at that shear, the HMS can only reach its
    elastic limit after moment redistribution. In that case the analysis
    continues as a plastic-capacity analysis in HMS-limit mode. That analysis
    stops when the HMS begins to yield after redistribution, and reports the
    redistributed stresses at the EL2 shear.
``run_plastic_capacity``
    EL1, followed by the plastic capacity with moment redistribution, starting
    the shear sweep at the elastic limit.
``run_given_forces``
    The state of the opening under a prescribed shear and moment pair. If the
    applied shear equals the elastic limit, the EL1 result is returned. If it
    exceeds the elastic limit, the plastic capacity is checked first. If the
    applied shear reaches the capacity with redistribution, the plastic-capacity
    result is returned with a warning, because the given forces cannot be
    carried.

Every workflow takes an optional ``a_b_ratio``. With it, the elliptical
implementations are used; without it, the circular ones are used.

Each workflow returns a :class:`WorkflowResult` that holds the result of the
final algorithm run, which algorithms were run, and any warnings.
"""

import math
from typing import Any, NamedTuple, Optional, Tuple

from .el1 import run_mode_el1
from .el2 import run_mode_el2
from .plcap import run_mode_plcap
from .given_forces import run_mode_given_forces
from .el1_elliptical import run_mode_el1_elliptical
from .el2_elliptical import run_mode_el2_elliptical
from .plcap_elliptical import run_mode_plcap_elliptical
from .given_forces_elliptical import run_mode_given_forces_elliptical

__all__ = [
    "WorkflowResult",
    "run_elastic_limit",
    "run_elastic_limit_hms",
    "run_plastic_capacity",
    "run_given_forces",
]


class WorkflowResult(NamedTuple):
    """Result of a complete analysis workflow.

    Attributes
    ----------
    workflow : str
        The workflow that was requested: ``'elastic_limit'``,
        ``'elastic_limit_hms'``, ``'plastic_capacity'`` or ``'given_forces'``.
    reported_mode : str
        The algorithm whose result is held in ``result``: ``'el1'``, ``'el2'``,
        ``'plcap'``, ``'plcap_hms_limit'`` or ``'given_forces'``.
    algorithms_run : tuple of str
        The algorithms run, in order.
    warnings : tuple of str
        Conditions the designer should be aware of. Empty when there are none.
    result : NamedTuple
        The result of the final algorithm (e.g. an ``EL2Result`` or a
        ``PLCAPResult``, or the elliptical equivalent).
    el1 : NamedTuple or None
        The EL1 result, where EL1 was run as part of the workflow.
    el2 : NamedTuple or None
        The EL2 result, where EL2 was run as part of the workflow.
    """

    workflow: str
    reported_mode: str
    algorithms_run: Tuple[str, ...]
    warnings: Tuple[str, ...]
    result: Any
    el1: Optional[Any] = None
    el2: Optional[Any] = None


def _runners(a_b_ratio):
    """Return the four mode runners, bound to the opening shape.

    Every returned runner takes the circular call signature, so the workflows
    below need not know which shape they are analysing.
    """
    if a_b_ratio is None:
        return run_mode_el1, run_mode_el2, run_mode_plcap, run_mode_given_forces

    def el1(h, h_o, b_f, t_w, t_f, r, f_y, M_V_Ratio):
        return run_mode_el1_elliptical(h, h_o, a_b_ratio, b_f, t_w, t_f, r, f_y, M_V_Ratio)

    def el2(h, h_o, b_f, t_w, t_f, r, f_y, M_V_Ratio, **kwargs):
        return run_mode_el2_elliptical(h, h_o, a_b_ratio, b_f, t_w, t_f, r, f_y, M_V_Ratio, **kwargs)

    def plcap(h, h_o, b_f, t_w, t_f, r, f_y, M_V_Ratio, **kwargs):
        return run_mode_plcap_elliptical(h, h_o, a_b_ratio, b_f, t_w, t_f, r, f_y, M_V_Ratio, **kwargs)

    def given_forces(h, h_o, b_f, t_w, t_f, r, f_y, Ved, Med, **kwargs):
        return run_mode_given_forces_elliptical(h, h_o, a_b_ratio, b_f, t_w, t_f, r, f_y,
                                                Ved, Med, **kwargs)

    return el1, el2, plcap, given_forces


def run_elastic_limit(h, h_o, b_f, t_w, t_f, r, f_y, M_V_Ratio, a_b_ratio=None):
    """Elastic limit of the lower moment side (EL1).

    Parameters
    ----------
    h, h_o, b_f, t_w, t_f, r, f_y : float
        Section depth, opening depth, flange width, web thickness, flange
        thickness, root radius (mm) and yield strength (MPa).
    M_V_Ratio : float
        Moment-to-shear ratio at the opening centre-line (m).
    a_b_ratio : float, optional
        Ratio of the horizontal to the vertical axis of an elliptical opening.
        Omit for a circular opening.

    Returns
    -------
    WorkflowResult
    """
    el1_run, _, _, _ = _runners(a_b_ratio)
    el1 = el1_run(h, h_o, b_f, t_w, t_f, r, f_y, M_V_Ratio)
    return WorkflowResult("elastic_limit", "el1", ("el1",), (), el1, el1=el1)


def run_elastic_limit_hms(h, h_o, b_f, t_w, t_f, r, f_y, M_V_Ratio, max_n=20,
                          a_b_ratio=None):
    """Elastic limit of the higher moment side, with redistribution if required.

    EL2 is run first. If the LMS has fully yielded at the EL2 shear
    (``redistribution_required``), the HMS cannot reach that elastic limit
    without moment redistribution, so the EL2 result does not describe a state
    the opening can reach. EL1 is then run, followed by a plastic-capacity
    analysis in HMS-limit mode. That analysis starts at the elastic limit and
    stops when the HMS begins to yield after redistribution. Its result, with
    the redistributed stresses evaluated at the EL2 shear, is returned.

    Parameters
    ----------
    h, h_o, b_f, t_w, t_f, r, f_y, M_V_Ratio, a_b_ratio
        As for :func:`run_elastic_limit`.
    max_n : float, optional
        Upper bound of the plasticity strain factor grid (default 20).

    Returns
    -------
    WorkflowResult
        ``reported_mode`` is ``'el2'``, or ``'plcap_hms_limit'`` when the
        redistribution was required.
    """
    el1_run, el2_run, plcap_run, _ = _runners(a_b_ratio)
    section = (h, h_o, b_f, t_w, t_f, r, f_y, M_V_Ratio)

    el2 = el2_run(*section, max_n=max_n)
    if not el2.redistribution_required:
        return WorkflowResult("elastic_limit_hms", "el2", ("el2",), (), el2, el2=el2)

    el1 = el1_run(*section)
    plcap = plcap_run(*section, max_n=max_n,
                      min_Ved=el1.V_ed_EL1 * 1e3, Ved_EL2=el2.V_ed_EL2 * 1e3)
    warning = (
        f"The lower moment side has fully yielded ({el2.pl_ratio_Q1:.1f}%) at the "
        f"higher moment side's elastic limit ({el2.V_ed_EL2:.1f} kN); the elastic "
        f"limit is reported after moment redistribution."
    )
    return WorkflowResult("elastic_limit_hms", "plcap_hms_limit",
                          ("el2", "el1", "plcap"), (warning,), plcap, el1=el1, el2=el2)


def run_plastic_capacity(h, h_o, b_f, t_w, t_f, r, f_y, M_V_Ratio, max_n=20,
                         a_b_ratio=None):
    """Plastic capacity with moment redistribution.

    EL1 is run first and its shear is used as the start of the plastic-capacity
    sweep.

    Parameters
    ----------
    h, h_o, b_f, t_w, t_f, r, f_y, M_V_Ratio, max_n, a_b_ratio
        As for :func:`run_elastic_limit_hms`.

    Returns
    -------
    WorkflowResult
    """
    el1_run, _, plcap_run, _ = _runners(a_b_ratio)
    section = (h, h_o, b_f, t_w, t_f, r, f_y, M_V_Ratio)

    el1 = el1_run(*section)
    plcap = plcap_run(*section, max_n=max_n, min_Ved=el1.V_ed_EL1 * 1e3)
    return WorkflowResult("plastic_capacity", "plcap", ("el1", "plcap"), (),
                          plcap, el1=el1)


def run_given_forces(h, h_o, b_f, t_w, t_f, r, f_y, Ved, Med, max_n=20,
                     a_b_ratio=None):
    """State of the opening under a prescribed shear and moment pair.

    The moment-to-shear ratio is taken as ``Med / Ved`` and EL1 is run at it.

    * If ``Ved`` equals the elastic limit, the EL1 result is returned.
    * If ``Ved`` exceeds the elastic limit, the plastic capacity is determined.
      If ``Ved`` reaches the capacity with redistribution, the forces cannot be
      carried. The plastic-capacity result is then returned with a warning.
    * Otherwise the Given Forces analysis is run, using the EL1 shear.

    Parameters
    ----------
    h, h_o, b_f, t_w, t_f, r, f_y, max_n, a_b_ratio
        As for :func:`run_elastic_limit_hms`.
    Ved : float
        Applied shear at the opening centre-line (kN). Must be positive.
    Med : float
        Applied moment at the opening centre-line (kNm).

    Returns
    -------
    WorkflowResult
        ``reported_mode`` is ``'el1'``, ``'plcap'`` (forces beyond the capacity)
        or ``'given_forces'``.
    """
    if Ved <= 0:
        raise ValueError("Ved must be positive.")
    el1_run, _, plcap_run, gf_run = _runners(a_b_ratio)
    M_V_Ratio = Med / Ved
    section = (h, h_o, b_f, t_w, t_f, r, f_y)

    el1 = el1_run(*section, M_V_Ratio)
    Ved_EL1 = el1.V_ed_EL1

    if math.isclose(Ved, Ved_EL1, rel_tol=1e-9, abs_tol=1e-9):
        return WorkflowResult("given_forces", "el1", ("el1",), (), el1, el1=el1)

    algorithms = ["el1"]
    if Ved > Ved_EL1:
        plcap = plcap_run(*section, M_V_Ratio, max_n=max_n, min_Ved=Ved_EL1 * 1e3)
        algorithms.append("plcap")
        if Ved >= plcap.V_ed_pl_RE:
            warning = (
                f"The applied shear ({Ved:.1f} kN) reaches or exceeds the plastic "
                f"capacity with redistribution ({plcap.V_ed_pl_RE:.1f} kN); the "
                f"plastic-capacity result is reported instead."
            )
            return WorkflowResult("given_forces", "plcap", tuple(algorithms),
                                  (warning,), plcap, el1=el1)

    gf = gf_run(*section, Ved, Med, Ved_EL1=Ved_EL1, max_n=max_n)
    algorithms.append("given_forces")
    warnings = ()
    if gf.total_failure:
        warnings = ("The higher moment side has fully yielded at these forces.",)
    return WorkflowResult("given_forces", "given_forces", tuple(algorithms),
                          warnings, gf, el1=el1)


if __name__ == "__main__":
    # Demonstration runs (UB 457x152x52, S355, 75%h circular opening).
    section = dict(h=449.8, h_o=337.35, b_f=152.4, t_w=7.6, t_f=10.9, r=10.2, f_y=355)

    def show(label, wf):
        print(f"{label}: reported '{wf.reported_mode}' after {' -> '.join(wf.algorithms_run)}")
        for warning in wf.warnings:
            print(f"  WARNING: {warning}")

    show("Elastic limit (HMS), M/V = 1.333", run_elastic_limit_hms(**section, M_V_Ratio=1.333))
    wf = run_elastic_limit_hms(**section, M_V_Ratio=2.333)
    show("Elastic limit (HMS), M/V = 2.333", wf)
    print(f"  V_ed = {wf.result.V_ed_pl_RE:.0f} kN, stop criterion: {wf.result.stop_criterion}")
    show("Given forces, 100 kN / 133 kNm", run_given_forces(**section, Ved=100, Med=133))
    wf = run_given_forces(**section, Ved=200, Med=267)
    show("Given forces, 200 kN / 267 kNm", wf)
