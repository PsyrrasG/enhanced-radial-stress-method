# Copyright (C) 2026 Georgios Psyrras
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Command-line interface for the Enhanced Radial Stress Method.

A single entry point dispatches to the four analysis modes through subcommands::

    enhanced-rsm el1           --h 449.8 ... --mv 1.333
    enhanced-rsm el2           --h 449.8 ... --mv 1.333
    enhanced-rsm plcap         --h 449.8 ... --mv 1.333
    enhanced-rsm given-forces  --h 449.8 ... --ved 100 --med 133

The section geometry and material flags are shared by every subcommand; each
subcommand adds only the arguments specific to it. ``--ab`` selects an
elliptical opening with the given axis ratio.

``el2``, ``plcap`` and ``given-forces`` run the complete workflows of
:mod:`enhanced_rsm.workflow` (for example, ``el2`` continues with moment
redistribution when the lower moment side has already fully yielded). Add
``--standalone`` to run the single algorithm only.

Results are printed as a readable summary and can additionally be written to a
JSON file with ``--output``. ``--plot`` draws the edge-stress distribution
(requires matplotlib).
"""

import argparse
import json
import sys

import numpy as np

from . import __version__
from .el1 import run_mode_el1
from .el2 import run_mode_el2
from .plcap import run_mode_plcap
from .given_forces import run_mode_given_forces
from .el1_elliptical import run_mode_el1_elliptical
from .el2_elliptical import run_mode_el2_elliptical
from .plcap_elliptical import run_mode_plcap_elliptical
from .given_forces_elliptical import run_mode_given_forces_elliptical
from .workflow import (
    run_elastic_limit,
    run_elastic_limit_hms,
    run_plastic_capacity,
    run_given_forces,
)


def _section_parser():
    """Return a parent parser holding the shared section and material flags."""
    parser = argparse.ArgumentParser(add_help=False)
    section = parser.add_argument_group("section geometry and material")
    section.add_argument("--h", type=float, required=True,
                         help="section depth (mm)")
    section.add_argument("--ho", type=float, required=True, dest="h_o",
                         help="opening diameter (mm)")
    section.add_argument("--bf", type=float, required=True, dest="b_f",
                         help="flange width (mm)")
    section.add_argument("--tw", type=float, required=True, dest="t_w",
                         help="web thickness (mm)")
    section.add_argument("--tf", type=float, required=True, dest="t_f",
                         help="flange thickness (mm)")
    section.add_argument("--r", type=float, required=True,
                         help="root radius (mm)")
    section.add_argument("--fy", type=float, required=True, dest="f_y",
                         help="yield strength (MPa)")
    section.add_argument("--ab", type=float, default=None, dest="a_b_ratio",
                         help="elliptical opening: ratio of the horizontal to the "
                              "vertical axis (omit for a circular opening)")

    output = parser.add_argument_group("output")
    output.add_argument("--output", metavar="FILE",
                        help="write the full results to a JSON file")
    output.add_argument("--stresses", action="store_true",
                        help="also print the edge-stress distribution")
    output.add_argument("--plot", nargs="?", const="", default=None,
                        metavar="FILE",
                        help="plot the edge-stress distribution; shown on screen, "
                             "or saved to FILE if given (requires matplotlib)")
    return parser


def _add_standalone(parser):
    """Add the flag that bypasses the workflow and runs one algorithm only."""
    parser.add_argument("--standalone", action="store_true",
                        help="run this algorithm only, without the workflow "
                             "around it")


def _build_parser():
    """Return the top-level argument parser with one subcommand per mode."""
    shared = _section_parser()
    parser = argparse.ArgumentParser(
        prog="enhanced-rsm",
        description="Enhanced Radial Stress Method for perforated steel beams "
                    "with circular or elliptical web openings.",
        epilog="Example: enhanced-rsm plcap --h 449.8 --ho 337.35 --bf 152.4 "
               "--tw 7.6 --tf 10.9 --r 10.2 --fy 355 --mv 1.333",
    )
    parser.add_argument("--version", action="version",
                        version=f"enhanced-rsm {__version__}")
    subparsers = parser.add_subparsers(dest="mode", required=True,
                                       metavar="MODE")

    el1 = subparsers.add_parser(
        "el1", parents=[shared], help="elastic limit (lower moment side)",
        description="Determine the shear at which the lower moment side first "
                    "reaches yield.")
    el1.add_argument("--mv", type=float, required=True, dest="M_V_Ratio",
                     help="moment-to-shear ratio at the opening centre-line (m)")

    el2 = subparsers.add_parser(
        "el2", parents=[shared], help="elastic limit (higher moment side)",
        description="Determine the shear at which the higher moment side first "
                    "reaches yield, and the plasticity already developed on the "
                    "lower moment side at that shear. If the lower moment side "
                    "has already fully yielded, the analysis continues with "
                    "moment redistribution (unless --standalone).")
    el2.add_argument("--mv", type=float, required=True, dest="M_V_Ratio",
                     help="moment-to-shear ratio at the opening centre-line (m)")
    el2.add_argument("--max-n", type=float, default=20, dest="max_n",
                     help="upper bound of the plasticity strain factor "
                          "(default: 20)")
    _add_standalone(el2)

    plcap = subparsers.add_parser(
        "plcap", parents=[shared], help="plastic capacity with redistribution",
        description="Determine the plastic capacity, with and without moment "
                    "redistribution from the lower to the higher moment side.")
    plcap.add_argument("--mv", type=float, required=True, dest="M_V_Ratio",
                       help="moment-to-shear ratio at the opening centre-line (m)")
    plcap.add_argument("--max-n", type=float, default=20, dest="max_n",
                       help="upper bound of the plasticity strain factor "
                            "(default: 20)")
    _add_standalone(plcap)

    gf = subparsers.add_parser(
        "given-forces", parents=[shared],
        help="state of the opening at a prescribed shear and moment",
        description="Report the state of the opening under a prescribed pair of "
                    "applied forces. Forces at or beyond the plastic capacity "
                    "are reported with a warning (unless --standalone).")
    gf.add_argument("--ved", type=float, required=True, dest="Ved",
                    help="applied shear at the opening centre-line (kN)")
    gf.add_argument("--med", type=float, required=True, dest="Med",
                    help="applied moment at the opening centre-line (kNm)")
    gf.add_argument("--ved-el1", type=float, default=None, dest="Ved_EL1",
                    help="elastic limit (kN), with --standalone only; computed "
                         "automatically if omitted")
    gf.add_argument("--max-n", type=float, default=20, dest="max_n",
                    help="upper bound of the plasticity strain factor "
                         "(default: 20)")
    _add_standalone(gf)

    return parser


def _format_value(value):
    """Render a single result field for the printed summary."""
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.3f}" if abs(value) < 10 else f"{value:.2f}"
    return str(value)


def _print_summary(mode, result, show_stresses=False, workflow=None):
    """Print a readable summary of a mode result."""
    print(f"\nEnhanced RSM - mode '{mode}'")
    print("=" * (22 + len(mode)))
    if workflow is not None:
        print(f"  {'algorithms run':<24}: {' -> '.join(workflow.algorithms_run)}")
        print(f"  {'reported result':<24}: {workflow.reported_mode}")
        for warning in workflow.warnings:
            print(f"  WARNING: {warning}")
        print()
    for name, value in zip(result._fields, result):
        if isinstance(value, np.ndarray):
            if show_stresses:
                print(f"  {name}:")
                for i in range(0, len(value), 12):
                    row = "  ".join(f"{v:7.1f}" for v in value[i:i + 12])
                    print(f"    {i:>3d}: {row}")
            else:
                print(f"  {name:<24}: {len(value)} values "
                      f"(use --stresses to print)")
        else:
            print(f"  {name:<24}: {_format_value(value)}")
    print()


def _to_serialisable(result):
    """Convert a result to plain Python types for JSON output."""
    out = {}
    for name, value in zip(result._fields, result):
        if isinstance(value, np.ndarray):
            out[name] = [float(v) for v in value]
        elif isinstance(value, tuple):
            out[name] = [float(v) for v in value]
        elif isinstance(value, (np.floating, np.integer)):
            out[name] = value.item()
        else:
            out[name] = value
    return out


_CIRCULAR = {
    "el1": run_mode_el1,
    "el2": run_mode_el2,
    "plcap": run_mode_plcap,
    "given-forces": run_mode_given_forces,
}
_ELLIPTICAL = {
    "el1": run_mode_el1_elliptical,
    "el2": run_mode_el2_elliptical,
    "plcap": run_mode_plcap_elliptical,
    "given-forces": run_mode_given_forces_elliptical,
}
_WORKFLOWS = {
    "el1": run_elastic_limit,
    "el2": run_elastic_limit_hms,
    "plcap": run_plastic_capacity,
    "given-forces": run_given_forces,
}


def _run(mode, params, standalone):
    """Run a mode, standalone or as a workflow. Returns ``(result, workflow)``."""
    if standalone:
        a_b_ratio = params.pop("a_b_ratio")
        if a_b_ratio is None:
            return _CIRCULAR[mode](**params), None
        return _ELLIPTICAL[mode](a_b_ratio=a_b_ratio, **params), None
    workflow = _WORKFLOWS[mode](**params)
    return workflow.result, workflow


def _plot(result, f_y, target, title):
    """Draw the edge-stress plot, on screen or to a file."""
    try:
        from .plotting import plot_edge_stress
        if target:
            import matplotlib
            matplotlib.use("Agg")
        ax = plot_edge_stress(result, f_y=f_y, title=title)
    except ImportError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if target:
        ax.figure.savefig(target, dpi=150, bbox_inches="tight")
        print(f"Plot written to {target}\n")
    else:
        import matplotlib.pyplot as plt
        plt.show()
    return 0


def main(argv=None):
    """Parse the command line, run the requested mode and report the result."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    params = vars(args).copy()
    mode = params.pop("mode")
    output = params.pop("output")
    show_stresses = params.pop("stresses")
    plot = params.pop("plot")
    # el1 is a single algorithm, so it has no --standalone flag.
    standalone = params.pop("standalone", True)

    if params.get("Ved_EL1") is not None and not standalone:
        parser.error("--ved-el1 can only be used with --standalone")
    if not standalone:
        params.pop("Ved_EL1", None)

    try:
        result, workflow = _run(mode, dict(params), standalone)
    except (ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    _print_summary(mode, result, show_stresses, workflow)

    if output:
        report = {"mode": mode, "inputs": params}
        if workflow is not None:
            report["workflow"] = {
                "algorithms_run": list(workflow.algorithms_run),
                "reported_mode": workflow.reported_mode,
                "warnings": list(workflow.warnings),
            }
        report["results"] = _to_serialisable(result)
        with open(output, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        print(f"Results written to {output}\n")

    if plot is not None:
        title = f"Edge stress - {mode}" + (
            f" (a/b = {params['a_b_ratio']:g})" if params.get("a_b_ratio") else "")
        return _plot(result, params["f_y"], plot, title)

    return 0


if __name__ == "__main__":
    sys.exit(main())
