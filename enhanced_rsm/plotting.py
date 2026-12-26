# Copyright (C) 2026 Georgios Psyrras
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Plots of the edge-stress distribution around the opening.

:func:`plot_edge_stress` takes the result of any analysis mode, or a
:class:`~enhanced_rsm.workflow.WorkflowResult`, and plots the normal edge stress
along the opening edge:

* **Circular openings:** a 2D line plot of stress against the position around
  the edge (0-359 degrees).
* **Elliptical openings:** a 3D stem plot, with each stress drawn at its
  ``(x, y)`` position on the perimeter so that the shape of the opening is kept.
  The plot can be rotated with the mouse when shown in an interactive window
  (``show=True``, the CLI's ``--plot`` without a file name, or
  ``%matplotlib widget`` in Jupyter, which needs the ``ipympl`` package).

Where the result carries a redistributed distribution (``s_edge_360_RE``, from a
plastic-capacity analysis), both distributions are drawn: orange without
redistribution and purple with it. A single distribution is drawn in purple.

The array index runs clockwise from the horizontal axis on the lower moment side
(LMS): 0-89 is Q1 (upper LMS), 90-179 is Q2 (upper HMS), 180-269 is Q3 (bottom
HMS) and 270-359 is Q4 (bottom LMS).

matplotlib is an optional dependency, installed with
``pip install enhanced-rsm[plot]``.
"""

import numpy as np

__all__ = ["plot_edge_stress"]

_WITHOUT_RE = "C1"  # orange
_WITH_RE = "C4"     # purple
_QUADRANT_LABELS = ("Q1 (LMS)", "Q2 (HMS)", "Q3 (HMS)", "Q4 (LMS)")

# Gridline spacing: position (degrees) and stress (MPa), major and minor.
_X_MAJOR, _X_MINOR = 15, 5
_STRESS_MAJOR, _STRESS_MINOR = 50, 25


def _stress_limit(series, f_y):
    """Return the stress-axis limit: the next major gridline above the peak.

    The peak is the larger of ``f_y`` (if given) and the largest absolute
    stress plotted, so that, for example, f_y = 355 MPa gives an axis to
    +/- 400 MPa. A peak on a gridline goes to the next one, so that the
    yield plateau never lies on the frame.
    """
    peak = max(float(np.nanmax(np.abs(stresses))) for _, _, stresses in series)
    if f_y is not None:
        peak = max(peak, float(f_y))
    return (np.floor(peak / _STRESS_MAJOR) + 1) * _STRESS_MAJOR


def _import_pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise ImportError(
            "Plotting requires matplotlib. Install it with "
            "'pip install enhanced-rsm[plot]' or 'pip install matplotlib'."
        ) from error
    return plt


def _series(result):
    """Return ``[(label, colour, stresses), ...]`` for the distributions held."""
    s_edge = np.asarray(result.s_edge_360, dtype=float)
    s_edge_RE = getattr(result, "s_edge_360_RE", None)
    if s_edge_RE is None:
        return [("Edge stress", _WITH_RE, s_edge)]
    return [
        ("Without redistribution", _WITHOUT_RE, s_edge),
        ("With redistribution", _WITH_RE, np.asarray(s_edge_RE, dtype=float)),
    ]


def _plot_2d(ax, series, f_y):
    import matplotlib.ticker as plt_ticker

    position = np.arange(len(series[0][2]))
    for label, colour, stresses in series:
        ax.plot(position, stresses, color=colour, linewidth=2, label=label)

    # Quadrant boundaries and names.
    for boundary in (90, 180, 270):
        ax.axvline(boundary, color="0.75", linewidth=0.8)
    for i, name in enumerate(_QUADRANT_LABELS):
        ax.text(45 + 90 * i, 1.01, name, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", color="0.3")
    ax.axhline(0, color="0.6", linewidth=0.8)

    ax.set_xlim(0, 359)
    ax.set_xticks(np.arange(0, 361, _X_MAJOR))
    ax.set_xticks(np.arange(0, 361, _X_MINOR), minor=True)
    limit = _stress_limit(series, f_y)
    ax.set_ylim(-limit, limit)
    ax.yaxis.set_major_locator(plt_ticker.MultipleLocator(_STRESS_MAJOR))
    ax.yaxis.set_minor_locator(plt_ticker.MultipleLocator(_STRESS_MINOR))
    ax.set_xlabel("Position around the opening edge (degrees)")
    ax.set_ylabel("Edge stress (MPa)")
    ax.grid(True, which="major", color="0.85")
    ax.grid(True, which="minor", color="0.94", linewidth=0.6)
    ax.set_axisbelow(True)


def _plot_3d(ax, series, x, y, f_y, stride, azim, elev):
    # The opening outline, closed, at zero stress.
    ax.plot(np.append(x, x[0]), np.append(y, y[0]), np.zeros(len(x) + 1),
            color="0.5", linewidth=1)
    markers = ("o", "x")
    for (label, colour, stresses), marker in zip(series, markers):
        container = ax.stem(x[::stride], y[::stride], stresses[::stride], orientation="z",
                            linefmt=f"{colour}-", markerfmt=f"{colour}{marker}",
                            basefmt=" ", label=label)
        container.stemlines.set_linewidth(0.6)
        container.stemlines.set_alpha(0.6)
        container.markerline.set_markersize(3.5)

    limit = _stress_limit(series, f_y)
    ax.set_zlim(-limit, limit)

    # Equal scales on x and y, so that the opening keeps its true shape.
    x_extent, y_extent = 1.05 * np.max(np.abs(x)), 1.05 * np.max(np.abs(y))
    ax.set_xlim(-x_extent, x_extent)
    ax.set_ylim(-y_extent, y_extent)
    ax.set_box_aspect((x_extent, y_extent, max(x_extent, y_extent)))
    ax.set_xlabel("x (mm)\n[horizontal]", labelpad=12)
    ax.set_ylabel("y (mm)\n[vertical]", labelpad=12)
    ax.set_zlabel("Edge stress (MPa)", labelpad=8)
    ax.view_init(azim=azim, elev=elev)


def plot_edge_stress(result, f_y=None, ax=None, title=None, stride=2,
                     azim=-45, elev=22.5, show=False):
    """Plot the edge-stress distribution of an analysis result.

    Parameters
    ----------
    result : NamedTuple or WorkflowResult
        The result of any analysis mode, circular or elliptical, or of a
        workflow (whose final result is plotted).
    f_y : float, optional
        Yield strength (MPa). When given, the stress axis extends to the next
        major gridline (every 50 MPa) above f_y, e.g. +/- 400 MPa for
        f_y = 355 MPa; otherwise to the one above the largest stress plotted.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. For an elliptical result these must be 3D axes
        (``projection='3d'``). A new figure is created if omitted.
    title : str, optional
        Plot title.
    stride : int, optional
        3D plot only: draw every ``stride``-th perimeter point (default 2), so
        that the stems stay legible. Use 1 to draw all 360 points.
    azim, elev : float, optional
        3D plot only: initial viewing angles in degrees (default -45 and
        22.5). The view can then be rotated with the mouse in any interactive
        window (``show=True``, or ``%matplotlib widget`` in Jupyter), or
        changed afterwards with ``ax.view_init(azim=..., elev=...)``.
    show : bool, optional
        Call ``matplotlib.pyplot.show()`` after drawing (default False).

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    plt = _import_pyplot()

    # A WorkflowResult carries the result of its final algorithm.
    if hasattr(result, "workflow") and hasattr(result, "result"):
        result = result.result

    series = _series(result)
    x = getattr(result, "x_360", None)
    y = getattr(result, "y_360", None)
    elliptical = x is not None and y is not None

    if elliptical:
        if ax is None:
            ax = plt.figure(figsize=(10, 9)).add_subplot(111, projection="3d")
        elif getattr(ax, "name", None) != "3d":
            raise ValueError("An elliptical result needs 3D axes (projection='3d').")
        _plot_3d(ax, series, np.asarray(x), np.asarray(y), f_y, max(1, int(stride)),
                 azim, elev)
    else:
        if ax is None:
            _, ax = plt.subplots(figsize=(12, 5.5), layout="constrained")
        _plot_2d(ax, series, f_y)

    if len(series) > 1:
        ax.legend(loc="upper left")
    if title:
        ax.set_title(title, pad=22 if not elliptical else None)
    if show:
        plt.show()
    return ax
