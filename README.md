# Enhanced Radial Stress Method

[![DOI](https://zenodo.org/badge/github/1309279176.svg)](https://doi.org/10.5281/zenodo.25671673)

Algorithmic implementation of the **Enhanced Radial Stress Method (Enhanced RSM)** for the *Vierendeel* bending design of perforated steel I-beams with circular or elliptical web openings, in accordance with **BS EN 1993-1-13:2024**.

The simplified methods in EN 1993-1-13 evaluate the *Vierendeel* bending resistance at a small number of predetermined cross-sections and select either the elastic or the fully plastic resistance according to the section classification, which produces a step between the two. The Enhanced RSM removes that step by allowing the inclined Tee section to develop a continuous level of plasticity – but in doing so it replaces a closed-form evaluation with an iterative search, which is why it needs software.

![Enhanced RSM force equilibrium in the upper Tee (Q1 and Q2)](docs/images/enhancedrsm_equilibrium.png)

Three features make the method impractical by hand:

- the **level of plasticity is unknown** and must be found by increasing a strain factor `n` until the applied moment on the inclined plane equals the section's elasto-plastic resistance, each trial requiring the solution of a quadratic equilibrium relation;
- the **critical plane is unknown** — the most highly stressed inclined section migrates around the opening edge as the load and the shear–moment ratio change, so it must be searched for;
- the **capacity depends on moment redistribution** between the lower and higher moment sides, which is itself determined incrementally and bounded by two competing limits.

This package implements that method as a small, dependency-light Python library with a command-line interface.

---

## What's new in v1.1.1

- **Open-source licence.** The code is now released under the GNU General Public License v3.0 or later (see [Licence](#licence)).
- **Vertical ellipses rejected.** Elliptical analyses with `a_b_ratio` < 1 now stop with a clear error, as they are outside the validated scope.


## What's new in v1.1.0

Version 1.1.0 adds the workflow logic of the desktop application, so that the analyses can be chained as a design check would chain them. The `run_mode_*` functions keep their v1.0.0 signatures and results (apart from the fix below); the new outputs are extra fields at the end of the result tuples. On the command line, `el2`, `plcap` and `given-forces` now run the complete workflows by default.

- **Complete workflows** (`enhanced_rsm.workflow`). New functions `run_elastic_limit`, `run_elastic_limit_hms`, `run_plastic_capacity` and `run_given_forces` run the algorithms in sequence and make the decisions between them (see [Complete workflows](#complete-workflows)). The `el2`, `plcap` and `given-forces` commands now use them; `--standalone` runs a single algorithm as before.
- **HMS-limit mode for the plastic capacity.** If the LMS has already fully yielded at the HMS elastic limit, `run_mode_plcap(..., Ved_EL2=...)` continues with moment redistribution. It stops when the HMS starts to yield after redistribution (stop criterion `"Elastic Limit 2."`) and evaluates the redistributed stresses at the EL2 shear.
- **Given forces beyond the capacity.** When the applied shear reaches the plastic capacity with redistribution, the plastic-capacity result is reported with a warning. When it equals the elastic limit, the EL1 result is reported.
- **Tee resistance.** The plastic-capacity and given-forces results now include `M_T_Rd`, the Tee's reduced plastic bending resistance at the opening centre-line (kNm), and `redistribution_utilisation` (`DM_T / M_T_Rd`).
- **Locations on elliptical openings.** The elliptical opening results now include the `(x, y)` coordinates of every critical point (`coords_*`), the perimeter coordinates `x_360` and `y_360`, `a_b_ratio` and `ellipse_type`.
- **Elliptical openings from the command line** with `--ab`.
- **Edge-stress plots.** `plot_edge_stress` draws a 2D plot for circular openings and a 3D stem plot for elliptical ones; `--plot` does the same from the command line (see [Plotting edge stresses](#plotting-edge-stresses)).
- **Fix.** In the plastic-capacity analysis, the LMS critical plane is now always taken from the step that set the plastic capacity. Previously, a fallback could replace a critical plane at index 0 with the plane of peak edge stress.
- **uv support** documented as an alternative to pip for installation and development.

---

## Installation

Requires Python 3.9 or later.

```bash
git clone https://github.com/PsyrrasG/enhanced-radial-stress-method.git
cd enhanced-radial-stress-method

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt    # pinned versions, for reproducibility
pip install -e .                   # installs the `enhanced-rsm` command
```

Alternatively, with [uv](https://docs.astral.sh/uv/), which does not require pip:

```bash
uv venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

uv pip install -r requirements.txt
uv pip install -e .
```

To try the command without cloning or installing anything, uv can run it straight from GitHub:

```bash
uvx --from git+https://github.com/PsyrrasG/enhanced-radial-stress-method@v1.1.1 enhanced-rsm --help
```

A `Dockerfile` is also provided if you want a fully reproducible environment:

```bash
docker build -t enhanced-rsm .
docker run --rm enhanced-rsm --help
```

---

## Quick start

Analyse a UB 457×152×52 in S355 with a circular opening of 75 % of the section depth, at a moment-to-shear ratio of 1.333 m:

```bash
enhanced-rsm el1 --h 449.8 --ho 337.35 --bf 152.4 --tw 7.6 --tf 10.9 --r 10.2 --fy 355 --mv 1.333
```

```
Enhanced RSM - mode 'el1'
=========================
  duration                : 0.037
  V_ed_EL1                : 78.00
  M_ed_EL1                : 103.97
  theta_critical_Q1       : 18
  theta_critical_Q2       : 27
  theta_critical_Q3       : 27
  theta_critical_Q4       : 18
  s_edge_max_Q1           : -356.19
  s_edge_max_Q2           : 265.63
  s_edge_max_Q3           : -265.63
  s_edge_max_Q4           : 356.19
  s_edge_360              : 360 values (use --stresses to print)
```

The same analysis from Python:

```python
from enhanced_rsm import run_mode_el1

result = run_mode_el1(h=449.8, h_o=337.35, b_f=152.4, t_w=7.6,
                      t_f=10.9, r=10.2, f_y=355, M_V_Ratio=1.333)

print(result.V_ed_EL1)          # 78.0 kN
print(result.theta_critical_Q1) # 18 degrees
print(result.s_edge_360.shape)  # (360,)
```

---

## Analysis modes

All four modes share the same numerical core and differ only in what they hold fixed and what they solve for. They are best understood as **one method with four entry points**.

| Mode | Command | What it determines |
|------|---------|--------------------|
| **EL1** | `el1` | Elastic limit — the shear at which the lower moment side (LMS) first yields |
| **EL2** | `el2` | Elastic limit of the higher moment side (HMS), plus the plasticity already developed on the LMS at that shear |
| **PLCAP** | `plcap` | Plastic capacity, with and without moment redistribution from the LMS to the HMS |
| **Given Forces** | `given-forces` | The state of the opening at a prescribed shear and moment |

Two of these correspond to response stages identified in the finite element studies (the elastic limit and the plastic capacity). The other two are operational entry points: EL2 reports the companion higher-moment-side limit, and Given Forces lets an engineer inspect the section at a chosen pair of forces.

Each mode exists in a circular and an elliptical form. They share the same orchestration and the same geometry-independent numerics, and differ only in how the opening is discretised — see [Elliptical openings](#elliptical-openings) below.

### Complete workflows

The four modes can be run on their own (`run_mode_*`), or chained as complete workflows. The workflows follow the logic of the desktop application:

| Workflow | Command | Algorithms run |
|----------|---------|----------------|
| `run_elastic_limit` | `el1` | EL1 |
| `run_elastic_limit_hms` | `el2` | EL2. If the LMS has fully yielded at the EL2 shear, the HMS cannot reach that limit without redistribution: EL1 and PLCAP then follow, with PLCAP in HMS-limit mode |
| `run_plastic_capacity` | `plcap` | EL1, then PLCAP from the elastic limit upwards |
| `run_given_forces` | `given-forces` | EL1 at `M/V = Med / Ved`. If `Ved` equals the elastic limit, the EL1 result is reported. Above it, PLCAP checks the capacity: if `Ved` reaches the capacity with redistribution, the PLCAP result is reported with a warning. Otherwise Given Forces runs |

Each workflow returns a `WorkflowResult` with the final `result`, the `reported_mode`, the `algorithms_run`, any `warnings`, and the intermediate `el1` and `el2` results:

```python
from enhanced_rsm import run_elastic_limit_hms

wf = run_elastic_limit_hms(h=449.8, h_o=337.35, b_f=152.4, t_w=7.6,
                           t_f=10.9, r=10.2, f_y=355, M_V_Ratio=2.333)

print(wf.algorithms_run)           # ('el2', 'el1', 'plcap')
print(wf.reported_mode)            # 'plcap_hms_limit'
print(wf.result.V_ed_pl_RE)        # 93.0 kN
print(wf.result.stop_criterion)    # 'Elastic Limit 2.'
```

Every workflow takes an optional `a_b_ratio`; when given, the elliptical implementations are used.

### Shared arguments

Every mode takes the section geometry and material:

| Flag | Quantity | Unit |
|------|----------|------|
| `--h` | section depth | mm |
| `--ho` | opening diameter | mm |
| `--bf` | flange width | mm |
| `--tw` | web thickness | mm |
| `--tf` | flange thickness | mm |
| `--r` | root radius | mm |
| `--fy` | yield strength | MPa |
| `--ab` | elliptical opening only: ratio of horizontal to vertical axis | – |

Plus three output options: `--output FILE` writes the full results to JSON, `--stresses` prints the edge-stress distribution, and `--plot [FILE]` plots it (on screen, or saved to `FILE`; requires matplotlib).

### Mode-specific arguments

`el1`, `el2`, `plcap` take `--mv`, the moment-to-shear ratio at the opening centre-line (m). `el2` and `plcap` also accept `--max-n` (default 20), the upper bound of the plasticity strain factor grid — raising it is not normally necessary, since values beyond full plasticity are not physically meaningful.

`given-forces` takes `--ved` (applied shear, kN) and `--med` (applied moment, kNm).

`el2`, `plcap` and `given-forces` run the [complete workflows](#complete-workflows) by default. Add `--standalone` to run the single algorithm only; with it, `given-forces` also accepts `--ved-el1` (the elastic limit in kN, computed automatically if omitted).

### Examples

```bash
SECTION="--h 449.8 --ho 337.35 --bf 152.4 --tw 7.6 --tf 10.9 --r 10.2 --fy 355"

# Plastic capacity with redistribution
enhanced-rsm plcap $SECTION --mv 1.333

# Elastic limit of the higher moment side
enhanced-rsm el2 $SECTION --mv 2.333

# State of the opening at 100 kN / 133 kNm, saved to JSON
enhanced-rsm given-forces $SECTION --ved 100 --med 133 --output state.json

# Plastic capacity of an elliptical opening (a/b = 1.5), with the plot saved
enhanced-rsm plcap $SECTION --mv 1.333 --ab 1.5 --plot plcap.png

# EL2 on its own, without the redistribution that follows
enhanced-rsm el2 $SECTION --mv 2.333 --standalone
```

---

## Elliptical openings

The same four algorithms apply to elliptical openings. What changes is the geometry, and it changes in two ways that matter.

For a circle, the normal to the edge at any point passes through the centre of the opening, so an inclined plane is fully described by its angle to the vertical. For an ellipse it does not: the normal at a point P meets the vertical centre-line at a point A that moves with P, so each inclined plane has to be constructed from the local geometry of the curve.

Second, the perimeter of an ellipse has no closed-form expression, so points cannot be placed by a simple angular increment. Instead they are distributed at equal arc length around the quarter perimeter: the total arc length is obtained by numerical integration and the parameter increments by a fourth-order Runge–Kutta scheme. Equal arc-length spacing is what allows a direct comparison with the equally spaced nodes of a finite element mesh.

Consequently the critical location is reported as a point index (0 at the vertical centre-line to 90 at the horizontal) together with its coordinates on the perimeter, rather than as an angle.

Each elliptical mode takes an additional `a_b_ratio` argument, the ratio of the horizontal to the vertical axis of the opening, where `h_o` is the vertical axis. From the command line, use `--ab`:

> **Scope: horizontal ellipses only (`a_b_ratio` ≥ 1).** The elliptical implementation has been tested and validated for horizontal ellipses, where *Vierendeel* bending may govern failure. Vertical ellipses (`a_b_ratio` < 1) are outside the scope of this software and are rejected with an error.

```python
from enhanced_rsm import run_mode_el1_elliptical

result = run_mode_el1_elliptical(h=449.8, h_o=337.35, a_b_ratio=1.5,
                                 b_f=152.4, t_w=7.6, t_f=10.9, r=10.2,
                                 f_y=355, M_V_Ratio=1.333)

print(result.V_ed_EL1)             # 60.0 kN
print(result.point_critical_Q1)    # 22
print(result.coords_critical_Q1)   # (-81.1, 159.8) mm from the opening centre
```

The corresponding functions are `run_mode_el1_elliptical`, `run_mode_el2_elliptical`, `run_mode_plcap_elliptical` and `run_mode_given_forces_elliptical`. Every elliptical result carries the coordinates of its critical points (`coords_*`, in mm from the opening centre) and the perimeter coordinates `x_360` and `y_360`, which match the edge-stress distribution index for index. `point_coordinates(props, index, quadrant)` gives the location of any single point.

Setting `a_b_ratio = 1` describes a circle, and in that case the elliptical implementation reproduces the circular one exactly. Because the two are written independently — one discretising by equal angles, the other by equal arc length — that agreement is a genuine check on both, and it is asserted by the test suite.

---

## Plotting edge stresses

`plot_edge_stress` plots the edge-stress distribution of any result, or of a workflow. It needs matplotlib, which is an optional dependency:

```bash
pip install -e ".[plot]"
```

```python
from enhanced_rsm import run_plastic_capacity, plot_edge_stress

section = dict(h=449.8, h_o=337.35, b_f=152.4, t_w=7.6, t_f=10.9, r=10.2, f_y=355)

ax = plot_edge_stress(run_plastic_capacity(**section, M_V_Ratio=1.333), f_y=355)
ax.figure.savefig("circular.png")

ax = plot_edge_stress(run_plastic_capacity(**section, M_V_Ratio=1.333, a_b_ratio=1.5), f_y=355)
ax.figure.savefig("elliptical.png")
```

For a circular opening the stress is plotted against the position around the edge. The position starts on the horizontal axis on the LMS side and runs through Q1, Q2, Q3 and Q4. Plastic-capacity results show the distribution without redistribution (orange) and with it (purple).

![Edge stress around a circular opening](docs/images/edge_stress_circular.png)

For an elliptical opening each stress is drawn as a stem at its position on the perimeter, so the shape of the opening is kept. The 3D view can be rotated with the mouse when the plot is shown in an interactive window: `plot_edge_stress(..., show=True)`, `--plot` without a file name, or `%matplotlib widget` in Jupyter (which needs `pip install ipympl`). The starting view is set with `azim` and `elev` (default −45° and 22.5°), and can be changed later with `ax.view_init(azim=..., elev=...)`:

![Edge stress around an elliptical opening](docs/images/edge_stress_elliptical.png)

---

## Conventions

Getting these right matters when comparing results with finite element output.

**Units.** Interfaces use engineering units — lengths in mm, yield strength in MPa, shear in kN, moments in kNm. Internally the calculations are carried out in N and N·mm and converted at the boundary.

**Quadrants.** The opening edge is divided into four quadrants. Q1 and Q2 belong to the upper Tee, Q4 and Q3 to the bottom Tee. Q1 and Q4 are on the lower moment side (LMS), Q2 and Q3 on the higher moment side (HMS).

**Planes.** Each quadrant is discretised into 91 inclined planes at one-degree increments from 0° to 90° measured from the vertical.

**Edge stress.** Tension positive, to match the finite element results. The `s_edge_360` array runs continuously around the whole opening perimeter.

---

## How it works

The performance of the solver rests on expressing the inner calculations as operations on arrays rather than as explicit loops, which is what makes an otherwise intractable iterative method run interactively.

Two vectorisation strategies are used according to the question being asked. For the **elastic limit**, the calculation is vectorised over the *load* axis: a grid is formed whose axes are the plane position and the trial shear force, and the edge stress is evaluated for the entire grid in one array operation, the first plane to yield then being recovered by array reductions. For the **elasto-plastic** analysis, the calculation is vectorised over the *plasticity* axis: at each shear force the section is solved for every plane and every trial value of `n` simultaneously.

The package is organised accordingly:

```
enhanced_rsm/
├── core.py                                         circular geometry, section properties, kernels
├── core_elliptical.py                              elliptical geometry and shape-dependent kernels
├── tee_bending_resistance.py                       Tee resistances at the opening centre-line
├── el1.py / el1_elliptical.py                      elastic limit (LMS)
├── el2.py / el2_elliptical.py                      elastic limit (HMS)
├── plcap.py / plcap_elliptical.py                  plastic capacity with redistribution
├── given_forces.py / given_forces_elliptical.py    state at prescribed forces
└── cli.py                                          command-line interface
```

`core.py` holds everything the four modes have in common — the section properties at every plane, the force-equilibrium relations, the elasto-plastic neutral-axis solve, the plasticity search and the redistribution step. Each mode module contains only its own orchestration.

`core_elliptical.py` holds only what genuinely depends on the shape of the opening: the arc-length discretisation, the construction of the inclined plane from the local normal, and the two force-equilibrium kernels that use the resulting lever arm. The neutral-axis solve, the plasticity search, the edge-stress calculation and the redistribution step do not depend on the geometry and are re-used from `core.py` rather than duplicated.

---

## Validation

The method itself is validated against non-linear finite element analyses and test results in the publications listed below; this repository is the implementation of that validated method.

> **Note.** Results produced by this public implementation should agree with those reported in the accompanying thesis and papers. Where a discrepancy arises, the publications take precedence and the difference should be reported as an issue.

The repository additionally carries a test suite asserting the internal consistency of the two implementations — that the elliptical code reproduces the circular code exactly at unit axis ratio, at the level of the section properties, the internal forces, the moment ratio and every one of the four modes:

```bash
pip install -e ".[dev]"
pytest tests/ -q
```

---

## Development

To work on the code or run the test suite, install the package with its
development dependencies:

```bash
git clone https://github.com/PsyrrasG/enhanced-radial-stress-method.git
cd enhanced-radial-stress-method

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -e ".[dev]"            # runtime + testing dependencies
```

With uv, the equivalent is:

```bash
uv venv
uv pip install -e ".[dev]"
```

The `[dev]` extra adds `pytest` and `matplotlib` (for the plotting test), which are
not required to run an analysis and are therefore kept out of `requirements.txt`.
Runtime dependencies (NumPy, SciPy) are pinned in `requirements.txt` and declared
in `pyproject.toml`; the optional dependencies are declared in `pyproject.toml`
under `[project.optional-dependencies]` (`[plot]` for matplotlib alone, `[dev]`
for development).

Run the tests with:

```bash
pytest tests/ -q
```

---

## Citing this work

If you use this software in published work, please cite both the software and the method.

**Software** – see `CITATION.cff`, or cite the archived release: [10.5281/zenodo.25671673](https://doi.org/10.5281/zenodo.25671673) (all versions). The version accompanying the PhD thesis is tagged `v1.0.0`.

**Method** – References for the accompanying papers:

- Psyrras, G., Tsavdaridis, K.D. and Lawson, R.M. (2026) ‘Enhanced Radial Stress Method for cellular beams in EN 1993-1-13 to account for elasto-plastic behaviour’, Journal of Constructional Steel Research, 239, p. 110221. Available at: https://doi.org/10.1016/J.JCSR.2025.110221.

- Psyrras, G., Tsavdaridis, K.D. and Lawson, R.M. (2027) ‘Analytical methods for Vierendeel bending design of steel beams with elliptical openings’, Journal of Constructional Steel Research, 250, p. 110915. Available at: https://doi.org/10.1016/j.jcsr.2026.110915.

---

## Licence

Copyright © 2026 Georgios Psyrras.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See [`LICENSE`](LICENSE) for the full terms.

Versions up to and including v1.1.0 were published as all rights reserved.

---

## Acknowledgements

City St George's, University of London
