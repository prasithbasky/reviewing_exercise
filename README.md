# reviewing_exercise
2D heat Equation solver python Program

## Directory layout 

The package uses the following directory layout:

*   `heat2d/` (Main package directory)

    *   `__init__.py`

    *   `config.yaml` &mdash; example configuration

    *   `solver.py` &mdash; implementation

    *   `output/` &mdash; created at runtime

    *   `tests/` (Test suite directory)

        *   `test_solver.py`

### Features


*   Reads the simulation parameters from a YAML configuration file.

*   Solves the 2‑D heat equation on a rectangular domain with an explicit FTCS scheme.

*   Writes the temperature field at each saved time‑step to a NumPy `.npz` file.

*   Ships a small pytest‑based test suite that checks convergence against an analytical steady‑state solution.


## Quick start for a user

```bash

# 1. Install dependencies (prefer a virtual environment)
pip install numpy pyyaml pytest

# 2. Run the example simulation
python -m heat2d.solver -c config.yaml -o results

# 3. Inspect the output (e.g. with matplotlib)
python - <<'PY'
import numpy as np, matplotlib.pyplot as plt
data = np.load('results/results.npz')
T = data['T'][-1]          # final temperature field
x, y = np.meshgrid(data['x'], data['y'])
plt.contourf(x, y, T, 20, cmap='hot')
plt.colorbar(label='Temperature [°C]')
plt.title('2‑D Heat diffusion – final state')
plt.show()
PY

```