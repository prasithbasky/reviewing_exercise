"""
Unit tests for heat2d.solver
"""

import pathlib
import numpy as np
import pytest
from heat2d.solver import load_config, run_simulation, step_explicit

# ----------------------------------------------------------------------
# Helper: a tiny configuration that admits an analytical steady state
# ----------------------------------------------------------------------
@pytest.fixture
def steady_cfg(tmp_path) -> dict:
    cfg = {
        "domain": {"x_min": 0.0, "x_max": 1.0, "y_min": 0.0, "y_max": 1.0},
        "grid": {"nx": 11, "ny": 11},
        "material": {"alpha": 1.0e-4},
        "time": {"dt": 0.01, "t_end": 2.0, "output_interval": 1.0},
        "boundary": {"left": 0.0, "right": 100.0, "bottom": 0.0, "top": 100.0},
    }
    return cfg


def test_load_config(tmp_path):
    """YAML loader must return the exact dictionary structure."""
    yaml_path = tmp_path / "cfg.yaml"
    yaml_path.write_text(
        """
domain:
  x_min: 0.0
  x_max: 1.0
  y_min: 0.0
  y_max: 1.0
grid:
  nx: 5
  ny: 5
material:
  alpha: 1e-4
time:
  dt: 0.01
  t_end: 0.1
  output_interval: 0.05
boundary:
  left: 0.0
  right: 10.0
  bottom: 0.0
  top: 10.0
"""
    )
    cfg = load_config(yaml_path)
    assert cfg["grid"]["nx"] == 5
    assert cfg["boundary"]["right"] == 10.0


def test_step_stability():
    """
    Verify the explicit scheme respects the CFL condition:
          dt <= 0.5 * min(dx,dy)^2 / α
    The test deliberately uses a stable dt; the temperature must remain bounded.
    """
    nx, ny = 21, 21
    dx = dy = 0.05
    alpha = 1.0e-4
    dt = 0.5 * min(dx, dy) ** 2 / alpha * 0.9  # 10 % below limit
    T = np.zeros((ny, nx))
    T[:, 0] = 100.0  # left boundary
    T[:, -1] = 0.0   # right boundary
    T_new = step_explicit(T, alpha, dx, dy, dt)
    assert np.all(np.isfinite(T_new))
    assert T_new.max() <= 100.0
    assert T_new.min() >= 0.0


def test_convergence_to_steady_state(steady_cfg, tmp_path):
    """
    Run the solver long enough to reach the analytical steady solution
    T(x,y) = 100 * x   (because left=0, right=100, and homogeneous y‑BC).
    The L2 error after the run must be < 1 % of the temperature scale.
    """
    out_dir = tmp_path / "out"
    results = run_simulation(steady_cfg, out_dir)
    T_final = results["T"][-1]          # last saved snapshot
    x = results["x"]
    # Analytical solution (linear in x, independent of y)
    T_exact = 100.0 * x[np.newaxis, :]
    error = np.linalg.norm(T_final - T_exact) / np.linalg.norm(T_exact)
    assert error < 0.01, f"L2 error too large: {error:.3%}"


def test_output_file_exists(steady_cfg, tmp_path):
    """The solver must create a compressed NPZ file with the requested name."""
    out_dir = tmp_path / "out2"
    run_simulation(steady_cfg, out_dir)
    npz_path = out_dir / "results.npz"
    assert npz_path.is_file()
    data = np.load(npz_path)
    for key in ("times", "x", "y", "T"):
        assert key in data
