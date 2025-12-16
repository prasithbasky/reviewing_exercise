"""
heat2d.solver
==============

Finite‑difference (FTCS) solver for the 2‑D heat equation

    ∂T/∂t = α (∂²T/∂x² + ∂²T/∂y²)

The implementation is deliberately simple, suitable for teaching
or quick prototyping.  All parameters are read from a YAML file
(see ``config.yaml``) and the temperature field is saved as a NumPy
``.npz`` archive containing a 3‑D array `T[t, i, j]` and the
corresponding spatial grids `x`, `y`, and the output times `times`.
"""

from __future__ import annotations

import pathlib
import yaml
import numpy as np


def load_config(path: str | pathlib.Path) -> dict:
    """Load a YAML configuration file and return a plain dictionary."""
    with open(path, "rt", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def initialise_grid(cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create uniform x‑ and y‑coordinates and a zero temperature field."""
    dx = (cfg["domain"]["x_max"] - cfg["domain"]["x_min"]) / (cfg["grid"]["nx"] - 1)
    dy = (cfg["domain"]["y_max"] - cfg["domain"]["y_min"]) / (cfg["grid"]["ny"] - 1)

    x = np.linspace(cfg["domain"]["x_min"], cfg["domain"]["x_max"], cfg["grid"]["nx"])
    y = np.linspace(cfg["domain"]["y_min"], cfg["domain"]["y_max"], cfg["grid"]["ny"])

    T = np.zeros((cfg["grid"]["ny"], cfg["grid"]["nx"]), dtype=np.float64)
    # Dirichlet boundaries
    T[:, 0] = cfg["boundary"]["left"]
    T[:, -1] = cfg["boundary"]["right"]
    T[0, :] = cfg["boundary"]["bottom"]
    T[-1, :] = cfg["boundary"]["top"]
    return x, y, T


def step_explicit(
    T: np.ndarray,
    alpha: float,
    dx: float,
    dy: float,
    dt: float,
) -> np.ndarray:
    """
    Perform one FTCS time step.

    Parameters
    ----------
    T
        Current temperature field (including ghost cells for boundaries).
    alpha
        Thermal diffusivity.
    dx, dy
        Grid spacing.
    dt
        Time step.

    Returns
    -------
    np.ndarray
        Updated temperature field (same shape as ``T``).
    """
    # Compute second‑order central differences (interior points only)
    T_new = T.copy()
    coeff_x = alpha * dt / dx**2
    coeff_y = alpha * dt / dy**2

    # Vectorised update
    T_new[1:-1, 1:-1] = (
        T[1:-1, 1:-1]
        + coeff_x * (T[1:-1, 2:] - 2 * T[1:-1, 1:-1] + T[1:-1, :-2])
        + coeff_y * (T[2:, 1:-1] - 2 * T[1:-1, 1:-1] + T[:-2, 1:-1])
    )
    return T_new


def run_simulation(cfg: dict, output_dir: str | pathlib.Path = "output") -> dict:
    """
    Execute the heat‑diffusion simulation.

    The function returns a dictionary containing the arrays
    ``times``, ``x``, ``y`` and ``T`` (shape: ``(n_out, ny, nx)``) that
    are also saved to ``output_dir/results.npz``.

    Parameters
    ----------
    cfg
        Configuration dictionary as returned by :func:`load_config`.
    output_dir
        Directory where the ``results.npz`` file is written.

    Returns
    -------
    dict
        Results container (same content as the saved file).
    """
    # Extract scalar parameters
    alpha = cfg["material"]["alpha"]
    dt = cfg["time"]["dt"]
    t_end = cfg["time"]["t_end"]
    out_int = cfg["time"]["output_interval"]

    # Grid information
    nx, ny = cfg["grid"]["nx"], cfg["grid"]["ny"]
    dx = (cfg["domain"]["x_max"] - cfg["domain"]["x_min"]) / (nx - 1)
    dy = (cfg["domain"]["y_max"] - cfg["domain"]["y_min"]) / (ny - 1)

    # Initialise fields and storage
    x, y, T = initialise_grid(cfg)
    times = [0.0]
    snapshots = [T.copy()]  # store initial state

    t = 0.0
    next_output = out_int
    while t < t_end - 1e-12:
        T = step_explicit(T, alpha, dx, dy, dt)
        t += dt

        # Enforce Dirichlet boundaries after each step (they are overwritten by update)
        T[:, 0] = cfg["boundary"]["left"]
        T[:, -1] = cfg["boundary"]["right"]
        T[0, :] = cfg["boundary"]["bottom"]
        T[-1, :] = cfg["boundary"]["top"]

        if t >= next_output - 1e-12:
            times.append(t)
            snapshots.append(T.copy())
            next_output += out_int

    # Assemble results
    results = {
        "times": np.array(times),
        "x": x,
        "y": y,
        "T": np.stack(snapshots, axis=0),  # shape (n_out, ny, nx)
    }

    # Write to disk
    out_path = pathlib.Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path / "results.npz", **results)

    return results


if __name__ == "__main__":
    # Simple command‑line usage:
    import argparse

    parser = argparse.ArgumentParser(description="2‑D heat equation solver")
    parser.add_argument(
        "-c", "--config", default="config.yaml", help="Path to YAML configuration file"
    )
    parser.add_argument(
        "-o",
        "--output",
        default="output",
        help="Directory for the results (created if missing)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_simulation(cfg, args.output)
    print(f"Simulation finished – results saved in '{args.output}/results.npz'")
