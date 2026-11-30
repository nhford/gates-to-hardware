"""Run the canonical 20-circuit cohort through TKET.

Install the optional dependencies from the repository root with
``.venv/bin/python -m pip install -r requirements-tket.txt``, then run
``.venv/bin/python -m helpers.run_cohort25_tket``. Results are checkpointed
through the existing cohort completion runner.
"""
from __future__ import annotations

from importlib.util import find_spec

from .cohort25_completion import fill_missing_levels, fill_missing_routing


def main() -> int:
    if find_spec("pytket") is None or find_spec("pytket.extensions.qiskit") is None:
        raise SystemExit(
            "TKET dependencies are missing. Install them with: "
            ".venv/bin/python -m pip install -r requirements-tket.txt"
        )

    level_failures = fill_missing_levels(
        target_basis="IBM New", target_optimizers={"TKET"}
    )
    route_failures = fill_missing_routing(
        target_basis="IBM New", target_optimizers={"TKET"}
    )
    return int(bool(level_failures or route_failures))


if __name__ == "__main__":
    raise SystemExit(main())
