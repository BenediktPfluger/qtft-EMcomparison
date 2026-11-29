"""A dataset as the figures and the comparison see it: a label, its analysis result, experiment or simulation,
and its colour (the experiment black, the simulation runs in the run colours, in order)."""

from __future__ import annotations

from dataclasses import dataclass

from .style import EXPERIMENT_COLOR, run_color


@dataclass
class Dataset:
    label: str
    res: dict
    kind: str = "experiment"          # "experiment" | "simulation"
    color: str = EXPERIMENT_COLOR

    @property
    def is_experiment(self) -> bool:
        return self.kind == "experiment"


def datasets(experiment: tuple[str, dict] | None = None, simulations=()) -> list[Dataset]:
    """[experiment, run 1, run 2, …] with their colours; simulations = [(label, result), …]."""
    out = [Dataset(experiment[0], experiment[1])] if experiment is not None else []
    out += [Dataset(label, res, "simulation", run_color(i)) for i, (label, res) in enumerate(simulations)]
    return out
