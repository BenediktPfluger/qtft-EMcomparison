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


def datasets(experiment: tuple[str, dict] | None = None, simulations=(), colors=None) -> list[Dataset]:
    """[experiment, run 1, run 2, …] with their colours; simulations = [(label, result), …]; colors: one per run
    (default: the run colours in order)."""
    simulations = list(simulations)
    colors = list(colors) if colors is not None else [run_color(i) for i in range(len(simulations))]
    out = [Dataset(experiment[0], experiment[1])] if experiment is not None else []
    out += [Dataset(label, res, "simulation", c) for (label, res), c in zip(simulations, colors)]
    return out
