"""The manuscript figures of a simulation run (<run>/manuscript_figures/): one figure per EM dataset.

    manuscript_figures(run_dir)  prepare the inputs of the figures of a run and draw them
    prepare(run_dir)             only the prepared inputs

The EM side comes from the raw data of this repository (em_inputs.py).
"""

from .figure import manuscript_figures
from .prepare import FIGURES, ManuscriptSettings, prepare

__all__ = ["manuscript_figures", "prepare", "ManuscriptSettings", "FIGURES"]
