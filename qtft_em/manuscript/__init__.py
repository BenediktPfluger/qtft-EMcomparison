"""The manuscript figures of a simulation run (<run>/manuscript_figures/): one figure per EM dataset.

    import_em_inputs(clone)      once: the FIB-SEM inputs of the manuscript figures → data/manuscript/raw/
    manuscript_figures(run_dir)  prepare the inputs of the figures of a run and draw them
    prepare(run_dir)             only the prepared inputs
"""

from .em_inputs import import_em_inputs
from .figure import manuscript_figures
from .prepare import FIGURES, ManuscriptSettings, prepare

__all__ = ["import_em_inputs", "manuscript_figures", "prepare", "ManuscriptSettings", "FIGURES"]
