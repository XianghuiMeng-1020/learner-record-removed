"""Person-level deletion of learner records: preservation of engagement findings."""

import warnings

# scikit-learn emits convergence and penalty notices for the unpenalized fits that
# the design uses on purpose; they do not affect any estimate.
warnings.filterwarnings("ignore", message="Setting penalty=None")
warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"sklearn\..*")

__version__ = "1.0.0"
