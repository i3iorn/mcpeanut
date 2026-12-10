"""Console output facade: the app-facing Output singleton over peanut_presentation."""

from .output import MAX_VERBOSITY, MIN_VERBOSITY, Output, output

__all__ = ["MAX_VERBOSITY", "MIN_VERBOSITY", "Output", "output"]
