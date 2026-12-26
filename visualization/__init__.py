"""Offline analysis and rendering of two sampled CFD flow planes.

Data attribution: Wasserman & Lesnik, "Mesh files for the 1st OpenFOAM HPC
Challenge (OHC-1)", v2, https://doi.org/10.5281/zenodo.15012221, CC BY 4.0.
Derived export: two flow sampling planes decoded from binary VTP inputs.
"""

from .analysis import analyze, render

__all__ = ["analyze", "render"]
