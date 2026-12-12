"""SECE-Ω Apex research package.

This is an executable small-width engineering package, not the 2.02B trained model.
The original prototype remains preserved under prototypes/sece_omega_core/.
"""
__version__ = "0.1.0"
from .contracts import SECEState, WorkspaceState
__all__ = ["SECEState", "WorkspaceState", "__version__"]
