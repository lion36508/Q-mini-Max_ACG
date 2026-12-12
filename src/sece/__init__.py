"""SECE-Ω Apex research package.

Small-width executable reference and meta-only flagship shape graph. Neither
represents a trained 2.02B assistant.
"""
__version__="0.2.0"
from .contracts import SECEState,WorkspaceState
from .model import SECEOmegaEngine,SECEOutput
from .apex import ApexConfig,SECEApexShapeGraph,parameter_ledger
__all__=["SECEState","WorkspaceState","SECEOmegaEngine","SECEOutput",
         "ApexConfig","SECEApexShapeGraph","parameter_ledger","__version__"]
