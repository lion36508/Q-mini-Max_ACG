"""SECE-Ω Apex research package.

Small-width executable reference and meta-only flagship shape graph. Neither
represents a trained 2.02B assistant.
"""
__version__="0.2.0"
from .contracts import SECEState,WorkspaceState
from .model import SECEOmegaEngine,SECEOutput
from .apex import ApexConfig,SECEApexShapeGraph,parameter_ledger
from .silicon.quant_5sym import FiveSymbolLinear,annealed_five_symbol_quantize
from .workspace.session_io import load_session_state,save_session_state
__all__=["SECEState","WorkspaceState","SECEOmegaEngine","SECEOutput",
         "ApexConfig","SECEApexShapeGraph","parameter_ledger","FiveSymbolLinear",
         "annealed_five_symbol_quantize","load_session_state","save_session_state","__version__"]
