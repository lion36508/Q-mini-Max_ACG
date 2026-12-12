"""Atomic local save/resume for versioned SECE session state.

The serialized payload contains only tensors and built-in data types. Loading
uses PyTorch weights_only=True; never weaken that setting for untrusted files.
"""
from __future__ import annotations
import os
from pathlib import Path
import tempfile
import torch
from ..contracts import SECEState

def save_session_state(path:str|os.PathLike[str],state:SECEState)->Path:
    """Atomically save a CPU-normalized session state dictionary."""
    destination=Path(path).expanduser()
    destination.parent.mkdir(parents=True,exist_ok=True)
    payload=state.state_dict()
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(mode="wb",dir=destination.parent,
                                         prefix=f".{destination.name}.",suffix=".tmp",
                                         delete=False) as handle:
            temporary=Path(handle.name)
            torch.save(payload,handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary,destination)
        try:
            directory_fd=os.open(destination.parent,os.O_RDONLY)
            try: os.fsync(directory_fd)
            finally: os.close(directory_fd)
        except OSError:
            # Some filesystems do not support directory fsync; the file rename
            # is still atomic, but crash-durability of the directory entry varies.
            pass
        return destination
    except Exception:
        if temporary is not None:
            try: temporary.unlink(missing_ok=True)
            except OSError: pass
        raise

def load_session_state(path:str|os.PathLike[str],*,map_location:str|torch.device="cpu")->SECEState:
    """Load only trusted, app-created state files with restricted deserialization."""
    source=Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(source)
    payload=torch.load(source,map_location=map_location,weights_only=True)
    return SECEState.from_state_dict(payload)
