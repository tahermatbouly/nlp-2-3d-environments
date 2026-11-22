"""
Shared test setup. When PyTorch is not installed (CI, a laptop without
torch), a tiny stand-in lets the offline tests run. With real torch
installed, nothing is replaced.
"""

import contextlib
import sys
import types

try:
    import torch  # noqa: F401
except ImportError:
    _torch = types.ModuleType("torch")
    _torch.inference_mode = contextlib.nullcontext
    _torch.float16 = "float16"
    _torch.float32 = "float32"
    _torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    sys.modules["torch"] = _torch
