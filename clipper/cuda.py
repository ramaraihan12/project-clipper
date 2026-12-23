"""Register CUDA DLL directories before ctranslate2 loads them.

On Windows the nvidia-* pip packages ship their DLLs in ``nvidia/<pkg>/bin``,
while on Linux they land in ``nvidia/<pkg>/lib``. faster-whisper fails with
``Library cublas64_12.dll is not found`` unless those directories are on the
DLL search path, so call :func:`register` before constructing a WhisperModel.
"""

from __future__ import annotations

import os
import site
import sys

_PACKAGES = ("cublas", "cudnn", "cuda_nvrtc")
_done = False


def register() -> list[str]:
    """Add bundled CUDA DLL directories to the search path. Idempotent."""
    global _done
    added: list[str] = []
    if _done:
        return added

    bases = list(site.getsitepackages())
    user_site = site.getusersitepackages()
    if isinstance(user_site, str):
        bases.append(user_site)
    bases.append(os.path.dirname(os.path.dirname(os.__file__)))

    for base in bases:
        for pkg in _PACKAGES:
            for sub in ("bin", "lib"):
                path = os.path.join(base, "nvidia", pkg, sub)
                if not os.path.isdir(path) or path in added:
                    continue
                if sys.platform == "win32":
                    try:
                        os.add_dll_directory(path)
                    except OSError:
                        pass
                os.environ["PATH"] = path + os.pathsep + os.environ["PATH"]
                added.append(path)

    _done = True
    return added
