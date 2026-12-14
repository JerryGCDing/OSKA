"""OSKA. This module runs before any submodule, so before numpy is imported anywhere in a
`python -m oska.<entry>` process, including the SAM 3, SAM 3D Objects and Blender subprocesses,
which are launched the same way.

`NUMPY_MADVISE_HUGEPAGE=0` stops numpy from asking the kernel for transparent huge pages on every
array of 4 MB or more (`madvise(MADV_HUGEPAGE)`); on some hosts that request turns into kernel
time on the thread that touches the memory, which can stall large-array work. Set here so no
entry point can miss it; a value already in the environment is respected."""
import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

#: The system's version, written into every run's header (`tools.spec_fingerprint`).
VERSION = "1.0.0"
