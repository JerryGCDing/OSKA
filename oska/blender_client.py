"""The agent's handle on a Blender session: spawns `blender_server` and speaks its protocol.

Runs in the agent's own environment and imports nothing but the standard library and
`paths.py` -- `bpy` never enters this process. Each method is one request; the reply is the
session's return value, or a `BlenderError` carrying the server's message. The server survives
a failed request, so an error does not end the session.

    with BlenderClient(NPZ) as b:
        b.set_body(anterior, dorsal)
        cam = b.render_side("left", f"{RUN_DIR}/left.png", 768, 512)   # the camera record

The session renders the six faces; rays and projections are computed on this side from the
camera record each render returns.
"""

import json
import os
import subprocess

from . import paths

SENTINEL = "@@BLENDER "
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class BlenderError(RuntimeError):
    """The server refused a request. The session is still open."""


class BlenderClient:
    def __init__(self, npz, samples=48, stderr_log=None):
        """`stderr_log`: a path for the server's console noise (bpy banners, Cycles progress)."""
        interpreter = str(paths.path("SAM3D_PYTHON"))
        self._err = open(stderr_log, "w") if stderr_log else subprocess.DEVNULL
        self.proc = subprocess.Popen(
            [interpreter, "-m", "oska.blender_server"],
            cwd=REPO_ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._err,
            text=True, bufsize=1)
        self._n = 0
        self.info = self._call("open", npz=os.path.abspath(npz), samples=samples)

    # -- protocol --------------------------------------------------------------------------

    def _call(self, op, **args):
        if self.proc.poll() is not None:
            raise BlenderError(f"server exited with code {self.proc.returncode}")
        self._n += 1
        req = {"op": op, "seq": self._n, **args}
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise BlenderError(f"server exited with code {self.proc.wait()} during {op!r}")
            if line.startswith(SENTINEL):
                resp = json.loads(line[len(SENTINEL):])
                break
        if not resp.get("ok"):
            raise BlenderError(resp.get("error", "server returned no error text"))
        if resp.get("seq") != self._n:
            raise BlenderError(f"response seq {resp.get('seq')} does not match request {self._n}")
        return resp["result"]

    # -- the animal frame and the six faces ------------------------------------------------

    def set_body(self, anterior, dorsal):
        return self._call("set_body", anterior=list(map(float, anterior)), dorsal=list(map(float, dorsal)))

    def render_side(self, side, path, width, height):
        """Render one face of the animal's bounding box; returns its camera record."""
        return self._call("render_side", side=side, path=os.path.abspath(path),
                          width=int(width), height=int(height))

    # -- lifecycle -------------------------------------------------------------------------

    def close(self, timeout=10.0):
        if self.proc.poll() is None:
            try:
                self._call("close")
            except BlenderError:
                pass
            try:
                self.proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if self._err not in (subprocess.DEVNULL, None):
            self._err.close()
        return self.proc.returncode

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
