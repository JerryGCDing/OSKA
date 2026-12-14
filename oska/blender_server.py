"""One `BlenderSession` behind a line protocol, so a process without `bpy` can drive it.

    $SAM3D_PYTHON -m oska.blender_server

Reads one JSON request per line on stdin, writes one JSON response per line on stdout. A
request is `{"op": ..., "seq": ..., ...args}`; a response is `{"seq", "ok", "result"}` or
`{"seq", "ok": false, "error"}`. Images are written to the paths the client names, and the
response carries the path -- nothing binary crosses the pipe.

**Responses are prefixed with a sentinel** because stdout is not ours alone: `bpy` and Cycles
print progress and banners at the C level, which no Python-side redirection catches. The client
keeps only lines that start with the sentinel and treats the rest as noise.

One process holds one session, because `bpy.data` is a process singleton. `close` ends the
process. The server keeps no history: every request is logged by the harness on the other
side, which is where the trajectory lives.
"""

import json
import sys
import traceback

from .blender_session import BlenderSession

SENTINEL = "@@BLENDER "


def _jsonable(o):
    return o.tolist() if hasattr(o, "tolist") else str(o)


def dispatch(session, op, a):
    if op == "open":
        session = BlenderSession(a["npz"], samples=int(a.get("samples", 48)))
        return session, {"extent": session.extent, "image_size": [session.W, session.H]}
    if session is None:
        raise RuntimeError("no session is open; send {'op': 'open', 'npz': ...} first")
    if op == "set_body":
        return session, session.set_body(a["anterior"], a["dorsal"])
    if op == "render_side":
        return session, session.render_side(a["side"], a["path"], a["width"], a["height"])
    raise ValueError(f"unknown op {op!r}")


def main():
    session = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        seq = None
        try:
            req = json.loads(line)
            seq = req.pop("seq", None)
            op = req.pop("op")
            if op == "close":
                out = {"seq": seq, "ok": True, "result": {"closed": True}}
                sys.stdout.write(SENTINEL + json.dumps(out) + "\n")
                sys.stdout.flush()
                return
            session, result = dispatch(session, op, req)
            out = {"seq": seq, "ok": True, "result": result}
        except Exception as e:  # the server must survive a bad request; the client raises
            traceback.print_exc(file=sys.stderr)
            out = {"seq": seq, "ok": False, "error": f"{type(e).__name__}: {e}"}
        sys.stdout.write(SENTINEL + json.dumps(out, default=_jsonable) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
