"""Load hosukim's schedule_v8 with the layer barrier replaced by local precedence (GCA-ALNS preds=overlap).

Import this module before `solve` so `import schedule_v8` gets the patched module.  Changes:
  - a layer no longer starts at max(robot clocks): each robot keeps its own clock;
  - a chunk may start only after every previous-layer D segment within one bead width of it
    (overlapping bead footprints) has finished;
  - arc continuation into a chunk is allowed only when that chunk is already ready.
Collision checking is untouched: the Checker already holds every committed timeline.
"""

import sys
import types
from pathlib import Path

ICPBL = (Path(__file__).resolve().parent.parent / "icpbl_src")
sys.path.insert(0, str(ICPBL))

SRC = (ICPBL / "schedule_v8.py").read_text(encoding="utf-8")

PATCHES = [
    # 1. no barrier: lift/lower to the layer height in place (XY unchanged, so no new arm conflicts)
    ("""    clock = max(rb.t for rb in robots)
    for rb in robots:
        rb.idle_until(clock)
        if abs(rb.pos[2] - zl) > 1e-6:
            rb.travel([rb.pos[0], rb.pos[1], zl])
    clock = max(rb.t for rb in robots)
    for rb in robots:
        rb.idle_until(clock)
    chk.sync()
""", """    for rb in robots:
        if abs(rb.pos[2] - zl) > 1e-6:
            rb.travel([rb.pos[0], rb.pos[1], zl])
    chk.sync()
    _ready = _ready_fn(robots, ctx.get("z_last"))
"""),
    # 2. precedence on the start time
    ("""                s0 = rb.t + off
""", """                s0 = max(rb.t + off, _ready(ch))
"""),
    # 3. no arc continuation into a chunk whose support is unfinished
    ("""                if cont:
                    pts, _ = plan(pos, rb.t, ch, z, vd, arc_on, cont=True)""",
     """                if cont and _ready(ch) <= rb.t + 1e-9:
                    pts, _ = plan(pos, rb.t, ch, z, vd, arc_on, cont=True)"""),
    # 4. remember this layer's height for the next layer's precedence
    ("""    ctx["first"] = first
    return yields
""", """    ctx["first"] = first
    ctx["z_last"] = z
    return yields
"""),
]

HELPER = '''

def _ready_fn(robots, z_prev):
    """chunk -> earliest start allowed by overlapping previous-layer beads (their finish time)."""
    if z_prev is None:
        return lambda ch: 0.0
    import shapely
    from shapely.strtree import STRtree
    segs, ends = [], []
    for rb in robots:
        rows = rb.rows
        for i in range(len(rows) - 2, -1, -1):
            t, x, y, zz, m = rows[i]
            if m == "D" and zz < z_prev - 1e-6:
                break                      # reached an older layer
            if m == "D" and abs(zz - z_prev) < 1e-6:
                segs.append(shapely.LineString([(x, y), (rows[i + 1][1], rows[i + 1][2])]))
                ends.append(rows[i + 1][0])
    if not segs:
        return lambda ch: 0.0
    tree = STRtree(segs)
    w = toolpath.W

    def ready(ch):
        line = shapely.LineString(np.asarray(ch, float)[:, :2])
        hit = tree.query(line, predicate="dwithin", distance=w - 1e-6)
        return max((ends[j] for j in hit), default=0.0)
    return ready
'''


def load():
    src = SRC
    for old, new in PATCHES:
        assert src.count(old) == 1, f"patch target not found exactly once:\n{old}"
        src = src.replace(old, new)
    mod = types.ModuleType("schedule_v8")
    mod.__file__ = str(ICPBL / "schedule_v8.py")
    sys.modules["schedule_v8"] = mod
    exec(compile(src + HELPER, mod.__file__, "exec"), mod.__dict__)
    return mod


load()
