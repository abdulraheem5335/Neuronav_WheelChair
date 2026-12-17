"""Turn a 1-D benchmark route into a 2-D hospital floor and a Gazebo world.

The MVP benchmark (mvp/neuronav/sim.py, make_route) describes a route as a list of junctions:
distance from the previous junction, which branches exist (L/S/R), what vision reports, and
which branch the user wants. Here that same list is laid out on a grid of corridor cells:

  * the chair drives along the corridor, and at each junction the branches that exist are open;
  * the branch the user wants carries on to the next junction;
  * every other branch is a dead end (a short stub), so a wrong choice is visible and costs time;
  * corridors never touch each other except at their own junction (checked cell by cell).

Pure Python + the standard library, so it can be tested without ROS or Gazebo.
"""
from __future__ import annotations

from dataclasses import dataclass, field

CELL = 2.4          # m, corridor width (typical hospital corridor) = one grid cell
WALL_T = 0.15       # m, wall thickness
WALL_H = 1.4        # m, wall height
STUB = 2            # cells, length of a dead-end side branch
TAIL = 3            # cells after the last junction to the finish

# headings: 0 = +x, 1 = +y, 2 = -x, 3 = -y  (left turn = +1, right turn = -1)
STEP = [(1, 0), (0, 1), (-1, 0), (0, -1)]


def turn(h: int, b: str) -> int:
    return (h + {"S": 0, "L": 1, "R": -1}[b]) % 4


@dataclass
class JunctionLayout:
    index: int
    cell: tuple                 # junction cell (grid)
    heading: int                # heading while approaching it
    branches: tuple             # branches that physically exist
    vision: dict                # what (simulated) vision reports, branch -> confidence
    target: str                 # what the user wants
    dist_m: float               # actual approach length used (m, cell centre to cell centre)

    def centre(self) -> tuple:
        return (self.cell[0] * CELL, self.cell[1] * CELL)

    def out_heading(self, b: str) -> int:
        return turn(self.heading, b)


@dataclass
class Layout:
    start: tuple
    start_heading: int
    junctions: list
    finish: tuple
    cells: dict = field(default_factory=dict)       # (i, j) -> label
    obstacles: list = field(default_factory=list)   # (kind, x, y, yaw)
    route_seed: int | None = None


class LayoutError(RuntimeError):
    pass


def _nbrs8(c):
    return [(c[0] + dx, c[1] + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]


def _try_run(cells: dict, anchor: tuple, h: int, n: int) -> list | None:
    """Cells of a straight run of n cells leaving `anchor` in heading h, or None if it would
    touch another corridor. The first cell may sit next to the anchor's own branches."""
    dx, dy = STEP[h]
    run = [(anchor[0] + dx * k, anchor[1] + dy * k) for k in range(1, n + 1)]
    allowed_first = {anchor} | {(anchor[0] + a, anchor[1] + b) for a, b in STEP}
    for k, c in enumerate(run):
        if c in cells:
            return None
        own = set(run[:k + 1]) | {anchor} if k == 0 else set(run)
        for q in _nbrs8(c):
            if q in cells and q not in own and not (k == 0 and q in allowed_first):
                return None
    return run


def _lengths(dist: float) -> list[int]:
    """Candidate approach lengths in cells, closest to the benchmark distance first."""
    n0 = max(3, round(dist / CELL))
    return [n for n in (n0, n0 + 1, n0 - 1, n0 + 2, n0 - 2, n0 + 3) if n >= 3]


def _place(cells: dict, route, k: int, pos: tuple, h: int, out: list) -> dict | None:
    """Depth-first: lay junction k onwards; returns the final cell map or None."""
    if k == len(route):
        tail = _try_run(cells, pos, h, TAIL)
        if tail is None:
            return None
        cells = dict(cells)
        cells.update({c: "corridor" for c in tail})
        cells[tail[-1]] = "finish"
        return cells
    j = route[k]
    for n in _lengths(j.dist):
        run = _try_run(cells, pos, h, n)
        if run is None:
            continue
        trial = dict(cells)
        trial.update({c: "corridor" for c in run[:-1]})
        jc = run[-1]
        trial[jc] = f"junction{k}"
        ok = True
        for b in j.branches:
            if b == j.target:
                continue
            stub = _try_run(trial, jc, turn(h, b), STUB)
            if stub is None:
                ok = False
                break
            trial.update({c: f"deadend{k}{b}" for c in stub})
        if not ok:
            continue
        out.append(JunctionLayout(k, jc, h, tuple(j.branches), dict(j.vision), j.target, dist_m=n * CELL))
        done = _place(trial, route, k + 1, jc, turn(h, j.target), out)
        if done is not None:
            return done
        out.pop()
    return None


def build(route, seed: int | None = None, obstacles: bool = False, rng=None) -> Layout:
    """route: objects with .dist, .branches, .vision, .target (mvp.neuronav.sim.Junction)."""
    out: list[JunctionLayout] = []
    cells = _place({(0, 0): "start"}, route, 0, (0, 0), 0, out)
    if cells is None:
        raise LayoutError("no room for this route on the grid; try another route seed")
    finish = next(c for c, lab in cells.items() if lab == "finish")
    lay = Layout(start=(0, 0), start_heading=0, junctions=out, finish=finish, cells=cells, route_seed=seed)
    if obstacles:
        _place_obstacles(lay, rng)
    return lay


def _place_obstacles(lay: Layout, rng) -> None:
    """A parked cart or a standing person against a wall in some approach corridors."""
    import random
    r = rng or random.Random(lay.route_seed or 0)
    prev = lay.start
    for j in lay.junctions:
        hx, hy = STEP[j.heading]
        n = round(j.dist_m / CELL)
        if n >= 5 and r.random() < 0.5:
            k = r.randint(2, n - 3)                      # well before the junction
            c = (prev[0] + hx * k, prev[1] + hy * k)
            side = r.choice((-1, 1))
            off = CELL / 2 - 0.35                        # against the wall
            x = c[0] * CELL + (-hy) * side * off
            y = c[1] * CELL + hx * side * off
            yaw = {0: 0.0, 1: 1.5708, 2: 3.1416, 3: -1.5708}[j.heading]
            lay.obstacles.append((r.choice(("cart", "person")), x, y, yaw))
        prev = j.cell


# ------------------------------------------------------------------------------- walls / SDF
def walls(cells: dict) -> list[tuple]:
    """Wall segments (x0, y0, x1, y1) on every edge between a free and a blocked cell,
    with collinear neighbours merged."""
    horiz: dict = {}   # y -> list of x spans
    vert: dict = {}    # x -> list of y spans
    for (i, j) in cells:
        for (dx, dy) in STEP:
            if (i + dx, j + dy) in cells:
                continue
            if dy:   # wall along x at y = (j + dy/2) * CELL
                y = round((j + dy / 2) * CELL, 4)
                horiz.setdefault(y, []).append(((i - 0.5) * CELL, (i + 0.5) * CELL))
            else:
                x = round((i + dx / 2) * CELL, 4)
                vert.setdefault(x, []).append(((j - 0.5) * CELL, (j + 0.5) * CELL))

    def merge(spans):
        spans = sorted(spans)
        out = [list(spans[0])]
        for a, b in spans[1:]:
            if a <= out[-1][1] + 1e-6:
                out[-1][1] = max(out[-1][1], b)
            else:
                out.append([a, b])
        return out

    segs = []
    for y, sp in horiz.items():
        segs += [(a, y, b, y) for a, b in merge(sp)]
    for x, sp in vert.items():
        segs += [(x, a, x, b) for a, b in merge(sp)]
    return segs


def _mat(rgba: str, tex: str | None = None) -> str:
    if tex:
        return (f"<material><ambient>{rgba}</ambient><diffuse>{rgba}</diffuse><specular>0.05 0.05 0.05 1</specular>"
                f"<pbr><metal><albedo_map>{tex}</albedo_map><roughness>0.85</roughness><metalness>0.0</metalness>"
                f"</metal></pbr></material>")
    return f"<material><ambient>{rgba}</ambient><diffuse>{rgba}</diffuse></material>"


def _box(name, x, y, z, sx, sy, sz, rgba, yaw=0.0, collide=True, tex=None):
    geo = f"<geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry>"
    col = f"<collision name='{name}_c'>{geo}</collision>" if collide else ""
    return (f"<link name='{name}'><pose>{x:.3f} {y:.3f} {z:.3f} 0 0 {yaw:.4f}</pose>"
            f"{col}<visual name='{name}_v'>{geo}{_mat(rgba, tex)}</visual></link>")


def _cyl(name, x, y, z, r, length, rgba, collide=False):
    geo = f"<geometry><cylinder><radius>{r}</radius><length>{length}</length></cylinder></geometry>"
    col = f"<collision name='{name}_c'>{geo}</collision>" if collide else ""
    return (f"<link name='{name}'><pose>{x:.3f} {y:.3f} {z:.3f} 0 0 0</pose>{col}"
            f"<visual name='{name}_v'>{geo}{_mat(rgba)}</visual></link>")


def _sph(name, x, y, z, r, rgba):
    return (f"<link name='{name}'><pose>{x:.3f} {y:.3f} {z:.3f} 0 0 0</pose><visual name='{name}_v'>"
            f"<geometry><sphere><radius>{r}</radius></sphere></geometry>{_mat(rgba)}</visual></link>")


def wall_panels(cells: dict) -> list[tuple]:
    """One wall panel per blocked cell edge: (cx, cy, along_x) -- unmerged, so textures keep scale."""
    out = []
    for (i, j) in cells:
        for (dx, dy) in STEP:
            if (i + dx, j + dy) not in cells:
                out.append(((i + dx / 2) * CELL, (j + dy / 2) * CELL, dy != 0))
    return out


def side_openings(lay: Layout) -> list[tuple]:
    """Doorways at the side branches of every junction: (cx, cy, along_x, into_x, into_y),
    the opening's centre, its orientation and the direction pointing into the side branch."""
    out = []
    for j in lay.junctions:
        for b in j.branches:
            if b == "S":
                continue
            hx, hy = STEP[turn(j.heading, b)]
            cx, cy = (j.cell[0] + hx / 2) * CELL, (j.cell[1] + hy / 2) * CELL
            out.append((cx, cy, hy != 0, hx, hy))
    return out


def _doorway(k, cx, cy, along_x, ix, iy, tex):
    """Frame (two posts + header) and two door leaves held open against the branch walls."""
    half = CELL / 2
    links = []
    # unit vector along the opening
    ax, ay = (1, 0) if along_x else (0, 1)
    frame = "0.80 0.82 0.80 1"
    for s, nm in ((-1, "a"), (1, "b")):
        px, py = cx + ax * s * (half - 0.06), cy + ay * s * (half - 0.06)
        links.append(_box(f"d{k}post{nm}", px, py, 1.1, 0.12, 0.12, 2.2, frame, collide=False))
        # leaf: hinged at the post, swung 90 degrees into the branch, flat against its wall
        lx, ly = px + ix * 0.58 - ax * s * 0.06, py + iy * 0.58 - ay * s * 0.06
        sx, sy = (0.05, 1.05) if along_x else (1.05, 0.05)
        links.append(_box(f"d{k}leaf{nm}", lx, ly, 1.05, sx, sy, 2.1, "1 1 1 1", collide=False, tex=tex))
    hx_, hy_ = (CELL, 0.14) if along_x else (0.14, CELL)
    links.append(_box(f"d{k}head", cx, cy, 2.4, hx_, hy_, 0.4, frame, collide=False))
    return links


def open_branches(lay: Layout) -> set:
    """doors:=mixed -- every second side branch is a plain corridor opening without a doorway."""
    return {k for k in range(len(side_openings(lay))) if (k + (lay.route_seed or 0)) % 2 == 0}


def closed_doors(lay: Layout) -> list[tuple]:
    """doors:=mixed -- closed room doors on corridor walls: (cx, cy, along_x, into_x, into_y).
    One beside every junction on each side without a path, one or two along every approach."""
    branch = {(round(c[0], 2), round(c[1], 2)) for c in side_openings(lay)}
    out, prev = [], lay.start
    for j in lay.junctions:
        hx, hy = STEP[j.heading]
        n = round(j.dist_m / CELL)
        spots = [(j.cell, 1), (j.cell, -1)]
        spots += [((prev[0] + hx * k, prev[1] + hy * k), 1 if (k + j.index) % 4 < 2 else -1) for k in range(2, n, 2)]
        for c, s in spots:
            ix, iy = -hy * s, hx * s
            if (c[0] + ix, c[1] + iy) in lay.cells:
                continue
            e = ((c[0] + ix / 2) * CELL, (c[1] + iy / 2) * CELL)
            if (round(e[0], 2), round(e[1], 2)) not in branch and all(e != o[:2] for o in out):
                out.append((*e, iy != 0, ix, iy))
        prev = j.cell
    return out


def _closed_door(k, cx, cy, along_x, ix, iy, tex):
    """A shut door in the wall: leaf flush with the wall, narrow frame around it."""
    face = WALL_T / 2 + 0.015
    x, y = cx - ix * face, cy - iy * face
    ax, ay = (1, 0) if along_x else (0, 1)
    size = lambda w, t: (w, t) if along_x else (t, w)                   # noqa: E731
    frame = "0.80 0.82 0.80 1"
    out = [_box(f"cd{k}leaf", x, y, 1.05, *size(1.05, 0.03), 2.1, "1 1 1 1", collide=False, tex=tex),
           _box(f"cd{k}head", x, y, 2.14, *size(1.21, 0.05), 0.08, frame, collide=False)]
    return out + [_box(f"cd{k}post{n}", x + ax * s * 0.565, y + ay * s * 0.565, 1.05, *size(0.08, 0.05), 2.1, frame,
                       collide=False) for n, s in (("a", -1), ("b", 1))]


def _obstacle_links(kind):
    if kind == "cart":       # hospital trolley: body, top tray, handle, wheels
        return "".join([
            _box("body", 0, 0, 0.55, 0.85, 0.48, 0.55, "0.33 0.52 0.70 1"),
            _box("tray", 0, 0, 0.86, 0.92, 0.52, 0.04, "0.82 0.84 0.86 1", collide=False),
            _box("handle", -0.48, 0, 1.0, 0.04, 0.44, 0.04, "0.65 0.67 0.70 1", collide=False),
            _box("box1", 0.15, 0.05, 0.97, 0.30, 0.25, 0.18, "0.92 0.92 0.88 1", collide=False),
            *[_cyl(f"wh{n}", x, y, 0.06, 0.06, 0.04, "0.15 0.15 0.15 1") for n, (x, y) in
              enumerate(((0.35, 0.2), (0.35, -0.2), (-0.35, 0.2), (-0.35, -0.2)))]])
    # standing person in scrubs: legs, torso, arms, head
    skin, scrubs, trousers = "0.80 0.62 0.50 1", "0.30 0.55 0.62 1", "0.22 0.40 0.48 1"
    return "".join([
        f"<link name='coll'><pose>0 0 0.85 0 0 0</pose><collision name='c'><geometry><cylinder><radius>0.25</radius>"
        f"<length>1.7</length></cylinder></geometry></collision></link>",
        _cyl("leg_l", 0, 0.09, 0.42, 0.07, 0.84, trousers), _cyl("leg_r", 0, -0.09, 0.42, 0.07, 0.84, trousers),
        _box("torso", 0, 0, 1.15, 0.24, 0.40, 0.62, scrubs, collide=False),
        _cyl("arm_l", 0, 0.25, 1.12, 0.05, 0.58, scrubs), _cyl("arm_r", 0, -0.25, 1.12, 0.05, 0.58, scrubs),
        _sph("head", 0, 0, 1.60, 0.11, skin), _sph("hair", -0.02, 0, 1.65, 0.105, "0.18 0.13 0.10 1")])


def world_sdf(lay: Layout, sensors: bool = True, rtf: float = 1.0, textures: dict | None = None,
              doors: str = "open") -> str:
    """textures (from textures.ensure) = realistic ward for cameras; None = plain colours (fast).
    doors: open = an open doorway at every side branch; mixed = half of them without one, plus closed room doors."""
    real = textures is not None
    wall_h = 2.6 if real else WALL_H
    links = []
    if real:
        for k, (x, y, along_x) in enumerate(wall_panels(lay.cells)):
            sx, sy = (CELL + WALL_T, WALL_T) if along_x else (WALL_T, CELL + WALL_T)
            links.append(_box(f"w{k}", x, y, wall_h / 2, sx, sy, wall_h, "1 1 1 1", tex=textures["wall"]))
    else:
        for k, (x0, y0, x1, y1) in enumerate(walls(lay.cells)):
            L = abs(x1 - x0) + abs(y1 - y0) + WALL_T
            sx, sy = (L, WALL_T) if y0 == y1 else (WALL_T, L)
            links.append(_box(f"w{k}", (x0 + x1) / 2, (y0 + y1) / 2, wall_h / 2, sx, sy, wall_h, "0.86 0.87 0.85 1"))
    for (i, j), lab in lay.cells.items():
        nm = f"{i}_{j}".replace("-", "m")
        if real:
            tint = "0.88 1 0.90 1" if lab == "finish" else "1 1 1 1"
            links.append(_box(f"f{nm}", i * CELL, j * CELL, 0.001, CELL, CELL, 0.002, tint, collide=False,
                              tex=textures["floor"]))
            # one-sided plane facing down: the chair's camera sees a ceiling, the top-down GUI view does not
            links.append(f"<link name='c{nm}'><pose>{i * CELL:.3f} {j * CELL:.3f} {wall_h:.3f} 0 0 0</pose>"
                         f"<visual name='c{nm}_v'><geometry><plane><normal>0 0 -1</normal><size>{CELL} {CELL}</size>"
                         f"</plane></geometry>{_mat('1 1 1 1', textures['ceiling'])}</visual></link>")
        else:
            rgba = {"finish": "0.55 0.80 0.60 1", "start": "0.80 0.80 0.86 1"}.get(lab, "0.70 0.72 0.70 1")
            if lab.startswith("junction"):
                rgba = "0.80 0.88 0.86 1"
            links.append(_box(f"f{nm}", i * CELL, j * CELL, 0.001, CELL, CELL, 0.002, rgba, collide=False))
    if real:
        plain = open_branches(lay) if doors == "mixed" else set()
        for k, o in enumerate(side_openings(lay)):
            if k not in plain:
                links += _doorway(k, *o, textures["door"])
        for k, o in enumerate(closed_doors(lay) if doors == "mixed" else []):
            links += _closed_door(k, *o, textures["door"])
    obst = "".join(f"<model name='{kind}_{k}'><static>true</static><pose>{x:.3f} {y:.3f} 0 0 0 {yaw:.4f}</pose>"
                   f"{_obstacle_links(kind)}</model>" for k, (kind, x, y, yaw) in enumerate(lay.obstacles))
    sensors_plugin = ("<plugin filename='gz-sim-sensors-system' name='gz::sim::systems::Sensors'>"
                      "<render_engine>ogre2</render_engine></plugin>") if sensors else ""
    sx, sy = lay.start[0] * CELL, lay.start[1] * CELL
    ambient = "1.0 1.0 1.0 1" if real else "0.75 0.75 0.75 1"
    return f"""<?xml version="1.0"?>
<!-- Generated by neuronav_wheelchair.layout from MVP route seed {lay.route_seed}. Do not edit. -->
<sdf version="1.9">
  <world name="neuronav_ward">
    <physics name="2ms" type="ignored"><max_step_size>0.002</max_step_size><real_time_factor>{rtf}</real_time_factor></physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>
    {sensors_plugin}
    <gui fullscreen="0"><camera name="user_camera"><pose>{sx - 6:.2f} {sy - 6:.2f} 9 0 0.75 0.78</pose></camera></gui>
    <scene><ambient>{ambient}</ambient><background>0.92 0.93 0.92 1</background><grid>false</grid></scene>
    <light type="directional" name="sun"><cast_shadows>false</cast_shadows><pose>0 0 10 0 0 0</pose>
      <diffuse>0.85 0.85 0.85 1</diffuse><specular>0.1 0.1 0.1 1</specular><direction>-0.3 0.2 -0.9</direction></light>
    <light type="directional" name="fill"><cast_shadows>false</cast_shadows><pose>0 0 10 0 0 0</pose>
      <diffuse>0.45 0.45 0.45 1</diffuse><specular>0 0 0 1</specular><direction>0.5 -0.6 -0.4</direction></light>
    <model name="ground"><static>true</static><link name="link">
      <collision name="c"><geometry><plane><normal>0 0 1</normal><size>400 400</size></plane></geometry>
        <surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface></collision>
      <visual name="v"><geometry><plane><normal>0 0 1</normal><size>400 400</size></plane></geometry>
        <material><ambient>0.35 0.36 0.35 1</ambient><diffuse>0.35 0.36 0.35 1</diffuse></material></visual></link></model>
    <model name="ward"><static>true</static>{''.join(links)}</model>
    {obst}
  </world>
</sdf>
"""


def to_json(lay: Layout) -> dict:
    """What the controller needs: junction geometry in metres + the user's intentions."""
    return {
        "cell": CELL, "route_seed": lay.route_seed,
        "start": [lay.start[0] * CELL, lay.start[1] * CELL], "start_heading": lay.start_heading,
        "finish": [lay.finish[0] * CELL, lay.finish[1] * CELL],
        "obstacles": [list(o) for o in lay.obstacles],
        "junctions": [{
            "index": j.index, "centre": list(j.centre()), "heading": j.heading,
            "branches": list(j.branches), "vision": j.vision, "target": j.target, "dist_m": j.dist_m,
            "out_heading": {b: j.out_heading(b) for b in j.branches},
        } for j in lay.junctions],
    }
