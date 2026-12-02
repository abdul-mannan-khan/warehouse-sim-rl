"""Replay a simulated shift inside NVIDIA's warehouse digital twin (Isaac Sim 6.2, headless, RTX).

    /isaac-sim/python.sh isaac/replay_isaac.py --trace media/trace.json --out frames/
    /isaac-sim/python.sh isaac/replay_isaac.py --trace media/trace.json --out preview/ --preview
    add --mocap mocap/ to animate the workers with motion-capture clips (export_mocap.py, README)
    add --packers people to put human packers back at the packing tables instead of UR5e arms
    add --pickers people to bring back human pickers instead of the robots' own dual-arm pickers

The SimPy event trace drives everything. For each frame we compute where every order is in its life
cycle (waiting, robot driving out, queueing at the picker, being picked, driving back) and place NVIDIA's
iw.hub robots along aisle routes in the `full_warehouse` environment. The four picking zones of the model are
mapped to four rack aisles and the depot to a packing area on the open floor. There are no people: every
iw.hub carries a dual-arm picking module (a mast with a lifting, turning torso and two UR5e arms with Robotiq
grippers, picker.py). While the simulator says a pick is in progress, the robot at the pick stop turns its torso
to the rack, rises to the shelf, squeezes the parcel between its two hands, pulls it out and sets it down on its
own tray. At the packing tables UR5e arms with Robotiq 2F-85 grippers move
items from the incoming bin into a shipping box while totes wait to be packed (arm.py: kinematics and IK; the
replay poses the links directly, no physics). With --mocap the work is built on Adobe Mixamo motion capture
(a stepping turn, a one-handed put-down with knee bend) retargeted onto the characters (mocap.py, work.py),
with the hand guided onto the parcel by IK and the supporting foot held in place; without it, the motions are
posed procedurally on a retargeted idle clip (pose.py).

The video is cut into five shots (establishing crane, a camera following one robot, a picker's aisle, the
packing area, and an overview of the rest of the shift). Each shot covers a different stretch of the shift at
its own time-lapse rate; overlay.py draws the clock, the rate, KPIs and labels from hud.json.
"""
import argparse
import json
import math
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--trace", required=True)
ap.add_argument("--out", default="frames/")
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--res", default="1920x1080")
ap.add_argument("--subframes", type=int, default=12)
ap.add_argument("--preview", action="store_true", help="render one frame from the middle of each shot")
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--end", type=int, default=-1)
ap.add_argument("--hud-only", action="store_true", help="write hud.json for the frames without rendering")
ap.add_argument("--frames", default="", help="comma-separated frame numbers to render (for checks)")
ap.add_argument("--mocap", default="", help="folder with the clip_*.npz files written by export_mocap.py")
ap.add_argument("--packers", choices=("arms", "people"), default="arms",
                help="who works the packing tables: UR5e arms (default) or human packers")
ap.add_argument("--pickers", choices=("robots", "people"), default="robots",
                help="who picks: the AMRs' own dual-arm modules (default) or human pickers")
args = ap.parse_args()
W, H = map(int, args.res.split("x"))

from isaacsim import SimulationApp                      # noqa: E402
app = SimulationApp({"headless": True, "renderer": "RayTracedLighting", "width": W, "height": H})

import carb                                            # noqa: E402
import numpy as np                                     # noqa: E402
import omni.client                                     # noqa: E402
import omni.replicator.core as rep                     # noqa: E402
import omni.usd                                        # noqa: E402
from PIL import Image                                  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, UsdSkel, Vt  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arm as armk                                     # noqa: E402
import picker as pickm                                 # noqa: E402

ROOT = get_assets_root_path()
ENV = f"{ROOT}/Isaac/Environments/Simple_Warehouse/full_warehouse.usd"
A_ROBOT = f"{ROOT}/Isaac/Robots/Idealworks/iwhub/iw_hub_static.usd"
A_TOTE = f"{ROOT}/Isaac/Props/KLT_Bin/small_KLT_visual.usd"
A_TABLE = f"{ROOT}/Isaac/Props/PackingTable/packing_table.usd"
A_FORKLIFT = f"{ROOT}/Isaac/Props/Forklift/forklift.usd"
A_PALLET = f"{ROOT}/Isaac/Props/Pallet/pallet.usd"
A_BOX = f"{ROOT}/Isaac/Environments/Simple_Warehouse/Props/SM_CardBoxA_01.usd"
A_ARM = f"{ROOT}/Isaac/Robots/UniversalRobots/ur5e/ur5e.usd"
PEOPLE = [f"{ROOT}/Isaac/People/Characters/{c}/{c}.usd" for c in
          ("male_adult_construction_05_new", "male_adult_construction_01_new", "male_adult_construction_03",
           "female_adult_police_03_new")]
ANIM = {"idle": (f"{ROOT}/Isaac/People/Animations/stand_idle_loop.skelanim.usd", None),
        "walk": (f"{ROOT}/Isaac/People/Animations/stand_walk_loop_in_place.skelanim.usd", None)}

T = json.load(open(args.trace))
ORDERS = sorted(T["orders"], key=lambda o: o["created"])
NZ = len(T["zone_distance_m"])
SHIFT = T["minutes"]

# ------------------------------------------------------------------ layout (metres, warehouse frame)
# Racks run along +y between y = 8.8 and 24.9; aisle centre lines sit between rack rows.
AISLE_X = [-22.85, -17.9, -12.95, -8.0, -3.0, 1.95]
ZONE_AISLE = [AISLE_X[3], AISLE_X[2], AISLE_X[1], AISLE_X[0]]      # the four clear aisles; zone 1 nearest
ZONE_PICK_Y = [14.8, 14.9, 18.9, 22.9]  # centre of a 4 m rack bay, clear of the rack uprights (probe)
PICKBOTS = args.pickers == "robots"
# out lane on the +x side of an aisle, return lane on the -x side; robots that pick for themselves drive close to
# the racks so their arms reach the shelf
LANE = 1.22 if PICKBOTS else 0.85     # 1.22 keeps the elbows off the shelf beams (clearance check)
RACK_FACE = 1.925                 # pick face of the rack on the +x side of each aisle (from the scene bounds)
SHELF_Z = 1.30                    # first shelf level above the floor pallets
PICKER_DX = 1.50                  # picker stands between the robot stop and the rack face
CROSS_OUT, CROSS_BACK = 5.4, 6.8  # two-lane cross aisle in front of the racks
# one-way lanes, so robots never meet head-on: out westbound 5.4, out eastbound 4.0, back eastbound 6.8,
# back westbound 2.6
OUT_E, BACK_W = 4.0, 2.6
DOCK_Y = -3.5
DOCK_X = [-14.5 + (2.6 if PICKBOTS else 1.9) * r for r in range(T["n_robots"])]   # room to turn
QUEUE_GAP = 2.0 if PICKBOTS else 1.6   # robot 1.43 m + folded rear elbow 0.26 m, plus a gap
# robot asset forward axis vs +x. The iw.hub drives along its own x axis; the human-picker replay keeps its
# original -90 so its videos stay reproducible.
YAW_OFF = float(os.environ.get("YAW_OFF", 0.0 if PICKBOTS else -90.0))
PICK_SHIFT = 0.62 if PICKBOTS else 0.0             # robots stop with their mast (0.62 m behind the axle) at the pick
ROBOT_PICK_Y = [y + PICK_SHIFT for y in ZONE_PICK_Y]


def path_out(o):
    r, z = o["robot"], o["zone"]
    x_in = ZONE_AISLE[z] + LANE
    ly = CROSS_OUT if (not PICKBOTS or x_in < DOCK_X[r]) else OUT_E
    return [(DOCK_X[r], DOCK_Y), (DOCK_X[r], ly), (x_in, ly), (x_in, ROBOT_PICK_Y[z])]


def path_back(o):
    r, z = o["robot"], o["zone"]
    x_in, x_back = ZONE_AISLE[z] + LANE, ZONE_AISLE[z] - LANE
    py = ROBOT_PICK_Y[z]
    ly = CROSS_BACK if (not PICKBOTS or DOCK_X[r] + 0.6 > x_back) else BACK_W
    return [(x_in, py), (x_in - 0.2, py + 0.9), (x_back, py + 0.9), (x_back, ly),
            (DOCK_X[r] + 0.6, ly), (DOCK_X[r] + 0.6, DOCK_Y + 0.8), (DOCK_X[r], DOCK_Y)]


class Poly:
    def __init__(self, pts):
        self.p = np.array(pts, float)
        seg = np.linalg.norm(np.diff(self.p, axis=0), axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(seg)])
        self.L = float(self.cum[-1])

    def at(self, s):
        s = min(max(s, 0.0), self.L)
        i = min(int(np.searchsorted(self.cum, s, side="right")) - 1, len(self.p) - 2)
        f = (s - self.cum[i]) / max(self.cum[i + 1] - self.cum[i], 1e-9)
        return self.p[i] + (self.p[i + 1] - self.p[i]) * f

    def pose(self, s):
        a, b = self.at(s - 0.45), self.at(s + 0.45)
        if np.linalg.norm(b - a) < 1e-6:
            a, b = self.at(self.L - 0.9), self.at(self.L)
        return self.at(s), math.atan2(b[1] - a[1], b[0] - a[0])


def ease(f):
    f = min(max(f, 0.0), 1.0)
    return f - math.sin(2 * math.pi * f) / (2 * math.pi)


# per-order route geometry and the orders ahead of it in the same zone queue
for o in ORDERS:
    if o["dispatched"] is None:
        continue
    o["P_out"], o["P_back"] = Poly(path_out(o)), Poly(path_back(o))
D_CLEAR = 3.2 if PICKBOTS else 0.0   # a robot moves up only once the one leaving has driven this far


def _t_clear(q):
    """When the robot leaving the pick stop has driven D_CLEAR along its way back (it has turned across the aisle)."""
    if q["pick_end"] is None:
        return None
    if D_CLEAR <= 0 or "P_back" not in q:
        return q["pick_end"]
    back = q["back"] if q["back"] is not None else q["pick_end"] + (q["at_zone"] - q["dispatched"])
    lo, hi = 0.0, 1.0
    for _ in range(40):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if ease(m) * q["P_back"].L < D_CLEAR else (lo, m)
    return q["pick_end"] + hi * (back - q["pick_end"])


for o in ORDERS:
    o["t_clear"] = _t_clear(o) if o.get("at_zone") is not None else None
for o in ORDERS:
    if o.get("at_zone") is None:
        continue
    o["ahead"] = [q for q in ORDERS if q is not o and q["zone"] == o["zone"] and q.get("at_zone") is not None
                  and q["at_zone"] < o["at_zone"] and (q["t_clear"] is None or q["t_clear"] > o["at_zone"])]
    o["slot0"] = len(o["ahead"])


def slot(o, t):
    """Queue position (0 = at the picker), easing forward once each robot ahead has cleared the stop."""
    s = 0.0
    for q in o["ahead"]:
        tc = q["t_clear"]
        s += 1.0 if tc is None or t < tc else max(0.0, 1.0 - (t - tc) / 0.12)
    return s


_PATHS = {}                                   # robot -> (kind, path, s) from the last _state_raw call


def _state_raw(t):
    _PATHS.clear()
    waiting = [[] for _ in range(NZ)]
    robots = {}
    picking = [None] * NZ
    done = late = 0
    ct_sum = 0.0
    for o in ORDERS:
        if o["created"] > t:
            break
        if o["dispatched"] is None or o["dispatched"] > t:
            waiting[o["zone"]].append(o["rush"])
            continue
        if o["done"] is not None and o["done"] <= t:
            done += 1
            ct = o["done"] - o["created"]
            ct_sum += ct
            late += ct > (T["sla_rush_min"] if o["rush"] else T["sla_normal_min"])
        if o["back"] is not None and t >= o["back"]:
            continue
        z = o["zone"]
        if o["at_zone"] is not None and t < o["at_zone"]:
            span = max(o["at_zone"] - o["dispatched"], 1e-9)
            f = (t - o["dispatched"]) / span
            turn = min(0.12, 0.25 / max(span, 1e-3))          # first moments: turn on the spot at the dock
            P = o["P_out"]
            end = P.L - QUEUE_GAP * o["slot0"]
            if f < turn:
                pos, _ = P.pose(0.0)
                h0, h1 = -math.pi / 2, math.pi / 2
                k = ease(f / turn)
                heading = h0 + (h1 - h0) * k
                _PATHS[o["robot"]] = ("in", P, heading - h1)       # turning on the spot: s in [-pi, 0]
            else:
                s_ = end * ease((f - turn) / (1 - turn))
                pos, heading = P.pose(s_)
                _PATHS[o["robot"]] = ("in", P, s_)
            phase = "out"
        elif o["pick_end"] is None or t < o["pick_end"]:
            k = slot(o, t)
            pos = np.array([ZONE_AISLE[z] + LANE, ROBOT_PICK_Y[z] - QUEUE_GAP * k])
            heading = math.pi / 2
            _PATHS[o["robot"]] = ("in", o["P_out"], o["P_out"].L - QUEUE_GAP * k)
            phase = "pick" if (o["pick_start"] is not None and t >= o["pick_start"] and k < 0.05) else "queue"
            if phase == "pick":
                picking[z] = o
        else:
            back = o["back"] if o["back"] is not None else o["pick_end"] + (o["at_zone"] - o["dispatched"])
            f = (t - o["pick_end"]) / max(back - o["pick_end"], 1e-9)
            pos, heading = o["P_back"].pose(o["P_back"].L * ease(f))
            _PATHS[o["robot"]] = ("back", o["P_back"], o["P_back"].L * ease(f))
            phase = "back"
        robots[o["robot"]] = (pos, heading, phase, o["rush"], z, o)
    packing = sum(1 for o in ORDERS if o["back"] is not None and o["back"] <= t
                  and (o["done"] is None or o["done"] > t))
    return dict(waiting=waiting, robots=robots, picking=picking, packing=packing, done=done, late=late,
                ct=(ct_sum / done if done else 0.0))


# ------------------------------------------------------------------ shots and the sim-time schedule
FPS = args.fps


def busiest(t_from, span, score, step=0.25, t_to=None):
    best, bt = -1, t_from
    t = t_from
    while t <= (t_to or SHIFT - span - 30):
        s = score(t, t + span)
        if s > best:
            best, bt = s, t
        t += step
    return bt


SHOTS = []                                    # (name, seconds, sim_start, sim_end, extra)
t = 0.0
SHOTS.append(("establish", 9.0, 0.0, 40.0, {}))
t = 40.0
follow = next(o for o in ORDERS if o["dispatched"] is not None and o["dispatched"] >= 45.0 and o["zone"] >= 2
              and o["back"] is not None)
fs = follow["dispatched"] - 0.04
SHOTS.append(("follow", 14.0, fs, fs + 14.0 * 10 / 60, {"robot": follow["robot"], "order": follow}))


def aisle_score(z, a, b):
    """Share of the window with a pick long enough to show the full shelf-to-tote motion, plus arrivals."""
    cover = sum(max(0.0, min(o["pick_end"], b) - max(o["pick_start"], a)) for o in ORDERS
                if o["zone"] == z and o["pick_start"] is not None and o["pick_end"] is not None
                and (o["pick_end"] - o["pick_start"]) * 5.0 >= 4.2)
    arrivals = sum(1 for o in ORDERS if o["zone"] == z and o.get("at_zone") is not None and a < o["at_zone"] < b)
    return cover / (b - a) + 0.15 * min(arrivals, 3)


AISLE_ZONE, a0 = max(((z, busiest(SHOTS[-1][3] + 1, 2.0, lambda a, b, z=z: aisle_score(z, a, b), step=0.1, t_to=200))
                      for z in range(NZ)), key=lambda zt: aisle_score(zt[0], zt[1], zt[1] + 2.0))
SHOTS.append(("aisle", 10.0, a0, a0 + 2.0, {"zone": AISLE_ZONE}))
d0 = busiest(SHOTS[-1][3] + 1, 1.8, lambda a, b: sum(1 for o in ORDERS if o["back"] and a + 0.2 < o["back"] < b)
             + sum(1 for o in ORDERS if o["dispatched"] and a + 0.2 < o["dispatched"] < b), t_to=260)
SHOTS.append(("depot", 9.0, d0, d0 + 1.8, {}))
SHOTS.append(("overview", 18.0, SHOTS[-1][3] + 0.5, SHIFT, {}))
N = int(round(sum(s[1] for s in SHOTS) * FPS))

PLAN = []                                     # per frame: (shot index, sim minute, local fraction)
for i, (name, sec, a, b, _) in enumerate(SHOTS):
    n = int(round(sec * FPS))
    for k in range(n):
        f = k / max(n - 1, 1)
        PLAN.append((i, a + (b - a) * f, f))
PLAN = PLAN[:N]
print("shots:", [(s[0], s[1], round(s[2], 1), round(s[3], 1)) for s in SHOTS], "frames", len(PLAN), flush=True)


# ------------------------------------------------------------------ traffic guard
# The event trace knows when each robot leaves and arrives, not where the others are on the way. Walking every shot
# frame by frame, each robot advances along its route (dock -> queue -> pick stop, and back) only as far as it can
# without coming within GUARD_GAP of another robot's base or folded arms; robots that are further along go first,
# a held robot waits and then catches up at a capped speed. A pick is shown only once the robot is at its stop.
GUARD_GAP = 0.25
AISLE_MAX = 3            # robots let out towards one pick aisle at a time (the rest wait at their docks)
GUARD_FLOOR = 0.10       # never closer than this, even when easing out of a tight spot
GUARD_LOOK = 1.6         # m of route ahead that must be free before a robot moves on
GUARD_PATIENCE = 40      # steps a robot waits on the look-ahead before only the contact gap counts
GUARD = {}
if PICKBOTS:
    _d = pickm.park()
    _Ts = pickm.torso_pose(_d["psi"], _d["h"])
    _pts = []
    for _side in (1, -1):
        _F = armk.fk(_d["q"][_side])
        _Mt = _Ts @ pickm.MOUNT[_side]
        _ch = [(_Mt @ _F[k])[:3, 3] for k in ("base_link", "shoulder_link", "upper_arm_link", "forearm_link",
                                              "wrist_1_link", "wrist_2_link", "wrist_3_link", "gripper", "tcp")]
        for _a, _b in zip(_ch[:-1], _ch[1:]):
            for _w in np.linspace(0.0, 1.0, 5):
                _pts.append((_a + (_b - _a) * _w)[:2])
    for _x in np.linspace(-1.03, 0.40, 9):                 # iw.hub base footprint (robot frame, from the asset)
        for _y in np.linspace(-0.33, 0.33, 4):
            _pts.append(np.array([_x, _y]))
    SHAPE = np.array(_pts)

    def _shape(pos, h):
        a = h + math.radians(YAW_OFF)
        c, s_ = math.cos(a), math.sin(a)
        return SHAPE @ np.array([[c, s_], [-s_, c]]) + np.asarray(pos[:2], float)

    def _gap(A, pa, others):
        g = 9.0
        for B, pb in others:
            if math.hypot(pa[0] - pb[0], pa[1] - pb[1]) > 3.4:
                continue
            g = min(g, float(np.min(np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2))))
        return g

    def _route_speed(o, kind):
        if kind == "back":
            back = o["back"] if o["back"] is not None else o["pick_end"] + (o["at_zone"] - o["dispatched"])
            return o["P_back"].L / max(back - o["pick_end"], 1e-6)
        return o["P_out"].L / max((o["at_zone"] or o["dispatched"] + 1.0) - o["dispatched"], 1e-6)

    _held_frames = 0
    _worst = 9.0
    _H1 = math.pi / 2

    def _rpose(P, s_):
        if s_ < 0.0:                                         # still turning on the spot at the dock
            return np.asarray(P.pose(0.0)[0]), _H1 + s_
        p_, h_ = P.pose(s_)
        return np.asarray(p_), h_

    _SEQ = []                                   # (shot, sim time, record?) with a warm-up run-in before every shot
    for _f, (_si, _t, _u) in enumerate(PLAN):
        if _f == 0 or PLAN[_f - 1][0] != _si:
            _dt = (PLAN[_f + 1][1] - _t) if _f + 1 < len(PLAN) else 0.1
            _w = max(60, int(math.ceil(6.0 / max(_dt, 1e-6)))) if _dt < 0.2 else 60
            _w = min(_w, 400)
            for _k in range(_w, 0, -1):
                if _t - _k * _dt > 0:
                    _SEQ.append((_si, _t - _k * _dt, False))
        _SEQ.append((_si, _t, True))
    act, prev_si, t_prev = {}, None, None
    for _si, _t, _rec in _SEQ:
        if _si != prev_si:
            act, prev_si, t_prev = {}, _si, None
        st = _state_raw(_t)
        paths = dict(_PATHS)
        dt = 0.0 if t_prev is None else _t - t_prev
        t_prev = _t
        movers, fixed, out = [], [], {}
        for r in range(T["n_robots"]):
            raw = st["robots"].get(r)
            pk = paths.get(r)
            a = act.get(r)
            busy_prev = a is not None and a.get("P") is not None and a["s"] < a["P"].L - 1e-3
            if raw is not None and pk is not None:
                o = raw[5]
                key = (id(o), pk[0])
                if a is not None and a["key"] != key and busy_prev:
                    a["end"] = a["P"].L
                    movers.append((r, a["P"].L, a))                       # finish the previous leg first
                    continue
                if a is None or a["key"] != key:
                    s_start = pk[2]
                    if a is not None and pk[0] == "back":
                        s_start = 0.0
                    if a is not None and pk[0] == "in":
                        s_start = -math.pi
                    a = act[r] = dict(key=key, kind=pk[0], P=pk[1], s=s_start, o=o, raw=raw, end=pk[2],
                                      v=_route_speed(o, pk[0]), h=None)
                a["end"] = max(a["end"], pk[2])
                a["raw"] = raw
                movers.append((r, pk[2], a))
            elif a is not None and busy_prev:
                a["end"] = a["P"].L
                movers.append((r, a["P"].L, a))
            else:
                pos, h = ((DOCK_X[r], DOCK_Y), -math.pi / 2) if raw is None else (raw[0], raw[1])
                if a is not None and raw is None:
                    act.pop(r, None)
                if raw is None:
                    act[r] = dict(key=None, kind="dock", P=None, s=0.0, end=0.0, o=None, raw=None, v=1.0,
                                  h=None, pos=pos, hd=h)
                fixed.append((r, pos, h))
        placed = [(_shape(p, h), p) for _, p, h in fixed]
        prev = {}
        for r, _, a in movers:
            if a.get("P") is not None:
                p, h = _rpose(a["P"], a["s"])
                prev[r] = (_shape(p, h), p)
        movers.sort(key=lambda m: (m[2]["kind"] != "back", -(m[2]["s"])))
        occ = {}                                    # zone -> robot holding its pick stop (there, or not yet clear)
        for r, _, a in movers:
            z_ = a["o"]["zone"]
            if (a["kind"] == "back" and a["s"] < D_CLEAR) or (a["kind"] == "in" and a["s"] >= a["P"].L - 0.05):
                occ.setdefault(z_, r)
        committed = {}                              # zone -> robots that have left their dock for it, or are at it
        for r, _, a in movers:
            z_ = a["o"]["zone"]
            if (a["kind"] == "in" and a["s"] > -math.pi + 1e-6) or (a["kind"] == "back" and a["s"] < D_CLEAR):
                committed[z_] = committed.get(z_, 0) + 1
        done_r = set()
        for r, s_des, a in movers:
            s0 = a["s"]
            if a["kind"] == "in" and s0 <= -math.pi + 1e-6:     # still parked: leave only if the aisle has room
                z_ = a["o"]["zone"]
                if committed.get(z_, 0) >= AISLE_MAX:
                    s_des = s0
                else:
                    committed[z_] = committed.get(z_, 0) + 1
            if a["kind"] == "in" and occ.get(a["o"]["zone"], r) != r:
                s_des = min(s_des, a["P"].L - QUEUE_GAP)
            step = 2.6 * a["v"] * dt if dt > 0 else 1e9
            cand = min(s_des, s0 + step) if s_des >= s0 else s0
            others = placed + [v for k, v in prev.items() if k != r and k not in done_r]
            # look ahead along the route (up to where this leg stops), so a robot waits short of a junction or a
            # corner another robot is using instead of nosing in; after a long wait only the contact gap counts
            look_end = a["P"].L if a["kind"] == "back" else a["end"]
            la = GUARD_LOOK if a.get("held", 0) < GUARD_PATIENCE else 0.0
            best = None
            _p0, _h0 = _rpose(a["P"], s0)
            g_cur = _gap(_shape(_p0, _h0), _p0, others)
            for fr in (1.0, 0.75, 0.5, 0.25, 0.0):
                s_try = s0 + (cand - s0) * fr
                p, h = _rpose(a["P"], s_try)
                A = _shape(p, h)
                g = _gap(A, p, others)
                ok = g >= GUARD_GAP or (g >= GUARD_FLOOR and (g >= g_cur - 1e-3 or a.get("held", 0) >= GUARD_PATIENCE))
                if ok and fr > 0.0 and la > 0.0:
                    s_end = min(look_end, s_try + la)
                    for sx in np.arange(s_try + 0.3, s_end + 1e-6, 0.3):
                        p2, h2 = _rpose(a["P"], sx)
                        if _gap(_shape(p2, h2), p2, others) < min(GUARD_GAP, g_cur):
                            ok = False
                            break
                if ok or fr == 0.0:
                    best = (s_try, p, h, A, g)
                    break
            s_new, p, h, A, g = best
            a["held"] = a.get("held", 0) + 1 if s_new < s_des - 1e-3 and s_new <= s0 + 1e-4 else 0
            if _rec:
                _held_frames += s_new < s_des - 1e-3
                _worst = min(_worst, g)
            a["s"] = s_new
            placed.append((A, p))
            done_r.add(r)
            raw = a["raw"]
            ph = raw[2]
            if a["kind"] == "in":
                at_end = s_new >= a["end"] - 0.05
                ph = "pick" if (ph == "pick" and s_new >= a["P"].L - 0.05) else ("queue" if at_end and ph in ("queue", "pick") else "out")
            else:
                ph = "back"
            out[r] = (p, h, ph, raw[3], raw[4], a["o"])
        if _rec:
            GUARD[_t] = out
    print("traffic guard: robot-frames held", _held_frames, "closest robot gap", round(_worst, 3), flush=True)


def state_at(t):
    st = _state_raw(t)
    g = GUARD.get(t)
    if g:
        for r, v in g.items():
            st["robots"][r] = v
        for z in range(NZ):
            o = st["picking"][z]
            if o is not None and not (o["robot"] in st["robots"] and st["robots"][o["robot"]][2] == "pick"
                                      and st["robots"][o["robot"]][5] is o):
                st["picking"][z] = None
    return st

# ------------------------------------------------------------------ stage
omni.usd.get_context().open_stage(ENV)
for _ in range(30):
    app.update()
stage = omni.usd.get_context().get_stage()
UsdGeom.Xform.Define(stage, "/World")

settings = carb.settings.get_settings()
for k, v in {"/rtx/indirectDiffuse/enabled": True, "/rtx/ambientOcclusion/enabled": True,
             "/rtx/reflections/enabled": True, "/rtx/directLighting/sampledLighting/enabled": True,
             "/rtx/post/aa/op": 3, "/rtx/post/dlss/execMode": 2}.items():
    settings.set(k, v)

cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])


def bbox(prim):
    cache.Clear()
    return cache.ComputeWorldBound(prim).ComputeAlignedRange()


# cut away the roof so the high shots can see in (walls stay)
roof = 0
for p in stage.GetDefaultPrim().GetChildren():
    n = p.GetName()
    if n.startswith(("SM_CeilingA", "SM_BeamA", "SM_LampCeiling", "SM_PillarPartA", "SM_PillarA")):
        UsdGeom.Imageable(p).MakeInvisible()
        roof += 1
print("roof prims hidden:", roof, flush=True)

_mats = {}


def material(name, rgb, emit=0.0, rough=0.5, metal=0.0):
    if name in _mats:
        return _mats[name]
    path = f"/World/Looks/{name}"
    m = UsdShade.Material.Define(stage, path)
    s = UsdShade.Shader.Define(stage, path + "/s")
    s.CreateIdAttr("UsdPreviewSurface")
    s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    s.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
    if emit:
        s.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[c * emit for c in rgb]))
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
    _mats[name] = m
    return m


def bind(prim, m):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(m, UsdShade.Tokens.strongerThanDescendants)


def xform(path, pos=(0, 0, 0), yaw=0.0):
    x = UsdGeom.Xform.Define(stage, path)
    t_ = x.AddTranslateOp()
    r_ = x.AddRotateZOp()
    t_.Set(Gf.Vec3d(*map(float, pos)))
    r_.Set(float(yaw))
    return x, t_, r_


def reference(path, url, pos=(0, 0, 0), yaw=0.0):
    x, t_, r_ = xform(path, pos, yaw)
    child = stage.DefinePrim(path + "/asset", "Xform")
    child.GetReferences().AddReference(url)
    return x, t_, r_


def fit(path, size, axis="max", base=True):
    """Scale a referenced asset so its largest side (or height, axis='z') is `size` m; stand it on z of its xform."""
    child = stage.GetPrimAtPath(path + "/asset")
    g = bbox(child)
    s = g.GetSize()
    ref = s[2] if axis == "z" else max(s)
    if ref <= 0:
        print("fit: empty bbox", path, flush=True)
        return 1.0
    k = size / ref
    UsdGeom.Xformable(child).AddScaleOp(opSuffix="fit").Set(Gf.Vec3f(k, k, k))
    if base:
        g2 = bbox(child)
        top = UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps()[0]
        t_ = top.Get()
        top.Set(Gf.Vec3d(t_[0], t_[1], t_[2] + (t_[2] - g2.GetMin()[2])))
    return k


M = {
    "normal": material("normal", (0.08, 0.32, 0.95), rough=0.35, emit=0.35),
    "rush": material("rush", (0.95, 0.12, 0.08), rough=0.35, emit=0.9),
    "pick": material("pick", (0.1, 0.85, 0.3), rough=0.35, emit=1.2),
    "idle": material("idle", (0.5, 0.52, 0.55), rough=0.5),
    "lane": material("lane", (0.95, 0.75, 0.05), rough=0.6, emit=0.15),
    "dock": material("dock", (0.1, 0.55, 0.95), rough=0.6, emit=0.2),
}


def strip(path, a, b, w, m):
    a, b = np.array(a, float), np.array(b, float)
    v = b - a
    mid = (a + b) / 2
    x, _, _ = xform(path, (mid[0], mid[1], 0.006), math.degrees(math.atan2(v[1], v[0])))
    c = UsdGeom.Cube.Define(stage, path + "/geo")
    c.CreateSizeAttr(1.0)
    c.AddScaleOp().Set(Gf.Vec3f(float(np.linalg.norm(v)) + w, w, 0.006))
    bind(c.GetPrim(), m)


# AMR travel lanes painted on the floor (cross aisle + zone aisles)
strip("/World/lanes/cross_out", (min(ZONE_AISLE) - 1, CROSS_OUT), (max(DOCK_X) + 1, CROSS_OUT), 0.07, M["lane"])
strip("/World/lanes/cross_back", (min(ZONE_AISLE) - 1, CROSS_BACK), (max(DOCK_X) + 1, CROSS_BACK), 0.07, M["lane"])
if PICKBOTS:
    strip("/World/lanes/out_e", (min(ZONE_AISLE) - 1, OUT_E), (max(DOCK_X) + 1, OUT_E), 0.07, M["lane"])
    strip("/World/lanes/back_w", (min(ZONE_AISLE) - 1, BACK_W), (max(DOCK_X) + 1, BACK_W), 0.07, M["lane"])
for r, x in enumerate(DOCK_X):                                       # charging / dock pads
    strip(f"/World/lanes/dock{r}a", (x - 0.55, DOCK_Y - 0.75), (x + 0.55, DOCK_Y - 0.75), 0.06, M["dock"])
    strip(f"/World/lanes/dock{r}b", (x - 0.55, DOCK_Y + 0.75), (x + 0.55, DOCK_Y + 0.75), 0.06, M["dock"])

# packing area: benches south of the docks with packers, pallets of outbound boxes, a parked forklift
PACK_Y = DOCK_Y - 2.8
TABLE_X = [DOCK_X[0] + 0.9, (DOCK_X[0] + DOCK_X[-1]) / 2, DOCK_X[-1] - 0.9]
for i, x in enumerate(TABLE_X):
    reference(f"/World/pack/table{i}", A_TABLE, (x, PACK_Y, 0.0), 0.0)
for i, (x, y) in enumerate([(-23.0, -5.0), (-23.0, -7.2), (-21.0, -5.0), (-21.0, -7.5), (-1.5, -9.0), (0.5, -9.0)]):
    reference(f"/World/pal/p{i}", A_PALLET, (x, y, 0.0), 90.0 * (i % 2))
    for j in range(3 if i % 3 else 2):
        reference(f"/World/pal/p{i}b{j}", A_BOX, (x - 0.3 + 0.6 * (j % 2), y + 0.25 - 0.5 * (j // 2), 0.16), 0.0)
reference("/World/forklift", A_FORKLIFT, (-22.5, -11.5, 0.0), 35.0)

# pickers: one per zone, standing between the robot stop and the rack face. With motion capture the picker
# stands up-aisle of the line between tote and shelf, 0.68 m from the tote and 0.52 m from the shelf, so the
# turn between them is ~130 deg, the angle of the captured turn.
MOCAP = bool(args.mocap)
ARMS = args.packers == "arms"


def picker_home(z):
    if not MOCAP:
        return ZONE_AISLE[z] + PICKER_DX, ZONE_PICK_Y[z]
    span, dt, ds = RACK_FACE + 0.03 - LANE, 0.68, 0.52
    px = (dt * dt - ds * ds + span * span) / (2 * span)
    return ZONE_AISLE[z] + LANE + px, ZONE_PICK_Y[z] + math.sqrt(max(dt * dt - px * px, 0.0))


CHARS, CHAR_URL, CHAR_OPS = [], [], []
PK0 = 0 if PICKBOTS else NZ                         # index of the first packer among the characters
for z in range(0 if PICKBOTS else NZ):
    path, url = f"/World/picker{z}", PEOPLE[z % len(PEOPLE)]
    CHAR_OPS.append(reference(path, url, (*picker_home(z), 0.0), 0.0))
    CHARS.append(path)
    CHAR_URL.append(url)

M["card"] = material("card", (0.60, 0.43, 0.25), rough=0.85)
M["tape"] = material("tape", (0.80, 0.68, 0.45), rough=0.4)
M["bin"] = material("bin", (0.25, 0.42, 0.62), rough=0.5)
M["pedestal"] = material("pedestal", (0.32, 0.34, 0.37), rough=0.45, metal=0.3)
M["plate"] = material("plate", (0.55, 0.57, 0.6), rough=0.3, metal=0.8)
M["product"] = material("product", (0.93, 0.93, 0.9), rough=0.45)
M["mast"] = material("mast", (0.16, 0.17, 0.19), rough=0.4, metal=0.5)
M["torso"] = material("torso", (0.86, 0.87, 0.89), rough=0.35)
M["head"] = material("head", (0.05, 0.05, 0.06), rough=0.25)
M["eye"] = material("eye", (0.10, 0.75, 1.0), emit=2.5, rough=0.3)
CART = (0.17, 0.21, 0.14)                         # parcel: depth, width, height (m)


def carton(path, size=CART):
    x, t_, r_ = xform(path)
    b = UsdGeom.Cube.Define(stage, path + "/box")
    b.CreateSizeAttr(1.0)
    b.AddScaleOp().Set(Gf.Vec3f(*size))
    bind(b.GetPrim(), M["card"])
    tp = UsdGeom.Cube.Define(stage, path + "/tape")
    tp.CreateSizeAttr(1.0)
    tp.AddTranslateOp().Set(Gf.Vec3d(0, 0, size[2] / 2))
    tp.AddScaleOp().Set(Gf.Vec3f(size[0] + 0.004, 0.05, 0.006))
    bind(tp.GetPrim(), M["tape"])
    uwl_labels(path, size)
    return {"prim": x.GetPrim(), "t": t_, "r": r_}


# ---- logo labels printed on every parcel (4 sides + top beside the tape) ----
LABEL_TEX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uwl_label.png")


def label_material(name="uwl_label"):
    if name in _mats:
        return _mats[name]
    path = f"/World/Looks/{name}"
    m = UsdShade.Material.Define(stage, path)
    s = UsdShade.Shader.Define(stage, path + "/s")       # OmniPBR (MDL): RTX samples its texture reliably
    s.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    s.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    s.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("file://" + os.path.join(os.path.dirname(LABEL_TEX), name + ".png")))
    s.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.55)
    s.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(0.0)
    s.CreateOutput("out", Sdf.ValueTypeNames.Token)
    for o in (m.CreateSurfaceOutput("mdl"), m.CreateVolumeOutput("mdl"), m.CreateDisplacementOutput("mdl")):
        o.ConnectToSource(s.ConnectableAPI(), "out")
    _mats[name] = m
    return m


PLAIN = os.environ.get("PLAIN", "1") == "1"      # default: plain research version (PLAIN=0 adds wall labels and banners)


def label_quad(path, c, u, v, w, h, tex="uwl_label"):
    if PLAIN:
        return
    c, u, v = (np.asarray(a, float) for a in (c, u, v))
    n = np.cross(u, v)
    pts = [c - u * w / 2 - v * h / 2, c + u * w / 2 - v * h / 2, c + u * w / 2 + v * h / 2, c - u * w / 2 + v * h / 2]
    q = UsdGeom.Mesh.Define(stage, path)
    q.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in pts]))
    q.CreateFaceVertexCountsAttr([4])
    q.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    q.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, n))] * 4))
    q.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    q.CreateSubdivisionSchemeAttr("none")
    st = UsdGeom.PrimvarsAPI(q).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)]))
    bind(q.GetPrim(), label_material(tex))


def uwl_labels(path, size):
    sx, sy, sz = size
    e = 0.0015

    def fit(fw, fh):
        w = 0.86 * fw
        h = w / 2
        if h > 0.72 * fh:
            h = 0.72 * fh
            w = 2 * h
        return w, h
    X, Y, Z = np.eye(3)
    w, h = fit(sy, sz)
    label_quad(path + "/uwl_px", X * (sx / 2 + e), Y, Z, w, h)
    label_quad(path + "/uwl_nx", -X * (sx / 2 + e), -Y, Z, w, h)
    w, h = fit(sx, sz)
    label_quad(path + "/uwl_py", Y * (sy / 2 + e), -X, Z, w, h)
    label_quad(path + "/uwl_ny", -Y * (sy / 2 + e), X, Z, w, h)
    lo, hi = 0.032, sy / 2 - 0.008                 # top: the strip between the tape and the edge
    if hi - lo >= 0.03:
        w = min(0.9 * sx, 2 * (hi - lo))
        label_quad(path + "/uwl_top", Z * (sz / 2 + e) + Y * (lo + hi) / 2, X, Y, w, w / 2)


def show(prim, on):
    im = UsdGeom.Imageable(prim)
    im.MakeVisible() if on else im.MakeInvisible()


def open_box(path, c, size=(0.40, 0.34, 0.24), wall=0.012):
    """Open shipping carton on the packing table; parcels are lowered into it."""
    sx, sy, sz = size
    parts = [((0, 0, wall / 2), (sx, sy, wall)),
             ((sx / 2, 0, sz / 2), (wall, sy, sz)), ((-sx / 2, 0, sz / 2), (wall, sy, sz)),
             ((0, sy / 2, sz / 2), (sx, wall, sz)), ((0, -sy / 2, sz / 2), (sx, wall, sz)),
             ((sx / 2 + 0.09, 0, sz + 0.04), (0.18, sy, wall))]                  # one flap folded out
    xform(path, c)
    for k, (o, sc) in enumerate(parts):
        q = UsdGeom.Cube.Define(stage, f"{path}/w{k}")
        q.CreateSizeAttr(1.0)
        q.AddTranslateOp().Set(Gf.Vec3d(*o))
        if k == 5:
            q.AddRotateYOp().Set(-35.0)
        q.AddScaleOp().Set(Gf.Vec3f(*sc))
        bind(q.GetPrim(), M["card"])


# one carton per worker (on the shelf / in the hands); three parcel slots in every robot's tote
HAND = [carton(f"/World/parcels/w{k}") for k in range(NZ + 3)]

robots = []
for r in range(T["n_robots"]):
    x, tr, rot = reference(f"/World/robot{r}", A_ROBOT, (DOCK_X[r], DOCK_Y, 0.0), -90.0 + YAW_OFF)
    robots.append({"x": x, "t": tr, "r": rot, "items": [carton(f"/World/robot{r}/item{k}") for k in range(3)]})

# banners on the upper walls (inner faces from the probe of full_warehouse.usd)
_WX0, _WX1, _WY0, _WY1 = -26.33, 5.46, -23.4, 30.6
_BZ, _BH = 4.5, 2.0
for k, (c_, u_, w_) in enumerate((
        ((-20.0, _WY1 - 0.06), (1, 0, 0), 8.0), ((-10.4, _WY1 - 0.06), (1, 0, 0), 8.0), ((-0.8, _WY1 - 0.06), (1, 0, 0), 8.0),
        ((-20.0, _WY0 + 0.26), (-1, 0, 0), 8.0), ((-10.4, _WY0 + 0.26), (-1, 0, 0), 8.0), ((-0.8, _WY0 + 0.26), (-1, 0, 0), 8.0),
        ((_WX0 + 0.06, -13.0), (0, 1, 0), 8.0),
        ((_WX1 - 0.26, -8.0), (0, -1, 0), 8.0), ((_WX1 - 0.26, 15.0), (0, -1, 0), 8.0))):
    label_quad(f"/World/uwl_banner{k}", (c_[0], c_[1], _BZ), u_, (0, 0, 1), w_, w_ / 4, tex="uwl_banner")

# lights: keep the warehouse's own ceiling lights, add sky and a soft sun through the open roof
dome = UsdLux.DomeLight.Define(stage, "/World/sky")
dome.CreateIntensityAttr(float(os.environ.get("DOME", 400)))
dome.CreateColorAttr(Gf.Vec3f(0.86, 0.91, 1.0))
sun = UsdLux.DistantLight.Define(stage, "/World/sun")
sun.CreateIntensityAttr(float(os.environ.get("SUN", 1500)))
sun.CreateAngleAttr(2.0)
sun.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.9))
UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(40.0, 15.0, -35.0))

for _ in range(120):                          # stream referenced assets before measuring them
    app.update()

for i in range(3):
    fit(f"/World/pack/table{i}", 2.0)
    g = bbox(stage.GetPrimAtPath(f"/World/pack/table{i}/asset")).GetSize()
    if g[1] > g[0]:                                         # long side along x, facing the docks
        UsdGeom.Xformable(stage.GetPrimAtPath(f"/World/pack/table{i}")).GetOrderedXformOps()[1].Set(90.0)
for p in stage.GetPrimAtPath("/World/pal").GetChildren():
    fit(str(p.GetPath()), 1.2 if "b" not in p.GetName() else 0.5)
fit("/World/forklift", 3.2)

# packing stations: an incoming bin and an open shipping box on each table, the packer in front of it
for _ in range(10):
    app.update()
tb = bbox(stage.GetPrimAtPath("/World/pack/table0/asset"))
TABLE_TOP, TABLE_FRONT = float(tb.GetMax()[2]), float(tb.GetMin()[1]) - PACK_Y
print("table", tb.GetSize(), "top", TABLE_TOP, "front", TABLE_FRONT, flush=True)
STATIONS = []
ARMS_ = []
ITEM = (0.065, 0.12, 0.09)                     # packed item: across the jaw, along the jaw, height (m)


def add_arm(i, base, sup, box):
    """UR5e on a pedestal at the front of packing table i, facing the table (+y); its cycle takes an item from
    the incoming bin `sup` to the shipping box `box`."""
    root = f"/World/pack/arm{i}"
    xform(root, tuple(base), 0.0)
    ped = UsdGeom.Cube.Define(stage, root + "/pedestal")
    ped.CreateSizeAttr(1.0)
    ped.AddTranslateOp().Set(Gf.Vec3d(0, 0, -base[2] / 2))
    ped.AddScaleOp().Set(Gf.Vec3f(0.20, 0.20, float(base[2])))
    bind(ped.GetPrim(), M["pedestal"])
    X_, Y_, Z_ = np.eye(3)                            # UWL logo on all four pedestal faces
    for k, (n_, u_) in enumerate(((X_, Y_), (-X_, -Y_), (Y_, -X_), (-Y_, X_))):
        label_quad(f"{root}/uwl_ped{k}", n_ * 0.1015 + Z_ * (-base[2] * 0.45), u_, Z_, 0.18, 0.09)
    plate = UsdGeom.Cylinder.Define(stage, root + "/plate")
    plate.CreateRadiusAttr(0.11)
    plate.CreateHeightAttr(0.012)
    plate.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.006))
    bind(plate.GetPrim(), M["plate"])
    a = stage.DefinePrim(root + "/asset", "Xform")
    a.GetReferences().AddReference(A_ARM)
    vs = a.GetVariantSets()
    for k, v in (("Gripper", "Robotiq_2f_85"), ("Physics", "None"), ("Sensor", "None")):
        if vs.HasVariantSet(k):
            vs.GetVariantSet(k).SetVariantSelection(v)
    lift = (ITEM[2] / 2) - 0.09 + 0.02                # item centre relative to the parcel centre the packer used
    src = sup - base + np.array([0.0, 0.0, lift])
    dst = box - base + np.array([0.0, 0.0, -0.10 + 0.015 + ITEM[2] / 2])
    items = [carton(f"/World/pack/{k}{i}", ITEM) for k in ("item", "placed")]
    for it in items:                                   # white product boxes stand out from the brown shipping box
        bind(stage.GetPrimAtPath(str(it["prim"].GetPath()) + "/box"), M["product"])
    ARMS_.append({"root": root, "base": base, "cycle": armk.PickPlace(src, dst, ITEM),
                  "item": items[0], "placed": items[1]})


for i, x in enumerate(TABLE_X):
    fy = PACK_Y + TABLE_FRONT
    sup = np.array([x - 0.55, fy + 0.30, TABLE_TOP + 0.09])
    box = np.array([x + 0.20, fy + 0.30, TABLE_TOP + 0.10])
    reference(f"/World/pack/bin{i}", A_TOTE, (sup[0], sup[1], TABLE_TOP + 0.005), 0.0)
    open_box(f"/World/pack/ship{i}", (box[0], box[1], TABLE_TOP + 0.003))
    STATIONS.append((sup, box))
    if ARMS:
        add_arm(i, np.array([x - 0.175, fy - 0.13, TABLE_TOP]), sup, box)
        continue
    path, url = f"/World/pack/packer{i}", PEOPLE[(NZ + i) % len(PEOPLE)]
    CHAR_OPS.append(reference(path, url, (x - 0.15, fy - (0.18 if MOCAP else 0.36), 0.0), 0.0))
    CHARS.append(path)
    CHAR_URL.append(url)
for _ in range(60):
    app.update()
for i in range(3):
    fit(f"/World/pack/bin{i}", 0.42)
    bind(stage.GetPrimAtPath(f"/World/pack/bin{i}"), M["bin"])
for c in CHARS:
    fit(c, 1.76, axis="z")
rb = bbox(stage.GetPrimAtPath("/World/robot0/asset"))
print("robot bbox", rb.GetSize(), rb.GetMin(), rb.GetMax(), flush=True)
# the asset origin is at the wheel axles, not the floor: lift the robots so the wheels sit on the floor
ROBOT_Z = max(0.0, -float(rb.GetMin()[2])) if rb.GetSize()[0] > 0 else 0.0
ROBOT_TOP = float(rb.GetMax()[2]) if rb.GetSize()[0] > 0 else 0.35     # in the robot frame
for r, rbt in enumerate(robots):
    rbt["t"].Set(Gf.Vec3d(DOCK_X[r], DOCK_Y, ROBOT_Z))
print("robot lift", ROBOT_Z, flush=True)
# logo labels on both sides and both ends of every AMR base (robot frame)
_lb = cache.ComputeRelativeBound(stage.GetPrimAtPath("/World/robot0/asset"),
                                 stage.GetPrimAtPath("/World/robot0")).ComputeAlignedRange()
_mn, _mx = _lb.GetMin(), _lb.GetMax()
print("robot local bbox", _mn, _mx, flush=True)
if _lb.GetSize()[0] > 0:
    _z0, _z1 = float(_mn[2]), ROBOT_TOP
    _h = 0.62 * (_z1 - _z0)
    _zc = (_z0 + _z1) / 2 + 0.02
    _X, _Y, _Z = np.eye(3)
    for r in range(len(robots)):
        b = f"/World/robot{r}"
        for k, (n_, u_, d_, span) in enumerate((( _Y, -_X, float(_mx[1]), float(_mx[0] - _mn[0])),
                                                (-_Y, _X, -float(_mn[1]), float(_mx[0] - _mn[0])),
                                                ( _X, _Y, float(_mx[0]), float(_mx[1] - _mn[1])),
                                                (-_X, -_Y, -float(_mn[0]), float(_mx[1] - _mn[1])))):
            h_ = min(_h, 0.4 * span / 2 * 2 / 2)
            label_quad(f"{b}/uwl_base{k}", n_ * (d_ + 0.004) + _Z * _zc, u_, _Z, 2 * h_, h_)
PICKERS = []
TRAY = (0.62, 0.44, 0.017, 0.03)                    # length, width, floor thickness, lip height


def box_geom(path, centre, size, mat):
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    c.AddTranslateOp().Set(Gf.Vec3d(*map(float, centre)))
    c.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    bind(c.GetPrim(), mat)
    return c


def cyl_geom(path, centre, radius, height, mat):
    c = UsdGeom.Cylinder.Define(stage, path)
    c.CreateRadiusAttr(float(radius))
    c.CreateHeightAttr(float(height))
    c.CreateAxisAttr("Z")
    c.AddTranslateOp().Set(Gf.Vec3d(*map(float, centre)))
    bind(c.GetPrim(), mat)
    return c


def tray(path, pos):
    """Flat tray with a low lip on the robot's deck (takes the order-state colour like the totes did)."""
    L, Wd, t, lip = TRAY
    xform(path, pos)
    box_geom(path + "/floor", (0, 0, t / 2), (L, Wd, t), M["idle"])
    for k, (c, sz) in enumerate((((L / 2, 0, lip / 2), (0.012, Wd, lip)), ((-L / 2, 0, lip / 2), (0.012, Wd, lip)),
                                 ((0, Wd / 2, lip / 2), (L, 0.012, lip)), ((0, -Wd / 2, lip / 2), (L, 0.012, lip)))):
        box_geom(f"{path}/lip{k}", c, sz, M["idle"])


def add_pickbot(r):
    """Mast, lifting and turning torso with a sensor head, and two UR5e arms on robot r (picker.py)."""
    root = f"/World/robot{r}/pick"
    xform(root)
    mh = pickm.MAST_TOP - ROBOT_TOP
    # round steel column: the torso slews about it on two bearing collars (below), which a square bar could not carry
    cyl_geom(root + "/mast", (pickm.MAST_X, 0, ROBOT_TOP + mh / 2), 0.045, mh, M["mast"])
    box_geom(root + "/foot", (pickm.MAST_X, 0, ROBOT_TOP + 0.02), (0.26, 0.26, 0.04), M["mast"])
    tx = UsdGeom.Xform.Define(stage, root + "/torso")
    t_op, r_op = tx.AddTranslateOp(), tx.AddRotateZOp()
    box_geom(root + "/torso/body", (0, 0, -0.08), (0.20, 0.30, 0.32), M["torso"])
    box_geom(root + "/torso/band", (0.101, 0, -0.02), (0.004, 0.24, 0.035), M["eye"])
    box_geom(root + "/torso/head", (0.015, 0, 0.13), (0.17, 0.20, 0.08), M["head"])
    box_geom(root + "/torso/eyes", (0.1015, 0, 0.135), (0.004, 0.15, 0.022), M["eye"])
    # slewing-bearing collars around the column, fixed to the torso (they turn with it) below the body and on the head
    # (the lower one sits just inside the body's base so it never meets the mast foot when the torso is lowest)
    for k, zc, hh in (("lo", -0.235, 0.012), ("hi", 0.20, 0.06)):
        cyl_geom(root + f"/torso/collar_{k}", (0, 0, zc), 0.078, hh, M["plate"])
        cyl_geom(root + f"/torso/collar_{k}_ring", (0, 0, zc), 0.082, min(hh, 0.012), M["mast"])
    X_, Y_, Z_ = np.eye(3)                            # UWL logo on the chest (below the light band) and back
    label_quad(root + "/torso/uwl_front", (0.1015, 0, -0.15), Y_, Z_, 0.18, 0.09)
    label_quad(root + "/torso/uwl_back", (-0.1015, 0, -0.10), -Y_, Z_, 0.26, 0.13)
    for side in (+1, -1):                            # shoulder blocks carrying the arm bases
        box_geom(root + f"/torso/shoulder{'L' if side > 0 else 'R'}", (0, side * 0.175, -0.035),
                 (0.13, 0.07, 0.13), M["torso"])
    arms = {}
    for side, nm in ((+1, "L"), (-1, "R")):
        ap_ = root + f"/torso/arm{nm}"
        ax_ = UsdGeom.Xform.Define(stage, ap_)
        ax_.AddTransformOp().Set(Gf.Matrix4d(*pickm.MOUNT[side].T.flatten().tolist()))
        a = stage.DefinePrim(ap_ + "/asset", "Xform")
        a.GetReferences().AddReference(A_ARM)
        vs = a.GetVariantSets()
        for k, v in (("Gripper", "Robotiq_2f_85"), ("Physics", "None"), ("Sensor", "None")):
            if vs.HasVariantSet(k):
                vs.GetVariantSet(k).SetVariantSelection(v)
        arms[side] = {"root": ap_}
    PICKERS.append({"t": t_op, "r": r_op, "arms": arms})
for r, rbt in enumerate(robots):
    path = f"/World/robot{r}/tote"
    if PICKBOTS:                                     # low tray: the arms set parcels down on it
        tray(path, (0.0, 0.0, ROBOT_TOP + 0.005))
        add_pickbot(r)
    else:
        reference(path, A_TOTE, (0.0, 0.0, ROBOT_TOP + 0.01), 90.0 - YAW_OFF)
        fit(path, 0.6)
    tote_geo = stage.GetPrimAtPath(path)
    bind(tote_geo, M["idle"])
    rbt["tote"] = tote_geo
tg = bbox(robots[0]["tote"])
print("tote bbox", tg.GetMin(), tg.GetMax(), flush=True)
ITEM_Z = ROBOT_TOP + (0.027 if PICKBOTS else 0.045) + CART[2] / 2
SLOTS = [(-0.09, 0.0, 0.0), (0.09, 0.0, 0.0), (0.0, 0.0, CART[2])]
for rbt in robots:
    for k, it in enumerate(rbt["items"]):
        it["t"].Set(Gf.Vec3d(SLOTS[k][0], SLOTS[k][1], ITEM_Z + SLOTS[k][2]))
        it["r"].Set(0.0)
        show(it["prim"], False)


def robot_point(pos, heading, off):
    """A point given in a robot's local frame (as its tote slots are), in world coordinates."""
    a = heading + math.radians(YAW_OFF)
    c, s_ = math.cos(a), math.sin(a)
    return np.array([pos[0] + c * off[0] - s_ * off[1], pos[1] + s_ * off[0] + c * off[1], off[2] + ROBOT_Z])


# ------------------------------------------------------------------ character animation
# NVIDIA's clips target the biped rig; the characters use a Reallusion rig, so retarget them (retarget.py).
# There is no pick or place clip, so work motions are posed procedurally on the idle clip (pose.py).
import sys                                             # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from retarget import Retargeter                        # noqa: E402
from pose import Poser, smooth as sm                   # noqa: E402

BIPED = f"{ROOT}/Isaac/People/Characters/Biped_Setup.usd"


def sole_points(char_prim, skel, r, ps, band=0.015, keep=400):
    """Shoe-sole vertices of a character: the lowest skinned vertices in the bind pose, each expressed in the
    frame of the joint that carries it most, so the soles can be followed through any pose."""
    from retarget import mat_rot
    bind = [mat_rot(m) for m in UsdSkel.Skeleton(skel).GetBindTransformsAttr().Get()]
    names = list(UsdSkel.Skeleton(skel).GetJointsAttr().Get())
    out_j, out_p = [], []
    for prim in Usd.PrimRange(char_prim):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        b = UsdSkel.BindingAPI(prim)
        ji, jw = b.GetJointIndicesPrimvar(), b.GetJointWeightsPrimvar()
        if not ji or not ji.HasValue() or not jw or not jw.HasValue():
            continue
        pts = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float)
        if not len(pts):
            continue
        k = ji.GetElementSize()
        idx = np.array(ji.Get(), int)
        wts = np.array(jw.Get(), float)
        if len(idx) != len(pts) * k:                   # constant interpolation: one influence set for the mesh
            idx = np.tile(idx[:k], len(pts))
            wts = np.tile(wts[:k], len(pts))
        idx, wts = idx.reshape(-1, k), wts.reshape(-1, k)
        mj = b.GetJointsAttr().Get() if b.GetJointsAttr() and b.GetJointsAttr().HasValue() else None
        remap = np.array([names.index(n) for n in mj]) if mj else np.arange(len(names))
        gb = b.GetGeomBindTransformAttr().Get() if b.GetGeomBindTransformAttr().HasValue() else Gf.Matrix4d(1)
        g = np.array([[gb[i][j] for j in range(4)] for i in range(4)])
        ps_ = pts @ g[:3, :3] + g[3, :3]                # bind (skeleton) space
        out_p.append(ps_)
        out_j.append(remap[idx[np.arange(len(pts)), wts.argmax(1)]])
    if not out_p:
        print("  no skinned meshes found for sole points", flush=True)
        return [], []
    P = np.concatenate(out_p)
    J = np.concatenate(out_j)
    h = P @ ps.up_s
    sel = np.where(h <= h.min() + band * ps.unit)[0]
    if len(sel) > keep:
        sel = sel[np.linspace(0, len(sel) - 1, keep).astype(int)]
    loc = [bind[J[i]][0].T @ (P[i] - bind[J[i]][1]) for i in sel]
    jn = sorted({ps.rt.tj[J[i]] for i in sel})
    print("  sole points", len(sel), "on joints", jn, flush=True)
    return [int(J[i]) for i in sel], loc

RT, CLIPS, WORKERS = {}, {}, []
xcache = UsdGeom.XformCache()
for i, c in enumerate(CHARS):
    skel = next(p for p in Usd.PrimRange(stage.GetPrimAtPath(c)) if p.IsA(UsdSkel.Skeleton))
    url = CHAR_URL[i]
    if url not in RT:
        RT[url] = Retargeter(BIPED, skel)
        for k, (clip_url, max_s) in ANIM.items():
            CLIPS[(url, k)] = RT[url].clip_mats(clip_url, FPS, max_s)
        print("retargeted", url.rsplit("/", 1)[-1], len(RT[url].tmap), "joints", flush=True)
    r = RT[url]
    a = UsdSkel.Animation.Define(stage, f"/World/anim/a{i}")
    a.GetJointsAttr().Set(r.tjoints)
    a.GetTranslationsAttr().Set(r.t_trans)
    a.GetScalesAttr().Set(r.t_scale)
    UsdSkel.BindingAPI.Apply(skel).CreateAnimationSourceRel().SetTargets([a.GetPath()])
    _, t_op, r_op = CHAR_OPS[i]
    xcache.Clear()
    skel_to_root = xcache.GetLocalToWorldTransform(skel) * xcache.GetLocalToWorldTransform(
        stage.GetPrimAtPath(c)).GetInverse()
    ps = Poser(r, skel_to_root)
    sj, sp = sole_points(stage.GetPrimAtPath(c), skel, r, ps)
    if len(sj):
        ps.set_sole(sj, sp, float(t_op.Get()[2]))
    root = t_op.Get()
    WORKERS.append({"a": a, "url": url, "poser": ps, "t": t_op, "r": r_op, "xy": np.array([root[0], root[1]]),
                    "z0": float(root[2]), "fwd": math.atan2(ps.fwd_r[1], ps.fwd_r[0]), "phase": int(FPS * 1.37 * i),
                    "carton": HAND[i + (NZ if PICKBOTS else 0)]})
    print("worker", c, "body forward in root frame", np.round(ps.fwd_r, 3), "arm", round(ps.arm_len, 3),
          "rest foot h", round(ps.foot_h0, 3), flush=True)
    ps.pose(CLIPS[(url, "idle")][0])
    print("  idle clip foot correction dz", round(ps.last_dz, 3), "sole points", len(sj), flush=True)
    ps.pose(ps.L0)
    print("  rest pose dz", round(ps.last_dz, 3), " squat 40deg dz",
          round((ps.pose(CLIPS[(url, "idle")][0], 0.3, None, squat=math.radians(40)), ps.last_dz)[1], 3), flush=True)

if MOCAP:
    import work as wkm                                 # noqa: E402
    from mocap import MocapClip, mirror_data           # noqa: E402
    MC = {}
    for W_ in WORKERS:
        url, ps = W_["url"], W_["poser"]
        if url not in MC:
            r = RT[url]
            loc_r = np.stack([a for a, _ in r.t_local_rest])
            MC[url] = {}
            for key, name, strip, mirror in (("turn", "box_turn_b", True, False),
                                             ("turn_m", "box_turn_b", True, True),
                                             ("put_down", "putting_down", False, False),
                                             ("pick_up", "picking_up", False, False)):
                d = dict(np.load(os.path.join(args.mocap, f"clip_{name}.npz")))
                if mirror:
                    d = mirror_data(d)
                m = MocapClip(d, r.tj, r.tpar, r.t_rest, r.t_bind_t, loc_r, ps.up_s, ps.leg_len)
                m.set_forward(ps.fwd_s)
                MC[url][key] = wkm.Clip(m, ps, strip_yaw=strip)
            print("mocap clips for", url.rsplit("/", 1)[-1], flush=True)
        W_["wk"] = wkm.Worker(ps, MC[url], CLIPS[(url, "idle")])
        print("  put-down frames", W_["wk"].put_k0, W_["wk"].put_rel, W_["wk"].put_k1, flush=True)

# a work cycle: turn to the pick point A, reach, grip, lift, turn to the place point B, lower, release, step back
PHASES = [("turnA", 0.00, 0.15), ("reach", 0.15, 0.29), ("grip", 0.29, 0.34), ("lift", 0.34, 0.44),
          ("turnB", 0.44, 0.60), ("lower", 0.60, 0.73), ("release", 0.73, 0.78), ("ret", 0.78, 0.89),
          ("rest", 0.89, 1.0)]
CARRY = np.array([0.30, 0.0, 1.02])                # parcel held in front of the chest (body frame)


def wrists(c):
    """Wrist targets that hold a parcel centred at body-frame point c."""
    hw = CART[1] / 2 + 0.035
    return {"L": (c[0] - 0.05, c[1] + hw, c[2]), "R": (c[0] - 0.05, c[1] - hw, c[2])}


def to_body(W, p, psi):
    d = np.asarray(p[:2]) - W["xy"]
    return np.array([d[0] * math.cos(psi) + d[1] * math.sin(psi),
                     -d[0] * math.sin(psi) + d[1] * math.cos(psi), p[2] - W["z0"]])


def to_world(W, b, psi):
    return np.array([W["xy"][0] + b[0] * math.cos(psi) - b[1] * math.sin(psi),
                     W["xy"][1] + b[0] * math.sin(psi) + b[1] * math.cos(psi), b[2] + W["z0"]])


def heading_to(W, p):
    d = np.asarray(p[:2]) - W["xy"]
    return math.atan2(d[1], d[0])


def work(W, u, A, B, turn_sign=0):
    """Pose for fraction u of a work cycle moving a parcel from A to B (world points).
    Returns facing, posture, hand target, leg blend, where the parcel is and whether it has been placed."""
    psiB = heading_to(W, B)
    dA = heading_to(W, A) - psiB
    dA = (dA + math.pi) % (2 * math.pi) - math.pi
    if turn_sign and dA * turn_sign < 0:
        dA += 2 * math.pi * turn_sign
    psiA = psiB + dA
    bA, bB = to_body(W, A, psiA), to_body(W, B, psiB)
    pA, pB = W["poser"].solve(wrists(bA)), W["poser"].solve(wrists(bB))
    name, k = "rest", 0.0
    for n, a0, a1 in PHASES:
        if a0 <= u < a1:
            name, k = n, (u - a0) / (a1 - a0)
            break
    s = sm(k)
    z = (0.0, 0.0)

    def lerp2(p, q, f_):
        return (p[0] + (q[0] - p[0]) * f_, p[1] + (q[1] - p[1]) * f_)

    leg = 1.0 if abs(dA) > 1.0 else 0.5
    out = {"psi": psiB, "post": z, "tgt": None, "w": 0.0, "legs": 0.0, "parcel": "A", "placed": False}
    if name == "turnA":
        out.update(psi=psiB + dA * s, legs=math.sin(math.pi * k) * leg)
    elif name == "reach":
        out.update(psi=psiA, post=lerp2(z, pA, s), tgt=bA, w=s)
    elif name == "grip":
        out.update(psi=psiA, post=pA, tgt=bA, w=1.0, parcel="A" if k < 0.5 else "hands")
    elif name == "lift":
        out.update(psi=psiA, post=lerp2(pA, z, s), tgt=bA + (CARRY - bA) * s, w=1.0, parcel="hands")
    elif name == "turnB":
        out.update(psi=psiA - dA * s, tgt=CARRY, w=1.0, parcel="hands", legs=math.sin(math.pi * k) * leg)
    elif name == "lower":
        out.update(post=lerp2(z, pB, s), tgt=CARRY + (bB - CARRY) * s, w=1.0, parcel="hands")
    elif name == "release":
        out.update(post=pB, tgt=bB, w=1.0, parcel="hands" if k < 0.5 else None, placed=k >= 0.5)
    elif name == "ret":
        out.update(post=lerp2(pB, z, s), tgt=bB, w=1.0 - s, parcel=None, placed=True)
    else:
        out.update(parcel=None, placed=True)
    return out


def drive(W, sec, m=None, idle_psi=0.0):
    """Apply a work pose (or idle, when m is None) to a worker's skeleton, root and parcel."""
    frames = CLIPS[(W["url"], "idle")]
    base = frames[(int(sec * FPS) + W["phase"]) % len(frames)]
    walk = CLIPS[(W["url"], "walk")]
    ps = W["poser"]
    if m is None:
        L, Tr = ps.pose(base)
        psi = idle_psi
    else:
        psi = m["psi"]
        hands = None
        if m["tgt"] is not None:
            hands = {sd: (np.array(p), m["w"]) for sd, p in wrists(m["tgt"]).items()}
        L, Tr = ps.pose(base, m["post"][0], hands, walk[int(sec * FPS * 1.3) % len(walk)], m["legs"],
                        squat=m["post"][1])
    W["a"].GetRotationsAttr().Set(Poser.quats(L))
    W["a"].GetTranslationsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*map(float, t)) for t in Tr]))
    W["r"].Set(math.degrees(psi - W["fwd"]))
    W["t"].Set(Gf.Vec3d(float(W["xy"][0]), float(W["xy"][1]), W["z0"] + ps.last_dz))   # feet on the floor
    pc = W["carton"]
    where = None if m is None else m["parcel"]
    p, yaw = None, psi
    if where == "A":
        p, yaw = m["A"], m.get("A_yaw", psi)
    elif where == "hands":
        p = to_world(W, ps.hand_mid(L, Tr), psi)
    show(pc["prim"], p is not None)
    if p is not None:
        pc["t"].Set(Gf.Vec3d(*map(float, p)))
        pc["r"].Set(math.degrees(yaw))


def pick_cycles(o, rate):
    """Shelf-to-tote cycles shown for an order's pick at this time-lapse rate (0: too fast to show)."""
    end = o["pick_end"] if o["pick_end"] is not None else SHIFT          # still being picked at the end of the shift
    pv = (end - o["pick_start"]) * 60.0 / rate
    if PICKBOTS or MOCAP:
        cyc = PICKBOT_T if PICKBOTS else wkm.PICK_CYCLE
        return 0 if pv < 0.72 * cyc else max(1, int(pv / cyc))
    if pv < 2.4:
        return 0
    return max(1, int(pv / 4.2))


PICKBOT_T = 6.0                                    # seconds of video per shelf-to-tray pick (nominal)


def shelf_point(z, k):
    if PICKBOTS:
        return stack_point(z, 0)                   # real picks come from the stack (stack_point)
    else:
        dy = ((-0.10, 0.05, -0.02, 0.12) if MOCAP else (-0.32, 0.18, 0.38, -0.08))[k % 4]
    return np.array([ZONE_AISLE[z] + RACK_FACE + 0.03, ZONE_PICK_Y[z] + dy, SHELF_Z + CART[2] / 2 + 0.005])


# stocked shelves that run down for real. Every zone's pick shelf holds a stack of STACK_N cartons at
# the pick spot plus two untouched 3-high stacks either side. Each pick shown in the video lifts the TOP carton
# off the stack; the stack is one carton lower from then on and nothing ever moves in to replace it. Spacing and
# depth come from a clearance check of the arm links (UR5e links as 5 cm tubes) against every other carton over
# a whole pick: neighbours 0.70 m away and the stack 0.08 m deeper on the shelf leave >= 2 cm everywhere.
STACK_N, STACK_DEEP, NB_D, NB_N = 4, 0.0, 0.70, 3
STOCK_Z = 0.025                                   # cartons stand on the front beam (its top is 2.5 cm above the deck)


def stack_point(z, level, dy=0.0):
    return np.array([ZONE_AISLE[z] + RACK_FACE + 0.03 + STACK_DEEP, ZONE_PICK_Y[z] + dy,
                     SHELF_Z + STOCK_Z + CART[2] / 2 + 0.005 + level * CART[2]])


def _ev_key(o, idx):
    return (o["robot"], round(o["pick_start"], 4), idx)


# every pick the video shows, per zone, in the order the parcels leave the shelf (sim time of the lift)
_EV = [dict() for _ in range(NZ)]
if PICKBOTS:
    for _si, _t, _u in PLAN:
        _st = state_at(_t)
        _rate = (SHOTS[_si][3] - SHOTS[_si][2]) * 60.0 / SHOTS[_si][1]
        for _z in range(NZ):
            _o = _st["picking"][_z]
            if _o is None:
                continue
            _n = pick_cycles(_o, _rate)
            if _n == 0:
                continue
            _end = _o["pick_end"] if _o["pick_end"] is not None else SHIFT
            _fr = (_t - _o["pick_start"]) / max(_end - _o["pick_start"], 1e-9)
            _i = int(min(max(_fr, 0.0) * _n, _n - 1e-6))
            _EV[_z].setdefault(_ev_key(_o, _i), _o["pick_start"] + (_i + 0.35) / _n * (_end - _o["pick_start"]))
EV_ORDER = [sorted(E, key=E.get) for E in _EV]
EV_LIFT = _EV
print("shown picks per zone:", [len(e) for e in EV_ORDER], flush=True)
assert all(len(e) <= STACK_N for e in EV_ORDER), "more shown picks than cartons in a stack"

STOCK = []
for _z in range(NZ):
    _stk = []
    for _l in range(STACK_N):
        _c = carton(f"/World/stock/z{_z}_stack{_l}")
        _c["t"].Set(Gf.Vec3d(*map(float, stack_point(_z, _l))))
        _stk.append(_c)
    for _s in (-1, 1):
        for _l in range(NB_N):
            _c = carton(f"/World/stock/z{_z}_nb{'p' if _s > 0 else 'm'}{_l}")
            _c["t"].Set(Gf.Vec3d(*map(float, stack_point(_z, _l, _s * NB_D))))
    STOCK.append(_stk)


def stack_show(z, t, cur=None, cur_on_shelf=False):
    """Show zone z's stack at sim time t: cartons whose pick has lifted them are gone for good. cur: the event
    being animated now (its carton stays on the stack until the arms actually lift it)."""
    for j, k in enumerate(EV_ORDER[z]):
        lvl = STACK_N - 1 - j
        if k == cur:
            on = cur_on_shelf
        else:
            on = EV_LIFT[z][k] > t
        show(STOCK[z][lvl]["prim"], on)


# clear the scene's loose props (pallets, boxes, bottles) out of each pick bay's reach so neither the arms nor the
# stock pass through them: on the pick shelf from the rack face to 0.75 m deep and 1.1 m up, and the lower-level
# loads that stick out past the rack face into the elbows' sweep. The rack structure (frames, shelves, signs)
# stays. Region and lane come from a clearance check of the whole picker against the probed rack meshes.
_OURS = ("/World/stock", "/World/parcels", "/World/robot", "/World/uwl_banner", "/World/Looks", "/World/sky",
         "/World/pack", "/World/pal", "/World/picker", "/World/anim", "/World/cam", "/World/sun",
         "/World/forklift", "/World/lanes")
_STRUCT = ("RackFrame", "RackShelf", "SignCVer", "Pillar", "Wall", "Floor", "Ceiling", "Beam", "Lamp")
_hid, _names = 0, []
_it = iter(Usd.PrimRange(stage.GetPseudoRoot()))
for _p in _it:
    _ps = str(_p.GetPath())
    if _ps.startswith(_OURS):
        _it.PruneChildren()
        continue
    if not (_p.HasAuthoredReferences() or _p.HasAuthoredPayloads() or _p.IsInstance() or _p.IsA(UsdGeom.Gprim)):
        continue
    _it.PruneChildren()
    if any(k in _ps for k in _STRUCT):
        continue
    _r = cache.ComputeWorldBound(_p).ComputeAlignedRange()
    if _r.IsEmpty():
        continue
    _lo, _hi = _r.GetMin(), _r.GetMax()
    if max(_hi[i] - _lo[i] for i in range(3)) > 2.0:
        continue
    _cx, _cy = (_lo[0] + _hi[0]) / 2, (_lo[1] + _hi[1]) / 2
    for _z in range(NZ):
        _rf = ZONE_AISLE[_z] + RACK_FACE
        if abs(_cy - ZONE_PICK_Y[_z]) >= 1.25:
            continue
        _up = _rf - 0.10 < _cx < _rf + 0.75 and SHELF_Z - 0.06 < _lo[2] < SHELF_Z + 1.10
        _low = _lo[0] < _rf + 0.10 and 0.45 < _hi[2] < SHELF_Z and _hi[0] > _rf - 0.6
        if _up or _low:
            UsdGeom.Imageable(_p).MakeInvisible()
            _hid += 1
            _names.append(_ps)
            break
print("pick-bay props cleared:", _hid, _names[:60], flush=True)

# the floor along every route the robots actually drive (every frame of every shot, after the traffic
# guard, plus the docks) is cleared of loose props, so no robot or folded arm passes through a pallet, cone or box.
# Anything too big to be a loose prop that still lies in the way is reported.
_OCC = set()
if PICKBOTS:
    def _occ_add(p, h):
        for q in _shape(p, h):
            _OCC.add((int(math.floor(q[0] / 0.1)), int(math.floor(q[1] / 0.1))))
    for _t, _g in GUARD.items():
        _st = _state_raw(_t)
        for _r in range(T["n_robots"]):
            if _r in _g:
                _occ_add(_g[_r][0], _g[_r][1])
            elif _r in _st["robots"]:
                _occ_add(_st["robots"][_r][0], _st["robots"][_r][1])
            else:
                _occ_add((DOCK_X[_r], DOCK_Y), -math.pi / 2)
_hid2, _names2, _big = 0, [], []
_it = iter(Usd.PrimRange(stage.GetPseudoRoot()))
for _p in (_it if _OCC else []):
    _ps = str(_p.GetPath())
    if _ps.startswith(_OURS):
        _it.PruneChildren()
        continue
    if not (_p.HasAuthoredReferences() or _p.HasAuthoredPayloads() or _p.IsInstance() or _p.IsA(UsdGeom.Gprim)):
        continue
    _it.PruneChildren()
    if any(k in _ps for k in ("Wall", "Floor", "Ceiling", "Lamp")):
        continue
    _r = cache.ComputeWorldBound(_p).ComputeAlignedRange()
    if _r.IsEmpty():
        continue
    _lo, _hi = _r.GetMin(), _r.GetMax()
    if _hi[2] < 0.03 or _lo[2] > 2.1:
        continue
    _hit = any((i, j) in _OCC for i in range(int(math.floor((_lo[0] - 0.15) / 0.1)), int(math.floor((_hi[0] + 0.15) / 0.1)) + 1)
               for j in range(int(math.floor((_lo[1] - 0.15) / 0.1)), int(math.floor((_hi[1] + 0.15) / 0.1)) + 1))
    if not _hit:
        continue
    if max(_hi[i] - _lo[i] for i in range(3)) > 2.0 or any(k in _ps for k in _STRUCT):
        _big.append(_ps)
        continue
    if UsdGeom.Imageable(_p).ComputeVisibility() == UsdGeom.Tokens.invisible:
        continue
    UsdGeom.Imageable(_p).MakeInvisible()
    _hid2 += 1
    _names2.append(_ps)
print("route props cleared:", _hid2, _names2[:80], flush=True)
print("ROUTE CHECK large objects in a robot route:", _big[:40], flush=True)


PACK_T = 4.6                                       # seconds per packing cycle
SHOT_START = {}
for _f, _p in enumerate(PLAN):
    SHOT_START.setdefault(_p[0], _f)


def animate_workers(f, st, rate):
    """Pose pickers and packers for frame f; returns the number of parcels in each robot's tote."""
    if MOCAP:
        return animate_workers_mocap(f, st, rate)
    sec = f / FPS
    items = {}
    for r, (pos, heading, phase, rush, z, o) in st["robots"].items():
        if phase == "back":
            items[r] = min(max(pick_cycles(o, rate), 1), 3)
    for z in range(0 if PICKBOTS else NZ):
        W = WORKERS[z]
        o = st["picking"][z]
        psi_idle = math.pi                                  # facing the aisle and the robot stop
        if o is None:
            drive(W, sec, None, psi_idle)
            continue
        pos, heading = st["robots"][o["robot"]][:2]
        n = pick_cycles(o, rate)
        end = o["pick_end"] if o["pick_end"] is not None else SHIFT
        frac = (PLAN[f][1] - o["pick_start"]) / max(end - o["pick_start"], 1e-9)
        if n == 0:
            items[o["robot"]] = 1 if frac > 0.5 else 0
            drive(W, sec, None, psi_idle)
            continue
        c = min(max(frac, 0.0) * n, n - 1e-6)
        idx, u = int(c), c - int(c)
        slot = SLOTS[min(idx, 2)]
        A = shelf_point(z, idx)
        B = robot_point(pos, heading, (slot[0], slot[1], ITEM_Z + slot[2] + 0.01))
        m = work(W, u, A, B, turn_sign=-1)                 # turn through the up-aisle side
        m["A"], m["A_yaw"] = A, 0.0
        items[o["robot"]] = min(idx + (1 if m["placed"] else 0), 3)
        drive(W, sec, m, psi_idle)
    if PICKBOTS:
        animate_pickbots(f, st, rate, items)
    if ARMS:
        animate_arms(f, sec, rate)
        return items
    for i, (sup, box) in enumerate(STATIONS):
        W = WORKERS[PK0 + i]
        cyc = (sec + 1.3 * i) / PACK_T
        u = cyc - int(cyc)
        f0 = max(f - int(u * PACK_T * FPS), SHOT_START[PLAN[f][0]])
        if rate < 30 and state_at(PLAN[f0][1])["packing"] > i:
            m = work(W, u, sup, box)
            m["A"], m["A_yaw"] = sup, 0.0
            drive(W, sec, m)
        else:
            drive(W, sec, None, heading_to(W, box))
    return items


def animate_arms(f, sec, rate):
    """Pose the packing arms for frame f: a bin-to-box cycle while their station has totes to pack, parked at
    the cycle's home pose (gripper open) otherwise. The shipping box keeps the last item packed."""
    for i, A in enumerate(ARMS_):
        cyc = A["cycle"]
        D = cyc.T
        c = (sec + 1.3 * i) / D
        u = c - int(c)
        f0 = max(f - int(u * D * FPS), SHOT_START[PLAN[f][0]])
        active = rate < 30 and state_at(PLAN[f0][1])["packing"] > i
        q, a, state = cyc.at(u * D) if active else cyc.at(0.0)
        pose_arm(A, q, a)
        it, pl = A["item"], A["placed"]
        show(pl["prim"], active)
        show(it["prim"], active and state != "dst")
        if active:
            b = A["base"]
            pl["t"].Set(Gf.Vec3d(*map(float, cyc.dst + b)))
            pl["r"].Set(0.0)
            if state == "src":
                it["t"].Set(Gf.Vec3d(*map(float, cyc.src + b)))
                it["r"].Set(0.0)
            elif state == "held":
                T = cyc.held_pose(q)
                it["t"].Set(Gf.Vec3d(*map(float, T[:3, 3] + b)))
                it["r"].Set(math.degrees(math.atan2(T[1, 1], T[0, 1])))


PICKS = {}                                         # (zone, shelf spot, tray slot) -> picker.Pick


def to_robot(pos, heading, p):
    a = heading + math.radians(YAW_OFF)
    c, s_ = math.cos(a), math.sin(a)
    d = np.asarray(p, float) - np.array([pos[0], pos[1], ROBOT_Z])
    return np.array([c * d[0] + s_ * d[1], -s_ * d[0] + c * d[1], d[2]])


def robot_tf(pos, heading):
    T = armk.rz(heading + math.radians(YAW_OFF))
    T[:3, 3] = [pos[0], pos[1], ROBOT_Z]
    return T


def pose_pickbot(r, d):
    K = PICKERS[r]
    K["t"].Set(Gf.Vec3d(pickm.MAST_X, 0.0, float(d["h"])))
    K["r"].Set(math.degrees(d["psi"]))
    for side, A in K["arms"].items():
        pose_arm(A, d["q"][side], pickm.CLOSED)


def animate_pickbots(f, st, rate, items):
    """Every robot's picking module: the robot being picked at each zone runs shelf-to-tray picks, the others
    travel in the park pose. Fills items (robot -> parcels on its tray). Each shown pick lifts the top carton
    of the zone's stack (see STOCK); the hand carton stands in for it only while it is in the arms."""
    busy = {}
    t_now = PLAN[f][1]
    for z in range(NZ):
        o = st["picking"][z]
        pc = HAND[z]
        show(pc["prim"], False)
        if o is None:
            stack_show(z, t_now)
            continue
        r = o["robot"]
        pos, heading = st["robots"][r][:2]
        n = pick_cycles(o, rate)
        end = o["pick_end"] if o["pick_end"] is not None else SHIFT
        frac = (t_now - o["pick_start"]) / max(end - o["pick_start"], 1e-9)
        if n == 0:
            items[r] = 1 if frac > 0.5 else 0
            stack_show(z, t_now)
            continue
        c = min(max(frac, 0.0) * n, n - 1e-6)
        idx = int(c)
        slot = SLOTS[min(idx, 2)]
        ek = _ev_key(o, idx)
        j = EV_ORDER[z].index(ek) if ek in EV_ORDER[z] else 0
        lvl = STACK_N - 1 - j
        key = (z, lvl, min(idx, 2))
        if key not in PICKS:
            A = stack_point(z, lvl)
            PICKS[key] = pickm.Pick(to_robot(pos, heading, A), (slot[0], slot[1], ITEM_Z + slot[2] + 0.004))
        pk = PICKS[key]
        d = pk.at(c - idx)
        busy[r] = d
        items[r] = min(idx + (1 if d["parcel"] == "placed" else 0), 3)
        stack_show(z, t_now, cur=ek, cur_on_shelf=d["parcel"] == "shelf")
        if d["parcel"] == "held":
            T = robot_tf(pos, heading) @ pickm.torso_pose(d["psi"], d["h"])
            p = (T @ np.append(d["c"], 1.0))[:3]
            pc["t"].Set(Gf.Vec3d(*map(float, p)))
            pc["r"].Set(math.degrees(heading) + YAW_OFF + math.degrees(d["psi"]))
            show(pc["prim"], True)
    park = pickm.park()
    for r in range(len(PICKERS)):
        pose_pickbot(r, busy.get(r, park))


def _set_pose(prim, T):
    """Write a 4x4 pose into a prim's translate/orient ops, keeping the attribute precision it was authored with."""
    t, o = prim.GetAttribute("xformOp:translate"), prim.GetAttribute("xformOp:orient")
    p, q = T[:3, 3], armk.mquat(T[:3, :3])
    if "3f" in str(t.GetTypeName()):
        t.Set(Gf.Vec3f(*map(float, p)))
    else:
        t.Set(Gf.Vec3d(*map(float, p)))
    if "quatf" in str(o.GetTypeName()):
        o.Set(Gf.Quatf(float(q[0]), Gf.Vec3f(*map(float, q[1:]))))
    else:
        o.Set(Gf.Quatd(float(q[0]), Gf.Vec3d(*map(float, q[1:]))))


def pose_arm(A, q, a):
    if "prims" not in A:
        r = A["root"] + "/asset"
        A["prims"] = {k: stage.GetPrimAtPath(f"{r}/{k}") for k in armk.LINKS + ["Gripper"]}
        A["fprims"] = {k: stage.GetPrimAtPath(f"{r}/Gripper/Robotiq_2F_85/{k}") for k in armk.fingers(0.0)}
        miss = [k for k, p in list(A["prims"].items()) + list(A["fprims"].items())
                if not p.IsValid() or not p.GetAttribute("xformOp:orient").IsValid()]
        print("arm", A["root"], "missing prims:", miss or "none", flush=True)
        A["prims"] = {k: p for k, p in A["prims"].items() if k not in miss}
        A["fprims"] = {k: p for k, p in A["fprims"].items() if k not in miss}
    F = armk.fk(q)
    for k, p in A["prims"].items():
        _set_pose(p, F["gripper" if k == "Gripper" else k])
    for k, T in armk.fingers(a).items():
        if k in A["fprims"]:
            _set_pose(A["fprims"][k], T)


# ------------------------------------------------------------------ motion-capture workers
ROOTS = {}                                         # (worker, cycle length, variant) -> root travel per frame
EASE_IN = 0.45                                     # seconds to blend from the idle clip into work and back


def world_xy(W, b, psi, root):
    return np.array([root[0] + b[0] * math.cos(psi) - b[1] * math.sin(psi),
                     root[1] + b[0] * math.sin(psi) + b[1] * math.cos(psi), b[2] + W["z0"]])


def body_of(W, p, psi, root):
    d = np.asarray(p[:2]) - root
    return np.array([d[0] * math.cos(psi) + d[1] * math.sin(psi),
                     -d[0] * math.sin(psi) + d[1] * math.cos(psi), p[2] - W["z0"]])


def set_skeleton(W, L, Tr, psi, root):
    W["a"].GetRotationsAttr().Set(Poser.quats(L))
    W["a"].GetTranslationsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*map(float, t)) for t in Tr]))
    W["r"].Set(math.degrees(psi - W["fwd"]))
    W["t"].Set(Gf.Vec3d(float(root[0]), float(root[1]), W["z0"] + W["poser"].last_dz))


def idle_pose(W, sec, psi):
    frames = CLIPS[(W["url"], "idle")]
    L, Tr = W["poser"].pose(frames[(int(sec * FPS) + W["phase"]) % len(frames)])
    set_skeleton(W, L, Tr, psi, W["xy"])
    show(W["carton"]["prim"], False)


def mocap_pose(W, sec, tc, D, segs, A, B, key, e=1.0, lean=(0.10, 0.15)):
    """Pose worker W at time tc of a work cycle of length D that takes a parcel at A and delivers it to B
    (world points). e < 1 blends towards the idle clip (start and end of a job). Returns whether the parcel
    has been delivered."""
    wk = W["wk"]
    home = W["xy"]
    psiS, psiR = heading_to(W, A), heading_to(W, B)
    ctx = {"psiS": psiS, "psiR": psiR, "A": body_of(W, A, psiS, home), "B": body_of(W, B, psiR, home),
           "lean": lean}
    k = (id(W), round(D, 2), key)
    if k not in ROOTS:
        ROOTS[k] = wkm.plan_root(wk, segs, wkm.station_desc, D, ctx)
    root = home + wkm.root_at(ROOTS[k], tc) * e
    ctx["A"], ctx["B"] = body_of(W, A, psiS, root), body_of(W, B, psiR, root)
    d = wkm.cycle_desc(wk, segs, wkm.station_desc, tc, D, ctx)
    if e < 1.0:
        frames = wk.idle
        d = dict(d)
        d["q"] = wkm.nlerp(frames[(int(sec * FPS) + W["phase"]) % len(frames)], d["q"], e)
        d["psi"] = psiR + wkm.wrap(d["psi"] - psiR) * e
        d["lean"] = d["lean"] * e
        if d.get("hand") is not None:
            d["hand"] = (d["hand"][0], d["hand"][1] * e)
        d["look_w"] = d.get("look_w", 0.0) * e
    L, Tr = wkm.apply_desc(wk, d)
    psi = d["psi"]
    set_skeleton(W, L, Tr, psi, root)
    pc = W["carton"]
    p, yaw = None, psi
    if d["parcel"] == "src":
        p, yaw = A, 0.0
    elif d["parcel"] == "hand":
        p = world_xy(W, wkm.palm(W["poser"], L, Tr), psi, root)
    show(pc["prim"], p is not None)
    if p is not None:
        pc["t"].Set(Gf.Vec3d(*map(float, p)))
        pc["r"].Set(math.degrees(yaw))
    return d.get("placed", False)


def animate_workers_mocap(f, st, rate):
    sec = f / FPS
    items = {}
    for r, (pos, heading, phase, rush, z, o) in st["robots"].items():
        if phase == "back":
            items[r] = min(max(pick_cycles(o, rate), 1), 3)
    for z in range(0 if PICKBOTS else NZ):
        W = WORKERS[z]
        o = st["picking"][z]
        stop = np.array([ZONE_AISLE[z] + LANE, ZONE_PICK_Y[z], ITEM_Z])
        if o is None:
            idle_pose(W, sec, heading_to(W, stop))
            continue
        pos, heading = st["robots"][o["robot"]][:2]
        n = pick_cycles(o, rate)
        end = o["pick_end"] if o["pick_end"] is not None else SHIFT
        frac = (PLAN[f][1] - o["pick_start"]) / max(end - o["pick_start"], 1e-9)
        if n == 0:
            items[o["robot"]] = 1 if frac > 0.5 else 0
            idle_pose(W, sec, heading_to(W, stop))
            continue
        pv = (end - o["pick_start"]) * 60.0 / rate
        D = pv / n
        c = min(max(frac, 0.0) * n, n - 1e-6)
        idx = int(c)
        tc = (c - idx) * D
        e = wkm.minjerk(min(frac * pv / EASE_IN, (1.0 - frac) * pv / EASE_IN, 1.0))
        slot = SLOTS[min(idx, 2)]
        A = shelf_point(z, idx)
        B = robot_point(pos, heading, (slot[0], slot[1], ITEM_Z + slot[2] + 0.01))
        placed = mocap_pose(W, sec, tc, D, wkm.PICK_SEG, A, B, ("pick", idx % 4, min(idx, 2)), e)
        items[o["robot"]] = min(idx + (1 if placed else 0), 3)
    if PICKBOTS:
        animate_pickbots(f, st, rate, items)
    if ARMS:
        animate_arms(f, sec, rate)
        return items
    for i, (sup, box) in enumerate(STATIONS):
        W = WORKERS[PK0 + i]
        D = wkm.PACK_CYCLE
        cyc = (sec + 1.3 * i) / D
        u = cyc - int(cyc)
        f0 = max(f - int(u * D * FPS), SHOT_START[PLAN[f][0]])
        if rate < 30 and state_at(PLAN[f0][1])["packing"] > i:
            mocap_pose(W, sec, u * D, D, wkm.PACK_SEG, sup, box, ("pack",), 1.0, lean=(0.20, 0.35))
        else:
            idle_pose(W, sec, heading_to(W, box))
    return items


# ------------------------------------------------------------------ camera
cam = UsdGeom.Camera.Define(stage, "/World/cam")
HAPER = 20.955
cam.CreateHorizontalApertureAttr(HAPER)
cam.CreateVerticalApertureAttr(HAPER * H / W)
cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 1000.0))
cam_focal = cam.CreateFocalLengthAttr(18.0)
cam_op = UsdGeom.Xformable(cam).AddTransformOp()


def lerp(a, b, f):
    return tuple(a[i] + (b[i] - a[i]) * f for i in range(len(a)))


def smooth(f):
    f = min(max(f, 0.0), 1.0)
    return f * f * (3 - 2 * f)


CENTER_X = (min(ZONE_AISLE) + max(DOCK_X)) / 2


def precompute_follow():
    """Chase camera for the follow shot: smoothed behind-and-above the robot."""
    i = next(k for k, s in enumerate(SHOTS) if s[0] == "follow")
    rid = SHOTS[i][4]["robot"]
    out, pos, fwd = {}, None, None
    for f, (si, t_, _) in enumerate(PLAN):
        if si != i:
            continue
        st = state_at(t_)
        if rid in st["robots"]:
            p, h, *_ = st["robots"][rid]
        else:
            p, h = np.array([DOCK_X[rid], DOCK_Y]), -math.pi / 2
        d = np.array([math.cos(h), math.sin(h)])
        pos = p.copy() if pos is None else pos + (p - pos) * 0.25
        fwd = d.copy() if fwd is None else fwd + (d - fwd) * 0.06
        fwd = fwd / max(np.linalg.norm(fwd), 1e-6)
        # offset to the robot's right; robots that pick drive close to the racks there, so they get it on the left
        so, ez = (-1.2, 3.0) if PICKBOTS else (1.2, 2.6)
        eye = (pos[0] - fwd[0] * 4.2 + fwd[1] * so, pos[1] - fwd[1] * 4.2 - fwd[0] * so, ez)
        tgt = (pos[0] + fwd[0] * 2.5, pos[1] + fwd[1] * 2.5, 0.5)
        out[f] = (eye, tgt, 16.0)
    return out


FOLLOW = precompute_follow()


def camera_for(f):
    si, t_, u = PLAN[f]
    name, ex = SHOTS[si][0], SHOTS[si][4]
    if name == "establish":
        k = smooth(u)
        eye = lerp((-44.0, -58.0, 46.0), (-24.0, -26.0, 17.0), k)
        tgt = lerp((-9.0, 4.0, 0.0), (-8.0, 9.0, 1.5), k)
        return eye, tgt, 18.0
    if name == "follow":
        return FOLLOW[f]
    if name == "aisle":
        z = ex["zone"]
        ax, py = ZONE_AISLE[z], ZONE_PICK_Y[z]
        k = smooth(u)
        eye = lerp((ax - 1.3, py + 3.9, 2.2), (ax - 1.0, py + 3.0, 1.9), k)
        return eye, (ax + 1.0, py - 1.2, 0.85), 18.0
    if name == "depot":
        k = smooth(u)
        mid = (DOCK_X[0] + DOCK_X[-1]) / 2
        eye = lerp((mid + 3.0, PACK_Y - 7.6, 4.3), (mid + 0.8, PACK_Y - 8.0, 4.0), k)
        return eye, (mid - 0.3, PACK_Y + 1.6, 0.4), 18.0
    k = smooth(u)                                                # overview
    eye = lerp((CENTER_X + 9.0, -27.0, 27.0), (CENTER_X - 7.0, -27.0, 27.0), k)
    return eye, (CENTER_X, 8.0, 0.0), 18.0


def set_camera(eye, tgt, focal):
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*tgt), Gf.Vec3d(0, 0, 1))
    cam_op.Set(view.GetInverse())
    cam_focal.Set(float(focal))
    return view


def project(view, focal, p):
    c = view.Transform(Gf.Vec3d(*p))
    if c[2] > -0.1:
        return None
    k = focal / HAPER * W
    x, y = W / 2 + k * c[0] / -c[2], H / 2 - k * c[1] / -c[2]
    return [x, y] if 0 <= x <= W and 0 <= y <= H else None


rp = rep.create.render_product("/World/cam", (W, H))
rgb = rep.AnnotatorRegistry.get_annotator("rgb")
rgb.attach([rp])


# ------------------------------------------------------------------ per frame
def apply(f):
    si, t_, u = PLAN[f]
    st = state_at(t_)
    for r, R in enumerate(robots):
        if r in st["robots"]:
            pos, heading, phase, rush, z, _ = st["robots"][r]
            R["t"].Set(Gf.Vec3d(float(pos[0]), float(pos[1]), ROBOT_Z))
            R["r"].Set(math.degrees(heading) + YAW_OFF)
            bind(R["tote"], M["pick"] if phase == "pick" else (M["rush"] if rush else M["normal"]))
        else:
            R["t"].Set(Gf.Vec3d(DOCK_X[r], DOCK_Y, ROBOT_Z))
            R["r"].Set(-90.0 + YAW_OFF)
            bind(R["tote"], M["idle"])
    name = SHOTS[si][0]
    rate = (SHOTS[si][3] - SHOTS[si][2]) * 60.0 / SHOTS[si][1]
    items = animate_workers(f, st, rate)
    for r, R in enumerate(robots):
        for k, it in enumerate(R["items"]):
            show(it["prim"], k < items.get(r, 0))
    eye, tgt, focal = camera_for(f)
    view = set_camera(eye, tgt, focal)
    labels = {}
    if name in ("establish", "overview"):
        labels = {f"Zone {z + 1}": project(view, focal, (ZONE_AISLE[z], 9.0, 6.6)) for z in range(NZ)}
        labels["Packing + docks"] = project(view, focal, ((DOCK_X[0] + DOCK_X[-1]) / 2, PACK_Y - 2.2, 0.0))
    elif name == "aisle":
        labels = {f"Zone {ex_z + 1} picker": project(view, focal, (ZONE_AISLE[ex_z] + PICKER_DX, ZONE_PICK_Y[ex_z], 2.1))
                  for ex_z in [SHOTS[si][4]["zone"]]}
    elif name == "follow":
        rid = SHOTS[si][4]["robot"]
        if rid in st["robots"]:
            p = st["robots"][rid][0]
            labels = {f"Robot {rid + 1}": project(view, focal, (p[0], p[1], 0.9))}
    ex = SHOTS[si][4]
    if name == "follow":
        caption = "Following robot {} to Zone {} ({} order)".format(ex["robot"] + 1, ex["order"]["zone"] + 1,
                                                                   "rush" if ex["order"]["rush"] else "normal")
    else:
        caption = {"establish": ("NVIDIA warehouse digital twin: 4 picking zones, packing area, 6 iw.hub robots"
                                 + (" with dual-arm pickers" if PICKBOTS else "")),
                   "aisle": (f"Zone {ex.get('zone', 0) + 1}: the robot picks each parcel off the shelf with both arms "
                             "while the next ones queue" if PICKBOTS else
                             f"Zone {ex.get('zone', 0) + 1}: the picker loads each robot's tote while the next ones queue"),
                   "depot": ("Packing area: UR5e arms pack picked items for shipping; idle robots wait at their docks"
                             if ARMS else
                             "Packing area: picked items are packed for shipping; idle robots wait at their docks"),
                   "overview": "Rest of the shift"}[name]
    return {"frame": f, "shot": name, "u": u, "t": t_, "rate": rate, "caption": caption, "done": st["done"],
            "late": st["late"], "ct": st["ct"], "waiting": [len(w) for w in st["waiting"]],
            "rush_waiting": sum(sum(w) for w in st["waiting"]),
            "labels": {k: v for k, v in labels.items() if v is not None}}


os.makedirs(args.out, exist_ok=True)
if args.preview:
    frames = []
    for i in range(len(SHOTS)):
        idx = [f for f, p in enumerate(PLAN) if p[0] == i]
        frames.append(idx[len(idx) // 2])
elif args.frames:
    frames = [int(v) for v in args.frames.split(",")]
else:
    frames = list(range(args.start, len(PLAN) if args.end < 0 else min(args.end, len(PLAN))))

hud = []
apply(frames[0])
for _ in range(4):                                     # warm-up: shaders, texture streaming
    rep.orchestrator.step(rt_subframes=24)
t0 = time.time()
for k, f in enumerate(frames):
    h = apply(f)
    hud.append(h)
    if args.hud_only:
        continue
    rep.orchestrator.step(rt_subframes=args.subframes)
    img = np.asarray(rgb.get_data())
    Image.fromarray(img[..., :3]).save(os.path.join(args.out, f"{f:04d}.png"))
    if k % 30 == 0 or args.preview:
        print(f"frame {f} ({k + 1}/{len(frames)}) {h['shot']} t={h['t']:.1f} "
              f"{(time.time() - t0) / (k + 1):.2f} s/frame", flush=True)
meta = {"W": W, "H": H, "fps": FPS, "policy": T["policy"], "n_robots": T["n_robots"], "nz": NZ,
        "shift": SHIFT, "n_frames": len(PLAN), "shots": [[s[0], s[1], s[2], s[3]] for s in SHOTS]}
name = "hud_preview.json" if (args.preview or args.frames) else f"hud_{args.start:04d}.json"
json.dump({"meta": meta, "frames": hud}, open(os.path.join(args.out, name), "w"))
print("DONE", len(frames), "frames", flush=True)
app.close()
