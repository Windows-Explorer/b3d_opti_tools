#!/usr/bin/env python3
"""
b3d_procedural_sscsm_baker.py -- bake the forward drive animation of a vehicle model into one looping b3d clip.

At runtime a vehicle is animated in two layers: the engine plays the key shake stored in the model
(set_animation on the move events) and a client script (*_sscsm.lua) overrides bones every frame from the
vehicle state (csm_bones.set_bone_position). The engine plays one clip at a time and has no bone layers, so
this script records both layers into a single loop that the server can play with set_animation:

    drive    one loop, the wheels (or any spinning bone) make a full revolution, the shake of the model
             runs in step with it, the body takes the pose of a moving vehicle

The loop is recorded by running the real sscsm file under lupa (it stays the source of truth, rerun the
script after tuning it). Nothing is hardcoded to a vehicle: the overridden bones, the spinning axes and
their rates, the shake bones and the length of the shake come from the lua and the model. The loop is
played at frame_speed = K * |speed| when the spin follows the speed (K * throttle when it follows the throttle),
a fixed fps otherwise, the number is printed at the end of the run together with the range of the loop.

Mesh, skin weights and node tree are copied byte for byte, only KEYS and ANIM chunks change (missing ones
are added). The file is a loop as a whole: it holds the cycle twice in a row (keys 1 .. 2 * count + 1) and
its last pose is its first pose, exactly. Play it with the range {x = 1, y = count + 1} (engine frames are
the keys minus one, the printed drive line): every window of one cycle is seamless, whichever way the
engine numbers the frames and wherever it cuts the end of a file. The written bytes are read back and
compared with the recorded poses on the skinned mesh by the engine rules (irrlicht interpolation,
transposed quaternions) before the file is saved.

    python b3d_opti_tools/b3d_procedural_sscsm_baker.py --car wooden_car
    python b3d_opti_tools/b3d_procedural_sscsm_baker.py model.b3d --sscsm model_sscsm.lua [--spec model.lua]

Options for a vehicle that differs from a car: --state name=value (state fields of the lua, a throttle
field defaults to 1), --event name (events fired before the recording, default move_start).

The base pose that the lua sets for a standing vehicle is compared with the rest pose of the model. The
absolute poses of the lua are baked by default, as the game shows them. When the base positions in the lua
are stale after the model was changed (a warning lists the bones), --pose model bakes only the motion of the
lua on the rest pose of the model.

A bone that moves without the period of the spin (the waves of a boat) would leave a jump where the loop
restarts. Its last part is cross-faded into the part before the loop (--crossfade, 0 keeps the jump), so the
loop closes. Spins that do not follow the speed like the rest are reported as warnings.

Needs numpy and lupa (pip install lupa).
"""
import argparse
import math
import os
import re
import struct
import sys

import numpy as np

SETTLE_STEPS = 360
STEP_DT = 1.0 / 60
SCAN_STEPS = 240
SCAN_DT = 1.0 / 240
SPEED_FRACTION = 2.0 / 3.0
DEFAULT_SPEED = 4.0
SHAKE_FPS = 30.0
SPIN_FRAMES = 18
MAX_KEY_ANGLE = 45.0
WIDE_KEY_ANGLE = 110.0

MATRIX_TOL = 0.0005
POS_TOL = 1.2e-4
VERIFY_TOL = 5e-4
REST_POS_TOL = 1e-3
REST_ROT_TOL = 0.5
CLOSED_POS_TOL = 5e-4
CLOSED_ROT_TOL = 0.5

HERE = os.path.dirname(os.path.abspath(__file__))


def find_root():
    d = HERE
    while not os.path.isdir(os.path.join(d, "games")):
        parent = os.path.dirname(d)
        if parent == d:
            sys.exit("repo root with a games folder not found above " + HERE)
        d = parent
    return d


def warn(text):
    print("warning: " + text, file=sys.stderr)


# ------------------------------------------------------------------ b3d tree

class Chunk:
    def __init__(self, tag, prefix=b"", body=b"", children=None):
        self.tag = tag
        self.prefix = prefix
        self.body = body
        self.children = children

    def pack(self):
        if self.children is not None:
            payload = self.prefix + b"".join(c.pack() for c in self.children)
        else:
            payload = self.body
        return self.tag.encode("latin1") + struct.pack("<i", len(payload)) + payload


def read_tree(data):
    if data[:4] != b"BB3D":
        sys.exit("not a b3d file")

    def parse(p, limit):
        out = []
        while p + 8 <= limit:
            tag = data[p:p + 4].decode("latin1")
            (size,) = struct.unpack_from("<i", data, p + 4)
            b0, b1 = p + 8, p + 8 + size
            if tag == "NODE":
                e = b0
                while data[e] != 0:
                    e += 1
                pre = e + 1 + 40
                out.append(Chunk(tag, data[b0:pre], children=parse(pre, b1)))
            elif tag in ("BB3D", "MESH"):
                out.append(Chunk(tag, data[b0:b0 + 4], children=parse(b0 + 4, b1)))
            else:
                out.append(Chunk(tag, body=data[b0:b1]))
            p = b1
        return out

    return parse(0, len(data))[0]


def find_chunk(chunk, tag):
    for c in chunk.children or []:
        if c.tag == tag:
            return c
        found = find_chunk(c, tag)
        if found:
            return found


def insert_chunk(node_chunk, new):
    # chunks of a node come before its child nodes
    kids = node_chunk.children
    kids.insert(next((i for i, c in enumerate(kids) if c.tag == "NODE"), len(kids)), new)


def parse_keys(body):
    (flags,) = struct.unpack_from("<i", body, 0)
    per = (3 if flags & 1 else 0) + (3 if flags & 2 else 0) + (4 if flags & 4 else 0)
    keys = []
    for i in range((len(body) - 4) // (4 + per * 4)):
        off = 4 + i * (4 + per * 4)
        (frame,) = struct.unpack_from("<i", body, off)
        v = struct.unpack_from("<%df" % per, body, off + 4)
        j = 0
        pos, scale, quat = None, None, None
        if flags & 1:
            pos, j = np.array(v[j:j + 3]), j + 3
        if flags & 2:
            scale, j = np.array(v[j:j + 3]), j + 3
        if flags & 4:
            quat = np.array(v[j:j + 4])
        keys.append((frame, pos, scale, quat))
    return keys


def collect_nodes(root):
    nodes = []

    def walk(ch, parent):
        e = ch.prefix.index(0)
        v = struct.unpack_from("<10f", ch.prefix, e + 1)
        node = {"name": ch.prefix[:e].decode("latin1"), "parent": parent, "pos": np.array(v[0:3]),
                "scale": np.array(v[3:6]), "quat": np.array(v[6:10]), "chunk": ch, "keys_chunk": None,
                "keys": None, "weights": None, "vertices": None}
        index = len(nodes)
        nodes.append(node)
        for c in ch.children:
            if c.tag == "NODE":
                walk(c, index)
            elif c.tag == "KEYS":
                node["keys_chunk"] = c
                # a channel that a key does not store keeps the value of the node
                node["keys"] = [(f, node["pos"] if p is None else p, node["scale"] if s is None else s,
                                 node["quat"] if q is None else q) for f, p, s, q in parse_keys(c.body)]
            elif c.tag == "BONE":
                node["weights"] = [struct.unpack_from("<if", c.body, i * 8) for i in range(len(c.body) // 8)]
            elif c.tag == "MESH":
                vrts = find_chunk(c, "VRTS")
                if vrts is not None:
                    flags, tcs, tcz = struct.unpack_from("<3i", vrts.body, 0)
                    stride = 3 + (3 if flags & 1 else 0) + (4 if flags & 2 else 0) + tcs * tcz
                    arr = np.frombuffer(vrts.body, dtype="<f4", offset=12).reshape(-1, stride)
                    node["vertices"] = arr[:, :3].astype(float)

    for c in root.children:
        if c.tag == "NODE":
            walk(c, -1)
    return nodes


# ------------------------------------------------------------------ math

def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def euler_matrix(rx, ry, rz):
    # the engine rotates by Rz * Ry * Rx, angles in degrees
    cr, sr = math.cos(math.radians(rx)), math.sin(math.radians(rx))
    cp, sp = math.cos(math.radians(ry)), math.sin(math.radians(ry))
    cy, sy = math.cos(math.radians(rz)), math.sin(math.radians(rz))
    return np.array([[cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy],
                     [cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy],
                     [-sp, sr * cp, cr * cp]])


def quat_matrix(q):
    # irrlicht uses the transposed matrix of a b3d quaternion and does not normalise it
    w, x, y, z = q
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return r.T


def matrix_quat(r):
    t = r[0, 0] + r[1, 1] + r[2, 2]
    if t > 0:
        s = math.sqrt(t + 1) * 2
        q = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        q = [(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        q = [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s]
    else:
        s = math.sqrt(1 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        q = [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def rot_to_b3d(r):
    return matrix_quat(r.T)


def irr_slerp(q1, q2, t, threshold=0.05):
    d = float(np.dot(q1, q2))
    if d < 0:
        q1, d = -q1, -d
    if d <= 1 - threshold:
        th = math.acos(d)
        s = 1.0 / math.sin(th)
        return q1 * (math.sin(th * (1 - t)) * s) + q2 * (math.sin(th * t) * s)
    return q1 * (1 - t) + q2 * t


def blend_nlerp(q1, q2, t):
    # blender blends the components of a quaternion linearly and normalises the result
    if float(np.dot(q1, q2)) < 0:
        q1 = -q1
    q = q1 * (1 - t) + q2 * t
    return q / np.linalg.norm(q)


def exact_slerp(q1, q2, t):
    d = float(np.dot(q1, q2))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.999999:
        return q1 * (1 - t) + q2 * t
    th = math.acos(d)
    return (q1 * math.sin(th * (1 - t)) + q2 * math.sin(th * t)) / math.sin(th)


def quat_angle(q1, q2):
    cos = abs(float(np.dot(q1, q2))) / (np.linalg.norm(q1) * np.linalg.norm(q2))
    return math.degrees(2 * math.acos(min(1.0, cos)))


def local_matrix(pos, scale, quat):
    m = np.eye(4)
    m[:3, :3] = quat_matrix(quat) * np.asarray(scale)[None, :]
    m[:3, 3] = pos
    return m


def unwrap(seq):
    out = list(seq)
    for i in range(1, len(out)):
        while out[i] - out[i - 1] > 180:
            out[i] -= 360
        while out[i] - out[i - 1] < -180:
            out[i] += 360
    shift = 360 * round(out[0] / 360)
    return [v - shift for v in out]


def continuous(quats):
    out = [quats[0]]
    for q in quats[1:]:
        out.append(-q if float(np.dot(out[-1], q)) < 0 else q)
    return np.array(out)


def evaluate_track(keys, frame, blend=irr_slerp):
    """pos and quat of [(frame, pos, quat)] at frame, irrlicht interpolation unless another blend is given"""
    if frame <= keys[0][0]:
        return keys[0][1], keys[0][2]
    if frame >= keys[-1][0]:
        return keys[-1][1], keys[-1][2]
    lo, hi = 0, len(keys) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if keys[mid][0] <= frame:
            lo = mid
        else:
            hi = mid
    f0, p0, q0 = keys[lo]
    f1, p1, q1 = keys[hi]
    t = (frame - f0) / (f1 - f0)
    return p0 + (p1 - p0) * t, blend(q0, q1, t)


# ------------------------------------------------------------------ lua side

MOCK = """
local function noop() end
csm_bones = setmetatable({
    set_bone_position = function(id, bone, pos, rot) return __record(id, bone, pos, rot) end,
}, {__index = function() return noop end})
machines_api = {csm = setmetatable({}, {__index = function(_, name)
    if name:find("^register_.*_visuals$") then return function(_, fn) __visuals = __visuals or fn end end
    if name:find("^register_.*_events$") then return function(_, fn) __events = __events or fn end end
    return noop
end})}
"""


class Sim:
    """the real sscsm file on mocked bone and registration functions"""

    def __init__(self, path):
        try:
            from lupa.luajit21 import LuaRuntime
        except ImportError:
            sys.exit("lupa is needed: pip install lupa")
        self.lua = LuaRuntime(unpack_returned_tuples=True)
        self.pose = {}

        def record(_id, bone, pos, rot):
            self.pose[bone] = (np.array([pos["x"], pos["y"], pos["z"]], dtype=float),
                               np.array([rot["x"], rot["y"], rot["z"]], dtype=float))
            return True

        g = self.lua.globals()
        g["__record"] = record
        self.lua.execute(MOCK)
        with open(path, encoding="utf-8") as f:
            try:
                self.lua.execute(f.read())
            except Exception as e:
                sys.exit("the lua file failed to load on the mocked api: %s" % e)
        self.visuals = g["__visuals"]
        self.events = g["__events"]
        if self.visuals is None:
            sys.exit("the lua file registered no visuals function (machines_api.csm.register_*_visuals)")

    def event(self, name):
        if self.events is not None:
            try:
                self.events(1, self.lua.table_from({"event": name}))
            except Exception as e:
                sys.exit("the lua failed on the event %s: %s" % (name, e))

    def step(self, state, dt):
        try:
            self.visuals(1, self.lua.table_from(state), dt)
        except Exception as e:
            sys.exit("the lua failed on the state %s (a missing field can be given with --state): %s" % (state, e))
        return {bone: (p.copy(), r.copy()) for bone, (p, r) in self.pose.items()}


def lua_numbers(text):
    return {m.group(1): float(m.group(2))
            for m in re.finditer(r"^local\s+([A-Z][A-Z_0-9]*)\s*=\s*(-?[0-9.]+)\s*$", text, re.M)}


def event_duration(text, event):
    m = re.search(r"\b%s\s*=\s*\{[^\n]*?duration\s*=\s*([A-Za-z_0-9.]+)" % event, text)
    if not m:
        return None
    token = m.group(1)
    try:
        return float(token)
    except ValueError:
        return lua_numbers(text).get(token)


def settled_sim(sscsm, state, events):
    sim = Sim(sscsm)
    for name in events:
        sim.event(name)
    for _ in range(SETTLE_STEPS):
        sim.step(state, STEP_DT)
    return sim


# ------------------------------------------------------------------ analysis of the lua and the model

def scan_channels(sscsm, state, events):
    """rate in degrees per second and the deviation from a straight line of every euler channel"""
    sim = settled_sim(sscsm, state, events)
    series = {}
    for _ in range(SCAN_STEPS):
        for bone, (_, rot) in sim.step(state, SCAN_DT).items():
            for axis in range(3):
                series.setdefault((bone, axis), []).append(rot[axis])
    t = np.arange(SCAN_STEPS) * SCAN_DT
    out = {}
    for channel, values in series.items():
        y = np.array(unwrap(values))
        slope, icpt = np.polyfit(t, y, 1)
        out[channel] = (float(slope), float(np.max(np.abs(y - (slope * t + icpt)))))
    return out


def find_spinners(scan):
    return {ch: slope for ch, (slope, dev) in scan.items() if abs(slope) > 5 and dev < 0.02 * abs(slope)}


def source_shake(nodes, overridden, size):
    """one cycle of the animation stored in the model, per bone a list of (pos, quat) per frame, and its length"""
    frames = sorted({k[0] for n in nodes if n["keys"] for k in n["keys"]})
    if len(frames) < 2:
        return {}, 0
    first, last = frames[0], frames[-1]
    series = {}
    for node in nodes:
        if not node["keys"] or node["name"] in overridden:
            continue
        track = [(k[0], k[1], k[3]) for k in node["keys"]]
        dense = [evaluate_track(track, f) for f in range(first, last + 1)]
        moves = any(np.max(np.abs(p - dense[0][0])) > POS_TOL * size or quat_angle(q, dense[0][1]) > 0.01
                    for p, q in dense)
        if moves:
            series[node["name"]] = dense
    if not series:
        return {}, 0
    # a last key equal to the first one only closes the loop, it is not a frame of its own
    closed = all(np.max(np.abs(d[-1][0] - d[0][0])) <= CLOSED_POS_TOL * size and
                 quat_angle(d[-1][1], d[0][1]) <= CLOSED_ROT_TOL for d in series.values())
    period = len(frames) if not closed else last - first
    period = max(1, min(period, last - first + 1))
    return {name: dense[:period] for name, dense in series.items()}, period


def spec_value(text, key):
    # the spec comes last, earlier tables of the file (sounds) can carry the same key
    found = re.findall(r"^\s*%s\s*=\s*(-?\d+(?:\.\d+)?)\s*," % key, text, re.M)
    return float(found[-1]) if found else None


def move_fps(text):
    m = re.search(r"set_animation\(\s*\{[^}]*\}\s*,\s*(\d+(?:\.\d+)?)", text)
    return float(m.group(1)) if m else None


# ------------------------------------------------------------------ the loop

class Loop:
    """the loop twice in a row, frames 0 .. 2 * count with the first pose at both ends, key = frame + 1"""

    def __init__(self, count):
        self.count = count
        self.span = 2 * count + 1
        self.pos = {}
        self.quat = {}
        self.shake_u = None
        self.opened = []
        self.jump = 0.0


def plan_loop(ctx, state, shake_period, shake_fps, frames_arg):
    scan = scan_channels(ctx.sscsm, state, ctx.events)
    spinners = find_spinners(scan)
    if not spinners:
        sys.exit("no spinning bone found with this state, pass the state of a moving vehicle with --state name=value")
    rates = sorted(spinners.items(), key=lambda kv: (abs(kv[1]), kv[0]))
    ref_channel, ref_rate = rates[0]

    revs = 1
    for k in range(1, 13):
        if all(abs(abs(r) / abs(ref_rate) * k - round(abs(r) / abs(ref_rate) * k)) < 0.02 for _, r in rates):
            revs = k
            break
    else:
        warn("the spin rates %s are not multiples of each other, the loop will not close for every bone" %
             ", ".join("%s.%s %.0f" % (b, "xyz"[a], r) for (b, a), r in rates))

    if shake_period:
        # shake cycles of the source during one loop, the loop holds a whole number of them
        def per_loop(r):
            return shake_fps / shake_period * r * 360.0 / abs(ref_rate)

        if per_loop(revs) < 1:
            revs *= math.ceil(1 / per_loop(revs))
        want = per_loop(revs)
        low = max(1, int(want))
        cycles = low if abs(low / want - 1) <= abs((low + 1) / want - 1) + 1e-9 else low + 1
        count = shake_period * cycles
    else:
        cycles = 0
        count = SPIN_FRAMES * revs
    if frames_arg:
        count = frames_arg
        if shake_period and count % shake_period:
            warn("--frames is not a multiple of the shake length (%d), the shake will not close" % shake_period)

    # the state field that a spin follows is the one whose half halves the rate, a rate that none changes is fixed
    halves = {f: scan_channels(ctx.sscsm, dict(state, **{f: v * 0.5}), ctx.events) for f, v in state.items() if v}

    def driver(channel, rate):
        ratios = {f: scan.get(channel, (0.0, 0.0))[0] / rate for f, scan in halves.items()}
        for field, ratio in ratios.items():
            if abs(ratio - 0.5) < 0.05:
                return field
        return "" if all(abs(ratio - 1.0) < 0.05 for ratio in ratios.values()) else "?"

    def label(d):
        return "is irregular" if d == "?" else "is fixed" if d == "" else "follows %s" % d

    ref_driver = driver(ref_channel, ref_rate)
    if ref_driver == "?":
        warn("the spin of %s.%s neither follows a state field nor stays fixed" % (
            ref_channel[0], "xyz"[ref_channel[1]]))
    for channel, rate in rates:
        if driver(channel, rate) != ref_driver:
            warn("the spin of %s.%s %s but the spin of the loop %s, they will not match when it changes" % (
                channel[0], "xyz"[channel[1]], label(driver(channel, rate)), label(ref_driver)))
    loop_seconds = revs * 360.0 / abs(ref_rate)
    return {"channel": ref_channel, "rate": ref_rate, "spinners": rates, "revs": revs, "cycles": cycles,
            "count": count, "dt": loop_seconds / count, "fps": count / loop_seconds, "driver": ref_driver}


def record_loop(ctx, state, plan, pre):
    """poses of the lua for the frames -pre .. count, frame 0 starts the loop and frame count closes it"""
    sim = settled_sim(ctx.sscsm, state, ctx.events)
    (bone, axis), rate = plan["channel"], plan["rate"]
    step = rate * plan["dt"]
    # walk the reference angle to the first recorded frame, then advance in exact steps
    current = sim.step(state, 0.0)[bone][1][axis] % 360
    target = (-pre * step) % 360
    advance = (target - current) % 360 if rate > 0 else -((current - target) % 360)
    frames = [sim.step(state, advance / rate)]
    for _ in range(pre + plan["count"]):
        frames.append(sim.step(state, plan["dt"]))
    return frames


def neutral_pose(ctx):
    idle = {k: 0.0 for k in ctx.state}
    sim = settled_sim(ctx.sscsm, idle, [])
    return sim.step(idle, 0.0)


class Ctx:
    def __init__(self, args, nodes, lua_text, spec_text):
        self.sscsm = args.sscsm
        self.nodes = nodes
        self.events = args.event or ["move_start"]
        fields = sorted(set(re.findall(r"\bstate\.([A-Za-z_]\w*)", lua_text)) | {"speed"})
        speed = args.speed
        self.speed_from = "--speed"
        if speed is None:
            top = spec_value(spec_text, "max_speed") if spec_text else None
            speed = top * SPEED_FRACTION if top else DEFAULT_SPEED
            self.speed_from = "max_speed %g x 2/3" % top if top else "default"
        self.state = {f: (1.0 if f == "throttle" else 0.0) for f in fields}
        self.state["speed"] = speed
        for item in args.state or []:
            name, _, value = item.partition("=")
            self.state[name] = float(value)
        # a bone can be overridden only while the vehicle moves
        moving = Sim(args.sscsm)
        for name in self.events:
            moving.event(name)
        self.overridden = set(Sim(args.sscsm).step({f: 0.0 for f in fields}, 0.0)) | set(moving.step(self.state, 0.0))


# ------------------------------------------------------------------ dense data per bone

def shaker_pose(track, u):
    n = len(track)
    u = u % n
    j = int(math.floor(u))
    t = u - j
    p0, q0 = track[j]
    p1, q1 = track[(j + 1) % n]
    return p0 + (p1 - p0) * t, (q0 if t == 0 else irr_slerp(q0, q1, t))


def check_rest(ctx, neutral):
    """differences between the base pose of the lua and the rest pose of the model, per bone"""
    out = {}
    by = {n["name"]: n for n in ctx.nodes}
    for bone, (pos, rot) in neutral.items():
        node = by.get(bone)
        if node is None:
            sys.exit("the lua overrides %r, the model has no such bone" % bone)
        r_lua, r_rest = euler_matrix(*rot), quat_matrix(node["quat"])
        cos = (np.trace(r_rest.T @ r_lua) - 1) / 2
        out[bone] = (pos - node["pos"], math.degrees(math.acos(max(-1.0, min(1.0, cos)))))
    return out


def lua_to_keys(ctx, frames, neutral, pose):
    """dense pos (A, 3) and quat (A, 4) of every bone the lua overrides"""
    by = {n["name"]: n for n in ctx.nodes}
    out = {}
    for bone in ctx.overridden:
        node = by[bone]
        rebase = pose == "model" and bone in neutral
        if pose == "model" and not rebase:
            warn("%s has no base pose in the lua, its poses are baked as they are" % bone)
        n_pos, n_rot = (neutral[bone][0], euler_matrix(*neutral[bone][1])) if rebase else (None, None)
        r_rest = quat_matrix(node["quat"])
        positions, quats = [], []
        for f in frames:
            p, r = f[bone][0], euler_matrix(*f[bone][1])
            if rebase:
                # the motion of the lua around its base pose, carried over to the rest pose of the model
                base = r_rest @ n_rot.T
                p, r = node["pos"] + base @ (p - n_pos), base @ r
            positions.append(p)
            quats.append(rot_to_b3d(r))
        out[bone] = (np.array(positions), continuous(quats))
    return out


def close_loop(recorded, count, pre, size):
    """one cycle per bone, frames 0 .. count, the bones whose frame count differs from frame 0 and the biggest
    difference in model units, with pre frames recorded before the loop those bones are cross-faded into them"""
    opened, jump = [], 0.0
    for bone, (pos, quat) in recorded.items():
        dp = float(np.max(np.abs(pos[pre] - pos[pre + count])))
        dr = float(np.max(np.abs(quat_matrix(quat[pre]) - quat_matrix(quat[pre + count]))))
        if dp > POS_TOL * size or dr > MATRIX_TOL:
            opened.append(bone)
            jump = max(jump, dp + dr * size / 2)
    out = {}
    for bone, (pos, quat) in recorded.items():
        pos, quat = pos.copy(), quat.copy()
        if pre and bone in opened:
            for i in range(count - pre, count + 1):
                s = (i - (count - pre)) / pre
                w = s * s * (3 - 2 * s)
                a, b = pre + i, i - count + pre
                pos[a] = pos[a] + (pos[b] - pos[a]) * w
                quat[a] = exact_slerp(quat[a], quat[b], w)
        out[bone] = (pos[pre:], quat[pre:])
    return out, sorted(opened), jump


def twice(values, count):
    """the frames 0 .. count of a cycle as the cycle twice, the frame count itself is replaced by the first frame"""
    return values[[i % count for i in range(2 * count + 1)]]


def build_loop(ctx, frames, neutral, pose, shake, plan, pre, size):
    loop = Loop(plan["count"])
    loop.shake_u = lambda i: float(i % loop.count)
    recorded, loop.opened, loop.jump = close_loop(lua_to_keys(ctx, frames, neutral, pose), plan["count"], pre, size)
    for node in ctx.nodes:
        name = node["name"]
        if name in recorded:
            pos, quat = recorded[name]
            loop.pos[name], loop.quat[name] = twice(pos, loop.count), continuous(twice(quat, loop.count))
        elif name in shake:
            poses = [shaker_pose(shake[name], loop.shake_u(a)) for a in range(loop.span)]
            loop.pos[name] = np.array([p for p, _ in poses])
            loop.quat[name] = continuous([q for _, q in poses])
        elif node["keys"] is not None:
            _, p, _, q = node["keys"][0]
            loop.pos[name] = np.tile(p, (loop.span, 1))
            loop.quat[name] = np.tile(q, (loop.span, 1))
    return loop


# ------------------------------------------------------------------ keys

def sparsify(pos, quat, pos_tol, forced):
    """indices of the keys that rebuild the dense track with the engine interpolation, the forced ones are kept"""
    n = len(pos)
    mats = [quat_matrix(q) for q in quat]
    if (np.max(np.abs(pos - pos[0])) < 1e-6 and
            all(np.max(np.abs(m - mats[0])) < 1e-7 for m in mats)):
        return sorted({0, n - 1, *forced})
    keep = [0]
    i = 0
    while i < n - 1:
        # not monotone: a short span goes through the inexact linear branch of the slerp, a long one does not
        fits = []
        for j in range(i + 1, min((f for f in forced if f > i), default=n - 1) + 1):
            angle = quat_angle(quat[i], quat[j])
            if angle <= WIDE_KEY_ANGLE and span_fits(pos, quat, i, j, pos_tol, irr_slerp):
                fits.append((j, angle, span_fits(pos, quat, i, j, pos_tol, blend_nlerp)))
        # the engine decides, blender is nice to have: its blend is exact enough only for short or small spans
        both = [j for j, angle, blender in fits if blender and angle <= MAX_KEY_ANGLE]
        narrow = [j for j, angle, _ in fits if angle <= MAX_KEY_ANGLE]
        if both:
            best = max(both)
        elif narrow:
            best = max(narrow)
        else:
            best = min((j for j, _, _ in fits), default=i + 1)
        keep.append(best)
        i = best
    return keep


def span_fits(pos, quat, i, j, pos_tol, blend):
    """the interpolation between the keys i and j stays on the dense data, quarter frames included"""
    ends = [(0, pos[i], quat[i]), (j - i, pos[j], quat[j])]
    for q4 in range(1, (j - i) * 4):
        u = q4 / 4.0
        k = int(u)
        t = u - k
        truth_pos = pos[i + k] + (pos[i + k + 1] - pos[i + k]) * t
        truth_quat = exact_slerp(quat[i + k], quat[i + k + 1], t) if t else quat[i + k]
        p, q = evaluate_track(ends, u, blend)
        if (np.max(np.abs(p - truth_pos)) > pos_tol or
                np.max(np.abs(quat_matrix(q) - quat_matrix(truth_quat))) > MATRIX_TOL):
            return False
    return True


def same_key(a, b):
    return (np.max(np.abs(a[1] - b[1])) < 1e-7 and
            np.max(np.abs(quat_matrix(a[2]) - quat_matrix(b[2]))) < 1e-7)


def reduce_runs(keys):
    out = []
    for k, key in enumerate(keys):
        if 0 < k < len(keys) - 1 and same_key(keys[k - 1], key) and same_key(key, keys[k + 1]):
            continue
        out.append(key)
    return out


def build_tracks(loop, size):
    tracks = {}
    for name in loop.pos:
        keys = [(a + 1, loop.pos[name][a], loop.quat[name][a])
                for a in sparsify(loop.pos[name], loop.quat[name], POS_TOL * size, (loop.count, loop.span - 1))]
        tracks[name] = reduce_runs(keys)
    return tracks, loop.span


def write_keys(tree, nodes, tracks, last_frame):
    for node in nodes:
        track = tracks.get(node["name"])
        if track is None:
            continue
        if node["keys_chunk"] is None:
            node["keys_chunk"] = Chunk("KEYS")
            insert_chunk(node["chunk"], node["keys_chunk"])
        body = [struct.pack("<i", 7)]
        for frame, pos, quat in track:
            body.append(struct.pack("<i3f3f4f", frame, *pos, *node["scale"], *quat))
        node["keys_chunk"].body = b"".join(body)
    anim = find_chunk(tree, "ANIM")
    if anim is None:
        anim = Chunk("ANIM")
        insert_chunk(next(c for c in tree.children if c.tag == "NODE"), anim)
    anim.body = struct.pack("<iif", 0, last_frame - 1, 60.0)


# ------------------------------------------------------------------ verification

class Skin:
    """weighted skinning of every mesh node, as irrlicht does it"""

    def __init__(self, nodes):
        self.nodes = nodes
        self.rest = self.world(lambda n: local_matrix(n["pos"], n["scale"], n["quat"]))
        self.meshes = [i for i, n in enumerate(nodes) if n["vertices"] is not None]
        self.groups = {i: [] for i in self.meshes}
        for b, node in enumerate(nodes):
            if not node["weights"]:
                continue
            owner = node["parent"]
            while owner >= 0 and owner not in self.groups:
                owner = nodes[owner]["parent"]
            if owner < 0:
                continue
            count = len(nodes[owner]["vertices"])
            ids = np.array([v for v, w in node["weights"] if 0 <= v < count and w != 0.0], dtype=int)
            weights = np.array([w for v, w in node["weights"] if 0 <= v < count and w != 0.0])
            self.groups[owner].append((b, ids, weights, np.linalg.inv(self.rest[b])))

    def world(self, local_of):
        world = []
        for n in self.nodes:
            m = local_of(n)
            world.append(m if n["parent"] < 0 else world[n["parent"]] @ m)
        return world

    def pose(self, local_of):
        world = self.world(local_of)
        out = []
        for mesh in self.meshes:
            pts = self.nodes[mesh]["vertices"]
            homog = np.c_[pts, np.ones(len(pts))]
            acc, total = np.zeros_like(pts), np.zeros(len(pts))
            for b, ids, weights, inv in self.groups[mesh]:
                acc[ids] += weights[:, None] * (homog[ids] @ (world[b] @ inv).T)[:, :3]
                total[ids] += weights
            moved = total > 0
            skinned = pts.copy()
            skinned[moved] = acc[moved] / total[moved][:, None]
            node = self.rest[mesh]
            out.append(skinned @ node[:3, :3].T + node[:3, 3])
        return np.concatenate(out)


def baked_local(tracks, frame):
    def local_of(n):
        track = tracks.get(n["name"])
        if track is None:
            return local_matrix(n["pos"], n["scale"], n["quat"])
        p, q = evaluate_track(track, frame)
        return local_matrix(p, n["scale"], q)
    return local_of


def recorded_local(ctx, loop, shake, a):
    lo = min(int(a), loop.span - 2)
    t = a - lo

    def local_of(n):
        name = n["name"]
        if name not in loop.pos:
            return local_matrix(n["pos"], n["scale"], n["quat"])
        if name in shake:
            p, q = shaker_pose(shake[name], loop.shake_u(a))
        else:
            p = loop.pos[name][lo] + (loop.pos[name][lo + 1] - loop.pos[name][lo]) * t
            q = exact_slerp(loop.quat[name][lo], loop.quat[name][lo + 1], t)
        return local_matrix(p, n["scale"], q)
    return local_of


def verify(ctx, loop, shake, tracks, nodes):
    skin = Skin(nodes)
    worst = 0.0
    for a4 in range((loop.span - 1) * 4 + 1):
        a = a4 / 4.0
        baked = skin.pose(baked_local(tracks, 1 + a))
        truth = skin.pose(recorded_local(ctx, loop, shake, a))
        worst = max(worst, float(np.max(np.abs(baked - truth))))
    first = skin.pose(baked_local(tracks, 1))
    middle = skin.pose(baked_local(tracks, 1 + loop.count))
    last = skin.pose(baked_local(tracks, loop.span))
    return worst, float(max(np.max(np.abs(first - middle)), np.max(np.abs(first - last))))


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description="bake the forward drive animation of a vehicle model")
    ap.add_argument("model", nargs="?", help="source .b3d")
    ap.add_argument("--car", help="a car of the cars mod, e.g. wooden_car (model, sscsm and spec by name)")
    ap.add_argument("--sscsm", help="client lua with the procedural animation")
    ap.add_argument("--spec", help="lua with the vehicle definition, gives max_speed and the fps of the model shake")
    ap.add_argument("--out", help="result, default <model>_baked.b3d next to the model")
    ap.add_argument("--crossfade", type=float, default=0.25, metavar="FRACTION",
                    help="part of the loop that is cross-faded for a bone that does not return to its first pose "
                         "(waves of a boat), 0 leaves a seam, default 0.25")
    ap.add_argument("--speed", type=float, help="speed of the recorded drive, default 2/3 of max_speed")
    ap.add_argument("--state", action="append", metavar="NAME=VALUE", help="more fields of the vehicle state")
    ap.add_argument("--event", action="append", metavar="NAME", help="events fired first, default move_start")
    ap.add_argument("--frames", type=int, help="frames of the loop, default from the shake of the model")
    ap.add_argument("--pose", choices=("lua", "model"), default="lua",
                    help="lua: the absolute poses of the lua as the game shows them, model: only the motion of the "
                         "lua carried over to the rest pose of the model, for a lua with stale base positions")
    args = ap.parse_args()

    if args.car:
        cars = os.path.join(find_root(), "games", "Proprietary_game", "mods", "furniture_modpack", "cars")
        args.model = args.model or os.path.join(cars, "models", "cars_%s.b3d" % args.car)
        args.sscsm = args.sscsm or os.path.join(cars, "%s_sscsm.lua" % args.car)
        args.spec = args.spec or os.path.join(cars, "%s.lua" % args.car)
    if not args.model or not args.sscsm:
        ap.error("give a model and --sscsm, or --car")
    for path in (args.model, args.sscsm):
        if not os.path.isfile(path):
            sys.exit("no such file: " + path)
    stem = os.path.splitext(os.path.basename(args.model))[0]
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.model)), stem + "_baked.b3d")
    if os.path.abspath(out) == os.path.abspath(args.model):
        sys.exit("the result must not overwrite the source model")

    raw = open(args.model, "rb").read()
    tree = read_tree(raw)
    if tree.pack() != raw:
        sys.exit("the b3d tree does not round trip")
    nodes = collect_nodes(tree)
    meshes = [n["vertices"] for n in nodes if n["vertices"] is not None]
    if not meshes:
        sys.exit("the model has no mesh")
    allpts = np.concatenate(meshes)
    size = float(np.linalg.norm(allpts.max(0) - allpts.min(0)))

    lua_text = open(args.sscsm, encoding="utf-8").read()
    spec_text = open(args.spec, encoding="utf-8").read() if args.spec and os.path.isfile(args.spec) else ""
    ctx = Ctx(args, nodes, lua_text, spec_text)
    shake, period = source_shake(nodes, ctx.overridden, size)
    shake_fps = move_fps(spec_text) or SHAKE_FPS
    plan = plan_loop(ctx, ctx.state, period, shake_fps, args.frames)
    follows = plan["driver"] not in ("", "?")
    speed_text = ("frame_speed = %g * %s" % (round(plan["fps"] / ctx.state[plan["driver"]], 4),
                                             "|speed|" if plan["driver"] == "speed" else plan["driver"])
                  if follows else "fixed frame_speed %g" % round(plan["fps"], 4))

    neutral = neutral_pose(ctx)
    mismatch = {b: (dp, da) for b, (dp, da) in check_rest(ctx, neutral).items()
                if np.max(np.abs(dp)) > REST_POS_TOL * size or da > REST_ROT_TOL}
    for bone, (dp, da) in sorted(mismatch.items()):
        warn("base pose of %s in the lua differs from the model rest: pos %s, rotation %.1f deg" % (
            bone, np.round(dp, 3).tolist(), da))
    if mismatch:
        warn("the motion of the lua is carried over to the rest pose of the model (--pose model)"
             if args.pose == "model" else
             "the absolute poses of the lua are baked as the game shows them, with stale base positions in the lua "
             "use --pose model")

    pre = 0
    loop = build_loop(ctx, record_loop(ctx, ctx.state, plan, pre), neutral, args.pose, shake, plan, pre, size)
    if args.crossfade > 0 and loop.opened:
        # record again with frames before the loop to fade into
        pre = max(2, round(args.crossfade * plan["count"]))
        loop = build_loop(ctx, record_loop(ctx, ctx.state, plan, pre), neutral, args.pose, shake, plan, pre, size)
    tracks, last_frame = build_tracks(loop, size)
    write_keys(tree, nodes, tracks, last_frame)
    data = tree.pack()

    # judge the written bytes, not the data in memory
    check_nodes = collect_nodes(read_tree(data))
    check_tracks = {n["name"]: [(k[0], k[1], k[3]) for k in n["keys"]] for n in check_nodes if n["keys"] is not None}
    worst, seam = verify(ctx, loop, shake, check_tracks, check_nodes)
    keys = sum(len(t) for t in check_tracks.values())

    state_text = ", ".join("%s=%g" % kv for kv in sorted(ctx.state.items()) if kv[1])
    print("model    %s, %d nodes, size %.1f" % (os.path.basename(args.model), len(nodes), size))
    print("lua      %s, overrides %s" % (os.path.basename(args.sscsm), ", ".join(sorted(ctx.overridden))))
    print("state    %s (speed from %s), events %s" % (state_text, ctx.speed_from, ", ".join(ctx.events)))
    print("spin     %s" % ", ".join("%s.%s %.0f deg/s" % (b, "xyz"[a], r) for (b, a), r in plan["spinners"]))
    print("shake    %s" % (("%s, %d frames at %g fps" % (", ".join(sorted(shake)), period, shake_fps)) if shake
                           else "none in the model"))
    print("loop     %d frames, %d revolution(s)%s, %s" % (
        plan["count"], plan["revs"], (", %d shake cycle(s)" % plan["cycles"]) if plan["cycles"] else "", speed_text))
    print("file     %d frames, the loop twice, the first pose is the last pose (the seam is %.5f units)" % (
        loop.span, seam))
    if loop.opened and pre:
        print("fade     %s do not return to their first pose, the last %d frames are cross-faded" % (
            ", ".join(loop.opened), pre))
    print("check    %d keys, %.1f KiB, worst deviation %.5f units" % (keys, len(data) / 1024, worst))
    if worst > VERIFY_TOL * size:
        sys.exit("verification failed, nothing written")
    if loop.opened and not pre:
        warn("%s do not return to their first pose, the loop jumps by up to %.3f units where it restarts "
             "(--crossfade fades the end into the start)" % (", ".join(loop.opened), loop.jump))

    with open(out, "wb") as f:
        f.write(data)
    print("wrote    %s" % out)
    print("drive    {x = %d, y = %d}" % (1, 1 + plan["count"]))
    blend = [(k, event_duration(lua_text, k)) for k in ("move_start", "move_stop")]
    blend = ["%s %g s" % kv for kv in blend if kv[1] is not None]
    if blend:
        print("blend    frame_blend of the lua keyframes: %s" % ", ".join(blend))


if __name__ == "__main__":
    main()
