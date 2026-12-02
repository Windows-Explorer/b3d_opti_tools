#!/usr/bin/env python3
"""
bake_player_anims.py -- export advanced_player.b3d clips to a Lua table for the
client-side animation system (games/Proprietary_game/mods/player/player_anim).

The engine can only play one skeletal clip at a time, so player_anim samples and
blends poses itself in Lua. It cannot read .b3d files, so this script bakes the
per-bone keyframes of every clip listed in player_anim/clip_ranges.lua into
player_anim/anim_data.lua. The server ships that table to clients over an SSCSM
com channel at load time.

Keyframes are decimated (Ramer-Douglas-Peucker, exact kept values) since the
model bakes a key on every frame. Rotations are stored as xyzw quaternions.

    python b3d_opti_tools/bake_player_anims.py
    python b3d_opti_tools/bake_player_anims.py --pos-tol 0.02 --rot-tol 1.0

Needs numpy and b3dlib.py (same directory).
"""
import argparse
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b3dlib import parse, quat_to_R, world_at  # noqa: E402
from b3d_decimate_keys import decimate_track  # noqa: E402
from b3d_legacy_rig import engine_view, qconj, qmul, rig_issues  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MOD = os.path.normpath(os.path.join(
    HERE, "..", "..", "games", "Proprietary_game", "mods", "player", "player_anim"))
RANGES_LUA = os.path.join(MOD, "clip_ranges.lua")
OUT_LUA = os.path.join(MOD, "anim_data.lua")
FOOT_NODES = ("Leg_Left_End", "Leg_Right_End")
CONTACT_HEIGHT = 0.15
LEG_BONES = ("Leg_Left", "Leg_Right")
MIRROR_BONES = {"Leg_Left": "Leg_Right", "Leg_Right": "Leg_Left",
                "Arm_Left": "Arm_Right", "Arm_Right": "Arm_Left"}


def read_ranges():
    txt = open(RANGES_LUA, "r", encoding="utf-8").read()
    fps = int(re.search(r"fps\s*=\s*(\d+)", txt).group(1))
    model = re.search(r'model\s*=\s*"([^"]+)"', txt).group(1)
    bones = re.findall(r'"([A-Za-z0-9_]+)"', txt.split("bones", 1)[1])
    clips = {}
    body = txt.split("clips", 1)[1]
    for name, a, b, tail in re.findall(
            r"(\w+)\s*=\s*{\s*(-?\d+),\s*(-?\d+)([^}]*)}", body):
        lead = re.search(r'\blead\s*=\s*"(left|right)"', tail)
        clips[name] = {
            "range": (int(a), int(b)),
            "loop": "loop = true" in tail or "loop=true" in tail,
            "gait": "gait = true" in tail or "gait=true" in tail,
            "lead": lead.group(1) if lead else None,
        }
    return fps, model, bones, clips


def num(x):
    s = "%.5g" % x
    return "0" if s in ("-0", "-0.0") else s


def q_xyzw(q_wxyz):
    w, x, y, z = q_wxyz
    return (x, y, z, w)


# Every animation range in model.lua starts with one lead-in/blend frame that is
# not part of the motion (e.g. walk frame 699 has the body flipped 95 deg and
# shifted 6 units). The engine hides it behind its transition blend; we bake it
# out. The true loop is [f0+1 .. f1], with f1 matching f0+1.
def bake_track(keys, f0, f1, fps, pos_tol, rot_tol):
    lo = min(f0 + 1, f1)
    seg = [k for k in keys if lo <= k[0] <= f1]
    if not seg:
        seg = [min(keys, key=lambda k: abs(k[0] - lo))]
    if len(seg) > 2:
        seg = decimate_track(seg, [lo, f1], pos_tol, rot_tol)
    dur = max(f1 - lo, 1) / fps
    out = []
    for fr, p, _s, q in seg:
        x, y, z, w = q_xyzw(q)
        out.append([(fr - lo) / fps, (float(p[0]), float(p[1]), float(p[2])),
                    (x, y, z, w)])
    out[0][0] = 0.0
    if len(out) > 1:
        out[-1][0] = dur
    return out


def is_still(track):
    if len(track) == 1:
        return True
    a, b = track[0], track[-1]
    return (len(track) == 2
            and max(abs(a[1][i] - b[1][i]) for i in range(3)) < 1e-4
            and max(abs(a[2][i] - b[2][i]) for i in range(4)) < 1e-5)


def gait_speed(nodes, by_name, f0, f1, fps):
    lo = min(f0 + 1, f1)
    index = {id(n): i for i, n in enumerate(nodes)}
    tracks = []
    for foot in FOOT_NODES:
        i = index[id(by_name[foot])]
        pts = [world_at(nodes, f)[i][:3, 3] for f in range(lo, f1 + 1)]
        tracks.append((min(p[1] for p in pts), pts))
    height = CONTACT_HEIGHT
    while True:
        speeds = []
        for floor, pts in tracks:
            for a, b in zip(pts, pts[1:]):
                if max(a[1], b[1]) < floor + height:
                    speeds.append(math.hypot(b[0] - a[0], b[2] - a[2]) * fps)
        if len(speeds) >= 4 or height > 8:
            return float(np.median(speeds)) if speeds else 0.0
        height *= 2


def fmt_keys(track):
    parts = []
    for t, p, r in track:
        parts.append("{t=%s,p={%s,%s,%s},r={%s,%s,%s,%s}}" % (
            num(t), num(p[0]), num(p[1]), num(p[2]),
            num(r[0]), num(r[1]), num(r[2]), num(r[3])))
    return "{" + ",".join(parts) + "}"


def mirror_tracks(tracks):
    return [
        (MIRROR_BONES.get(bone, bone),
         [(t, (-p[0], p[1], p[2]), (r[0], -r[1], -r[2], r[3])) for t, p, r in track])
        for bone, track in tracks
    ]


def lateral_jump_tracks(tracks, by_name, f0, f1, fps, pos_tol, rot_tol):
    left, right = [[key for key in (by_name[bone].keys or ()) if f0 < key[0] <= f1]
                   for bone in LEG_BONES]
    if [key[0] for key in left] != [key[0] for key in right] or not left:
        sys.exit("lateral jump frames %d..%d need matching leg keys" % (f0, f1))
    alternate = ([], [])
    end_z = [quat_to_R(qconj(keys[-1][3]))[2, 1] for keys in (left, right)]
    for pair in zip(left, right):
        rotations = [qconj(key[3]) for key in pair]
        directions = [quat_to_R(q)[:, 1] for q in rotations]
        radii = [math.hypot(v[0], v[2]) for v in directions]
        side_limits = [radii[1 - i] / max(abs(v[0]), 1e-6) for i, v in enumerate(directions)]
        side_scale = min(1.0, *side_limits)
        for i, (frame, pos, scale, _) in enumerate(pair):
            other = directions[1 - i]
            x = directions[i][0] * side_scale
            z = math.sqrt(max(0, radii[1 - i] ** 2 - x ** 2))
            z = math.copysign(z, other[2] if abs(other[2]) > 1e-4 else end_z[1 - i])
            target = np.array([x, other[1], z])
            source = directions[i]
            turn = np.array([1 + np.dot(source, target), *np.cross(source, target)])
            rotation = qmul(turn / np.linalg.norm(turn), rotations[i])
            alternate[i].append((frame, pos, scale, qconj(rotation)))
    new_tracks = {b: bake_track(keys, f0, f1, fps, pos_tol, rot_tol)
                  for b, keys in zip(LEG_BONES, alternate)}
    return [(bone, new_tracks.get(bone, track)) for bone, track in tracks]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos-tol", type=float, default=0.01)
    ap.add_argument("--rot-tol", type=float, default=0.6, help="degrees")
    ap.add_argument("--model", help="override the model path from clip_ranges.lua")
    ap.add_argument("--out", default=OUT_LUA, help="output .lua path")
    args = ap.parse_args()

    fps, model, bones, clips = read_ranges()
    MODEL = args.model or os.path.normpath(os.path.join(MOD, model))
    _, nodes, _, _, _ = parse(MODEL)
    gait_nodes = engine_view(nodes)
    gait_by_name = {n.name: n for n in gait_nodes}
    for issue in rig_issues(nodes):
        print("warning: %s; attached items (wield, shields, hats, armour) will be "
              "misplaced, run b3d_legacy_rig.py on the model first" % issue, file=sys.stderr)
    by_name = {n.name: n for n in nodes}
    for b in list(bones) + list(FOOT_NODES):
        if b not in by_name:
            sys.exit("bone %r not in %s" % (b, MODEL))

    lines = [
        "-- GENERATED by b3d_opti_tools/bake_player_anims.py -- do not edit.",
        "-- Source: %s + clip_ranges.lua" % os.path.basename(MODEL),
        "return {",
        "\tversion = 1,",
        "\tfps = %d," % fps,
        "\tskeleton = {",
    ]
    for b in bones:
        n = by_name[b]
        parent = nodes[n.parent].name if n.parent >= 0 else False
        px, py, pz = n.rest_pos
        x, y, z, w = q_xyzw(n.rest_quat)
        lines.append("\t\t%s = {parent=%s, p={%s,%s,%s}, r={%s,%s,%s,%s}}," % (
            b, ('"%s"' % parent) if parent else "false",
            num(px), num(py), num(pz), num(x), num(y), num(z), num(w)))
    lines += ["\t},", "\tclips = {"]

    total = 0
    for name in sorted(clips):
        f0, f1 = clips[name]["range"]
        dur = max(f1 - min(f0 + 1, f1), 1) / fps  # lead-in frame f0 is dropped
        gs = ""
        if clips[name]["gait"]:
            gs = " gs=%s," % num(gait_speed(gait_nodes, gait_by_name, f0, f1, fps))
        tracks = [(b, bake_track(by_name[b].keys, f0, f1, fps, args.pos_tol, args.rot_tol))
                  for b in bones if by_name[b].keys]
        if f1 - f0 > 2 and all(is_still(t) for _, t in tracks):
            sys.exit("clip %r (frames %d..%d) has no motion in any bone: the model "
                     "export lost its animation, nothing written" % (name, f0, f1))
        lead = clips[name]["lead"]
        variants = [(name, tracks, lead)]
        if lead:
            if name.endswith(("_left", "_right")):
                alt_tracks = lateral_jump_tracks(
                    tracks, by_name, f0, f1, fps, args.pos_tol, args.rot_tol)
            else:
                alt_tracks = mirror_tracks(tracks)
            variants.append((name + "_alt", alt_tracks, "right" if lead == "left" else "left"))
        for clip, clip_tracks, clip_lead in variants:
            ld = ' lead="%s",' % clip_lead if clip_lead else ""
            lines.append("\t\t%s = {loop=%s, dur=%s,%s%s bones={" % (
                clip, "true" if clips[name]["loop"] else "false", num(dur), gs, ld))
            for b, track in clip_tracks:
                total += len(track)
                lines.append("\t\t\t%s = %s," % (b, fmt_keys(track)))
            lines.append("\t\t}},")
    lines += ["\t},", "}", ""]

    open(args.out, "w", encoding="utf-8", newline="\n").write("\n".join(lines))
    size = os.path.getsize(args.out)
    print("wrote %s  (%d clips, %d keys total, %.1f KiB)" % (
        os.path.relpath(args.out, os.path.join(HERE, "..", "..")),
        len(clips) + sum(c["lead"] is not None for c in clips.values()), total, size / 1024))


if __name__ == "__main__":
    main()
