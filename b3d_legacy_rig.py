#!/usr/bin/env python3
import argparse
import copy
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b3dlib import parse, bind_world, vertex_owner, skinned_vertices

FLIP = np.array([0.0, 1.0, 0.0, 0.0])
LIMBS = ("Arm_Left", "Arm_Right", "Leg_Left", "Leg_Right")


def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def flip_vec(p):
    return np.array([p[0], -p[1], -p[2]])


def is_unit(v):
    return bool(np.all(np.abs(np.asarray(v) - 1.0) < 1e-6))


def limb_is_upright(nd):
    return nd.name in LIMBS and abs(nd.rest_quat[0]) > 0.5


def descendants(nodes, i):
    out = []
    for j, n in enumerate(nodes):
        a = n.parent
        while a >= 0:
            if a == i:
                out.append(j)
                break
            a = nodes[a].parent
    return out


def rig_issues(nodes):
    issues = []
    for nd in nodes:
        if not is_unit(nd.rest_scale):
            issues.append("node %s has scale %s" % (nd.name, np.round(nd.rest_scale, 3).tolist()))
        if limb_is_upright(nd):
            issues.append("limb %s has an upright local frame" % nd.name)
    return issues


def map_keys(nd, fn):
    if nd.keys:
        nd.keys = [fn(*k) for k in nd.keys]


def bake_scale(nodes):
    changed = False
    for i, nd in enumerate(nodes):
        if is_unit(nd.rest_scale):
            continue
        k = float(nd.rest_scale[0])
        if abs(nd.rest_scale[1] - k) > 1e-6 or abs(nd.rest_scale[2] - k) > 1e-6:
            sys.exit("node %s has a non-uniform scale, cannot bake it" % nd.name)
        if nd.keys and any(np.abs(key[2] - nd.rest_scale).max() > 1e-6 for key in nd.keys):
            sys.exit("node %s animates its scale, cannot bake it" % nd.name)
        for j in descendants(nodes, i):
            d = nodes[j]
            if not is_unit(d.rest_scale):
                sys.exit("node %s is scaled below the scaled node %s" % (d.name, nd.name))
            d.rest_pos = d.rest_pos * k
            map_keys(d, lambda f, p, s, q: (f, p * k, s, q))
        nd.rest_scale = np.ones(3)
        map_keys(nd, lambda f, p, s, q: (f, p, np.ones(3), q))
        changed = True
    return changed


def flip_limbs(nodes):
    changed = False
    inv = qconj(FLIP)
    for i, nd in enumerate(nodes):
        if not limb_is_upright(nd):
            continue
        nd.rest_quat = qmul(nd.rest_quat, FLIP)
        map_keys(nd, lambda f, p, s, q: (f, p, s, qmul(q, FLIP)))
        for c in nodes:
            if c.parent == i:
                c.rest_pos = flip_vec(c.rest_pos)
                c.rest_quat = qmul(inv, c.rest_quat)
                map_keys(c, lambda f, p, s, q: (f, flip_vec(p), s, qmul(inv, q)))
        changed = True
    return changed


def engine_view(nodes):
    out = []
    for nd in nodes:
        c = copy.copy(nd)
        c.rest_quat = qconj(nd.rest_quat)
        if nd.keys:
            c.keys = [(f, p, s, qconj(q)) for f, p, s, q in nd.keys]
        out.append(c)
    return out


def pack(data, nodes):
    buf = bytearray(data)
    for nd in nodes:
        struct.pack_into("<10f", buf, nd.hdr, *nd.rest_pos, *nd.rest_scale, *nd.rest_quat)
        if nd.keys:
            kf = nd.keys_flags
            off = nd.keys_span[0] + 4
            for fr, p, s, q in nd.keys:
                struct.pack_into("<i", buf, off, fr)
                off += 4
                if kf & 1:
                    struct.pack_into("<3f", buf, off, *p)
                    off += 12
                if kf & 2:
                    struct.pack_into("<3f", buf, off, *s)
                    off += 12
                if kf & 4:
                    struct.pack_into("<4f", buf, off, *q)
                    off += 16
    return bytes(buf)


def max_vertex_deviation(path_a, path_b):
    _, na, va, ba, _ = parse(path_a)
    _, nb, vb, bb, _ = parse(path_b)
    na, nb = engine_view(na), engine_view(nb)
    frames = sorted({k[0] for n in na if n.keys for k in n.keys})
    frames = frames[::max(1, len(frames) // 60)] + [frames[-1]]
    oa, ob = vertex_owner(na, ba), vertex_owner(nb, bb)
    ia = [np.linalg.inv(m) for m in bind_world(na)]
    ib = [np.linalg.inv(m) for m in bind_world(nb)]
    worst = 0.0
    for f in frames:
        d = np.abs(skinned_vertices(na, va, oa, f, ia) - skinned_vertices(nb, vb, ob, f, ib)).max()
        worst = max(worst, float(d))
    return worst


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Bring a re-exported player .b3d back to the rig convention that all "
                    "attachment offsets in the game were tuned for (wielded items, shields, "
                    "hats, armour and backpack parts). Newer exports differ in two ways: the "
                    "skeleton root carries a 0.1 scale with 10x bigger bones (attached "
                    "objects inherit it), and the arm/leg bones have an upright local frame "
                    "instead of one turned 180 degrees around X. The mesh, the skinning and "
                    "every animated pose stay identical; the result is verified before it "
                    "is written, using the engine's own convention (Irrlicht builds node rotations "
                    "from the transposed quaternion matrix). Running it on an already "
                    "converted model changes nothing.")
    ap.add_argument("input")
    ap.add_argument("output", nargs="?", help="default: overwrite the input")
    ap.add_argument("--backup", help="copy the untouched input here before overwriting it")
    ap.add_argument("--check", action="store_true", help="only report, exit 1 if conversion is needed")
    args = ap.parse_args(argv)

    data, nodes, _, _, _ = parse(args.input)
    issues = rig_issues(nodes)
    if args.check or not issues:
        for line in issues or ["already in the legacy rig convention"]:
            print(line)
        return 1 if issues else 0

    work = engine_view(nodes)
    scaled = bake_scale(work)
    flipped = flip_limbs(work)
    out_path = args.output or args.input
    tmp_path = out_path + ".tmp"
    open(tmp_path, "wb").write(pack(data, engine_view(work)))

    left = rig_issues(parse(tmp_path)[1])
    worst = max_vertex_deviation(args.input, tmp_path)
    if left or worst > 1e-3:
        os.remove(tmp_path)
        sys.exit("conversion check failed: leftovers %s, vertex deviation %.5f" % (left, worst))

    if args.backup:
        open(args.backup, "wb").write(open(args.input, "rb").read())
    os.replace(tmp_path, out_path)
    print("%s: %s%s; worst vertex deviation over played frames %.6f" % (
        out_path,
        "root scale baked" if scaled else "",
        (", " if scaled else "") + "limb frames flipped" if flipped else "",
        worst))
    return 0


if __name__ == "__main__":
    sys.exit(main())
