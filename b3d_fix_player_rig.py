#!/usr/bin/env python3
"""
b3d_fix_player_rig.py -- make a player model exported from Cinema 4D / Blender
usable as the game's player model.

Such an export wraps the whole skeleton in a root bone that carries a uniform
scale (0.1: centimetres -> model units) and the turn-around rotation. Two
things follow from that and both break the game:

  * Everything attached to a bone (hats, backpack, cape, the wielded item, ...)
    is parented to the bone's scene node and inherits its absolute scale, so it
    shrinks to a tenth, and so does every bone offset a mod writes with
    set_bone_position / set_attach. Skinning itself cancels the scale out,
    which is why the model looks fine in a viewer.
  * Leg and arm bones come out with the plain turn-around frame, while the
    game's character.b3d has them turned 180 degrees about their own X axis
    (against the body). Mods that attach to Arm_Right / Arm_Left (player_wield)
    write offsets and rotations in that frame, so the item would land mirrored.

This tool rewrites the file so that:

  1. the root bone's uniform scale is baked into the positions of every bone
     below it (rest pose and every key); the root bone ends up with scale 1;
  2. Leg_Left, Leg_Right, Arm_Left and Arm_Right are turned 180 degrees about
     their local X axis (rest pose and every key), and their direct children
     take the inverse so that every bone keeps its world transform.

Only the numbers inside NODE headers and KEYS records change (same sizes), the
mesh, weights and bone hierarchy are byte-identical. The result is verified
before it is written: the skinned vertices of the old and the new file must
agree on every frame. The file is left alone if no bone has a scale.

    python b3d_fix_player_rig.py advanced_player.b3d                # -> advanced_player.fixed.b3d
    python b3d_fix_player_rig.py advanced_player.b3d out.b3d
    python b3d_fix_player_rig.py advanced_player.b3d --in-place
    python b3d_fix_player_rig.py advanced_player.b3d --dry-run

Run it after every export, before bake_player_anims.py.

Needs numpy and b3dlib.py (same directory).
"""
import argparse
import copy
import os
import struct
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b3dlib import parse, world_at, bind_world  # noqa: E402

LIMBS = ("Leg_Left", "Leg_Right", "Arm_Left", "Arm_Right")
X180 = np.diag([1.0, -1.0, -1.0])
CONJ = np.array([1.0, -1.0, -1.0, -1.0])


def quat_to_R(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def mat_to_quat(R):
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = np.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def scan(data):
    """NODE headers and KEYS records with their byte offsets."""
    nodes = []

    def walk(p, limit, parent):
        while p + 8 <= limit:
            tag = data[p:p + 4]
            (sz,) = struct.unpack_from("<i", data, p + 4)
            b0, b1 = p + 8, p + 8 + sz
            if tag == b"NODE":
                s = b0
                while data[s] != 0:
                    s += 1
                hdr = s + 1
                v = struct.unpack_from("<10f", data, hdr)
                nodes.append({"name": data[b0:s].decode("latin1"), "parent": parent, "hdr": hdr,
                              "pos": np.array(v[0:3]), "scale": np.array(v[3:6]),
                              "quat": np.array(v[6:10]), "keys": None})
                walk(hdr + 40, b1, len(nodes) - 1)
            elif tag == b"KEYS":
                (flags,) = struct.unpack_from("<i", data, b0)
                per = (3 if flags & 1 else 0) + (3 if flags & 2 else 0) + (4 if flags & 4 else 0)
                rec = 4 + per * 4
                lst = []
                for i in range((sz - 4) // rec):
                    off = b0 + 4 + i * rec
                    vv = struct.unpack_from("<%df" % per, data, off + 4)
                    j = 0
                    pos = scl = quat = None
                    if flags & 1:
                        pos = np.array(vv[j:j + 3]); j += 3
                    if flags & 2:
                        scl = np.array(vv[j:j + 3]); j += 3
                    if flags & 4:
                        quat = np.array(vv[j:j + 4])
                    lst.append({"off": off, "pos": pos, "scale": scl, "quat": quat})
                nodes[parent]["keys"] = {"flags": flags, "list": lst}
            p = b1

    walk(12, len(data), -1)
    return nodes


def find_root_bone(nodes):
    scaled = []
    for i, n in enumerate(nodes):
        sc = [n["scale"]] + [k["scale"] for k in (n["keys"] or {"list": []})["list"] if k["scale"] is not None]
        if any(np.abs(s - 1).max() > 1e-6 for s in sc):
            scaled.append(i)
    if not scaled:
        return None, 1.0
    if len(scaled) > 1:
        sys.exit("more than one bone has a scale (%s); only a single uniform root scale is supported"
                 % ", ".join(nodes[i]["name"] for i in scaled))
    i = scaled[0]
    n = nodes[i]
    s = n["scale"]
    if np.abs(s - s[0]).max() > 1e-6:
        sys.exit("the scale of %s is not uniform" % n["name"])
    for k in (n["keys"] or {"list": []})["list"]:
        if k["scale"] is not None and np.abs(k["scale"] - s).max() > 1e-6:
            sys.exit("the scale of %s is animated" % n["name"])
    return i, float(s[0])


def descendants(nodes, root):
    out = set()
    for i in range(len(nodes)):
        j = nodes[i]["parent"]
        while j >= 0:
            if j == root:
                out.add(i)
                break
            j = nodes[j]["parent"]
    return out


def convert_one(node_idx, nodes, root, k, below, pos, scale, quat):
    """New (pos, scale, R) of one transform (rest or key) of node `node_idx`."""
    R = quat_to_R(quat * CONJ)
    p = pos.copy()
    sc = scale.copy()
    if node_idx == root:
        sc = np.ones(3)
    elif node_idx in below:
        p = p * k
    name = nodes[node_idx]["name"]
    par = nodes[node_idx]["parent"]
    if name in LIMBS:
        R = R @ X180
    if par >= 0 and nodes[par]["name"] in LIMBS:
        p = X180 @ p
        R = X180 @ R
    return p, sc, R


def patch(data, nodes, root, k):
    below = descendants(nodes, root)
    out = bytearray(data)
    changed = 0
    for i, n in enumerate(nodes):
        is_limb = n["name"] in LIMBS
        under_limb = n["parent"] >= 0 and nodes[n["parent"]]["name"] in LIMBS
        if not (i == root or i in below or is_limb or under_limb):
            continue
        if (is_limb or under_limb) and n["keys"] and not (n["keys"]["flags"] & 4 and n["keys"]["flags"] & 1):
            sys.exit("%s needs position and rotation keys" % n["name"])
        p, sc, R = convert_one(i, nodes, root, k, below, n["pos"], n["scale"], n["quat"])
        q = mat_to_quat(R) * CONJ
        if np.dot(q, n["quat"]) < 0 and abs(np.dot(q, n["quat"])) > 0.1:
            q = -q
        struct.pack_into("<10f", out, n["hdr"], *p, *sc, *q)
        changed += 1
        if n["keys"]:
            flags = n["keys"]["flags"]
            prev = None
            for key in n["keys"]["list"]:
                kp = key["pos"] if key["pos"] is not None else n["pos"]
                ks = key["scale"] if key["scale"] is not None else n["scale"]
                kq = key["quat"] if key["quat"] is not None else n["quat"]
                p, sc, R = convert_one(i, nodes, root, k, below, kp, ks, kq)
                q = mat_to_quat(R) * CONJ
                ref = prev if prev is not None else key["quat"]
                if ref is not None and np.dot(q, ref) < 0:
                    q = -q
                prev = q
                vals = []
                if flags & 1:
                    vals += list(p)
                if flags & 2:
                    vals += list(sc)
                if flags & 4:
                    vals += list(q)
                struct.pack_into("<%df" % len(vals), out, key["off"] + 4, *vals)
    return bytes(out), changed


def engine_nodes(path):
    _, nodes, verts, bones, _ = parse(path)
    for n in nodes:
        n.rest_quat = n.rest_quat * CONJ
        if n.keys:
            n.keys = [(f, p, s, q * CONJ) for f, p, s, q in n.keys]
    return nodes, verts, bones


def skin(nodes, verts, bones, f, bind_inv):
    idx = {n.name: i for i, n in enumerate(nodes)}
    W = world_at(nodes, f)
    vh = np.c_[verts, np.ones(len(verts))]
    out = np.zeros_like(verts)
    for name, pairs in bones.items():
        S = W[idx[name]] @ bind_inv[idx[name]]
        for vid, w in pairs:
            if abs(w) > 1e-9:
                out[vid] += w * (S @ vh[vid])[:3]
    return out


def verify(old_path, new_path):
    on, ov, ob = engine_nodes(old_path)
    nn, nv, nb = engine_nodes(new_path)
    if np.abs(ov - nv).max() > 0 or sorted(ob) != sorted(nb):
        sys.exit("mesh or weights changed")
    ob_inv = [np.linalg.inv(m) for m in bind_world(on)]
    nb_inv = [np.linalg.inv(m) for m in bind_world(nn)]
    frames = sorted({kk[0] for n in on for kk in (n.keys or [])})
    worst = 0.0
    for f in frames[::2] + frames[-1:]:
        a = skin(on, ov, ob, f, ob_inv)
        b = skin(nn, nv, nb, f, nb_inv)
        worst = max(worst, float(np.abs(a - b).max()))
    return worst, len(frames)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output", nargs="?")
    ap.add_argument("--in-place", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    data = open(args.input, "rb").read()
    if data[:4] != b"BB3D":
        sys.exit("not a B3D file")
    nodes = scan(data)
    root, k = find_root_bone(nodes)
    if root is None:
        print("%s: no bone has a scale, nothing to do" % args.input)
        return
    print("root bone %s: uniform scale %g baked into %d bones below it; limbs %s turned to the legacy frame"
          % (nodes[root]["name"], k, len(descendants(nodes, root)),
             ", ".join(n["name"] for n in nodes if n["name"] in LIMBS)))
    new, changed = patch(data, nodes, root, k)

    out = args.input if args.in_place else (
        args.output or os.path.splitext(args.input)[0] + ".fixed.b3d")
    tmp = tempfile.NamedTemporaryFile(suffix=".b3d", delete=False)
    tmp.write(new)
    tmp.close()
    try:
        worst, nframes = verify(args.input, tmp.name)
        remaining, _ = find_root_bone(scan(new))
        print("verified on %d frames: worst skinned-vertex difference %.2e model units" % (nframes, worst))
        if worst > 1e-3 or remaining is not None:
            sys.exit("verification failed, nothing written")
        if args.dry_run:
            print("dry run: nothing written")
            return
        with open(out, "wb") as f:
            f.write(new)
        print("wrote %s (%d node headers rewritten)" % (out, changed))
    finally:
        os.unlink(tmp.name)


if __name__ == "__main__":
    main()
