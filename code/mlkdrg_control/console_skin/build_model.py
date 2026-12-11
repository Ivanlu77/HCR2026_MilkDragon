"""
Build model.bin, the robot drawing the console skin shows, from a URDF.

Made for the open XLeRobot model (github.com/Vector-Wangel/XLeRobot,
simulation/xlerobot, Apache-2.0), but it reads any URDF whose visuals
are binary STL meshes. Every link is placed by forward kinematics at the
joint angles in POSE (zero where not listed), and the meshes are thinned
by vertex clustering so the file stays small.

    python build_model.py <path to .urdf> [out]

File layout (little-endian): uint32 group count, then per group
uint32 kind, uint32 float count, float32 xyz triples (triangle soup, metres).
Kinds: 0 structure, 1 servo, 2 wheel, 3 camera.
"""
from pathlib import Path
import struct
import sys
import xml.etree.ElementTree as ET

import numpy as np

POSE = {}              # joint name -> radians
GRID = 0.0025          # clustering cell, metres


def kind_of(mesh_name):
    name = mesh_name.lower()
    if 'motor' in name or 'sts3215' in name:
        return 1
    if 'wheel' in name:
        return 2
    if 'camera' in name:
        return 3
    return 0


def rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def origin(node):
    out = np.eye(4)
    tag = node.find('origin') if node is not None else None
    if tag is not None:
        out[:3, :3] = rpy(*[float(v) for v in tag.get('rpy', '0 0 0').split()])
        out[:3, 3] = [float(v) for v in tag.get('xyz', '0 0 0').split()]
    return out


def axis_turn(axis, angle):
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    c, s, t = np.cos(angle), np.sin(angle), 1 - np.cos(angle)
    out = np.eye(4)
    out[:3, :3] = [[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                   [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                   [t * x * z - s * y, t * y * z + s * x, t * z * z + c]]
    return out


def read_stl(path):
    raw = path.read_bytes()
    count = struct.unpack_from('<I', raw, 80)[0]
    if 84 + 50 * count != len(raw):
        raise ValueError(f'{path.name}: not a binary STL')
    record = np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')])
    return np.frombuffer(raw, record, count, 84)['v'].astype(np.float64)


def thin(tris, cell):
    """Vertex clustering: snap to a grid, drop collapsed and duplicate faces."""
    flat = np.round(tris / cell).astype(np.int64).reshape(-1, 3)
    uniq, inverse = np.unique(flat, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    sums = np.zeros((len(uniq), 3))
    np.add.at(sums, inverse, tris.reshape(-1, 3))
    centres = sums / np.bincount(inverse, minlength=len(uniq))[:, None]
    faces = inverse.reshape(-1, 3)
    keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces = faces[keep]
    _, first = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    return centres[faces[np.sort(first)]]


def build(urdf):
    root = ET.parse(urdf).getroot()
    joints = {j.find('child').get('link'): j for j in root.findall('joint')}
    world = {}

    def link_pose(name):
        if name not in world:
            joint = joints.get(name)
            if joint is None:
                world[name] = np.eye(4)
            else:
                matrix = link_pose(joint.find('parent').get('link')) @ origin(joint)
                if joint.get('type') in ('revolute', 'continuous'):
                    axis = [float(v) for v in joint.find('axis').get('xyz').split()]
                    matrix = matrix @ axis_turn(axis, POSE.get(joint.get('name'), 0.0))
                world[name] = matrix
        return world[name]

    parts = {}
    for link in root.findall('link'):
        for visual in link.findall('visual'):
            mesh = visual.find('geometry/mesh')
            if mesh is None:
                continue
            path = urdf.parent / mesh.get('filename')
            scale = [float(v) for v in mesh.get('scale', '1 1 1').split()]
            matrix = link_pose(link.get('name')) @ origin(visual)
            tris = (read_stl(path) * scale) @ matrix[:3, :3].T + matrix[:3, 3]
            parts.setdefault(kind_of(path.name), []).append(thin(tris, GRID))
    return {kind: np.concatenate(tris) for kind, tris in sorted(parts.items())}


def main():
    urdf = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).with_name('model.bin')
    groups = build(urdf)
    everything = np.concatenate(list(groups.values())).reshape(-1, 3)
    print('bounds min', everything.min(0).round(3), 'max', everything.max(0).round(3))
    with out.open('wb') as file:
        file.write(struct.pack('<I', len(groups)))
        for kind, tris in groups.items():
            data = tris.astype('<f4').tobytes()
            file.write(struct.pack('<II', kind, len(data) // 4))
            file.write(data)
            print(f'kind {kind}: {len(tris)} triangles')
    print(f'{out}: {out.stat().st_size / 1e6:.2f} MB')


if __name__ == '__main__':
    main()
