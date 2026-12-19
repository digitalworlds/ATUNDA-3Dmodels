#!/usr/bin/env python3
"""
Convert a folder of PLY frames (00000000.ply, 00000001.ply, ...) into one
compact, gzipped mesh-sequence file (.mseq.gz) for the web player.

Works when every frame has the same triangles and vertex colours and only the
vertex positions move (typical for 4D body captures / mesh fits).

    python3 tools/ply2mseq.py chokobodi                 # -> chokobodi.mseq.gz
    python3 tools/ply2mseq.py chokobodi -o out.mseq.gz --step 1.0 --fps 25

Requires: numpy

File layout (little endian, whole file gzipped)
-----------------------------------------------
header, 64 bytes:
  char[4]  magic "MSEQ"
  u32      version = 1
  u32      vertex count  (nv)
  u32      triangle count (nf)
  u32      frame count   (nframes)
  f32      fps
  f32      step   - quantisation step in model units
  f32[3]   origin - position of quantised value 0
  u32      flags  - bit0: has vertex colours, bit1: 32-bit indices
  u32[5]   reserved (0)
colours:   nv * 4 u8 (RGBA)                      if flags bit0
indices:   nf * 3 u16 (u32 if flags bit1), padded to a multiple of 4 bytes
frames:    nframes blocks of nv*3*2 bytes each:
  Positions are quantised to u16: q = round((p - origin) / step).
  Each frame stores d = q[frame] - q[frame-1] (q[-1] = 0), wrapped to 16 bits,
  zigzag-encoded, written component-planar (all x, all y, all z) and then
  split into byte planes: first all low bytes, then all high bytes.
"""
import argparse
import gzip
import re
import struct
import sys
from pathlib import Path

import numpy as np

PLY_TYPES = {
    'char': 'i1', 'int8': 'i1', 'uchar': 'u1', 'uint8': 'u1',
    'short': 'i2', 'int16': 'i2', 'ushort': 'u2', 'uint16': 'u2',
    'int': 'i4', 'int32': 'i4', 'uint': 'u4', 'uint32': 'u4',
    'float': 'f4', 'float32': 'f4', 'double': 'f8', 'float64': 'f8',
}


def read_ply(path):
    """Minimal binary PLY reader: returns positions (n,3) f4, colours (n,4) u1 or None, faces (m,3)."""
    data = path.read_bytes()
    end = data.find(b'end_header')
    if end < 0:
        raise ValueError(f'{path}: not a PLY file')
    body = data.index(b'\n', end) + 1
    lines = data[:body].decode('ascii', 'replace').splitlines()

    fmt = None
    elements = []  # [name, count, [(prop, type) | (prop, ('list', count_type, item_type))]]
    for ln in lines:
        tok = ln.split()
        if not tok:
            continue
        if tok[0] == 'format':
            fmt = tok[1]
        elif tok[0] == 'element':
            elements.append([tok[1], int(tok[2]), []])
        elif tok[0] == 'property':
            if tok[1] == 'list':
                elements[-1][2].append((tok[4], ('list', tok[2], tok[3])))
            else:
                elements[-1][2].append((tok[2], tok[1]))
    if fmt not in ('binary_little_endian', 'binary_big_endian'):
        raise ValueError(f'{path}: only binary PLY is supported (got {fmt})')
    bo = '<' if fmt == 'binary_little_endian' else '>'

    off = body
    pos = cols = faces = None
    for name, count, props in elements:
        if all(not isinstance(t, tuple) for _, t in props):
            dt = np.dtype([(p, bo + PLY_TYPES[t]) for p, t in props])
            arr = np.frombuffer(data, dt, count, off)
            off += dt.itemsize * count
            if name == 'vertex':
                pos = np.stack([arr['x'], arr['y'], arr['z']], 1).astype(np.float32)
                names = arr.dtype.names
                if all(c in names for c in ('red', 'green', 'blue')):
                    c = [arr['red'], arr['green'], arr['blue'],
                         arr['alpha'] if 'alpha' in names else np.full(count, 255)]
                    c = np.stack(c, 1)
                    if c.dtype.kind == 'f':
                        c = np.clip(c * 255 + 0.5, 0, 255)
                    cols = c.astype(np.uint8)
        elif name == 'face' and len(props) == 1:
            _, (_, ct, it) = props[0]
            # Fast path: every face is a triangle.
            dt = np.dtype([('n', bo + PLY_TYPES[ct]), ('i', bo + PLY_TYPES[it], 3)])
            arr = np.frombuffer(data, dt, count, off)
            if not (arr['n'] == 3).all():
                raise ValueError(f'{path}: only triangle meshes are supported')
            faces = arr['i'].astype(np.int64)
            off += dt.itemsize * count
        else:
            raise ValueError(f'{path}: unsupported element layout "{name}"')
    if pos is None or faces is None:
        raise ValueError(f'{path}: needs vertex and face elements')
    return pos, cols, faces


def frame_files(folder):
    files = sorted(p for p in folder.iterdir() if re.fullmatch(r'\d+\.ply', p.name))
    # stop at the first gap, matching how the player discovers frames
    out = []
    for i, p in enumerate(files):
        if int(p.stem) != int(files[0].stem) + i:
            print(f'warning: gap after {out[-1].name}; ignoring later files', file=sys.stderr)
            break
        out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folder', type=Path, help='folder with 00000000.ply, 00000001.ply, ...')
    ap.add_argument('-o', '--out', type=Path, help='output file (default: <folder>.mseq.gz next to the folder)')
    ap.add_argument('--step', type=float, default=0.5,
                    help='quantisation step in millimetres, assuming the PLY is in metres (default 0.5)')
    ap.add_argument('--fps', type=float, default=30.0, help='playback rate stored in the file (default 30)')
    a = ap.parse_args()

    folder = a.folder.resolve()
    files = frame_files(folder)
    if not files:
        sys.exit(f'no numbered .ply files in {folder}')
    out = a.out or folder.with_name(folder.name + '.mseq.gz')

    pos0, cols, faces = read_ply(files[0])
    nv, nf = len(pos0), len(faces)
    P = np.empty((len(files), nv, 3), np.float32)
    P[0] = pos0
    for i, f in enumerate(files[1:], 1):
        p, c, fc = read_ply(f)
        if len(p) != nv or not np.array_equal(fc, faces) or \
                (cols is not None and (c is None or not np.array_equal(c, cols))):
            sys.exit(f'{f.name}: triangles or colours differ from frame 0; '
                     'this format needs a fixed mesh (keep using the PLY folder for this one)')
        P[i] = p
        if (i + 1) % 100 == 0 or i + 1 == len(files):
            print(f'read {i + 1}/{len(files)} frames', file=sys.stderr)

    origin = P.min((0, 1)).astype(np.float64)
    extent = float((P.max((0, 1)) - origin).max())
    step = a.step / 1000.0
    if extent / step > 65535:
        step = extent / 65535
        print(f'note: step raised to {step * 1000:.3f} mm to fit 16 bits', file=sys.stderr)

    q = np.round((P - origin) / step).astype(np.int64).astype(np.uint16)
    d = np.diff(q, axis=0, prepend=np.zeros((1, nv, 3), np.uint16))   # wraps mod 2^16
    s = d.view(np.int16).astype(np.int32)
    z = ((s << 1) ^ (s >> 31)).astype(np.uint16)                        # zigzag
    planar = np.ascontiguousarray(z.transpose(0, 2, 1)).reshape(len(files), -1)  # x.., y.., z..
    b = planar.astype('<u2').view(np.uint8).reshape(len(files), -1, 2)
    frames = np.concatenate([b[:, :, 0], b[:, :, 1]], axis=1)          # lo plane, hi plane

    big = nv > 65535
    flags = (1 if cols is not None else 0) | (2 if big else 0)
    header = struct.pack('<4sIIIIff3fI5I', b'MSEQ', 1, nv, nf, len(files), a.fps, step,
                         *origin, flags, 0, 0, 0, 0, 0)
    assert len(header) == 64
    idx = faces.astype('<u4' if big else '<u2').tobytes()
    idx += b'\0' * (-len(idx) % 4)

    with gzip.open(out, 'wb', compresslevel=9) as fh:
        fh.write(header)
        if cols is not None:
            fh.write(cols.tobytes())
        fh.write(idx)
        fh.write(frames.tobytes())

    # report accuracy and size
    err = np.abs(q.astype(np.float64) * step + origin - P).max()
    src = sum(f.stat().st_size for f in files)
    print(f'{len(files)} frames, {nv} vertices, {nf} triangles')
    print(f'max position error: {err * 1000:.3f} mm (step {step * 1000:.3f} mm)')
    print(f'{src / 1e6:.1f} MB of PLY -> {out.stat().st_size / 1e6:.1f} MB  ({out})')


if __name__ == '__main__':
    main()
