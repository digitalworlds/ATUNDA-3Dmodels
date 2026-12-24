#!/usr/bin/env python3
"""
Build what index.html needs to browse the dataset: catalog.json and thumbs/.

    python3 tools/build_catalog.py            # run again after adding sequences

Every <move>/<sequence>.mseq.gz in the repo is listed in catalog.json and gets
thumbs/<move>/<sequence>.webp, a strip of 8 poses spread over the sequence.
Sequences named in tools/hidden.txt are marked as hidden, which keeps them out of
the listings unless their ID is typed.
Thumbnails that are already up to date are kept (--force redraws them all).

Requires: numpy, pillow (python3 -m pip install numpy pillow)
"""
import argparse
import gzip
import json
import os
import re
import struct
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parent.parent
HIDDEN = REPO / 'tools' / 'hidden.txt'
POSES = 8                 # index.html expects this many poses per strip
W, H, SS = 128, 160, 2    # size of one pose in pixels, and supersampling
LIGHT = np.array([0.35, 0.55, 0.76])    # unit vector towards the light


def read_header(fh):
    h = fh.read(64)
    if h[:4] != b'MSEQ':
        raise ValueError('not an MSEQ file')
    nv, nf, n = struct.unpack_from('<3I', h, 8)
    fps, step, ox, oy, oz = struct.unpack_from('<5f', h, 20)
    flags, = struct.unpack_from('<I', h, 40)
    return nv, nf, n, fps, step, np.array([ox, oy, oz]), flags


def read_poses(path):
    """Decode the file (layout: see ply2mseq.py) and keep POSES evenly spaced frames."""
    with gzip.open(path) as fh:
        nv, nf, n, _, step, origin, flags = read_header(fh)
        color = np.array([200, 200, 200.])
        if flags & 1:
            color = np.frombuffer(fh.read(nv * 4), np.uint8).reshape(nv, 4)[:, :3].mean(0)
        size = nf * 3 * (4 if flags & 2 else 2)
        faces = np.frombuffer(fh.read(size), '<u4' if flags & 2 else '<u2').reshape(nf, 3).astype(np.int64)
        fh.read(-size % 4)
        wanted = np.round((np.arange(POSES) + 0.5) / POSES * (n - 1)).astype(int).tolist()
        q = np.zeros(nv * 3, np.uint16)
        poses, m = {}, nv * 3
        for k in range(wanted[-1] + 1):
            b = np.frombuffer(fh.read(m * 2), np.uint8)
            z = b[:m].astype(np.uint16) | (b[m:].astype(np.uint16) << 8)
            q += (z >> 1) ^ (0 - (z & 1)).astype(np.uint16)      # zigzag, wraps mod 2^16
            if k in wanted:
                poses[k] = q.reshape(3, nv).T * step + origin
    return [poses[k] for k in wanted], faces, color


def draw(p, faces, color, scale):
    """Front view of one pose as an RGBA image: filled triangles, farthest first."""
    w, h = W * SS, H * SS
    a, b, c = (p[faces[:, i]] for i in range(3))
    nrm = np.cross(b - a, c - a)
    front = nrm[:, 2] > 0                                         # camera looks down -z
    nrm = nrm[front]
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    shade = 0.45 + 0.7 * np.clip((nrm * LIGHT).sum(1), 0, 1)
    rgb = np.clip(color * shade[:, None], 0, 255).astype(int)
    lo, hi = p.min(0), p.max(0)
    xy = np.stack([(p[:, 0] - (lo[0] + hi[0]) / 2) * scale + w / 2,
                   0.96 * h - (p[:, 1] - lo[1]) * scale], 1)
    tri = xy[faces[front]].reshape(-1, 6)
    order = np.argsort((a[:, 2] + b[:, 2] + c[:, 2])[front])
    # The body colour as background (alpha 0) keeps edges clean when scaled down.
    img = Image.new('RGBA', (w, h), (*color.astype(int).tolist(), 0))
    polygon = ImageDraw.Draw(img).polygon
    for t, f in zip(tri[order].tolist(), rgb[order].tolist()):
        polygon(t, fill=(*f, 255))
    return img.resize((W, H), Image.BOX)


def thumbnail(job):
    src, dst = job
    try:
        poses, faces, color = read_poses(src)
        size = np.array([np.ptp(p, axis=0) for p in poses]).max(0)
        scale = min(0.92 * H * SS / size[1], 0.94 * W * SS / size[0])
        strip = Image.new('RGBA', (W * POSES, H))
        for i, p in enumerate(poses):
            strip.paste(draw(p, faces, color, scale), (i * W, 0))
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix('.part')
        strip.save(tmp, 'WEBP', quality=72, method=3)
        tmp.replace(dst)
        return None
    except Exception as e:
        return f'{src.relative_to(REPO)}: {e}'


def natural(name):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', name)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--force', action='store_true', help='redraw every thumbnail')
    a = ap.parse_args()

    moves, jobs, errors = [], [], []
    hidden = set()
    if HIDDEN.exists():
        lines = (ln.split('#')[0].strip() for ln in HIDDEN.read_text().splitlines())
        hidden = {ln for ln in lines if ln}
    unknown = set(hidden)
    for d in sorted(REPO.iterdir()):
        if not d.is_dir() or d.name.startswith('.') or d.name in ('tools', 'thumbs'):
            continue
        takes = []
        for f in sorted(d.glob('*.mseq.gz'), key=lambda f: natural(f.name)):
            seq = f.name[:-len('.mseq.gz')]
            try:
                with gzip.open(f) as fh:
                    _, _, n, fps, *_ = read_header(fh)
            except Exception as e:
                errors.append(f'{d.name}/{f.name}: {e}')
                continue
            takes.append({'id': seq, 'frames': n, 'fps': round(fps, 3), 'bytes': f.stat().st_size})
            if f'{d.name}/{seq}' in hidden:
                takes[-1]['hidden'] = True
                unknown.discard(f'{d.name}/{seq}')
            dst = REPO / 'thumbs' / d.name / f'{seq}.webp'
            if a.force or not dst.exists() or dst.stat().st_mtime < f.stat().st_mtime:
                jobs.append((f, dst))
        if takes:
            moves.append({'name': d.name, 'takes': takes})
    if not moves:
        sys.exit(f'no <move>/<sequence>.mseq.gz files in {REPO}')

    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as pool:
        for i, err in enumerate(pool.map(thumbnail, jobs), 1):
            if err:
                errors.append(err)
            if i % 50 == 0 or i == len(jobs):
                print(f'thumbnails {i}/{len(jobs)}', flush=True)

    # One line per sequence keeps the file readable in diffs.
    rows = ',\n'.join('{"name": %s, "takes": [\n  %s\n]}' % (
        json.dumps(m['name']), ',\n  '.join(json.dumps(t) for t in m['takes'])) for m in moves)
    (REPO / 'catalog.json').write_text('{"moves": [\n' + rows + '\n]}\n')

    print(f'{len(moves)} moves, {sum(len(m["takes"]) for m in moves)} sequences in catalog.json, {len(hidden - unknown)} of them hidden')
    if unknown:
        print('warning: in hidden.txt but not found: ' + ', '.join(sorted(unknown)))
    if errors:
        print('problems:\n  ' + '\n  '.join(errors))
        sys.exit(1)


if __name__ == '__main__':
    main()
