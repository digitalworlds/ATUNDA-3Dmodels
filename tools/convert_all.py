#!/usr/bin/env python3
"""
Run ply2mseq.py on every motion sequence in a folder of dance moves.

Expected input:                                        Output:
    <root>/Ethigi/IMG_2149 2/mesh_4d_individual/1/*.ply    <out>/ethigi/2149.mseq.gz
    <root>/<move>/<sequence>/mesh_4d_individual/1/*.ply    <out>/<move>/<sequence>.mseq.gz

Output names are tidied: move folders become lowercase, and sequences lose a
leading "IMG_" and a trailing " 2".

    python3 tools/convert_all.py /path/to/root             # writes into this repo
    python3 tools/convert_all.py /path/to/root -o /path/to/out --fps 25
    python3 tools/convert_all.py /path/to/root --dry-run   # only list what would be done

Source files are never changed. Sequences whose output is already newer than
their PLY files are skipped, so it is safe to re-run after adding new ones
(use --force to convert everything again, e.g. after changing --step or --fps).
A sequence that fails is reported and the rest still run.

Requires: numpy (python3 -m pip install numpy)
"""
import argparse
import importlib.util
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote

CONVERTER = Path(__file__).resolve().with_name('ply2mseq.py')
REPO = CONVERTER.parent.parent
GITHUB_LIMIT = 100 * 1024 * 1024    # GitHub rejects larger files


def subfolders(p):
    return sorted(d for d in p.iterdir() if d.is_dir() and not d.name.startswith('.'))


def clean_move(name):
    return name.lower()


def clean_seq(name):
    return re.sub(r' 2$', '', re.sub(r'^IMG_', '', name))


def convert(src, dst, step, fps):
    """Convert one sequence. Returns (ok, converter output)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temporary name so an interrupted run never leaves a broken file behind.
    tmp = dst.with_name(dst.name + '.part')
    try:
        r = subprocess.run([sys.executable, str(CONVERTER), str(src), '-o', str(tmp),
                            '--step', str(step), '--fps', str(fps)],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if r.returncode == 0:
            tmp.replace(dst)
        return r.returncode == 0, r.stdout.strip().splitlines()
    finally:
        tmp.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('root', type=Path, help='folder that contains the dance move folders')
    ap.add_argument('-o', '--out', type=Path, default=REPO, help='output folder (default: this repo)')
    ap.add_argument('--inner', default='mesh_4d_individual/1',
                    help='where the PLYs are inside each sequence folder (default: mesh_4d_individual/1)')
    ap.add_argument('--step', type=float, default=0.5, help='rounding in millimetres (default 0.5)')
    ap.add_argument('--fps', type=float, default=30.0, help='playback rate stored in the files (default 30)')
    ap.add_argument('--force', action='store_true', help='convert even if the output is up to date')
    ap.add_argument('--dry-run', action='store_true', help='list the work without converting')
    a = ap.parse_args()

    root = a.root.expanduser().resolve()
    out = a.out.expanduser().resolve()
    if not root.is_dir():
        sys.exit(f'not a folder: {root}')

    jobs, no_plys = [], []
    for move in subfolders(root):
        for seq in subfolders(move):
            src = seq / a.inner
            plys = [p for p in src.iterdir() if re.fullmatch(r'\d+\.ply', p.name)] if src.is_dir() else []
            if plys:
                jobs.append((move.name, seq.name, src, plys))
            elif (seq / Path(a.inner).parts[0]).is_dir():
                no_plys.append(f'{move.name}/{seq.name}')
    for name in no_plys:
        print(f'warning: {name} has no numbered .ply files in {a.inner}')
    if not jobs:
        sys.exit(f'nothing to convert: expected {root}/<move>/<sequence>/{a.inner}/00000000.ply\n'
                 'Pass the folder that contains the dance moves, not a dance move itself.')

    # Tidied names must stay unique, or one sequence would overwrite another.
    seen = {}
    for move, seq, _, _ in jobs:
        key = f'{clean_move(move)}/{clean_seq(seq)}'
        if key in seen:
            sys.exit(f'"{seen[key]}" and "{move}/{seq}" would both be written to {key}.mseq.gz; rename one of them')
        seen[key] = f'{move}/{seq}'

    if not a.dry_run and importlib.util.find_spec('numpy') is None:
        sys.exit(f'numpy is not installed for this Python ({sys.executable}). Install it with:\n'
                 f'    "{sys.executable}" -m pip install numpy')

    done = skipped = 0
    failed = []
    for i, (move, seq, src, plys) in enumerate(jobs, 1):
        label = f'[{i}/{len(jobs)}] {move}/{seq}'
        name = f'{clean_move(move)}/{clean_seq(seq)}'
        dst = out / f'{name}.mseq.gz'
        if not a.force and dst.exists() and dst.stat().st_mtime >= max(p.stat().st_mtime for p in plys):
            print(f'{label}: up to date, skipped')
            skipped += 1
            continue
        if a.dry_run:
            print(f'{label}: {len(plys)} frames -> {dst}')
            continue

        print(f'{label}: converting {len(plys)} frames...', flush=True)
        ok, log = convert(src, dst, a.step, a.fps)
        if not ok:
            failed.append(f'{move}/{seq}')
            print(f'    FAILED: {log[-1] if log else "unknown error"}')
            continue
        done += 1
        for line in log:
            if line.startswith(('warning:', 'note:')):
                print(f'    {line}')
        size = dst.stat().st_size
        src_size = sum(p.stat().st_size for p in plys)
        print(f'    {src_size / 1e6:.1f} MB -> {size / 1e6:.1f} MB   player.html?q={quote(name)}')
        if size > GITHUB_LIMIT:
            print('    warning: over 100 MB, GitHub will reject this file (try a larger --step)')

    if a.dry_run:
        return
    print(f'\n{done} converted, {skipped} up to date, {len(failed)} failed')
    if failed:
        print('failed: ' + ', '.join(failed))
        sys.exit(1)


if __name__ == '__main__':
    main()
