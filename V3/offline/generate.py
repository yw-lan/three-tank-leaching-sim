"""Build a complete V3.6 data directory without changing the V3.4 simulator."""
from __future__ import annotations

import argparse
import csv
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .acquisition import acquire_all
from .design import SIZES, plan
from .reader import SHAPE
from .verify import digest, inspect


def pack_split(work, jobs, output):
    # Build one split at a time. Never serialize the simulator's audit dict.
    arrays = {}
    for i, (seed, mode) in enumerate(jobs):
        path = work / f'{seed}-{mode}.npz'
        with np.load(path, allow_pickle=False) as f:
            if set(f.files) != set(SHAPE):
                raise ValueError(f'Unexpected fields from {path}')
            for key in SHAPE:
                x = f[key]
                if i == 0:
                    arrays[key] = np.empty((len(jobs), *x.shape), dtype=x.dtype)
                if x.shape != SHAPE[key] or x.dtype != arrays[key].dtype:
                    raise ValueError(f'Unexpected {key} from {path}')
                arrays[key][i] = x
    np.savez_compressed(output, **arrays)


def package(groups, work, target, *, smoke, fast):
    """Assemble measured splits, audit summaries and provenance, then read back."""
    work, target = Path(work), Path(target)
    target.mkdir(parents=True, exist_ok=False)
    if smoke:
        (target / 'SMOKE').write_text('Integration check only.\n', encoding='ascii')
    idx = [i for i, (_, mode) in enumerate(groups['train']) if mode == 'light']
    np.savetxt(target / 'pair_index.txt', idx, fmt='%d')
    paired = [(groups['train'][i][0], 'rec') for i in idx]
    files = {'pair_index.txt': digest(target / 'pair_index.txt')}
    audit = []
    for split, jobs in {**groups, 'replacements': paired}.items():
        path = target / f'{split}.npz'
        pack_split(work, jobs, path)
        files[path.name] = digest(path)
        for i, (seed, mode) in enumerate(jobs):
            with (work / f'{seed}-{mode}.csv').open(encoding='utf-8', newline='') as f:
                row, = csv.DictReader(f)
            if (int(row['seed']), row['mode']) != (seed, mode):
                raise ValueError('Acquisition and split manifest disagree')
            audit.append(dict(split=split, index=i, **row))

    # Simulation-only quantities are kept separate, never returned by load_split.
    (target/'audit').mkdir()
    with (target/'audit'/'episodes.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(audit[0]))
        w.writeheader()
        w.writerows(audit)
    manifest = dict(schema='V3.6', simulator='V3.4', size=len(groups['train']),
                    smoke=smoke, fast=fast, python=platform.python_version(),
                    numpy=np.__version__, groups=groups, files=files)
    (target/'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    results = inspect(target)
    (target/'summary.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    return results


def generate(out, *, n=192, workers=1, fast=False, smoke=False):
    """Publish only a complete run. Never replace a user's existing directory."""
    out = Path(out).absolute()
    if out.exists():
        raise FileExistsError(f'Output exists, choose a new path: {out}')
    groups = plan(n, smoke=smoke)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix='.v36-') as tmp:
        work, target = Path(tmp)/'work', Path(tmp)/'bundle'
        acquire_all(groups, work, workers=workers, fast=fast)
        results = package(groups, work, target, smoke=smoke, fast=fast)
        if out.exists():
            raise FileExistsError(out)
        target.rename(out)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--size', type=int, choices=SIZES, default=192)
    group.add_argument('--smoke', action='store_true', help='2/1/1 independent integration check')
    p.add_argument('--workers', type=int, default=1, help='independent processes')
    p.add_argument('--fast', action='store_true', help='opt in to the original Linux/GCC V3.4 kernel')
    args = p.parse_args()
    generate(args.out, n=args.size, workers=args.workers, fast=args.fast, smoke=args.smoke)
    print(f'Complete: {args.out}')


if __name__ == '__main__':
    main()
