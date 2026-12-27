"""Replay trained actors on paired, unseen mother seeds with the V3.4 plant."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
import json
from pathlib import Path

import numpy as np

from ..accelerate34 import accelerated
from .baseline import RUNS, action, load_actor
from .collection import mature
from .design import TEST, VAL
from .evaluate import rollout, write_csv
from .train import label


def _batch(args):
    models, cfg, seeds, hours, fast = args
    h = cfg['history_min']
    burn = 0 if h is None else 120
    methods = [('pi', 'ref', 0, 'pi'), ('routine', 'ref', 0, 'rec')]
    for pool in cfg['pools']:
        for init in cfg['inits']:
            for alg in (('IQL', 'BC') if cfg['bc'] else ('IQL',)):
                key = label(cfg['n'], pool, init, alg)
                w = load_actor(models/(key+'.npz'))
                methods.append((alg, pool, init, partial(action, w, history_min=h)))

    rows = []
    with (accelerated() if fast else nullcontext()):
        for seed in seeds:
            snapshot = mature(seed)
            for alg, pool, init, a in methods:
                scores = rollout(snapshot, seed, a, hours=hours, burn_min=burn,
                                 history_min=h or 120)
                rows.append(dict(seed=seed, n=cfg['n'], alg=alg, pool=pool,
                                 init=init, steps=cfg['steps'], hours=hours,
                                 history_min=h or 120, burn_min=burn, **scores))
            print(f'finished paired evaluation: {seed}', flush=True)
    return rows


def summarize(rows, *, reference=False):
    """All trajectories have equal duration. Each initialization has equal weight."""
    expected = json.loads(Path(__file__).with_name('reference.json').read_text(
        encoding='utf-8'))['closed']
    groups = {}
    for row in rows:
        key = row['alg'] if row['pool'] == 'ref' else (
            f"{row['n']}_{row['pool']}_{row['steps']}_{row['alg']}")
        groups.setdefault(key, []).append(row)
    results = {}
    for name, entries in groups.items():
        avg = {k: float(np.mean([r[k] for r in entries])) for k in expected['pi']}
        results[name] = avg
        print(f"{name}: true={avg['true']:.4f}%  measured={avg['meas']:.4f}%  "
              f"MAE={avg['mae']:.6f}  TV_flow/day={avg['tv_flow_true']:.3f}")
        if reference:
            if name not in expected:
                raise ValueError(f'No reference for {name}')
            for key, value in avg.items():
                np.testing.assert_allclose(value, expected[name][key], rtol=0, atol=1e-8,
                                           err_msg=f'V3.5c: {name} / {key}')
    return results


def benchmark(models, output, *, split='valid', hours=None, workers=1, fast=False,
              reference=False, seeds=None):
    models, output = Path(models), Path(output)
    if output.exists():
        raise FileExistsError(output)
    cfg = json.loads((models/'config.json').read_text(encoding='utf-8'))
    if cfg.get('schema') != 'V3.6' or not cfg.get('inits') or not cfg.get('pools'):
        raise ValueError('Missing model configuration')
    limit = 120 if cfg['history_min'] is None else 118
    hours = limit if hours is None else hours
    if not (1 <= hours <= limit and workers >= 1):
        raise ValueError(f'Choose 1..{limit} hours and at least one worker')
    if split not in ('test', 'valid'):
        raise ValueError('Choose test or valid')
    seeds = tuple(seeds) if seeds is not None else (TEST if split == 'test' else VAL)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Choose distinct evaluation seeds')
    if reference:
        if (seeds != TEST or hours != 120 or tuple(cfg['inits']) != RUNS
                or (cfg['n'], cfg['steps']) not in ((96, 6000), (192, 6000), (192, 12000))
                or (cfg['steps'] == 12000 and cfg['bc'])):
            raise ValueError('Reference requires TEST, 120 h, inits 11/22/33, '
                             '96 or 192 at 6000, or 192 at 12000 with --iql-only')
    count = min(workers, len(seeds))
    jobs = [(models, cfg, seeds[i::count], hours, fast) for i in range(count)]
    if count == 1:
        rows = _batch(jobs[0])
    else:
        with ProcessPoolExecutor(max_workers=count) as pool:
            rows = [r for batch in pool.map(_batch, jobs) for r in batch]
    rows.sort(key=lambda r: (r['seed'], r['pool'], r['alg'], r['init']))
    write_csv(output, rows)
    return summarize(rows, reference=reference)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('models', type=Path)
    p.add_argument('--output', required=True, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument('--split', choices=('valid', 'test'), default='valid')
    g.add_argument('--seeds', type=int, nargs='+', help='independent simulation seeds')
    p.add_argument('--hours', type=int)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--fast', action='store_true')
    p.add_argument('--reference', action='store_true')
    benchmark(**vars(p.parse_args()))


if __name__ == '__main__':
    main()
