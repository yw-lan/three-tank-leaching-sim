"""Train measured-only V3.5c IQL / matched BC. There is no simulator rollout here."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from .baseline import HIST, RUNS, STEPS, pack, save_actor, train
from .design import SIZES
from .evaluate import write_csv
from .reader import load_split


def label(n, pool, init, alg):
    return f'{n}_{pool}_{init}_{alg}'


def _fit(job):
    root, dest, pool, n, init, steps, history, bc = job
    x = pack(load_split(root, n=n, regular=pool == 'rec'), history_min=history)
    actor, clone, log = train(x, init, steps=steps, also_bc=bc)
    save_actor(dest/(label(n, pool, init, 'IQL')+'.npz'), actor)
    if bc:
        save_actor(dest/(label(n, pool, init, 'BC')+'.npz'), clone)
    print(f'{pool}  init={init}  updates={steps}  transitions={len(x)}', flush=True)
    return [dict(pool=pool, init=init, **row) for row in log]


def fit(root, out, *, n=192, pools=('rec', 'mix'), inits=RUNS, steps=STEPS,
        history_min=None, bc=True, workers=1):
    root, out = Path(root), Path(out)
    if out.exists():
        raise FileExistsError(out)
    if not inits or min(inits) < 0 or len(set(inits)) != len(inits):
        raise ValueError('Specify unique nonnegative initialization seeds')
    if not pools or set(pools) - {'rec', 'mix'} or len(pools) != len(set(pools)):
        raise ValueError('Use rec, mix or both once')
    if not 1 <= workers <= 4:
        raise ValueError('Choose 1..4 training workers, allowing 1 GB RAM each')
    config = dict(n=n, pools=list(pools), inits=list(inits), steps=steps, bc=bc,
                  history_min=history_min, schema='V3.6')
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix='.train-') as tmp:
        dest = Path(tmp)/'models'
        dest.mkdir()
        jobs = [(root, dest, p, n, s, steps, history_min, bc) for p in pools for s in inits]
        if workers == 1:
            logs = list(map(_fit, jobs))
        else:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                logs = list(executor.map(_fit, jobs))
        write_csv(dest/'training.csv', [row for log in logs for row in log])
        (dest/'config.json').write_text(json.dumps(config, indent=2)+'\n', encoding='utf-8')
        if out.exists():
            raise FileExistsError(out)
        dest.rename(out)
    return config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, help='generated data directory')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--size', type=int, choices=(2, *SIZES), default=192)
    p.add_argument('--pools', choices=('mix', 'rec'), nargs='+', default=['rec', 'mix'])
    p.add_argument('--inits', type=int, nargs='+', default=RUNS)
    p.add_argument('--steps', type=int, default=STEPS)
    p.add_argument('--iql-only', action='store_true')
    p.add_argument('--history-min', type=int, choices=HIST,
                   help='72-feature matched ablation only. Omit for main 54-feature model')
    p.add_argument('--workers', type=int, default=1)
    a = p.parse_args()
    fit(a.root, a.out, n=a.size, pools=a.pools, inits=a.inits, steps=a.steps,
        history_min=a.history_min, bc=not a.iql_only, workers=a.workers)


if __name__ == '__main__':
    main()
