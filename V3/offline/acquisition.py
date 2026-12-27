"""Independent worker shards for offline acquisition. No shared mutable plants."""
import csv
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from ..accelerate34 import accelerated
from .collection import acquire, mature
from .design import H


def _shard(jobs, path, fast):
    with (accelerated() if fast else nullcontext()):
        for seed, mode in jobs:
            snap = mature(seed)
            primary, stats = acquire(snap, seed, mode)
            entries = [(primary, stats)]
            if mode == 'light':
                other, stats_rec = acquire(snap, seed, 'rec')
                np.testing.assert_array_equal(primary['rows'][:H], other['rows'][:H])
                np.testing.assert_array_equal(primary['minute'][:, 3:], other['minute'][:, 3:])
                entries.append((other, stats_rec))
            for data, info in entries:
                stem = path / f"{seed}-{info['mode']}"
                np.savez(stem.with_suffix('.npz'), **data)
                with stem.with_suffix('.csv').open('w', encoding='utf-8', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(info))
                    writer.writeheader()
                    writer.writerow(info)
            print(f"completed {seed} ({mode})", flush=True)


def acquire_all(groups, path, workers=1, fast=False):
    """Collect one paired snapshot per mother seed. The caller owns the scratch dir."""
    if workers < 1:
        raise ValueError('workers must be positive')
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    jobs = [job for group in groups.values() for job in group]
    if len(set(s for s, _ in jobs)) != len(jobs):
        raise ValueError('Duplicate mother seed')
    # Start evaluation seeds early. Output is still packed in manifest order.
    jobs.reverse()
    count = min(workers, len(jobs))
    if count == 1:
        _shard(jobs, path, fast)
        return
    with ProcessPoolExecutor(max_workers=count) as pool:
        outputs = [pool.submit(_shard, jobs[i::count], path, fast) for i in range(count)]
        for f in outputs:
            f.result()
