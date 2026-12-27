"""Read-back checks, cross-file identity and frozen V3.5c array fingerprints."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .design import N, plan
from .reader import SHAPE, load_split, summary, transitions


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fingerprint(data):
    # Hash decompressed values, independent of ZIP compression and metadata.
    h = hashlib.sha256()
    for key in sorted(SHAPE):
        x = data[key]
        h.update(f'{key}/{x.shape}/{x.dtype}'.encode('ascii'))
        h.update(np.ascontiguousarray(x, dtype=x.dtype.newbyteorder('<')).data)
    return h.hexdigest()


def stats(data):
    ph = data['minute'][..., 0]
    return dict(episodes=len(ph), steps=len(ph) * N,
                good_minutes=int((abs(ph - 3.25) <= .25).sum()),
                measured_pct=float(100 * (abs(ph - 3.25) <= .25).mean()),
                mae=float(abs(ph - 3.25).mean()), reward=float(data['reward'].mean()),
                values_sha256=fingerprint(data))


def inspect(root, *, reference=False):
    """Validate even an original V3.5c bundle without new metadata."""
    root = Path(root)
    smoke = (root/'SMOKE').exists()
    if smoke and reference:
        raise ValueError('A smoke test is not a V3.5c data set')
    manifest = root/'manifest.json'
    meta = None
    if manifest.exists():
        meta = json.loads(manifest.read_text(encoding='utf-8'))
        expected = {'train.npz', 'valid.npz', 'test.npz', 'replacements.npz', 'pair_index.txt'}
        if set(meta['files']) != expected or meta['smoke'] != smoke:
            raise ValueError('Invalid file set or profile')
        for name, value in meta['files'].items():
            if digest(root/name) != value:
                raise ValueError(f'Checksum failed for {name}')

    results = {}
    for label in ('train', 'valid', 'test', 'regular'):
        data = (load_split(root, label) if label != 'regular'
                else load_split(root, regular=True))
        for index in range(len(data['rows'])):
            x = transitions(data, index)
            np.testing.assert_array_equal(x['window'][1:], x['next_window'][:-1])
            np.testing.assert_array_equal(x['window'][0], data['rows'][index, :24])
            np.testing.assert_array_equal(x['next_window'][-1], data['rows'][index, -24:])
            if len(x['reward']) != N:
                raise ValueError('Incomplete transition table')
        results[label] = stats(data)
        print(f'{label}: {summary(data)}', flush=True)
        del data

    n = results['train']['episodes']
    if meta is not None:
        groups = plan(192 if smoke else n, smoke=smoke)
        if (meta['groups'] != {g: [list(x) for x in seq] for g, seq in groups.items()}
                or meta['schema'] != 'V3.6' or meta['size'] != n):
            raise ValueError('Unrecognized or inconsistent split manifest')
    if reference:
        expected = json.loads(Path(__file__).with_name('reference.json').read_text(
            encoding='utf-8'))['data'][str(n)]
        for label, record in results.items():
            if record['values_sha256'] != expected[label]['values_sha256']:
                raise ValueError(f'{label}: numeric arrays differ from V3.5c. '
                                 'Check the simulator version, acceleration and NumPy build.')
        print('V3.5c: all measured data, labels and boundaries match exactly.')
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--reference', action='store_true',
                   help='require exact numeric equality with V3.5c on the reference platform')
    args = p.parse_args()
    inspect(args.root, reference=args.reference)


if __name__ == '__main__':
    main()
