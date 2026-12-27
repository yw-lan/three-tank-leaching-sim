"""V3.5c split order, fixed before simulation and independent of outcomes."""
import csv
from pathlib import Path

SIZES = (16, 32, 48, 96, 192)
N = 1440  # 120 hours of five-minute decisions
H = 24    # 120 min measured history at handover


def _read():
    groups = {k: [] for k in ('train', 'valid', 'test')}
    with Path(__file__).with_name('split.csv').open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            values = groups[row['split']]
            if int(row['index']) != len(values) or row['mode'] not in ('rec', 'light'):
                raise ValueError('Invalid V3.5c manifest')
            values.append((int(row['seed']), row['mode']))
    train, valid, test = groups.values()
    if (len(train), len(valid), len(test)) != (192, 12, 24):
        raise ValueError('Incomplete split')
    if len({s for s, _ in train + valid + test}) != 228:
        raise ValueError('Repeated mother seed')
    if any(m != 'rec' for _, m in valid + test):
        raise ValueError('Evaluation collection must be routine')
    for i in range(0, len(train), 16):
        if sum(m == 'light' for _, m in train[i:i + 16]) != 6:
            raise ValueError('Invalid allocation within a 16-run block')
    return tuple(train), tuple(s for s, _ in valid), tuple(s for s, _ in test)


TRAIN, VAL, TEST = _read()


def plan(n=192, *, smoke=False):
    """Ordered training and evaluation arms; paired replacements are separate."""
    if n not in SIZES:
        raise ValueError(f'Choose a training size in {SIZES}')
    # The small integration test does not consume any official seed.
    if smoke:
        return dict(train=((36901, 'rec'), (36902, 'light')),
                    valid=((36903, 'rec'),), test=((36904, 'rec'),))
    return dict(train=TRAIN[:n], valid=tuple((s, 'rec') for s in VAL),
                test=tuple((s, 'rec') for s in TEST))
