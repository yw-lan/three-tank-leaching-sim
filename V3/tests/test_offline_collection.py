"""Golden regression fixtures from the V3.5c experiment, with no training files."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from V3.offline.behavior import Routine, Enhanced
from V3.offline.collection import warmup_minutes
from V3.offline.design import SIZES, TRAIN, VAL, TEST, plan
from V3.offline.generate import generate
from V3.offline.verify import inspect


class CollectionTests(unittest.TestCase):
    def test_frozen_design(self):
        self.assertEqual(len({s for s, _ in TRAIN} | set(VAL) | set(TEST)), 228)
        self.assertEqual(len(VAL), 12)
        self.assertEqual(len(TEST), 24)
        for n in SIZES:
            group = plan(n)
            self.assertEqual(group['train'], TRAIN[:n])
            self.assertEqual(sum(m == 'light' for _, m in group['train']), 3*n//8)
            self.assertTrue(all(m == 'rec' for _, m in group['valid'] + group['test']))
        official = {s for seq in plan().values() for s, _ in seq}
        self.assertFalse(any(s in official for seq in plan(smoke=True).values() for s, _ in seq))
        with self.assertRaises(ValueError):
            plan(24)

    def test_clock_selected_before_reset(self):
        for seed, m in zip((35910, 35915, 36001, 36501), (6860, 4635, 4510, 5020)):
            self.assertEqual(warmup_minutes(seed), m)
        for s in (True, -1, 1.5):
            with self.assertRaises(ValueError):
                warmup_minutes(s)

    def test_collectors_match_independent_legacy_action_streams(self):
        t = np.arange(-24, 1440)
        w = np.column_stack([3.25 + .0625*((t//18) % 9 - 4), 96 + (t//12) % 7 - 3,
                             37 + (t//9) % 2, *(np.full_like(t, k) for k in (23, 17, 1, 285, 135))])
        for actor, expected in (
            (Routine(35910), '899f3215ff766fd18feedeb6e53454c620d03c188c2ed01608006e4189438c2c'),
            (Enhanced(35910), '4da00058a7091f24693dec76357bc9743bcd83bb48f65c482cf437cd20c661bc'),
        ):
            du, extra = [], []
            for i in range(1440):
                du.append(actor.act(i, w[i:i+24]))
                if getattr(actor, 'extra', 0):
                    extra.append(i)
            self.assertEqual(hashlib.sha256(np.asarray(du, dtype='<f8').tobytes()).hexdigest(),
                             expected)
            if isinstance(actor, Enhanced):
                self.assertEqual(len(extra), 26)
                self.assertGreaterEqual(min(np.diff(extra)), 12)
                self.assertLessEqual(max(np.bincount(np.array(extra)//96)), 4)
            with self.assertRaises(ValueError):
                actor.act(0, w[:24])

    def test_no_overwrite_or_smoke_reference(self):
        with TemporaryDirectory() as d:
            with self.assertRaises(FileExistsError):
                generate(d)
            (Path(d)/'SMOKE').touch()
            with self.assertRaisesRegex(ValueError, 'smoke'):
                inspect(d, reference=True)
            with self.assertRaises(ValueError):
                generate(Path(d)/'absent', workers=0)
            self.assertFalse((Path(d)/'absent').exists())
