"""Optional Linux/GCC replay acceleration for the V3.4 experiments only.

Use `with accelerated():` in a single-process, single-threaded research runner.
Only explicitly enrolled experiment instances use the compiled loop. The
production Plant class is never patched. No binary is distributed or cached.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import ctypes
from itertools import islice
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from .plant import (M_FE, M_FE2O3, M_FEOH3, M_ZN, M_ZNO, Kinetics, Plant,
                    conserved, feed_fluxes)

_factory = ContextVar("v34_replay_factory", default=None)


def enroll(process):
    """Use the optional replay subclass *before* resetting this research process."""
    cls = _factory.get()
    if cls is not None:
        if type(process.plant) is not Plant or process.plant._x is not None:
            raise ValueError("Expected a new V3.3 research process")
        process.plant = cls(process.plant.cfg, global_activity=process.plant.global_activity)


@contextmanager
def accelerated():
    """Opt into an equivalent 24-substep RK4 replay loop, with reference fallback."""
    with TemporaryDirectory(prefix="v34-replay-") as tmp:
        binary = str(Path(tmp).resolve() / "rk34.so")
        source = str(Path(__file__).with_name("rk34.c").resolve())
        subprocess.run(["gcc", "-std=c11", "-O3", "-ffp-contract=off", "-fno-builtin-pow",
                        "-fPIC", "-shared", source, "-o", binary, "-lm"], check=True)
        advance = ctypes.CDLL(binary).advance
        advance.argtypes = [ctypes.c_void_p] * 9
        advance.restype = ctypes.c_int
        reference = Plant.step_one_minute

        def step(plant, u):
            if (plant.substeps != 24 or plant.delay_steps < 24
                    or plant._x is None or plant._failure is not None):
                return reference(plant, u)
            q, j = feed_fluxes(plant.cfg, u, global_activity=plant.global_activity)
            k = Kinetics(plant.cfg, u, global_activity=plant.global_activity)
            params = np.array([k.kf, k.ks, k.kfe, k.hyd, k.red, k.ksp, k.passiv,
                               k.exponent, k.coverage, *k.activity, k.ka, k.kw, k.kz,
                               k.free, k.gamma, M_ZNO, M_FE2O3, M_FEOH3, M_ZN, M_FE],
                              dtype=np.float64)
            x, inv = np.array(plant._x, dtype=np.float64), np.array(plant._inv_v)
            v, mass = zip(*(zip(*islice(link, 24)) for link in plant._links))
            v, mass = np.array(v, dtype=np.float64), np.array(mass, dtype=np.float64)
            discharge, peak = np.zeros(11), np.zeros(1)
            if (x.shape != (3, 10) or j.shape != (3, 10) or q.shape != (3,)
                    or inv.shape != (3,) or params.shape != (22,)
                    or v.shape != (2, 24) or mass.shape != (2, 24, 10)):
                raise ValueError("Invalid physical replay buffer")
            arrays = x, j, q, inv, params, v, mass, discharge, peak
            if not advance(*(a.ctypes.data for a in arrays)):
                return reference(plant, u)
            k.max_residual = float(peak[0])
            plant._x = tuple(map(tuple, x.tolist()))
            for link, dv, packets in zip(plant._links, v.tolist(), mass.tolist()):
                link.extend(zip(dv, map(tuple, packets)))
            entered = conserved(j.sum(axis=0), q.sum())
            plant._input += entered
            plant._abs_input += np.abs(entered)
            plant._output += conserved(discharge[:10], discharge[10])
            plant.minute += 1
            return plant._diagnostics(k, float(discharge[10]))

        class ReplayPlant(Plant):
            step_one_minute = step

        token = _factory.set(ReplayPlant)
        try:
            yield ReplayPlant
        finally:
            _factory.reset(token)
