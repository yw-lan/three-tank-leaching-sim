"""Mature-state handover and single-trajectory acquisition, independent of storage."""
import numpy as np

from ..accelerate34 import enroll
from ..env import make_env
from .behavior import Enhanced, Routine
from .design import H, N


def warmup_minutes(seed):
    """Uniform on the decision grid [72 h, 120 h); no pH-dependent selection."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError('seed must be a non-negative integer')
    return 5 * int(np.random.default_rng([35011, seed]).integers(864, 1440))


def mature(seed):
    """Keep physical, sensor and transport memory, start a new operator at handover."""
    env = make_env(warmup_min=warmup_minutes(seed), history_steps=H, episode_steps=N)
    enroll(env._process)  # no-op unless the caller opted into V3.4 acceleration
    env.reset(seed=seed)
    return env.snapshot()


def acquire(snapshot, seed, mode):
    """Return an allowlisted measured trajectory and separate diagnostics."""
    if mode not in ('rec', 'light'):
        raise ValueError('Unknown collection mode')
    controller = (Routine if mode == 'rec' else Enhanced)(seed)
    env, _, obs = snapshot.fork('exact')
    prior = obs['window'].copy()
    extra = 0
    for t in range(N):
        delta = controller.act(t, obs['window'])
        extra += int(bool(getattr(controller, 'extra', 0)))
        obs, _, _, _, _ = env.step(delta)

    audit = env.audit(include_truth=True)
    bal = env.material_balance()
    err = max(abs(v) for v in bal['relative'].values())
    if not (err < 1e-8 and bal['max_ph_residual'] < 1e-9
            and np.max(abs(audit['action'])) <= 12.000001):
        raise ArithmeticError(f'Physical check failed at seed {seed}')
    minute = audit['minute_measured']
    rows = np.vstack((prior, minute.reshape(N, 5, 8).mean(1)))
    transitions = env.transitions()
    np.testing.assert_array_equal(transitions['reward'], audit['reward'])
    measured = dict(rows=rows, minute=minute)
    for key in ('proxy_delta', 'tail_proxy_delta', 'tail_valid',
                'reward', 'terminated', 'truncated'):
        measured[key] = transitions[key]
    ph = audit['ph_true']
    stats = dict(seed=seed, mode=mode, warm=warmup_minutes(seed), extra=extra,
                 true=float(np.mean(abs(ph-3.25) <= .25) * 100),
                 meas=float(np.mean(abs(minute[:, 0]-3.25) <= .25) * 100),
                 mae=float(abs(ph-3.25).mean()), balance=float(err),
                 residual=float(bal['max_ph_residual']))
    return measured, stats
