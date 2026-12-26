"""Isolated research conditions for V2.2. Each link is a transport FIFO.
Call make_env(delay_min) BEFORE reset. No policy/observation/reward modifications.
"""
import math

from . import config, multi_rate_env

LEVELS=(2,10,20)

def make_config(delay_min=2):
    """Set the same positive transport time on 1→2 and 2→3, in minutes."""
    d=float(delay_min)
    if not math.isfinite(d) or d<=0 or not math.isclose(d*24,round(d*24),rel_tol=0.,abs_tol=1e-8) or round(d*24)<1:
        raise ValueError('Use a positive integer multiple of one 2.5 s integration step.')
    cfg=config.make_v22_2d_config()
    cfg.plant.ode_substeps=24
    cfg.plant.launder_delay_min=d
    return cfg

def make_env(delay_min=2):
    """Return the original MultiRateLeachEnv API and window. No hidden delay flag."""
    return multi_rate_env.MultiRateLeachEnv(make_config(delay_min))
