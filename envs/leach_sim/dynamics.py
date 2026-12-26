"""Additional research factor. Multiply tank time constants without editing V2.2.
Scaling volumes by r and each kinetic prefactor by 1/r makes the tank derivative
F/r for a given state and material stream. Steady roots of F=0 are unchanged.
The launder queues, instrument clock, integration step, reward and policy are untouched.
"""
from .research_env import make_config,multi_rate_env
from .leach_plant import ZhuyeThreeTankPlant
import math
RATE_KEYS=('k_zno_fast','k_zno_slow','k_feox_diss','k_fe_hyd','k_fe_rediss')
def config_for_study(delay_min=2,response_scale=1.):
    r=float(response_scale)
    if not math.isfinite(r) or r<=0:raise ValueError('response_scale must be positive and finite')
    cfg=make_config(delay_min)
    p=cfg.plant
    p.tank_volumes_m3=tuple(r*v for v in p.tank_volumes_m3)
    for name in RATE_KEYS:setattr(p,name,getattr(p,name)/r)
    return cfg

def make_study_env(delay_min=2,response_scale=1.):
    return multi_rate_env.MultiRateLeachEnv(config_for_study(delay_min,response_scale))
