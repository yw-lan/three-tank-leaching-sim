"""V2.8 timing policy only. Collection, file handling and dataset selection are separate."""
import numpy as np

from .policy import Logger, N, SHIFT, commands, safe_pair, tapes

ARMS=('hold','wide','close')
MIX=(.10,.45,.45)
def focus_tapes(seed):
    shifts,_=tapes(seed)
    rng=np.random.default_rng(np.random.SeedSequence([154910,int(seed)]))
    return shifts,rng.random((N,14))

class TimingLogger(Logger):
    """Offer an equal-command-cost pulse pair, or hold. No future look-ahead."""
    def __init__(self):
        super().__init__('explore')
    def _offer(self,t,c,base,z):
        if t<self.available or min(N-t,SHIFT-t%SHIFT)<18:return
        if abs(c['trend'])>=.125 or not (2.975<c['p']<3.535):return
        if abs(c['change'])>=5. or abs(c['need'])>=8.5 or z[4]>=.54:return
        amp=(4.,4.,6.,6.,8.)[int(z[9]*5)]
        if not safe_pair(base-[0.,amp],base+[0.,amp],c['m1']):return
        side=1 if c['need']>=0 else -1
        if abs(c['need'])<1.3:side=1 if c['p']>3.25 else -1
        # Conditional schedule assignment at the offer. No selection after rollout.
        j=int(np.searchsorted(np.cumsum(MIX),z[10],side='right'))
        arm=ARMS[j]
        self._new(t,c,'block',base,commands(arm,base,side,amp),arm,side,amp,
                  parent=-1,offer_probability=MIX[j],moderate_review=False)
    def _stop_reason(self,t,c,e,u):
        if t==e['start']:return ''
        past=e['initial']
        if c['p']<2.89 or c['p']>3.59:return 'band'
        if abs(c['feed']-past['feed'])>12 or abs(c['m3']-past['m3'])>3. or abs(c['mix']-past['mix'])>55. or abs(c['sup']-past['sup'])>56.:
            return 'material'
        if abs(c['trend'])>.20 or abs(c['p']-past['p'])>.31:return 'trend'
        gap=c['need']+u.sum()-sum(e['base'])
        if abs(gap)>16 or gap*e['side']< -10.:return 'demand'
        return ''
