"""Closed-loop loggers for the transport experiment.

No simulator imports. The only process inputs are completed measurements and
commands. Review notes are audit metadata, never policy training features.
"""
from dataclasses import dataclass
import numpy as np

N, HIST, SHIFT, DT = 1440, 20, 96, 5
TAGS=('pH3_meas','fa1_meas_m3h','fa2_meas_m3h','m1_meas_th','m2_meas_th','m3_meas_th','fsup_meas_m3h','fmix_meas_m3h')
MODES=('regular','explore')
ARMS=('hold','early','late','wide','close')
# Weighted offer proportions, before review interruptions. One draw per eligible opportunity.
PROBS=(.18,.12,.12,.29,.29)
LIMIT=12.
LO=np.array([20.,0.])
HI=np.array([175.,105.])
@dataclass(frozen=True)
class Shift:
    name:str
    threshold:float
    gain:float
    wait:int
    max_move:float
    target:float

STYLES=(Shift('measured',3.25,23.,3,8.,3.245),
        Shift('standard',2.8,25.,2,10.,3.255),
        Shift('responsive',2.4,27.,2,11.,3.27))

def tapes(seed):
    # Noise for the logger has a private stream. Same tapes for both policies and all delays.
    children=np.random.SeedSequence([620031,int(seed)]).spawn(2)
    shifts=np.random.default_rng(children[0]).permutation(np.repeat(np.arange(3),5))
    return np.repeat(shifts,SHIFT),np.random.default_rng(children[1]).random((N,14))

def feed(x):
    # Nominal feedforward, using flow tags only. No concentration or process state.
    return 132.8 + 4.27*(x[...,3:6].sum(-1)-41.) - (25/170)*(x[...,6]-285.) - (2.5/170)*(x[...,7]-135.)

def summarize(x,u,style):
    q=feed(x)
    now=.8*q[-1]+.2*q[-2]
    p=float(.8*x[-1,0]+.2*x[-2,0])
    trend=float(p-.5*(x[-4,0]+x[-5,0]))
    bias=float(np.clip(np.mean(u[-16:].sum(-1)-q[-16:]),-36.,36.))
    target=now+bias+style.gain*(p-style.target)+32.*np.clip(trend,-.22,.22)
    return dict(p=p,trend=trend,need=float(target-u[-1].sum()),feed=float(now),
                change=float(now-q[-4]),m1=float(x[-3:,3].mean()),m2=float(x[-1,4]),m3=float(x[-1,5]),
                sup=float(x[-1,6]),mix=float(x[-1,7]))

def project(cmd,last):
    v=np.maximum(np.maximum(last-LIMIT,LO),np.minimum(np.minimum(last+LIMIT,HI),cmd))
    if v[1]<.5:v[1]=0. if last[1]<=LIMIT else .5
    return v.astype(np.float32)

def route(a,c,amount,z):
    # Move one valve or share the correction. Prefer a comfortable rather than extreme split.
    goal_total=float(np.clip(a.sum()+amount,42.,265.))
    goal1=np.clip(.565*goal_total+18+1.1*(c['m1']-22.5)-.6*(c['m2']-18.5),max(2.1*c['m1'],.57*goal_total,goal_total-100),min(170.,goal_total-4))
    optimal=np.clip((goal1-a[0])/amount,0.,1.)
    frac=1. if z<.16 else 0. if z<.32 else float(optimal) if z<.76 else .60
    move1=round(frac*amount*2)/2
    lo=max(20.,2.0*c['m1'],.55*goal_total,goal_total-104,a[0]-LIMIT)
    hi=min(175.,goal_total,goal_total-a[1]+LIMIT,a[0]+LIMIT)
    if lo>hi or a[1]-LIMIT>goal_total-lo:
        return project(np.array([goal1,goal_total-goal1]),a)
    n1=float(np.clip(a[0]+move1,max(lo,goal_total-a[1]-LIMIT),min(hi,goal_total-a[1]+LIMIT)))
    return project(np.array([n1,goal_total-n1]),a)

def safe_pair(low,high,m1):
    return (low[0]>=max(20.,m1*2.05) and low[1]>=1. and high[0]<=173. and high[1]<=103.
           and high[1]<=.459*(low[0]+high[1]))

def commands(arm,base,side,amount):
    """18 completed intervals of proposed operation. All paired pulses finish within 90 min."""
    u=np.repeat(np.asarray(base,dtype=float)[None,:],18,axis=0)
    # Additional volume relative to hold = amplitude * 30 / 60.
    pulses={'hold':(), 'early':((0,6),),'late':((8,14),),
            'wide':((1,4),(13,16)), 'close':((5,8),(9,12))}
    for a,b in pulses[arm]:u[a:b,1]+=side*amount
    return u

class Logger:
    def __init__(self,mode):
        if mode not in MODES:raise ValueError(mode)
        self.mode=mode
        self.next_check=0
        self.available=5
        self.pending=None
        self.events=[]
        self.now=-1

    def _ordinary(self,t,c,u,style,z):
        p,need=c['p'],c['need']
        urgent=abs(need)>12 or abs(c['change'])>9 or p<2.87 or p>3.61
        if (t<self.next_check and not urgent) or abs(need)<style.threshold:
            return u,'observe'
        if not urgent and z[0]<.17:
            self.next_check=t+1
            return u,'wait'
        lim=12. if urgent else style.max_move
        portion=1. if urgent else .74+z[1]*.34
        delta=np.sign(need)*min(lim,max(2.,round(abs(need)*portion/2)*2))
        self.next_check=t+(1 if urgent else style.wait+int(z[2]<.48)+int(z[2]<.12))
        return route(u,c,delta,z[3]),'correct' if urgent else 'adjust'

    def _new(self,t,c,typ,base,seq,arm,side,amp,**extra):
        event=dict(id=len(self.events),start=t,kind=typ,arm=arm,side=int(side),amplitude=float(amp),
                   base=base.tolist(),initial=c.copy(),proposed=seq.tolist(),**extra)
        self.pending=event
        self.events.append(event)
        return event

    def _offer(self,t,c,base,z):
        # No cross-shift plans. No query of future plant values.
        room=min(SHIFT-t%SHIFT,N-t)
        if t<self.available or room<18 or self.mode!='explore':return
        if not (2.975<c['p']<3.535 and abs(c['trend'])<.125 and abs(c['need'])<8.5
                and abs(c['change'])<5.):return
        if z[4]>.265:return
        need=c['need']
        side=1 if need>=0 else -1
        if abs(need)<1.3:
            side=1 if c['p']>3.25 else -1
        # A temporary deviation on valve 1 and a return. Direction can vary only in an interior band.
        if z[5]<.55 and 3.08<c['p']<3.43 and abs(need)<5.5:
            amp=(4.,4.,6.,8.)[int(4*z[6])]
            if not safe_pair(base-[amp,0.],base+[amp,0.],c['m1']):return
            length=(4,5,5,5,6)[int(z[7]*5)]
            side=1 if z[8]<.5 else -1
            plan=np.repeat(base[None,:],length+3,axis=0)
            plan[:length,0]+=side*amp
            self._new(t,c,'return',base,plan,'temporary',side,amp,pulse_steps=length,
                      side_probability=.5,reviewed=False)
        elif z[5]<.75 and abs(need)>=2.5:
            # Two staged portions with varying interval, sharing or switching valves.
            part=3 if z[6]<.65 else 4
            gap=(1,2,3,5,7,9)[int(z[7]*6)]
            order=int(z[8]*3)
            if not safe_pair(base-part,base+part,c['m1']):return
            seq=np.repeat(base[None,:],gap+3,axis=0)
            seq[:gap]+=side*part*np.array([[1.,0.],[0.,1.],[.5,.5]])[order]
            seq[gap:]+=side*part
            self._new(t,c,'stair',base,seq,('one_first','two_first','share')[order],side,part,gap=gap)
        else:
            self._block(t,c,base,side,z,-1)

    def _block(self,t,c,base,side,z,parent):
        amp=(4.,4.,6.,6.,8.)[int(z[9]*5)]
        if not safe_pair(base-[0.,amp],base+[0.,amp],c['m1']):return False
        j=int(np.searchsorted(np.cumsum(PROBS),z[10],side='right'))
        arm=ARMS[j]
        self._new(t,c,'block',base,commands(arm,base,side,amp),arm,side,amp,
                  parent=parent,offer_probability=PROBS[j],moderate_review=bool(z[13]<.50))
        return True

    def _stop_reason(self,t,c,e,u):
        if t==e['start']:return ''
        before=e['initial']
        if c['p']<2.90 or c['p']>3.595:return 'band'
        if abs(c['feed']-before['feed'])>9. or abs(c['m3']-before['m3'])>3. or abs(c['mix']-before['mix'])>48. or abs(c['sup']-before['sup'])>42.:return 'material'
        if abs(c['trend'])>.16 or abs(c['p']-before['p'])>.26:return 'trend'
        base_gap=c['need']+u.sum()-sum(e['base'])
        if abs(base_gap)>13. or (e['kind']!='return' and base_gap*e['side']< -6.):return 'demand'
        return ''

    def decide(self,t,x,past,shift,z):
        if t!=self.now+1 or x.shape!=(20,8) or past.shape!=(20,2):raise ValueError('Nonsequential or malformed history')
        self.now=t
        style=STYLES[int(shift)]
        u=past[-1].astype(float)
        c=summarize(x.astype(float),past.astype(float),style)
        if self.pending is None:self._offer(t,c,u,z)
        e=self.pending
        if e is None:
            a,reason=self._ordinary(t,c,u,style,z)
            return a,-1,reason
        age=t-e['start']
        why=self._stop_reason(t,c,e,u)
        if why:
            # Release the unexecuted suffix now. Ordinary feedback can keep or replace this command.
            e.update(stop=t,status=why)
            self.pending=None
            self.available=t+7
            self.next_check=t
            a,_=self._ordinary(t,c,u,style,z)
            return a,e['id'],'revise'
        if e['kind']=='return' and age==e['pulse_steps']+1:
            # Observable recheck after five minutes at the original setting.
            step=1 if c['need']>=0 else -1
            if abs(c['need'])<1.:step=1 if c['p']>=3.25 else -1
            b=np.asarray(e['base'])+[step*(3. if z[11]<.5 else 4.),0.]
            if (abs(c['need'])>=.8 or abs(c['p']-3.25)>.05) and safe_pair(b,b,c['m1']):
                e['follow']=b.tolist()
            e['reviewed']=True
        # Review at a planned pulse onset. If the correction loses urgency,
        # reduce only the unexecuted amplitude, never rewriting the original offer.
        cmd=np.array(e['proposed'][age])
        adjusted=False
        if e['kind']=='block' and e['moderate_review'] and age>0 and 'shrink' not in e:
            begins=abs(cmd[1]-e['base'][1])>1. and abs(e['proposed'][age-1][1]-e['base'][1])<.1
            shift_signal=(c['feed']-e['initial']['feed'])*e['side']
            recovery=(c['p']-e['initial']['p'])*e['side']
            if begins and (shift_signal< -3.0 or recovery< -.075 or c['need']*e['side']< -2.5):
                e['shrink']=t
                adjusted=True
        a=cmd
        if 'shrink' in e:a[1]=e['base'][1]+.5*(cmd[1]-e['base'][1])
        if 'follow' in e:a=np.array(e['follow'])
        a=project(a,u)
        if age+1==len(e['proposed']):
            e.update(stop=t+1,status='complete')
            self.pending=None
            self.available=t+6
            self.next_check=t+1
            # If eligible, offer the next block at the next decision, using that decision's data.
        return a,e['id'],'shrink' if adjusted else ('review' if age else 'offer')

    def step(self,t,x,past,shift,z):
        if self.events and self.pending is None:
            e=self.events[-1]
            if (e['kind']=='return' and e.get('stop')==t and e['status']=='complete' and
                    'follow' in e and SHIFT-t%SHIFT>=18 and t%SHIFT!=0 and z[12]<.9):
                c=summarize(x.astype(float),past.astype(float),STYLES[int(shift)])
                side=int(np.sign(e['follow'][0]-e['base'][0]))
                if 2.975<c['p']<3.54 and abs(c['trend'])<.12 and -5.<side*c['need']<9.:
                    self._block(t,c,past[-1].astype(float),side,z,e['id'])
        return self.decide(t,x,past,shift,z)
