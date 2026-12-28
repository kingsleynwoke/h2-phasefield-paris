"""History-updating nodal damage continuation. Each trial starts from the committed fields."""
from pathlib import Path
import numpy as np,sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v1a'))
from solve import Model,P,Retry,units,W,es,ell,mechanical,damage,N,material,fatigue,q,G
from experiment import record
from assembly import Mechanics

def advance(m,state,idx,F0,increase):
    u,d,old=state
    h=old
    history=[]
    goal=float(d[idx]+increase)
    p0=p=F0/P
    trace=[]
    result=dict(target=goal,increase=float(increase),converged=False,trace=trace)
    try:
        for j in range(1,81):
            v,w,info=mechanical(m,1.,old,P*p,True,u,d)
            raw,active,projected,its=damage(m,1.,w,state[1],d)
            err=max(float(abs(v-u).max()/(W*es)),float(abs(raw-d).max()),
                    float((abs(w-h).max(axis=(0,1))/units).max()))
            target_err=float(abs(goal-d[idx]))
            trace.append(dict(it=j,load=P*p,d=d[idx],change=err,target_error=target_err,projected=projected,**info))
            if err<1e-8 and projected<1e-9 and info['local']<1e-9 and target_err<1e-8:
                record(m,(v,d,w),state,info,P*p,1.)
                if info['force_error']>=1e-8: raise Retry('reaction error')
                result.update(converged=True,load=p*P,increment=p*P-F0,info=info,outer=j)
                return result,(v,d,w)
            residual=np.r_[raw-d,.2*(goal-raw[idx])]
            mapped=np.r_[raw,p+residual[-1]]
            history.append((residual,mapped))
            history=history[-6:]
            candidate=mapped
            if len(history)>1:
                dr,dy=[np.diff(np.vstack(x),axis=0).T for x in zip(*history)]
                corr=dy@np.linalg.lstsq(dr,residual,rcond=1e-8)[0]
                if np.linalg.norm(corr)<=50.*np.linalg.norm(residual):
                    candidate=mapped-corr
            d=np.clip(candidate[:-1],state[1],1.)
            d[m.collar]=0.
            p=float(np.clip(candidate[-1],p0-.08,p0+.08))
            u,h=v,w
        raise Retry('coupled iteration limit')
    except Retry as exc:
        result.update(reason=str(exc))
        return result,None

def node(m):
    pos=np.array([.25*W+ell/2,0.])
    idx=int(np.argmin(np.linalg.norm(m.x-pos,axis=1)))
    assert np.linalg.norm(m.x[idx]-pos)<1.e-10
    return idx

def at_load(F):
    return float(np.arccos(3.-4.*F/P)/(2.*np.pi)) if .5*P<=F<=P else None

def write(path,d):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False))
    tmp.replace(path)
