"""Nonlinear V1 solver. Never advance an irreversible state on an iteration."""
from model import *

def zero(m):
    return (np.zeros(2*m.n),np.zeros(m.n),np.zeros((len(m.t),3,15)))

def mechanical(m,scale,old,force,fat,u,d):
    B=m.B
    f=m.force*(force/(P*scale))
    if abs(f[1::2].sum()-force/scale)>1e-10*P/scale:
        raise ArithmeticError("Boundary resultant does not match prescribed force")
    fe=getattr(m,"fe",None)
    free=m.free
    dq=d[m.t]@N.T
    def trial(u):
        h,C,local=material(m.strain(u),dq,old,scale,fat)
        S=h[:,:,[9,10,12]]
        def assemble(s,b):
            elem=np.einsum("eij,ei->ej",b,s.sum(axis=1))*(m.area/3)[:,None]
            return np.bincount(m.deg.ravel(),elem.ravel(),minlength=len(f))
        force_int=assemble(S,B) if fe is None else fe.force(S.mean(axis=1))
        denominator=np.maximum(assemble(abs(S),abs(B))+abs(f),1e-12)
        r=force_int-f
        return float(np.max((abs(r)/denominator)[free])),r,C,h,local,float(-force_int[2*m.line+1].sum())
    val=trial(u)
    for it in range(31):
        err,r,C,h,loc,reaction=val
        if err<1e-10:
            if abs(reaction*scale-force)/P>=.002: raise Retry("force balance")
            return u,h,dict(newton=it,mechanical=err,local=loc,reaction=reaction)
        if it==30: break
        K=(m.stiff(C) if fe is None else fe.stiffness(C))[free][:,free]
        du=np.zeros_like(u)
        du[free]=spsolve(K,-r[free],permc_spec="COLAMD")
        if not np.isfinite(du).all(): raise Retry("singular displacement solve")
        norm=np.linalg.norm(r[free])
        for ls in range(16):
            v=u+(2.**(-ls))*du
            try: new=trial(v)
            except Retry: continue
            if new[0]<1e-10 or np.linalg.norm(new[1][free])<norm:
                u,val=v,new
                break
        else: raise Retry(f"mechanical line search residual {err}")
    raise Retry(f"mechanical limit {err}")

def damage(m,scale,h,lo,d):
    K,f=m.damage(h,scale)
    diag=K.diagonal()
    def projected(x):
        y=x-(K@x-f)/diag
        fixed=(y<=lo)|(y>=1.)|m.collar
        z=np.clip(y,lo,1.)
        z[m.collar]=0.
        return float(np.max(abs(x-z))),fixed,z
    err,active,z=projected(d)
    current=err
    if current<1e-12: return d,active,current,0
    for it in range(1,31):
        free=~active
        v=z.copy()
        if free.any():
            v[free]=spsolve(K[free][:,free],f[free]-K[free][:,active]@v[active],
                            permc_spec="COLAMD")
        err,active,z=projected(v)
        if err<1e-12:
            candidate=np.clip(v,lo,1.)
            candidate[m.collar]=0.
            if projected(candidate)[0]<1e-11: return candidate,active,current,it
    raise Retry(f"damage limit {err}")

def step(m,state,scale,force,fat,debug=False,trace=None):
    u,d,old=state
    h=old
    history=[]
    nmech=ndam=0
    factors=(scale**power)/units
    for j in range(1,81):
        v,w,info=mechanical(m,scale,old,force,fat,u,d)
        raw,active,projected,its=damage(m,scale,w,state[1],d)
        nmech+=info['newton'];ndam+=its
        r=raw-d
        err=max(float(abs(v-u).max()*scale/(W*es)),float(abs(r).max()),
                float((abs(w-h).max(axis=(0,1))*factors).max()))
        if debug: print('outer',j,info,projected,err,d.max(),w[:,:,8].max(),flush=True)
        if trace is not None:
            trace.append(dict(outer=j,change=err,projected=projected,max_d=float(d.max()),
                update=float(abs(r).max()),A=float(w[:,:,8].max()),**info))
        if err<1e-8 and projected<1e-9 and info['local']<1e-9:
            info.update(outer=j,updates=nmech,active_updates=ndam,change=err,damage=projected)
            return (v,d,w),info
        # Accelerate only the damage map. Never extrapolate material histories.
        history.append((r,raw))
        history=history[-6:]
        candidate=raw
        if len(history)>1:
            dr,dy=[np.diff(np.vstack(x),axis=0).T for x in zip(*history)]
            coef=np.linalg.lstsq(dr,r,rcond=1e-8)[0]
            corr=dy@coef
            if np.linalg.norm(corr)<=50.*np.linalg.norm(r):
                candidate=raw-corr
        d=np.clip(candidate,state[1],1.)
        d[m.collar]=0.
        u,h=v,w
    raise Retry(f"outer limit {err}, projected residual {projected}")

def compare(m,h1,h2,old1,old2):
    u,d,h=h1
    v,b,w=h2
    diff=dict(zip(names,(abs(h-w*(k**power)).max(axis=(0,1))/units).tolist()))
    def mx(y): return float(np.max(abs(y)))
    diff.update(u=mx(u-k*v)/(W*es),strain=mx(m.strain(u)-k*m.strain(v))/es,
                d=mx(d-b),dg=mx(h[:,:,4]-old1[2][:,:,4]-k*(w[:,:,4]-old2[2][:,:,4]))/es,
                U=mx(h[:,:,13]+.15*h[:,:,5]-q*(w[:,:,13]+.15*w[:,:,5]))/ws,
                F=mx(fatigue(h[:,:,8])-fatigue(w[:,:,8])),
                Q=mx(q*fatigue(h[:,:,8])-k*k*fatigue(w[:,:,8])))
    return diff
