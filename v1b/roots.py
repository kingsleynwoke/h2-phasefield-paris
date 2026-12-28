"""Two brackets, one immutable predecessor. Check force and projected damage at the common test load."""
from path import *

def audit(m,state,sol,F,fat=True):
    u,d,h=sol
    assert np.all(u[~m.free]==0.)
    h2,_,local=material(m.strain(u),d[m.t]@N.T,state[2],1.,fat)
    assert np.array_equal(h,h2)
    S=h[:,:,[9,10,12]]
    def assemble(B,S):
        F=np.einsum('eji,eqj->ei',B,S)*m.area[:,None]/3.
        return np.bincount(m.deg.ravel(),F.ravel(),minlength=len(u))
    applied=m.force*F/P
    fi=assemble(m.B,S)
    den=np.maximum(assemble(abs(m.B),abs(S))+abs(applied),1.e-12)
    residual=(abs(fi-applied)/den)[m.free].max()
    K,f=m.damage(h,1.)
    projected=np.clip(d-(K@d-f)/K.diagonal(),state[1],1.)
    projected[m.collar]=0
    reaction=-fi[2*m.line+1].sum()
    dr=abs(projected-d).max()
    info=dict(local=local,mechanical=residual,damage=dr,reaction=reaction)
    record(m,sol,state,info,F,1.)
    info['ok']=bool(residual<1e-10 and dr<1e-9 and info['force_error']<1e-8 and local<1e-9)
    return info

def directional(m,state,F,sol,v):
    u,d,h=sol
    K,b=m.damage(h,1.)
    R=K@d-b
    a=[]
    for e in [1.e-4,5.e-5,2.5e-5]:
        x=np.clip(d+e*v,state[1],1.)
        x[m.collar]=0.
        q=x-d
        _,hh,log=mechanical(m,1.,state[2],F,True,u,x)
        L,g=m.damage(hh,1.)
        a.append(float(q@(L@x-g-R)/(q@(K@q))))
    return dict(values=a,resolved=bool(min(abs(x) for x in a)>1.e-5 and min(a)*max(a)>0 and abs(a[-1]-a[-2])<=.05*abs(a[-1])))

def qualify(m,idx,old,rows,folder):
    start=rows[0]
    F0=start['load']
    assert start['d']==old[1][idx]
    points=[(0.,F0)]
    log=dict(pair=False,predecessor=start,probes=[],branches=[])
    def calc(inc):
        r,sol=advance(m,old,idx,F0,inc)
        log['probes'].append(r)
        write(folder/'probes.json',log)
        return r,sol
    def done(reason):
        log['reason']=reason
        write(folder/'probes.json',log)
        return {key:v for key,v in log.items() if key!='probes'}
    for row in rows[1:]:
        inc=row['d']-start['d']
        r,_=calc(inc)
        if not r['converged']:return done('Fixed-history probe unresolved')
        points.append((inc,r['load']))
    log['points']=points
    loads=[x[1] for x in points]
    peak=int(np.argmax(loads))
    if peak==0 or peak==4 or min(np.diff(loads[:peak+1]))<=1.e-4 or max(np.diff(loads[peak:]))>=-1.e-4:
        return done('Fixed-history turn absent or not resolved')
    F=.5*(max(loads[0],loads[-1])+loads[peak])
    log['target']=F
    brackets=[(p,r) for p,r in zip(points,points[1:]) if (p[1]-F)*(r[1]-F)<0]
    if len(brackets)!=2:return done('Two strict brackets not resolved')
    sols=[]
    for n,(lo,hi) in enumerate(brackets):
        samples=[(d,f-F) for d,f in (lo,hi)]
        entry=dict(bracket=[lo,hi],accepted=False)
        log['branches'].append(entry)
        for it in range(10):
            pairs=sorted(samples)
            (l,a),(r,b)=next((x,y) for x,y in zip(pairs,pairs[1:]) if x[1]*y[1]<0)
            inc=l-a*(r-l)/(b-a)
            if len(samples)>=3:
                x,y=np.array(sorted(samples,key=lambda v:abs(v[1]))[:3]).T
                roots=[float(t.real) for t in np.polynomial.Polynomial.fit(x,y,2).roots() if np.isreal(t) and l<t.real<r]
                if len(roots)==1:inc=roots[0]
            rr,sol=calc(inc)
            if sol is None:break
            delta=rr['load']-F
            if abs(delta)<1e-8:
                try:check=audit(m,old,sol,F)
                except Retry as e:
                    entry['reason']=str(e)
                    break
                entry.update(check=check,accepted=check['ok'],load_error=delta,control_d=sol[1][idx])
                if check['ok']:
                    sols.append(sol)
                    np.savez(folder/f'root_{n}.npz',u=sol[0],d=sol[1])
                break
            samples.append((inc,delta))
    if len(sols)!=2:return done('Two verified roots not recovered')
    delta=sols[1][1]-sols[0][1]
    log['separation']=float(abs(delta).max())
    log['pair']=log['separation']>1.e-4
    if log['pair']:
        v=np.maximum(delta,0.)
        v/=v.max()
        for sol,entry in zip(sols,log['branches']):
            try:entry['direction']=directional(m,old,F,sol,v)
            except Retry as e:entry['direction']=dict(resolved=False,reason=str(e))
    return done('Two numerical endpoints' if log['pair'] else 'Insufficient separation')
