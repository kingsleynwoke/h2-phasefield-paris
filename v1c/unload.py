"""One prescribed unloading leg. Run in an isolated process, separate from the mesh study."""
from run_c import *
import model,solve,roots
from model import E,Y,T,k
from contextlib import contextmanager

def increment(old,new,down,scale=1.):
    if not down:return np.zeros_like(new)
    gate=(Y/scale)**2/(2*E*.79)
    return np.maximum(old-np.maximum(new,gate),0.)/(T*(q if scale==1. else 1.))

def law(strain,d,old,scale,down):
    h,C,err=model.material(strain,d,old,scale,False)
    h[:,:,8]=old[:,:,8]+increment(old[:,:,13],h[:,:,13],down,scale)
    return h,C,err

@contextmanager
def unloading():
    # solve.mechanical and roots.audit reference the material update in their modules.
    a,b=solve.material,roots.material
    try:
        solve.material=roots.material=law
        yield
    finally:
        solve.material,roots.material=a,b

def unit():
    v=np.array([0.,.1,1.,2.,4.])
    w=v[::-1].copy()
    assert not increment(v,w,False).any() and not increment(v,v,True).any()
    assert not increment(v,v+1,True).any()
    u=increment(v,w,True)
    mid=(v+w)/2
    checks=[abs(u[-1]-(4.-Y**2/(2*E*.79))/(q*T)),abs(u-increment(v/q,w/q,True,k)).max(),
            abs(u-increment(v,mid,True)-increment(mid,w,True)).max()]
    assert max(checks)<1e-10
    return list(map(float,checks))

def program(folder,out):
    assert __debug__ and not (out/'decision.json').exists()
    out.mkdir(exist_ok=True,parents=True)
    rep=dict(unit=unit(),state='RUNNING',accepted=[],rejected=[])
    z=np.load(folder/'h4_t24/mesh.npz')
    m=Model(z['x'],z['t'])
    m.fe=Mechanics(m)
    rep.update(assembly=m.fe.check(m),elastic=m.elastic_check())
    source=folder/'off'
    pre=json.loads((source/'off.json').read_text())
    assert pre['status']=='REACHED_PEAK' and len(pre['records'])==62
    state=zero(m)
    alt=np.zeros_like(state[2][:,:,8])
    F=0.
    for row in pre['records']:
        assert row['load']>F
        F=row['load']
        sol=reconstruct(m,state,source/('r%05d.npz'%row['i']),False)
        assert roots.audit(m,state,sol,F,False)['ok'] and np.max(np.abs(sol[2][:,:,8]))==0.
        if row['i']>8:alt+=increment(state[2][:,:,13],sol[2][:,:,13],True)
        state=sol
    assert abs(F-P)<1e-9
    peak=state
    free=~m.collar[m.t].any(axis=1)
    rep.update(frozen_max=float(alt[free].max()),frozen_points=int((alt[free]>0).sum()),peak_d=float(state[1].max()))
    write(out/'decision.json',rep)
    print(rep,flush=True)
    def audit_step(prior,sol,F):
        ck=roots.audit(m,prior,sol,F,True)
        assert ck['ok']
        old=prior[2];new=sol[2]
        gate=Y**2/(2*E*.79)
        diff=np.maximum(old[:,:,13]-gate,0)-np.maximum(new[:,:,13]-gate,0)
        err=float(abs((new[:,:,8]-old[:,:,8])-np.maximum(diff,0)/(q*T)).max())
        assert err<1e-10
        return ck,err
    def trial(a,b,depth=0):
        nonlocal state
        val=load(b)
        assert load(a)>val
        meta=dict(left=a,right=b,depth=depth,force=val,trace=[])
        try:
            sol,info=step(m,state,1.,val,True,trace=meta['trace'])
            check,err=audit_step(state,sol,val)
        except Retry as e:
            meta['reason']=str(e)
            rep['rejected'].append(meta)
            print('rejected',b,depth,str(e),flush=True)
            write(out/'decision.json',rep)
            if depth==10:raise Unresolved(str(e))
            mid=(a+b)*.5
            trial(a,mid,depth+1)
            trial(mid,b,depth+1)
            return
        state=sol
        meta.update(audit=check,error=err,file='step%04d.npz'%len(rep['accepted']))
        snapshot(out/meta['file'],sol)
        rep['accepted'].append(meta)
        write(out/'decision.json',rep)
        print('accepted',b,val,check['d_max'],check['A_away'],flush=True)
    with unloading():
        try:
            for j in range(8):trial(.5+j/16,.5+(j+1)/16)
        except Unresolved as e:rep['failure']=str(e)
        state=peak
        for r in rep['accepted']:
            with np.load(out/r['file']) as z:u,d=z['u'],z['d']
            h,_,_=law(m.strain(u),d[m.t]@N.T,state[2],1.,True)
            sol=(u,d,h)
            check,err=audit_step(state,sol,r['force'])
            assert check==r['audit']
            state=sol
    good=rep['accepted'] and rep['accepted'][-1]['right']==1. and state[2][free,:,8].max()>0 and state[2][free,:,4].max()>0
    rep.update(replayed=len(rep['accepted']),state='UNLOAD_COMPLETE' if good else 'REVIEW')
    write(out/'decision.json',rep)
    print(rep['state'])
if __name__=='__main__':program(Path(sys.argv[1]),Path(sys.argv[2]))
