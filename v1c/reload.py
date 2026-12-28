"""One reload only after U1 has completed."""
from unload import *
def reload(folder,u1,out):
    assert __debug__ and not (out/'decision.json').exists()
    previous=json.loads((u1/'decision.json').read_text())
    assert previous['state']=='UNLOAD_COMPLETE' and previous['replayed']==len(previous['accepted'])
    out.mkdir(exist_ok=True,parents=True)
    rep=dict(state='RUNNING',accepted=[],rejected=[])
    z=np.load(folder/'h4_t24/mesh.npz')
    m=Model(z['x'],z['t'])
    m.fe=Mechanics(m)
    rep.update(assembly=m.fe.check(m),elastic=m.elastic_check())
    source=folder/'off'
    pre=json.loads((source/'off.json').read_text())
    state=zero(m)
    for row in pre['records']:
        state=reconstruct(m,state,source/('r%05d.npz'%row['i']),False)
    with unloading():
        for r in previous['accepted']:
            with np.load(u1/r['file']) as z:u,d=z['u'],z['d']
            h,_,_=law(m.strain(u),d[m.t]@N.T,state[2],1.,True)
            sol=(u,d,h)
            assert roots.audit(m,state,sol,r['force'],True)==r['audit']
            state=sol
    initial=state
    def trial(a,b,depth=0):
        nonlocal state
        val=load(b)
        assert load(a)<val
        meta=dict(left=a,right=b,depth=depth,force=val,trace=[])
        try:
            sol,info=step(m,state,1.,val,False,trace=meta['trace'])
            check=roots.audit(m,state,sol,val,False)
            assert check['ok'] and np.array_equal(sol[2][:,:,8],initial[2][:,:,8])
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
        meta.update(audit=check,file='step%04d.npz'%len(rep['accepted']))
        snapshot(out/meta['file'],sol)
        rep['accepted'].append(meta)
        write(out/'decision.json',rep)
        print('accepted',b,val,check['d_max'],check['A_away'],flush=True)
    times=.5*(1.-(1.-np.arange(25)/24)**1.45)
    try:
        for a,b in zip(times,times[1:]):trial(float(a),float(b))
    except Unresolved as e:rep['failure']=str(e)
    state=initial
    for r in rep['accepted']:
        sol=reconstruct(m,state,out/r['file'],False)
        assert roots.audit(m,state,sol,r['force'],False)==r['audit']
        state=sol
    good=rep['accepted'] and rep['accepted'][-1]['right']==.5
    rep.update(replayed=len(rep['accepted']),state='RELOAD_COMPLETE' if good else 'REVIEW')
    write(out/'decision.json',rep)
    print(rep['state'])
if __name__=='__main__':reload(*(Path(x) for x in sys.argv[1:]))
