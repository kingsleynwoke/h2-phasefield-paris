"""Audit the local energy law, without altering the fatigue model."""
from path import *
from model import E,Y,T
def analyze(root):
    mesh=np.load(root/'run/mesh.npz')
    m=Model(mesh['x'],mesh['t'])
    h0=np.load(root/'run/preload.npz')['h']
    h=h0
    assert np.max(abs(h0[:,:,8]))==0.
    gate=Y**2/(2*E*(1-.3+.3**2))
    t_eff=T*q
    last=np.load(root/'run/last_accepted.npz')['h']
    ij=np.unravel_index(last[:,:,8].argmax(),last[:,:,8].shape)
    acc=np.zeros_like(h0[:,:,8])
    extents=[]
    err=0.
    for r in map(json.loads,(root/'run/trials.jsonl').read_text().splitlines()):
        if not (r['accepted'] and r['cycle']): continue
        assert r['cycle']==1 and r['right']<.5
        a=np.load(root/'run'/r['fields'])
        old=h
        h,_,_=material(m.strain(a['u0']),a['d0'][m.t]@N.T,old,1.,True)
        da=(np.maximum(h[:,:,7]-gate,0)-np.maximum(old[:,:,7]-gate,0))
        acc+=np.maximum(da,0)/t_eff
        err=max(err,float(abs(h[:,:,8]-acc).max()))
        extents.append(dict(time=r['t'],alpha=h[ij][7],A=acc[ij],F=fatigue(acc[ij]),increment=da[ij]/t_eff))
    assert np.array_equal(last,h) and err<1e-10
    net=np.maximum(np.maximum(h[:,:,7]-gate,0)-np.maximum(h0[:,:,7]-gate,0),0)/t_eff
    extra=acc-net
    return dict(gate=gate,T_eff=t_eff,Q0=G*q,max_error=err,points=acc.size,
        points_above_one=int(np.sum(acc>1)),points_above_10=int(np.sum(acc>10)),
        maximum_extra_above_net=float(extra.max()),monotone_at_selected=bool(min(x['increment'] for x in extents)>=0),
        selected_point=(N[ij[1]]@m.x[m.t[ij[0]]]).tolist(),preload_alpha=h0[ij][7],
        final_alpha=h[ij][7],final_A=h[ij][8],net_A=net[ij],final_Q=G*q*fatigue(h[ij][8]),history=extents)
if __name__=='__main__':write(Path(sys.argv[2]),analyze(Path(sys.argv[1])))
