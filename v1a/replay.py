"""Audit recorded steps, including rejected trials. Reconstruct histories from the saved fields."""
import json,sys
from pathlib import Path
import numpy as np
root=Path(sys.argv[1])
if not __debug__: raise RuntimeError('Assertions required')
from model import Model,material,N,k,ell,P,W,Y,E,units,power,fatigue,es
from solve import zero,compare
mesh=np.load(root/'mesh.npz')
m=Model(mesh['x'],mesh['t'])
rows=[json.loads(line) for line in (root/'trials.jsonl').read_text().splitlines()]
u0,u1=zero(m),zero(m)
clock=0.
worst={}
rejected=[]
records=[]
reactions=[]
meta=json.loads((root/'v1.json').read_text())
assert meta['stage']=='V1A' and not meta['smoke'] and not meta['transport']
assert np.allclose(mesh['peak_force'],m.force,rtol=0.,atol=1.e-12)
assert np.array_equal(mesh['damage_collar'],m.collar) and np.array_equal(mesh['displacement_free'],m.free)
assert np.array_equal(mesh['quadrature'],N)
assert meta['theta']==.7930605251 and meta['k']==k
cycle_count=0
prev_preload=0.

for idx,row in enumerate(rows):
    assert 0<=row['halvings']<=10 and not row['transport']
    assert row['right']>row['left']
    if not row['accepted']:
        rejected.append([idx+1,row['cycle'],row['interval'],row['halvings'],row['reason']])
        continue
    trial=np.load(root/row['fields'])
    assert len(row['trials'])==2
    state=[]
    if not row['cycle']:
        assert row['dt']==0. and clock==0. and row['left']==prev_preload
        prev_preload=row['right']
    else:
        assert prev_preload==1. and row['cycle']==cycle_count+1
        assert abs(row['dt']-row['right']+row['left'])<1e-14
    Rpair=[]
    clock+=row['dt']
    assert abs(clock-row['t'])<1e-12
    F=P*(.75-.25*np.cos(2*np.pi*row['t'])) if row['cycle'] else P*row['right']/2
    for j,(scale,old) in enumerate([(1.,u0),(k,u1)]):
        info=row['trials'][j]
        assert info['change']<1e-8 and info['mechanical']<1e-10 and info['damage']<1e-9
        assert info['outer']==len(row['iterations'][j])<=80
        u=trial['u'+str(j)];d=trial['d'+str(j)]
        assert d.min()>=0 and d.max()<=1 and abs(d-old[1]).max()<=.05 and (d-old[1]).min()>=-1e-10
        assert np.all(d[m.collar]==0)
        h,_,err=material(m.strain(u),d[m.t]@N.T,old[2],scale,row['cycle']>0)
        assert np.isfinite(h).all() and (h[:,:,[4,5,6,8]]-old[2][:,:,[4,5,6,8]]).min()>=-1e-10
        assert err<1e-9
        if row['cycle']==0: assert h[:,:,8].max()==0.
        assert np.all(u[~m.free]==0.)
        # Independently sum internal forces directly from quadrature stresses.
        S=h[:,:,[9,10,12]]
        def assemble(stress,B):
            r=np.einsum('eji,eqj->ei',B,stress)*m.area[:,None]/3.
            return np.bincount(m.deg.ravel(),r.ravel(),minlength=len(u))
        f=assemble(S,m.B)
        applied=m.force*F/(P*scale)
        den=np.maximum(assemble(abs(S),abs(m.B))+abs(applied),1e-12)
        residual=float((abs(f-applied)/den)[m.free].max())
        K,rhs=m.damage(h,scale)
        w=np.clip(d-(K@d-rhs)/K.diagonal(),old[1],1.)
        w[m.collar]=0.
        dre=float(abs(w-d).max())
        R=-f[2*m.line+1].sum()
        Rpair.append(float(R))
        delta=abs(R*scale-F)/P
        assert residual<1e-7 and dre<1e-7 and delta<.002
        assert abs(R-row['trials'][j]['reaction'])/P<1.e-10
        assert m.lengths(d)[0]-m.lengths(old[1])[0]<=ell/4
        for key,v in [('free_residual',residual),('bound_residual',dre),('force_error',delta),('local',err)]:
            worst[key]=max(worst.get(key,0.),float(v))
        state.append((u,d,h))
    if (row['cycle']==0 and row['right']==1.) or (row['cycle'] and row['right'] in (.5,1.)):
        reactions.append(np.array(Rpair))
        if row['cycle'] and row['right']==1.:
            assert len(reactions)==3
            deltaR=float(abs(np.array(reactions[::2])/reactions[1]-.5).max())
            assert deltaR<=.002
            worst['ratio']=max(worst.get('ratio',0.),deltaR)
            reactions=reactions[-1:]
            cycle_count+=1
    fields=compare(m,state[0],state[1],u0,u1)
    fields['reaction']=float(abs(Rpair[0]-k*Rpair[1])/P)
    assert fields.keys()==row['errors'].keys()
    assert all(abs(v-row['errors'][key])<1e-10 and v<1e-5 for key,v in fields.items())
    u0,u1=state
    diff=np.max(abs(u0[2]-u1[2]*k**power)/units)
    err=max(diff,np.max(abs(u0[0]-k*u1[0]))/(W*es),np.max(abs(u0[1]-u1[1])))
    assert err<1.e-5 and max(row['errors'].values())<1.e-5
    worst['matched_fields']=max(worst.get('matched_fields',0.),float(err))
    worst['reported_all_fields']=max(worst.get('reported_all_fields',0.),max(row['errors'].values()))
    pt=m.x[np.argmax(u0[1])]
    records.append(dict(step=idx+1,cycle=row['cycle'],interval=row['interval'],time_s=clock,nominal_force=F,
                        d_max=u0[1].max(),location=pt.tolist(),A_max=u0[2][:,:,8].max(),
                        tip=m.lengths(u0[1])[0],change=row['trials'][0]['damage_step']))
if meta['state']!='RUNNING':
    assert len(records)==meta['accepted'] and len(rejected)==meta['rejected']
    assert cycle_count==meta['cycles'] and abs(meta['time_s']-clock)<1e-12
    if meta['state']=='PASS':
        assert cycle_count==10 and abs(clock-10.)<1e-12
        assert all(t[2][:,:,4].max()>0 and t[2][:,:,8].max()>0 for t in (u0,u1))
    elif (root/'last_accepted.npz').exists():
        saved=np.load(root/'last_accepted.npz')
        for suffix,case in zip(('','p'),(u0,u1)):
            for name,array in zip(('u','d','h'),case):
                assert np.array_equal(saved[name+suffix],array)
print(json.dumps(dict(completed_cycles=cycle_count,accepted=len(records),rejected=len(rejected),maxima=worst,
       last=records[-1],failures=rejected,accepted_steps=records),indent=2))
