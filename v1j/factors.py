"""One diffuse geometry per process. See PROTOCOL.md for CSF bit order."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v1h'))
from seed import *
import model,unload,pair
root=Path(sys.argv[1])
side=sys.argv[2]
cs=sys.argv[3]
assert __debug__ and dolfinx.__version__=='0.10.0' and side in ('up','down') and cs in ('00','10','01','11')
out=root/'jtest'/(cs+'_'+side)
out.mkdir(parents=True,exist_ok=False)
case='diffuse_'+side
old=root/('htest' if cs=='11' else 'itest')/case if cs in ('00','11') else None
q=1-.89*.7930605251
qc=q if cs[0]=='1' else 1.
by=1-.15*.7930605251 if cs[1]=='1' else 1.
model.q=qc
model.by=by
assert model.material.__globals__['by']==by and SeedModel.damage.__globals__['q']==qc
def set_threshold(bit):
 f=q if bit=='1' else 1.
 unload.q=pair.q=f
 assert unload.increment.__globals__['q']==pair.replay_one.__globals__['q']==f
 assert abs(unload.increment(np.array([2.]),np.array([1.]),True,1.)[0]-1/(f*model.T))<1e-12
set_threshold('0')
x,t,_=make_mesh(4,side)
m=SeedModel(x,t)
m.start('diffuse')
m.fe=Mechanics(m)
rep=dict(cs=cs,side=side,qc=qc,by=by,elastic=m.elastic_check(),assembly=m.fe.check(m),peak=[],attempts={})
state=m.init
if old:
 with np.load(old/'initial.npz') as z:
  assert np.array_equal(z['t'],t) and np.array_equal(z['x'],x) and np.array_equal(z['d'],state[1])
else:np.savez(out/'initial.npz',x=x,t=t,d=state[1],free=m.free)
forces=[float(P*.5*i/8) for i in range(1,9)]+[rise(t) for t in .5*(1.-(1.-np.arange(1,25)/24)**1.45)]
for i,F in enumerate(forces,1):
 tr=[]
 if old:
  data=old/f'r{i:05}.npz'
  row=get(data.with_suffix('.json')) if cs=='11' else get(old/'result.json')['accepted'][i-1]
  assert row['sha256']==digest(data) and abs(row.get('F',row.get('force'))-F)<1e-10
  info=row['info']
  with np.load(data) as z:u,d=z['u'],z['d']
 else:
  with unloading():sol,info=step(m,state,1.,F,False,trace=tr)
  record(m,sol,state,info,F,1.)
  u,d=sol[:2]
  data=out/f'r{i:05}.npz'
  np.savez(data,u=u,d=d)
 state,ck=replay_one(m,state,u,d,F,1.,False,info)
 assert info['A_max']==0.
 rep['peak'].append(dict(i=i,force=F,sha256=digest(data),audit=ck,info=info,trace=tr))
 print(out.name,i,'replay' if old else 'solve',flush=True)
write(out/'result.json',rep)
for bit in ('0','1'):
 if old and bit==cs[0]:continue
 set_threshold(bit)
 tr=[];info={}
 F=rise(.5625)
 r=dict(qf=pair.q,load=F,ok=False,trace=tr)
 try:
  with unloading():sol,info=step(m,state,1.,F,True,trace=tr)
  record(m,sol,state,info,F,1.)
  check,ck=replay_one(m,state,sol[0],sol[1],F,1.,True,info)
  assert info['A_away']>0 and info['p_away']>0
  file=out/('drop'+bit+'.npz')
  np.savez(file,u=sol[0],d=sol[1])
  r.update(ok=True,sha256=digest(file),audit=ck)
 except Retry as e:r.update(reason=str(e))
 r['info']=info
 rep['attempts'][cs+bit]=r
 write(out/'result.json',rep)
 print(out.name,bit,r['ok'],r.get('reason'),flush=True)
