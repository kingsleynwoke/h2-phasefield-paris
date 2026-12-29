"""One uncharged first unloading attempt per V1H peak geometry. Separate process per case."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v1h'))
import seed,model,solve,unload,pair
from seed import SeedModel,Mechanics,make_mesh,write,record,replay_one,step,rise,P,Retry,np,unloading
kind,side=sys.argv[2:4]
assert __debug__ and kind in ['slit','diffuse'] and side in ['up','down']
assert seed.dolfinx.__version__=='0.10.0'
out=Path(sys.argv[1])/(kind+'_'+side)
out.mkdir(parents=True,exist_ok=False)
# Set the scalar coefficients read by the constitutive kernel, damage matrix,
# unloading increment and independent replay in this one fresh process.
for module in [model,solve,unload,pair]:
 module.theta=0.
 module.q=module.by=module.k=1.
assert model.material.__globals__['by']==SeedModel.damage.__globals__['q']==1.
assert unload.increment.__globals__['q']==pair.replay_one.__globals__['q']==1.
assert abs(unload.increment(np.array([2.]),np.array([1.]),True,1.)[0]-1/model.T)<1e-12
x,t,stats=make_mesh(4,side)
m=SeedModel(x,t)
m.start(kind)
m.fe=Mechanics(m)
np.savez(out/'initial.npz',x=x,t=t,d=m.init[1],free=m.free)
r=dict(elastic=m.elastic_check(),assembly=m.fe.check(m),state='RUNNING',theta=0.,q=1.,by=1.,accepted=[])
state=m.init
forces=[float(P*.5*i/8) for i in range(1,9)]+[rise(t) for t in .5*(1.-(1.-np.arange(1,25)/24)**1.45)]+[rise(.5625)]
for i,F in enumerate(forces,1):
 down=i==33
 trace=[]
 info={}
 try:
  with unloading():sol,info=step(m,state,1.,F,down,trace=trace)
  record(m,sol,state,info,F,1.)
  state,ck=replay_one(m,state,sol[0],sol[1],F,1.,down,info)
  assert info['A_away']>0 if down else info['A_max']==0
  file=out/f'r{i:05}.npz'
  np.savez(file,u=sol[0],d=sol[1])
  r['accepted'].append(dict(i=i,force=F,info=info,audit=ck,sha256=seed.digest(file),trace=trace))
  if down:r['state']='ACCEPT'
 except Retry as e:
  r.update(state='REJECT' if down else 'NO_PEAK',rejection=dict(i=i,force=F,reason=str(e),trace=trace,info=info))
 write(out/'result.json',r)
 print(out.name,i,F,r['state'],flush=True)
 if r['state']!='RUNNING':break
