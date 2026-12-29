"""First unloading without fatigue. See OFF.md."""
from seed import *
import csv,os
def run(root,kind,side):
 name=kind+'_'+side
 folder=root/name
 with np.load(folder/'initial.npz') as z:m=SeedModel(z['x'],z['t'])
 m.start(kind)
 m.fe=Mechanics(m)
 u,d,h=m.init
 for j in range(1,33):
  p=folder/f'r{j:05}.json'
  a=get(p)
  assert a['ok'] and not a['key']['down'] and a['sha256']==digest(p.with_suffix('.npz'))
  with np.load(p.with_suffix('.npz')) as z:u=z['u'];d=z['d']
  h,_,err=solve.material(m.strain(u),d[m.t]@solve.N.T,h,1.,False)
  assert err<1e-9 and (h[:,:,8]==0).all()
 assert a['F']==P

 state=u,d,h
 results=dict(ok=False,accepted=[])
 try:
  for i in range(25,33):
   F=rise(.5+(i-24)/16)
   tr=[]
   sol,info=step(m,state,1.,F,False,trace=tr)
   record(m,sol,state,info,F,1.)
   state,audit=replay_one(m,state,sol[0],sol[1],F,1.,False,info)
   assert info['A_max']==0. and info['p_away']>0.
   p=root/f'off_{name}_{i}.npz'
   np.savez(p,u=state[0],d=state[1])
   results['accepted'].append(dict(force=F,phase=i,info=info,audit=audit,sha256=digest(p),trace=tr))
  assert abs(info['reaction']/P-.5)<.002
  results.update(ok=True)
 except Retry as e: results.update(reason=str(e),phase=i,trace=tr)
 write(root/('off_'+name+'.json'),results)
 print(name,results['ok'],results.get('reason'),len(results['accepted']),flush=True)
if __name__=='__main__':
 for k in ['diffuse','slit']:
  run(Path(sys.argv[1]),k,sys.argv[2])
