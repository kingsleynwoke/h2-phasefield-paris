"""Single-step exploratory control. See WEIGHT.md."""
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
 dq=d[m.t]@solve.N.T
 g=1.e-6+.999999*(1.-dq)**2
 X=solve.N@m.x[m.t]
 ahead=X[:,:,0]>=end

 from unload import law
 import pair,model
 initial=u,d,h
 F=rise(.5625)
 results=dict(force=F,ok=False,trace=[])
 def weighted(e,D,old,scale,down):
  H,C,err=law(e,D,old,scale,down)
  H[:,:,8]=old[:,:,8]+g*(H[:,:,8]-old[:,:,8])
  return H,C,err
 saved=solve.material
 try:
  solve.material=weighted
  sol,info=step(m,initial,1.,F,True,trace=results['trace'])
  results['info']=info
  record(m,sol,initial,info,F,1.)
  v,z,w=sol
  H,_,err=model.material(m.strain(v),z[m.t]@solve.N.T,h,1.,False)
  H[:,:,8]+=g*np.maximum(pair.b(h,1.)-pair.b(H,1.),0.)/(pair.T*pair.q)
  diff=float(abs(H-w).max())
  assert diff<1e-10
  K,r=m.damage(H,1.)
  dd=np.clip(z-(K@z-r)/K.diagonal(),d,1.)
  dd[m.collar]=0
  projected=float(abs(dd-z).max())
  S=H[:,:,[9,10,12]]
  def assemble(B,S):
   a=np.einsum('eji,eqj->ei',B,S)*m.area[:,None]/3.
   return np.bincount(m.deg.ravel(),a.ravel(),minlength=len(v))
  f=assemble(m.B,S)
  y=m.force*(F/P)
  denom=np.maximum(assemble(abs(m.B),abs(S))+abs(y),1.e-12)
  mech=float((abs(f-y)/denom)[m.free].max())
  assert projected<1e-7 and mech<1e-7 and abs(-f[2*m.line+1].sum()-F)/P<.002
  results.update(ok=True,projected=projected,replay_mechanical=mech,difference=diff)
  np.savez(root/('weighted_'+name+'.npz'),u=v,d=z)
 except Retry as e: results['reason']=str(e)
 finally:solve.material=saved
 write(root/('weighted_'+name+'.json'),results)
 print(name,results['ok'],results.get('reason'),len(results['trace']),flush=True)
if __name__=='__main__':
 for k in ['diffuse','slit']:
  run(Path(sys.argv[1]),k,sys.argv[2])
