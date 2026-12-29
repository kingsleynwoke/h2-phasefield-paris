"""Exploratory restart after damage iteration failure. Keep the failed parent."""
from extended import *
from cycle import diagnostics
import shutil
standard=solve.damage
events=[]
def fallback(z,scale,h,lo,d):
 try:return standard(z,scale,h,lo,d)
 except m.Retry as e:
  if not str(e).startswith('damage limit'):raise
  why=str(e)
 K,f=z.damage(h,scale);diag=K.diagonal()
 def projection(x):
  v=np.clip(x-(K@x-f)/diag,lo,1.)
  v[z.collar]=0
  return v
 initial=abs(d-projection(d)).max()
 # Bound eigenvalues of diagonally scaled operator by absolute row sums.
 omega=1/np.max(np.asarray(abs(K).sum(axis=1)).ravel()/diag)
 x=d.copy()
 for count in range(1,8193):
  x=np.clip(x-omega*(K@x-f)/diag,lo,1.)
  x[z.collar]=0.
  if count in (32,128,512,2048,8192):
   try:y,active,_,it=standard(z,scale,h,lo,x)
   except m.Retry:continue
   err=max(abs(y-projection(y)))
   assert err<1e-11
   events.append(dict(reason=why,smoothing=count,omega=omega,projected=err))
   return y,active,initial,it+count
 raise m.Retry('unresolved damage solve')
solve.damage=fallback
def retry(parent,dest):
 first=json.loads((parent/'history.json').read_text())
 assert first['status']=='REJECT' and 'damage limit' in first['reason']
 mesh=Path(first['source']);z0=json.loads((mesh/'air.json').read_text())
 n=z0['n'];z,ck=build(z0['j'],z0['side']);assert ck['ok']
 def read(f):
  with np.load(f) as data:return (data['u'].astype(np.longdouble),data['d'],data['h'])
 def surface(d):
  de=d[z.t]
  return z.area@(((de@m.N.T)**2).mean(axis=1)/ell+ell*np.einsum('ei,eij,ej->e',de,z.grad2,de))
 g0=surface(read(mesh/'state5.npz')[1])
 start=first['cycle'];dest=dest/mesh.name;dest.mkdir(parents=True,exist_ok=False)
 for k in range(3,start):
  for i in [n,2*n]:
   f=parent/f'state{k}_{i}.npz';shutil.copyfile(f,dest/f.name)
 log=dict(status='RUNNING',source=str(mesh),parent=str(parent),checks=ck,start=first['start'],steps=first['steps'][:2*n*(start-3)],events=events)
 state=read(mesh/'state5.npz' if start==3 else parent/f'state{start-1}_{2*n}.npz')
 base=diagnostics(z,state,state,.5*P,False)
 assert abs(base['total']-(log['steps'][-1] if log['steps'] else log['start'])['total'])<1e-10
 tip=base['advance']
 def write():
  (dest/'tmp').write_text(json.dumps(log,indent=2,default=float,allow_nan=False));(dest/'tmp').replace(dest/'history.json')
 write();ramp=np.arange(1,n+1)/n
 for k in range(start,7):
  prev=base['total']
  for i,F in enumerate(.5*P*np.r_[1+ramp,2-ramp],1):
   trace=[]
   try:
    proposed,info=solve.step(z,state,1.,F,True,trace=trace)
    res=diagnostics(z,state,proposed,F,True)
    rec=dict(N=k-1+i/(2*n),phase=i,**res,**info,dd=max(proposed[1]-state[1]),dFront=res['advance']-tip,
         dSurface=surface(proposed[1])-g0,Dcycle=res['total']-prev)
    if rec['dd']>.05 or rec['dFront']>ell/4:
     log['failed_trial']=rec;raise m.Retry('unresolved increment')
   except m.Retry as e:
    log.update(status='REJECT',cycle=k,i=i,reason=str(e),trace=trace);write()
    print('REJECT',k,i,e,flush=True);return
   log['steps'].append(rec);write()
   state=proposed;tip=rec['advance']
   if i in (n,2*n):
    np.savez_compressed(dest/f'state{k}_{i}.npz',u=state[0],d=state[1],h=state[2])
  base=res
  print(k,rec['Dcycle'],tip,rec['dSurface'],rec['maxA'],flush=True)
 log.update(status='COMPLETE');write()
if __name__=='__main__':retry(Path(sys.argv[1]),Path(sys.argv[2]))
