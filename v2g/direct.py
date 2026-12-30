"""V2C. Continue explicit mechanical cycles from accepted twelfth valleys."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v2a'))
from recover import *
def advance(parent,dest):
 first=json.loads((parent/'history.json').read_text())
 assert first['status']=='COMPLETE'
 mesh=Path(first['source']);z0=json.loads((mesh/'air.json').read_text())
 assert z0['kind']=='R' and first['steps'][-1]['N']==12
 n=z0['n'];z,ck=build(z0['j'],z0['side']);assert ck['ok']
 with np.load(mesh/'mesh.npz') as data:
  assert np.array_equal(data['x'],z.x) and np.array_equal(data['t'],z.t)
 def read(f):
  with np.load(f) as data:return (data['u'].astype(np.longdouble),data['d'],data['h'])
 def surface(d):
  de=d[z.t]
  return z.area@(((de@m.N.T)**2).mean(axis=1)/ell+ell*np.einsum('ei,eij,ej->e',de,z.grad2,de))
 g0=surface(read(mesh/'state5.npz')[1])
 dest=dest/mesh.name;dest.mkdir(parents=True,exist_ok=False)
 state=read(parent/f'state12_{2*n}.npz')
 base=diagnostics(z,state,state,.5*P,False)
 for key in ('total','advance','opening_um','control'):
  assert abs(base[key]-first['steps'][-1][key])<1e-10
 log=dict(status='RUNNING',source=str(mesh),parent=str(parent),checks=ck,start=base,steps=[],events=events)
 tip=base['advance']
 def write():
  (dest/'tmp').write_text(json.dumps(log,indent=2,default=float,allow_nan=False));(dest/'tmp').replace(dest/'history.json')
 write();ramp=np.arange(1,n+1)/n
 for k in range(13,25):
  prev=base['total']
  for i,F in enumerate(.5*P*np.r_[1+ramp,2-ramp],1):
   trace=[]
   try:
    proposed,info=solve.step(z,state,1.,F,True,trace=trace)
    res=diagnostics(z,state,proposed,F,True)
    rec=dict(N=k-1+i/(2*n),phase=i,**res,**info,dd=max(proposed[1]-state[1]),dFront=res['advance']-tip,
         dSurface=surface(proposed[1])-g0,Dcycle=res['total']-prev,line=proposed[1][z.line].tolist())
    if rec['dd']>.05 or rec['dFront']>ell/4:
     log['failed_trial']=rec;raise m.Retry('unresolved increment')
   except m.Retry as e:
    log.update(status='REJECT',cycle=k,i=i,reason=str(e),trace=trace);write()
    print('REJECT',k,i,e,flush=True);return
   log['steps'].append(rec);write()
   state=proposed;tip=rec['advance']
   if i==2*n:
    np.savez_compressed(dest/f'state{k}_{i}.npz',u=state[0],d=state[1],h=state[2])
  base=res
  print(k,rec['Dcycle'],tip,rec['dSurface'],rec['maxA'],flush=True)
 log.update(status='COMPLETE');write()
if __name__=='__main__':advance(Path(sys.argv[1]),Path(sys.argv[2]))
