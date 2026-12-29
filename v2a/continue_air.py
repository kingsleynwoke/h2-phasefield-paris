"""Direct re-equilibration after the second full cycle, using retained states."""
from extended import *
from cycle import diagnostics
def advance(root,out):
 z0=json.loads((root/'air.json').read_text())
 assert z0['status']=='COMPLETE'
 n=z0['n'];j=z0['j'];side=z0['side']
 z,ck=build(j,side)
 assert ck['ok']
 with np.load(root/'mesh.npz') as data:
  assert np.array_equal(data['x'],z.x) and np.array_equal(data['t'],z.t)
 with np.load(root/'state5.npz') as data:
  state=(data['u'].astype(np.longdouble),data['d'],data['h'])
 base=diagnostics(z,state,state,.5*P,False)
 assert abs(base['total']-z0['steps'][-1]['total'])<1e-10
 out=out/root.name;out.mkdir(parents=True,exist_ok=False)
 log=dict(status='RUNNING',source=str(root),checks=ck,start=base,steps=[])
 def write():
  (out/'tmp').write_text(json.dumps(log,indent=2,default=float,allow_nan=False));(out/'tmp').replace(out/'history.json')
 write()
 def surface(d):
  de=d[z.t]
  return z.area@(((de@m.N.T)**2).mean(axis=1)/ell+ell*np.einsum('ei,eij,ej->e',de,z.grad2,de))
 g0=surface(state[1]);tip=base['advance']
 ramp=np.arange(1,n+1)/n
 for k in range(3,7):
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
    np.savez_compressed(out/f'state{k}_{i}.npz',u=state[0],d=state[1],h=state[2])
  base=res
  print(k,rec['Dcycle'],tip,rec['dSurface'],rec['maxA'],flush=True)
 log.update(status='COMPLETE');write()
if __name__=='__main__':advance(Path(sys.argv[1]),Path(sys.argv[2]))
