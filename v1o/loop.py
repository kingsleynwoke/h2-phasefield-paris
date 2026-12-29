"""One case per fresh serial process. Preserve both the initial ramp and the closed cycle."""
import sys,json,time
from pathlib import Path
src=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(src/'v1l'))
from run_l import build,constrain,solve,m,E,Y,P,np,exponent
base,root=map(Path,sys.argv[1:3])
j,n=map(int,sys.argv[3:5]);side,k=sys.argv[5:7]
assert __debug__ and k in ('S','T','R') and side in ('up','down') and (j,n) in [(8,8),(16,8),(16,16)]
tag=f'h{j}_{side}';folder=root/(tag+'_'+k+str(n))
folder.mkdir(exist_ok=False,parents=True)
z,check=build(j,side);assert check['ok']
with np.load(base/tag/'mesh.npz') as mesh:
 assert np.array_equal(mesh['x'],z.x) and np.array_equal(mesh['t'],z.t) and abs(mesh['d']-z.d).max()<1e-9
constrain(z,k)
u,d,h=solve.zero(z)
if k!='S':d=z.d
X=z.x[z.t]
def square(a,b):
 mask=((X[:,:,0]>=a-1e-10)&(X[:,:,0]<=a+b+1e-10)&(X[:,:,1]<=b+1e-10)).all(axis=1)
 assert abs(z.area[mask].sum()/b**2-1)<1e-9
 return mask
regions={'front':square(10.,.1),'inner':square(10.,.05),'wake':square(9.9,.1)}
gate=Y*Y/(2*E*.79)
g=1.e-6+.999999*(1-d[z.t]@m.N.T)**2
def pos(v):return np.maximum(v,0.)
def measure(v):
 return {w:float(np.average(v[mask].mean(axis=1),weights=z.area[mask])) for w,mask in regions.items()}
def L(h):return pos(g*h[:,:,13]-gate)
log=dict(h=j,n=n,side=side,kind=k,gate=gate,state='RUNNING',steps=[],reproduction=[],n_h=exponent)
def save():
 f=folder/'temp';f.write_text(json.dumps(log,indent=2));f.replace(folder/'path.json')
save()
ramp=np.arange(1,n+1)/n
forces=P*np.r_[ramp,1-ramp/2,.5+ramp/2,1-ramp/2]
V={t:np.zeros_like(g) for t in ['load','unload','weighted','first']}
ids=regions['front']|regions['wake']
U=[];energy=[];work=[]
for i,F in enumerate(forces,1):
 try:v,w,info=solve.mechanical(z,1.,h,F,False,u,d)
 except m.Retry as e:
  log.update(state='REJECT',rejected=i,reason=str(e));save();print(folder,log['reason']);break
 S=w[:,:,[9,10,12]].mean(axis=1)
 x=np.einsum('eij,ei->ej',z.B,S)*z.area[:,None]
 r=np.bincount(z.deg.ravel(),x.ravel(),minlength=2*z.n)
 replay=max(abs((r-z.force*F/P)[z.free]))/F;balance=abs(-r[2*z.line+1].sum()/F-1)
 assert replay<1e-8 and balance<.002 and np.all(w[:,:,4]>=h[:,:,4]) and w[:,:,8].max()==0
 assert info['local']<1e-9 and info['mechanical']<1e-10 and abs(v[~z.free]).max()==0
 if i in (n,2*n):
  with np.load(base/tag/f'{k}{n}_{i}.npz') as prev:err=max(abs(prev['u']-v).max(),abs(prev['p']-w[:,:,4]).max(),abs(prev['stress']-S).max()/Y)
  assert err<1.e-7
  log['reproduction'].append(float(err))
 if n//2<i<=n:V['first']+=pos(L(w)-L(h))
 if i>2*n:
  V['load']+=pos(L(w)-L(h))
  if i>3*n:
   V['unload']+=pos(pos(h[:,:,13]-gate)-pos(w[:,:,13]-gate))
   V['weighted']+=pos(L(h)-L(w))
 if i>=2*n:
  if k=='S':U.append(v.copy())
  energy.append(w[ids,:,13].copy());work.append(w[ids,:,5].copy())
 ux,uy,t=z.strain(v).T
 vals=2000*v[2*np.array(z.gauges)+1]
 log['steps'].append(dict(i=i,force=F,replay=replay,balance=balance,global_um=vals[0],local_um=vals[1],max_strain=float(max(.5*(ux+uy+np.hypot(ux-uy,t)))),**info))
 u,h=v,w
 if i%n==0:print(folder,i,vals[:2],flush=True);save()
else:
 log.update(state='COMPLETE',**{name:measure(v) for name,v in V.items()})
 np.savez_compressed(folder/'cycle.npz',U=U,energy=energy,work=work,ids=np.flatnonzero(ids),g=g[ids],front=regions['front'][ids],inner=regions['inner'][ids])
 save();print(folder,log['load'],flush=True)
