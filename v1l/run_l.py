"""One serial process per grid. Use the existing V1A assembly with a separately built tensile law."""
import sys,os,subprocess,ctypes,json,time
from pathlib import Path
src=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(src/'v1a'),str(src/'v1k')]
from fit import E,Y,exponent,tensile
import benchmark as b
import model as m,solve
from assembly import Mechanics
import numpy as np
from scipy.spatial import Delaunay
from scipy.sparse.linalg import spsolve
assert __debug__ and b.dolfinx.__version__=='0.10.0'
W,P,a=26.67,1700./3.,10.
M=b.setup(W,P,'strain')
# Keep the original file unchanged. Only two substitutions, no hardening change in V1A.
raw=(src/'v1a/return.c').read_text()
assert raw.count('207000.')==3 and raw.count('.14')==2
s=raw.replace('207000.','210000.').replace('.14',str(exponent))
f=Path(m.tmp.name)/'fitted.c'
f.write_text(s)
subprocess.run([os.environ.get('CC','cc'),'-O3','-fPIC','-shared',str(f),'-lm','-o',str(f.with_suffix('.so'))],check=True)
lib=ctypes.CDLL(str(f.with_suffix('.so')))
lib.update.argtypes=m.kernel.argtypes
lib.update.restype=ctypes.c_double
m.kernel=lib.update
for mod in (m,solve):
 mod.Y=Y;mod.E=E;mod.W=W;mod.a=-W/4;mod.P=P;mod.R=W/8;mod.CY=.275*W
 mod.G=1.;mod.q=mod.by=mod.k=1.;mod.theta=0.
def grid(hn,side):
 h=.05/hn
 # Outer grid and hole are fixed. The regular rectangle spans 0.30 by 0.10 mm.
 X=9.95;cloud=[]
 for i in range(6+int(np.log2(hn/4))):
  dx=h*2**i
  if dx>.39:
   x=np.linspace(-W*.25,W,86);y=np.linspace(0,.6*W,42)
  else:
   x=X+dx*np.arange(-int(.15/dx+1.e-8+3.01*(1-h/dx)),int(.15/dx+1.e-8+3.01*(1-h/dx))+1)
   y=dx*np.arange(int(.1/dx+1.e-8+3.01*(1-h/dx))+1)
  xx,yy=np.meshgrid(x,y)
  mask=np.hypot(xx,yy-.275*W)>.15*W
  if i:mask&=(abs(xx-X)>w+.48*dx)|(yy>top+.48*dx)
  cloud.append(np.c_[xx[mask],yy[mask]])
  w=x[-1]-X;top=y[-1]
 for dr,n in [(0,144),(.007,144),(.016,96)]:
  angle=np.arange(n)*2*np.pi/n
  cloud.append(np.c_[W*(.125+dr)*np.cos(angle),.275*W+W*(.125+dr)*np.sin(angle)])
 x=np.unique(np.vstack(cloud).round(11),axis=0)
 t=Delaunay(x).simplices
 c=x[t].mean(axis=1)
 mask=(abs(c[:,0]-X)<.15-1e-10)&(c[:,1]<.1-1e-10)
 assert mask.sum()==2*6*hn*2*hn
 t=t[(np.hypot(c[:,0],c[:,1]-.275*W)>.125*W)&~mask]
 ids=np.flatnonzero((abs(x[:,0]-X)<=.15+1e-10)&(x[:,1]<=.1+1e-10)).reshape(6*hn+1,2*hn+1)
 l,r=ids[:-1,:-1].ravel(),ids[1:,:-1].ravel()
 patch=[np.c_[l,r,r+1],np.c_[l,r+1,l+1]] if side=='up' else [np.c_[l,r,l+1],np.c_[r,r+1,l+1]]
 t=np.vstack([t,*patch])
 edges,k=np.unique(np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0,return_counts=True)
 p=x[edges[k==1]].mean(axis=1)
 assert k.max()==2 and len(np.unique(t))==len(x)
 assert np.min(np.abs(np.c_[p[:,0]+.25*W,p[:,0]-W,p[:,1],p[:,1]-.6*W,np.hypot(p[:,0],p[:,1]-.275*W)-W/8*np.cos(np.pi/144)]),axis=1).max()<1e-9
 A=np.linalg.det(x[t[:,1:]]-x[t[:,:1]])/2
 assert A.min()>0 and abs(A.sum()-(.75*W**2-72*(W/8)**2*np.sin(np.pi/72)))<1e-7
 return x,t
def build(hn,side):
 x,t=grid(hn,side)
 z=m.Model(x,t);z.fe=Mechanics(z)
 z.base=z.line.copy()
 z.gauges=[np.where(np.linalg.norm(x-p,axis=1)<1e-10)[0].item() for p in ([0,0],[9.95,.05],[9.95,.025],[9.95,.1],[9.95,0])]
 z.d0=np.zeros(z.n);z.d0[z.base[(x[z.base,0]>=9.9-1e-10)&(x[z.base,0]<=a+1e-10)]]=1
 assert z.d0.sum()==2*hn+1
 u,zero,old=solve.zero(z)
 K,r=z.damage(old,1.)
 free=(z.d0==0)&~z.collar
 v=z.d0.copy();v[free]=spsolve(K[free][:,free],(-K@z.d0)[free])
 z.d=solve.damage(z,1.,old,z.d0,np.clip(v,z.d0,1.))[0]
 proj=np.clip(z.d-(K@z.d)/K.diagonal(),z.d0,1.)
 proj[z.collar]=0
 err=float(max(abs(proj-z.d)))
 assert err<1e-9
 constrain(z,'S')
 D=b.ct.stiffness(x,t)
 u[z.free]=spsolve(D[z.free][:,z.free],z.force[z.free])
 nominal=P*b.Y(a/W)/np.sqrt(W*1000)
 ks=np.asarray(b.pin.domain_K(x,t,u.reshape(-1,2),a))
 C=M*2*u[2*z.gauges[0]+1]/P
 checks=dict(Kerr=float(max(abs(ks/nominal-1))),spread=float(max(ks)/min(ks)-1),Cerr=float(abs(C/b.Cbar(a/W)-1)),zerr=float(abs(b.ratio(C)-a/W)))
 checks['ok']=bool(checks['Kerr']<=.03 and checks['spread']<=.01 and checks['Cerr']<=.03 and checks['zerr']<=.01)
 checks.update(seed=err,assembly=z.fe.check(z),elastic=z.elastic_check(),cells=len(t),nodes=len(x),exponent=exponent,K=ks.tolist(),linear_openings_um=(2000*u[2*np.array(z.gauges)+1]).tolist())
 return z,checks
def constrain(z,kind):
 z.line=z.base[z.x[z.base,0]>=(9.9 if kind=='T' else 10.)-1.e-10]
 z.free[2*z.base+1]=True
 z.free[2*z.line+1]=False
def path(z,kind,n,out):
 constrain(z,kind)
 u,d,old=solve.zero(z)
 if kind!='S':d=z.d
 name=kind+str(n);log=dict(kind=kind,intervals=n,state='INCOMPLETE',steps=[])
 def write():
  (out/(name+'.tmp')).write_text(json.dumps(log,indent=2))
  (out/(name+'.tmp')).replace(out/(name+'.json'))
 write()
 for i,F in enumerate(np.r_[np.linspace(0,P,n+1)[1:],np.linspace(P,P/2,n+1)[1:]],1):
  try:
   u,h,info=solve.mechanical(z,1.,old,F,False,u,d)
  except m.Retry as exc:
   log.update(state='REJECT',step=i,force=F,reason=str(exc));write();print(out,name,log['reason'],flush=True);return
  # Direct element assembly from stresses, independent of the DOLFINx vector.
  S=h[:,:,[9,10,12]].mean(axis=1)
  g=np.einsum('eij,ei->ej',z.B,S)*z.area[:,None]
  internal=np.bincount(z.deg.ravel(),g.ravel(),minlength=2*z.n)
  replay=max(abs((internal-z.force*F/P)[z.free]))/F
  reaction=abs(-internal[2*z.line+1].sum()/F-1)
  assert replay<1e-8 and reaction<.002 and np.all(h[:,:,4]>=old[:,:,4]) and h[:,:,8].max()==0
  assert abs(u[~z.free]).max()==0.
  x,y,t=z.strain(u).T
  strain=.5*(x+y+np.hypot(x-y,t))
  vals=2000*u[2*np.array(z.gauges)+1]
  assert np.min(vals[:2])>0
  old=h
  ck=dict(i=i,F=F,global_um=vals[0],local_um=vals[1],near_um=vals[2],far_um=vals[3],face_um=vals[4],pmax=h[:,:,4].max(),epsmax=strain.max(),replay=replay,closure=reaction,**info)
  log['steps'].append(ck)
  if i in (n,2*n):
   assert h[:,:,4].max()>0
   np.savez_compressed(out/(name+'_'+str(i)+'.npz'),u=u,p=h[:,:,4],stress=S)
   print(out,name,i,vals[:2],flush=True)
  write()
 log['state']='COMPLETE';write()
if __name__=='__main__':
 root=Path(sys.argv[1]);hn=int(sys.argv[2]);side=sys.argv[3]
 assert hn in (4,8,16) and side in ('up','down')
 out=root/f'h{hn}_{side}';out.mkdir(parents=True,exist_ok=False)
 z,c=build(hn,side)
 np.savez_compressed(out/'mesh.npz',x=z.x,t=z.t,d=z.d)
 (out/'checks.json').write_text(json.dumps(c,indent=2))
 print(out,c,flush=True)
 for n in ([8,16] if hn==16 else [8]):
  for kind in 'STR':path(z,kind,n,out)
