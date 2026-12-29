"""Air-limit coupled compact-tension benchmark. One serial invocation per case."""
from pathlib import Path
import sys,ctypes,os,json,subprocess
import numpy as np
from scipy.spatial import Delaunay
from scipy.sparse.linalg import spsolve
src=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(src/'v1a'),str(src/'v1k')]
import benchmark as b,model as m,solve
from assembly import Mechanics
assert __debug__
E=187000.;Y=430.;ell=.40;G=60.;T=G/(12*ell)
W=44.5;a=W/2;P=36*np.sqrt(1000*W)/b.Y(.5)
b.E=E;M=b.setup(W,P,'strain')
def fatigue(A):return (2./(1.+np.maximum(1.,A)))**2
for mod in [m,solve]:
 mod.E=E;mod.Y=Y;mod.ell=ell;mod.G=G;mod.T=T;mod.fatigue=fatigue
 mod.W=W;mod.a=-W/4;mod.P=P;mod.CY=.275*W;mod.R=W/8
 mod.q=mod.by=mod.k=1.;mod.theta=0.;mod.es=Y/E;mod.ws=Y*Y/E
 mod.units=np.array([mod.es]*5+[mod.ws]*3+[1.]+[Y]*4+[mod.ws,Y])
c=(src/'v1a/return.c').read_text()
for old,new,num in [('207000.','187000.',3),('.14','.10',2),('psi+.15*v[5]','psi',1)]:
 assert c.count(old)==num
 c=c.replace(old,new)
f=Path(m.tmp.name)/'air.c';f.write_text(c)
subprocess.run([os.environ.get('CC','cc'),'-O3','-fPIC','-shared',str(f),'-lm','-o',str(f.with_suffix('.so'))],check=True)
lib=ctypes.CDLL(str(f.with_suffix('.so')))
lib.update.argtypes=m.kernel.argtypes;lib.update.restype=ctypes.c_double
m.kernel=lib.update
def grid(j,side):
 h=ell/j
 pts=[]
 # identical tip patch extent on both grids
 for i in range({4:4,8:5,16:6}[j]):
  dx=h*2**i
  if dx>.79:
   x=np.linspace(-.25*W,W,81);y=np.linspace(0,.6*W,39)
  else:
   n=round((1.2+4*(dx-h))/dx)
   x=a+dx*np.arange(-n,n+1);y=dx*np.arange(n+1)
  X,Z=np.meshgrid(x,y)
  mask=np.hypot(X,Z-.275*W)>.15*W
  if i:mask&=np.maximum(abs(X-a),Z)>extent+.45*dx
  pts.append(np.c_[X[mask],Z[mask]])
  extent=y[-1]
 for dr,n in [(0,144),(.007,144),(.016,96)]:
  angle=np.arange(n)*2*np.pi/n
  pts.append(np.c_[W*(.125+dr)*np.cos(angle),.275*W+W*(.125+dr)*np.sin(angle)])
 x=np.unique(np.vstack(pts).round(11),axis=0)
 t=Delaunay(x).simplices;mid=x[t].mean(axis=1)
 mask=(abs(mid[:,0]-a)<1.2-1e-9)&(mid[:,1]<1.2-1e-9)
 assert mask.sum()==4*(3*j)**2
 t=t[(np.hypot(mid[:,0],mid[:,1]-.275*W)>W/8)&~mask]
 ids=np.flatnonzero((abs(x[:,0]-a)<1.2+1e-9)&(x[:,1]<1.2+1e-9)).reshape(6*j+1,3*j+1)
 l,r=ids[:-1,:-1].ravel(),ids[1:,:-1].ravel()
 patch=[np.c_[l,r,r+1],np.c_[l,r+1,l+1]] if side=='up' else [np.c_[l,r,l+1],np.c_[r,r+1,l+1]]
 t=np.vstack([t,*patch])
 A=np.linalg.det(x[t[:,1:]]-x[t[:,:1]])/2
 assert len(np.unique(t))==len(x) and A.min()>0 and abs(A.sum()-(.75*W**2-72*(W/8)**2*np.sin(np.pi/72)))<1e-7
 return x,t
def build(j,side):
 x,t=grid(j,side)
 z=m.Model(x,t);z.fe=Mechanics(z);z.base=z.line.copy()
 z.line=z.base[x[z.base,0]>=a-1e-10]
 z.free[2*z.base+1]=True;z.free[2*z.line+1]=False
 z.gauge=np.flatnonzero(np.linalg.norm(x,axis=1)<1e-9).item()
 z.control=z.line[j//2];assert abs(x[z.control,0]-a-ell/2)<1e-9
 u,d,old=solve.zero(z)
 D=b.ct.stiffness(x,t)
 u[z.free]=spsolve(D[z.free][:,z.free],z.force[z.free])
 ks=np.array(b.pin.domain_K(x,t,u.reshape(-1,2),a));C=M*2*u[2*z.gauge+1]/P
 check=dict(K=ks.tolist(),Kerr=max(abs(ks/36-1)),spread=max(ks)/min(ks)-1,Cerr=abs(C/b.Cbar(.5)-1),zerr=abs(b.ratio(C)-.5),nodes=z.n,cells=len(t),elastic=z.elastic_check(),assembly=z.fe.check(z))
 check['ok']=bool(check['Kerr']<=.03 and check['spread']<=.01 and check['Cerr']<=.03 and check['zerr']<=.01)
 d[z.base[(x[z.base,0]>=a-2*ell-1e-9)&(x[z.base,0]<=a+1e-9)]]=1
 assert d.sum()==2*j+1
 K,_=z.damage(old,1.)
 free=(d==0)&~z.collar
 v=d.copy();v[free]=spsolve(K[free][:,free],(-K@d)[free])
 z.seed=solve.damage(z,1.,old,d,np.clip(v,d,1.))[0]
 X=x[t]
 z.zone=((X[:,:,0]>=a-1e-9)&(X[:,:,0]<=a+2*ell+1e-9)&(X[:,:,1]<=2*ell+1e-9)).all(axis=1)
 assert abs(z.area[z.zone].sum()-4*ell**2)<1e-8
 return z,check
if __name__=='__main__' and sys.argv[1]=='grid':
 for j in (4,8):
  for side in ('up','down'):
   z,ck=build(j,side);print(j,side,ck,flush=True)
