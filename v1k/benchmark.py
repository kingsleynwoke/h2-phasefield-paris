"""V1K. Do not run these module-level elastic settings inside a V1 specimen process."""
from pathlib import Path
import sys,csv,json
import numpy as np
from scipy.optimize import brentq
from scipy.spatial import Delaunay,cKDTree
from scipy.sparse.linalg import spsolve
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'verification'))
import ct,pin,fenics_backend as fe,dolfinx
assert __debug__ and dolfinx.__version__=='0.10.0'
E=210000.
nu=.30
def Y(z):return (2+z)/(1-z)**1.5*(.886+4.64*z-13.32*z**2+14.72*z**3-5.6*z**4)
def poly(u):return np.polynomial.polynomial.polyval(u,[1.002,-4.0632,11.242,-106.04,464.33,-650.68])
def Cbar(z):
 u=brentq(lambda v:poly(v)-z,.02,.4)
 return (1/u-1)**2
def ratio(C):return poly(1/(np.sqrt(C)+1))
def abscissa(W,p,dk):return brentq(lambda z:p*.5*Y(z)/np.sqrt(1000*W)-dk,.2,.9)
def setup(W,p,mode):
 M=E/(1-nu**2) if mode=='strain' else E
 for module in [ct,pin,fe]:
  module.MU=E/(2*(1+nu))
  module.LAM=E*nu/((1+nu)*(1-2*nu)) if mode=='strain' else E*nu/(1-nu**2)
  module.W=W;module.R=.125*W;module.CY=.275*W;module.P=p
  module.E=E;module.NU=nu
 return M
def mesh(W,a,s):
 # A graded neighbourhood of the actual tip. All lengths scale with W.
 h=W/(2400*s);r=W*.125;cy=.275*W
 nodes=[]
 for i in range(6):
  dx=h*2**i
  if i==5:
   x=np.linspace(-W*.25,W,int(1.25*W/dx+.5)+1)
   y=np.linspace(0,.60*W,int(.60*W/dx+.5)+1)
  else:
   n=int((.008*W+3.5*(dx-h))/dx)+1
   x=a+dx*np.arange(-n,n+1)
   y=dx*np.arange(n+1)
  X,Y=np.meshgrid(x,y)
  mask=(np.hypot(X,Y-cy)>r+W*.025/s)
  if i:mask&=(np.maximum(abs(X-a),Y)>prev+.48*dx)
  prev=y[-1]
  nodes.append(np.c_[X[mask],Y[mask]])
 for dr,n in [(0,144),(.007,144),(.016,96)]:
  angle=np.arange(int(n*s))*2*np.pi/int(n*s)
  nodes.append(np.c_[(r+dr*W/s)*np.cos(angle),cy+(r+dr*W/s)*np.sin(angle)])
 nodes.append(np.array([[0.,0.]]))
 x=np.unique(np.vstack(nodes).round(11),axis=0)
 # Remove a near-duplicate gauge when the exterior grid almost includes x=0.
 x=x[~((abs(x[:,1])<1e-9)&(abs(x[:,0])<.3*dx)&(x[:,0]!=0))]
 t=Delaunay(x).simplices
 m=x[t].mean(axis=1)
 t=t[np.hypot(m[:,0],m[:,1]-cy)>r]
 assert len(np.unique(t))==len(x)
 D=x[t[:,1:]]-x[t[:,:1]]
 A=np.linalg.det(D)
 n=int(144*s)
 assert A.min()>0 and abs(A.sum()*.5-(.75*W**2-n*r*r*np.sin(2*np.pi/n)/2))<1e-6
 return x,t
def solve(W,a,p,s,mode):
 M=setup(W,p,mode)
 x,t=mesh(W,a,s)
 K,y=fe.elasticity(x,t)
 dist,ix=cKDTree(y).query(x);assert dist.max()<1e-9 and len(set(ix))==len(x)
 ids=(2*ix[:,None]+[0,1]).ravel()
 K=K[ids][:,ids]
 A=ct.stiffness(x,t)
 err=float(abs(K-A).sum(axis=1).max()/abs(A).sum(axis=1).max())
 f,fx,m=pin.load(x,s,'arc40')
 ids=np.where((abs(x[:,1])<1e-9)&(x[:,0]>=a-1e-8))[0]
 assert abs(x[ids,0].min()-a)<1e-8
 free=np.ones_like(f,bool);free[2*ids+1]=False;free[2*ids[-1]]=False
 u=np.zeros_like(f);u[free]=spsolve(K[free][:,free],f[free])
 r=K@u
 residual=float((abs(r-f)/(abs(K)@abs(u)+abs(f)+1e-12))[free].max())
 balance=max(fx,abs(m),abs(r[2*ids+1].sum()/p+1))
 gauge=np.argmin(np.linalg.norm(x,axis=1));assert np.linalg.norm(x[gauge])<1.e-10
 v=2*u[2*gauge+1]
 C=M*v/p
 z=a/W
 # pin.domain_K uses the plane-strain conversion, so convert back for plane stress.
 Jk=np.array(pin.domain_K(x,t,u.reshape(-1,2),a))*np.sqrt(M/(E/(1-nu**2)))
 nominal=p*Y(z)/np.sqrt(1000*W)
 assert abs(ct.nominal(z)-nominal)<1e-10
 return dict(mode=mode,W=W,a=a,z=z,scale=s,p=p,nodes=len(x),cells=len(t),assembly=err,residual=residual,closure=balance,
  Kmax=nominal,dK=.5*nominal,K1=Jk[0],K2=Jk[1],Kerr=max(abs(Jk/nominal-1)),spread=Jk.max()/Jk.min()-1,
  v_peak=v,v_range=.5*v,Cbar=C,target=Cbar(z),Cerr=abs(C/Cbar(z)-1),inferred_z=ratio(C),zerr=abs(ratio(C)-z),raw_z=ratio(E*v/p))
def cases():
 for fpc in (3.2,3.25):
  W=44.5;a=(.963-.438)*25.4+fpc
  yield 'CRES_'+str(fpc),W,a,16*np.sqrt(1000*W)/Y(a/W)
 W=26.67;p=1700./3.
 yield 'X70_start',W,10.,p
 for dk in (14,16,18,20):yield 'X70_'+str(dk),W,W*abscissa(W,p,dk),p
def main(out):
 out.mkdir(parents=True,exist_ok=True)
 rows=[]
 for name,W,a,p in cases():
  for mode in ['stress','strain']:
   for s in [1.,1.5]:
    r=solve(W,a,p,s,mode)
    r['name']=name
    r['ok']=bool(r['assembly']<1e-8 and r['residual']<1e-8 and r['closure']<.002 and r['Kerr']<=.03 and r['spread']<=.01 and r['Cerr']<=.03 and r['zerr']<=.01)
    if s>1:
     r['change']=max(abs(rows[-1][k]/r[k]-1) for k in ['K1','K2','Cbar'])
     r['ok']=bool(r['ok'] and r['change']<=.01)
    print(name,mode,s,'Kerr %.5f Cerr %.5f zerr %.5f'%(r['Kerr'],r['Cerr'],r['zerr']),r['ok'],flush=True)
    rows.append(r)
    (out/'results.json').write_text(json.dumps(rows,indent=2))
 with (out/'elastic.csv').open('w',newline='') as fp:
  wr=csv.DictWriter(fp,fieldnames=rows[-1]);wr.writeheader();wr.writerows(rows)
if __name__=='__main__':main(Path(sys.argv[1]))
