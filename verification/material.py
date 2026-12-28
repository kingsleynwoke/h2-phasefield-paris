"""Small constitutive and exact-law checks specified in local_protocol.txt. No spatial discretization."""
import numpy as np
from scipy.optimize import least_squares,brentq
from scipy.special import erfc
from itertools import combinations
E=207000.;nu=.3;mu=E/2/(1+nu);lam=2*mu*nu/(1-2*nu)
rt=8.314*300; c=140*np.exp(-28600/rt)*np.sqrt(5.5*np.exp(5.5e6*1.584e-5/rt))*6.02214e23/5.1e29
theta=c/(c+np.exp(-51500/rt));q=1-.89*theta;s=np.sqrt(q);b=1-.15*theta
d=.2;g=1e-6+(1-1e-6)*(1-d)**2
def history(scale):
 Y=380/scale;Q=q/scale**2;gate=Y**2/(2*E*(1-nu+nu**2))
 P=np.zeros((3,3));p=W=A=last=0.; records=[]
 for x,y,z in [(0,0,0),(.006,-.001,.002),(.002,0,0),(.005,.001,-.002),(.001,0,0)]:
  e,V=np.linalg.eigh(np.array([[x,z,0],[z,y,0],[0,0,0]])/scale-P)
  def stress(w):return lam*(g*max(w.sum(),0)+min(w.sum(),0))+2*mu*(g*np.maximum(w,0)+np.minimum(w,0))
  def data(t):
   dp=np.array([t[0],t[1],-t[0]-t[1]])*Y/E; dg=t[2]*Y/E;sig=stress(e-dp)
   dev=sig-sig.mean();vm=np.sqrt(1.5)*np.linalg.norm(dev);ys=Y*b*(1+E*(p+dg)/Y)**.14
   return dp,dg,sig,dev,vm,ys
  def fun(t):
   dp,dg,sig,dev,vm,ys=data(t)
   return np.r_[(dp-1.5*dg*dev/vm)[:2]*E/Y,(vm-ys)/Y]
  t=np.zeros(3)
  if data(t)[4]>data(t)[5]:
   t=least_squares(fun,t,gtol=1e-13,ftol=1e-13,xtol=1e-13).x
   assert np.max(abs(fun(t)))<1e-9
  dp,dg,sig,dev,vm,ys=data(t);P+=V@np.diag(dp)@V.T;p+=dg;W+=ys*dg
  assert abs(np.trace(P))<1e-10 and dg>=0 and vm<=ys+1e-8*Y and abs(sig@dp-ys*dg)<1e-8*Y**2/E
  w=e-dp; H=lam/2*max(w.sum(),0)**2+mu*np.sum(np.maximum(w,0)**2)+.15*W
  T=max(g*H-gate,0);A+=max(T-last,0)/(Q*.3);last=T
  records.append(np.r_[P.ravel()*E/Y,p*E/Y,W*E/Y**2,(V@np.diag(sig)@V.T).ravel()/Y,A])
 assert p>0 and A>0
 return np.array(records)
error=np.max(abs(history(1.)-history(s)));print('companion max error',error);assert error<1e-8
f=np.array([.001,.01,.1,1]);r=[]
for a in f:
 G=lambda x:x-1.e-6*(1+2.5*erfc(np.sqrt(25000*a*x)))**1.5
 y=brentq(G,1.e-6,1.e-5,xtol=1.e-20);assert abs(G(y)/y)<1e-10;r.append(y)
v=f*r; assert (np.diff(v)>0).all() and (np.diff(r)<0).all()
for i,j,k in combinations(range(4),3):
 w=(v[j]-v[i])/(v[k]-v[i]);assert np.log(r[j])<=(1-w)*np.log(r[i])+w*np.log(r[k])
print('Synthetic order and chord checks passed')
