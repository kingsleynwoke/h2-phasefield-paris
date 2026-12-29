"""Nonlocal trace equation using the modified Bessel kernel. Distances in ell."""
import numpy as np
from scipy.special import erfc,erfcinv,i0,k0
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.fft import dct
from numpy.polynomial.chebyshev import chebval
import csv,sys
from pathlib import Path
def segment(L,n):
 b=L/2
 t=np.pi*(np.arange(n)+.5)/n
 x=np.cos(t)
 m=np.arange(1,n)
 C=np.cos(np.outer(t,m))
 # Chebyshev quadrature applied to the smooth part and log product integration.
 Lg=(np.log(2)+2*(C/m)@C.T)/n
 r=b*abs(x[:,None]-x[None,:]);I=i0(r)
 np.fill_diagonal(r,1.)
 rem=k0(r)+np.log(r)*I
 np.fill_diagonal(rem,np.log(2)-np.euler_gamma)
 M=(Lg-np.log(b)/n)*I+rem/n
 p=np.linalg.solve(M,np.ones(n))
 assert min(p)>0 and max(abs(M@p-1))<1e-11
 coeff=dct(p,type=2)/n;coeff[0]*=.5
 # Density p(t) includes length Jacobian, energy is integral of outward flux.
 def value(xi):return np.mean(p*k0(xi+b*(1-x)))
 def verify(v):
  def f(theta):
   y=np.cos(theta)
   return k0(abs(v-y)*b)*chebval(y,coeff)/np.pi
  return quad(f,0,np.pi,points=[np.arccos(v)],epsabs=2e-10,epsrel=2e-10,limit=200)[0]
 res=max(abs(verify(v)-1) for v in [-.81,-.3,0.,.52,.92])
 pos=brentq(lambda z:value(z)-.9,1e-5,1,xtol=1.e-14)
 return dict(L=L,n=n,x90=pos,d50=value(.5),energy=np.pi*p.mean(),excess=np.pi*p.mean()-L,check=res)
if __name__=='__main__':
 out=Path(sys.argv[1]);out.mkdir(exist_ok=True)
 rows=[]
 for L in (2,4,8):
  for n in (32,64,128,256):
   r=segment(L,n);rows.append(r);print(*(f'{x:.10g}' for x in r.values()))
  for key in ('x90','d50'):assert abs(rows[-1][key]-rows[-2][key])<1e-6
  assert rows[-1]['check']<1e-7
 with (out/'reference.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 print('semi-infinite',erfcinv(.9)**2,erfc(np.sqrt(.5)))
