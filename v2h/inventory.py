"""Membrane and desorption compatibility checks. All physical inputs are in PROTOCOL.md."""
import sys,csv,math
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.linalg import solve_banded
NA=6.02214e23
R=8.314
NL=5.1e29
NT=10**(23.26-2.33)
Nmax=10**23.26
DL=.0127
Dobs=2.37e-6*100
S={'original':(140,28600),'SCM435_proxy':(102,27200),'SM490B_proxy':(159,23540)}
def C0(p,T,key):
 s,H=S[key]
 return NA*s*math.exp(-H/(R*T))*math.sqrt(p*math.exp(1.e6*p*1.584e-5/(R*T)))
def save(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def factor(beta):
 if beta<.05:return sum(6*(-beta)**k/((k+2)*(k+3)) for k in range(14))
 return 3*(beta*beta+2*beta-2*(1+beta)*math.log1p(beta))/beta**3
def bounds(out):
 lag=[];store=[]
 for key in S:
  for T in (300.,293.15,303.15):
   c=C0(4,T,key);A=NT/c;B=c*math.exp(48000/(R*T))/NL
   M=1+A*B*factor(B)
   ref=6*quad(lambda x:x*((1-x)+A*B*(1-x)/(1+B*(1-x))),0,1,epsabs=1e-12)[0]
   assert abs(M/ref-1)<1e-10
   assert 1<M<1+3*A
   for mode,weight in [('integral',1.),('first63',.37)]:
    Nreq=c*max(0.,weight*DL/Dobs-1)/3
    lag.append(dict(preset=key,T=T,mode=mode,C0=c,NT=NT,ratio=A,beta=B,lag_ratio=M,Dint=DL/M,limit_ratio=1+3*A,min_Dapp=weight*DL/(1+3*A),required_ratio=weight*DL/Dobs,required_NT=Nreq,required_sites_over_given=Nreq/NT,compatible=NT>=Nreq))
  for case,N in [('zero',NT),('ceiling',Nmax)]:
   w=1.008e-3*1e6/(NA*7870)
   c=C0(100,358.15,key);cap=w*(c+N)
   for plate,meas in [('received',[.12,.10,.11,.11]),('normalised_quenched',[.19,.21,.21,.22])]:
    store.append(dict(preset=key,case=case,plate=plate,lattice_wppm=c*w,full_traps_wppm=N*w,upper_wppm=cap,lo=min(meas),hi=max(meas),min_missing_wppm=max(0,min(meas)-cap),can_cover=sum(z<=cap for z in meas)))
 save(out/'permeation.csv',lag);save(out/'storage.csv',store)
 for row in lag[:2]+store:print(row)
def transient(n,dt,traps):
 # tau=DL t/L^2, c=CL/C0, M=c+NT/C0 theta. Cell-centred storage, half-width boundary resistances.
 c0=C0(4,300,'original')
 A=NT/c0 if traps else 0
 B=c0*math.exp(48000/(R*300))/NL
 mass=lambda v:v+A*(B*v)/(1+B*v)
 g=n*n*dt
 J=np.zeros((3,n))
 J[0,1:]=-g;J[2,:-1]=-g
 v=np.zeros(n);t=lag=net=old=worst=balance=0.
 q63=None
 for step in range(1,50001):
  initial=mass(v)
  y=v.copy()
  for k in range(20):
   flux=np.r_[2*(1-y[0]),-np.diff(y),2*y[-1]]*n
   r=mass(y)-initial+dt*n*np.diff(flux)
   if k>0 and max(abs(r))<1e-12:break
   J[1]=1+A*B/(1+B*y)**2+2*g;J[1,[0,-1]]+=g
   y+=solve_banded((1,1),J,-r,check_finite=False)
  else:raise RuntimeError('storage Newton limit')
  worst=max(worst,max(abs(r)))
  assert min(y)>=-1.e-10 and max(y)<=1+1.e-10 and min(y-v)>=-1.e-10
  now=flux[-1]
  assert now<=1+1.e-9
  if q63 is None and now>=.63:q63=t+dt*(.63-old)/(now-old)
  lag+=dt*(1-now)
  net+=dt*(flux[0]-now)
  balance=max(balance,abs(net-np.mean(mass(y)))/max(1e-12,abs(net)))
  v=y;old=now;t=step*dt
  if 1-now<1e-10:break
 else:raise RuntimeError('steady limit')
 ref=(1+A*B*factor(B))/6
 assert worst<1.e-10 and balance<1e-8 and abs(lag/ref-1)<.01 and .37*q63<=(1+3*A)/6+1.e-9
 return dict(traps=traps,cells=n,dt=dt,steps=step,lag=lag,exact=ref,relative=lag/ref-1,t63=q63,Dint_mm2_s=DL/(6*lag),D63_mm2_s=DL/(6*q63),mass=balance,residual=worst)
if __name__=='__main__':
 out=Path(sys.argv[1]);out.mkdir(exist_ok=True)
 bounds(out)
 runs=[]
 for trap in (True,False):
  for n in (64,128):
   z=transient(n,.064/n,trap);runs.append(z);print(z)
  assert abs(runs[-2]['t63']/runs[-1]['t63']-1)<.01
 save(out/'slab.csv',runs)
