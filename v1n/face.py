"""Boundary face comparison on the frozen sharp-slit fields."""
import sys,csv,math
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve,splu
from matplotlib.tri import Triangulation
root,out=map(Path,sys.argv[1:3])
ell=.05
assert __debug__
def edges(ext,h):
 widths=[h]
 while sum(widths)<ext:widths.append(min(.1,widths[-1]*1.2))
 factor=ext/sum(widths)
 return np.cumsum(widths)*factor
def box(div,pad):
 h=ell/div
 x=np.r_[9.8-edges(9.8+26.67/4,h)[::-1],np.linspace(9.8,10.2,div*8+1),10.2+edges(pad*ell-.2,h)]
 y=np.linspace(0,ell*pad,div*pad+1)
 dx,dy=np.diff(x),np.diff(y)
 cx,cy=np.meshgrid(x[:-1]+dx/2,y[:-1]+dy/2)
 assert abs(x.min()+26.67/4)<1e-10 and np.min(abs(x-10))<1e-10
 return cx,cy,dx,dy
def stress(path,n):
 with np.load(path/'mesh.npz') as z:x=z['x'];t=z['t']
 with np.load(path/f'S{n}_{n}.npz') as raw:u=raw['u'].reshape(-1,2)
 X=x[t];A=np.linalg.det(X[:,1:]-X[:,:1])/2
 inv=np.linalg.inv(np.concatenate([np.ones((len(t),3,1)),X],axis=2))
 B=inv[:,1:,:]
 hy=210000/(3*.4)*np.trace(B@u[t],axis1=1,axis2=2)
 f=np.bincount(t.ravel(),np.repeat(A*hy/3,3),minlength=len(x))
 finder=Triangulation(*x.T,triangles=t).get_trifinder()
 coefs={}
 for scale in [.75,.375]:
  op=A[:,None,None]*((np.eye(3)+1)/12+(.05*scale)**2*(B.transpose(0,2,1)@B))
  ii,jj=np.broadcast_arrays(t[:,:,None],t[:,None,:])
  K=coo_matrix((op.ravel(),(ii.ravel(),jj.ravel())),shape=(len(x),len(x))).tocsc()
  coefs[scale]=np.einsum('ijk,ik->ij',inv,spsolve(K,f)[t])
 def get(scale,cx,cy):
  idx=finder(cx,cy)
  assert idx.min()>=0
  if scale==0:return hy[idx]
  a,b,c=coefs[scale][idx].transpose(2,0,1)
  return a+b*cx+c*cy
 return get
def solve(box,A,nt,flat):
 x,y,dx,dy=box
 area=dy[:,None]*dx
 cap=(A*area).ravel()
 assert min(cap)>0
 id=np.arange(len(cap)).reshape(x.shape)
 hx=2*ell**2*dy[:,None]/(dx[:-1]/A[:,:-1]+dx[1:]/A[:,1:])
 hy=2*ell**2*dx/(dy[:-1,None]/A[:-1]+dy[1:,None]/A[1:])
 i=np.r_[id[:,:-1].ravel(),id[:-1].ravel()]
 j=np.r_[id[:,1:].ravel(),id[1:].ravel()]
 g=np.r_[hx.ravel(),hy.ravel()]
 assert g.min()>0
 b=np.zeros_like(cap)
 b[:len(dx)]=2*ell**2*dx*A[0]/dy[0]*(np.ones(len(dx)) if flat else (x[0]<10.))
 k=coo_matrix((-np.r_[g,g],(np.r_[i,j],np.r_[j,i])),shape=(len(b),len(b))).tocsc()
 G=k+diags(nt*cap+b-k@np.ones_like(b))
 lu=splu(G,permc_spec='MMD_AT_PLUS_A')
 ce=abs(lu.solve(nt*cap+b)-1).max()
 assert ce<1e-8
 v=np.zeros_like(cap)
 tot=err=bal=0.;low=high=0.
 for it in range(nt):
  rhs=nt*cap*v+b
  v=lu.solve(rhs)
  tot+=np.sum(b*(1-v))/nt
  mass=np.sum(v*cap)
  err=max(err,abs(G@v-rhs).max()/abs(rhs).max())
  bal=max(bal,abs(tot-mass)/mass)
  low=min(low,v.min());high=max(high,v.max())
  if err>1e-8 or bal>1e-8 or low< -1e-10 or high>1+1e-10:raise RuntimeError((it,err,bal,low,high))
 mask=(x>10)&(x<10.1)&(y<.1)
 assert abs(area[mask].sum()-.01)<1.e-10
 mean=np.sum((v*cap).reshape(x.shape)[mask])/.01
 ctl=abs(mass/dx.sum()/(2*ell/np.sqrt(np.pi))-1) if flat else None
 return dict(cells=len(cap),mean=mean,inventory=mass,control_error=ctl,constant=ce,lo=low,hi=high,balance=bal,residual=err)
def cases(tag):
 if tag=='flat':
  for div,pad,nt in [(8,8,32),(16,8,32),(32,8,32),(32,8,64),(32,12,64)]:
   yield 0,'flat',0,-1.,div,pad,nt,0
 else:
  side,number=tag.split('_')
  scale=float(number)
  for j,n,div,pad,nt in [(16,16,8,8,32),(16,16,16,8,32),(16,16,32,8,32),(16,16,32,8,64),(16,16,32,12,64),(8,8,16,8,32),(16,8,16,8,32)]:
   yield j,side,n,scale,div,pad,nt,0
   if scale==0 and (j,n,div,pad,nt)==(16,16,32,8,64):
    for shift in (-1,1):yield j,side,n,scale,div,pad,nt,shift
def run(tag):
 key=None
 with (out/(tag+'.csv')).open('w',newline='') as f:
  for it,(j,side,n,scale,div,pad,nt,shift) in enumerate(cases(tag)):
   grid=box(div,pad);x,y,dx,dy=grid
   if j:
    if key!=(j,n):
     interp=stress(root/f'h{j}_{side}',n);key=(j,n)
    A=np.exp(2*interp(scale,x+shift*1.e-8*dx,y)/(8.314*300))
   else:A=np.ones_like(x)
   z=solve(grid,A,nt,j==0)
   if not j:assert z['control_error']<.02
   rec=dict(h=j,side=side,n=n,scale=scale,div=div,pad=pad,nt=nt,shift=shift,**z)
   if it==0:w=csv.DictWriter(f,fieldnames=rec);w.writeheader()
   w.writerow(rec);f.flush()
   print(tag,it,rec['mean'],rec['inventory'],z['control_error'],flush=True)
run(sys.argv[3])
