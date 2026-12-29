"""One-way conservative FV through an entire cyclic stress history."""
import os,sys,json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import splu
from matplotlib.tri import Triangulation
assert __debug__
L,O,P=map(Path,sys.argv[1:4])
ell=.05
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
def solve_case(side,j,n,div,sub,pad,scale):
 tag=f'h{j}_{side}'
 case=P/f'{tag}_n{n}_d{div}_s{sub}_b{pad}_{scale}'
 if Path(str(case)+'.json').exists():raise FileExistsError(case)
 with np.load(L/tag/'mesh.npz') as mesh:x,t=mesh['x'],mesh['t']
 path=O/(tag+'_S'+str(n))
 log=json.loads((path/'path.json').read_text())
 assert log['state']=='COMPLETE'
 with np.load(path/'cycle.npz') as data:
  U=data['U'].reshape(2*n+1,len(x),2)
  ids=data['ids'][data['front']]
  e=data['energy'][:,data['front'],:]
  assert np.ptp(e,axis=2).max()<1.e-10
  w=np.maximum(np.diff(np.maximum(e[:,:,0]-log['gate'],0),axis=0),0)
 # Aggregate the two triangles within each square using the same node coordinates as V1L.
 grid=box(div,pad)
 cx,cy,dx,dy=grid
 zone=(cx>10)&(cx<10.1)&(cy<.1)
 assert zone.sum()==4*div**2
 Xt=x[t[ids]]
 cent=Xt.mean(axis=1)
 sq=np.floor((cent-[10,0])*j/ell).astype(int)
 assert sq.min()==0 and sq.max()==2*j-1
 tri=np.sign((cent[:,1]*j/ell-sq[:,1])-(cent[:,0]-10)*j/ell+sq[:,0]) if side=='up' else np.sign(cent[:,1]*j/ell-sq[:,1]+(cent[:,0]-10)*j/ell-sq[:,0]-1)
 assert np.all(tri!=0)
 W=np.zeros((2*n,2*j,2*j,2))
 W[:,sq[:,1],sq[:,0],(tri>0).astype(int)]=w
 I,J=np.indices((2*div,2*div))
 q=div//j
 assert div==j*q
 branch=(I%q-J%q if side=='up' else I%q+J%q+1-q)
 V=W[:,I//q,J//q,:]
 Wf=np.where(branch==0,V.mean(axis=-1),np.where(branch>0,V[:,:,:,1],V[:,:,:,0])).reshape(2*n,-1)
 assert abs(Wf.sum(axis=0).mean()/log['load']['front']-1)<1.e-9
 assert abs(Wf.mean(axis=1)-w.mean(axis=1)).max()<1.e-10
 X=x[t];A=np.linalg.det(X[:,1:]-X[:,:1])/2
 inv=np.linalg.inv(np.concatenate([np.ones((len(t),3,1)),X],axis=2));B=inv[:,1:,:]
 op=A[:,None,None]*((np.eye(3)+1)/12+(ell*scale)**2*(B.transpose(0,2,1)@B))
 ii,jj=np.broadcast_arrays(t[:,:,None],t[:,None,:])
 solve_s=splu(coo_matrix((op.ravel(),(ii.ravel(),jj.ravel())),shape=(len(x),len(x))).tocsc())
 idx=Triangulation(*x.T,triangles=t).get_trifinder()(cx,cy)
 assert idx.min()>=0
 point=t[idx]
 bary=np.einsum('...i,...ij->...j',np.stack([np.ones_like(cx),cx,cy],axis=-1),inv[idx])
 assert bary.min()>-1.e-7
 def project(u):
  hy=210000/(3*.4)*np.trace(B@u[t],axis1=1,axis2=2)
  f=np.bincount(t.ravel(),np.repeat(A*hy/3,3),minlength=len(x))
  proj=solve_s.solve(f)
  assert abs(A@(proj[t].mean(axis=1)-hy))/(A@abs(hy))<1e-9
  return (proj[point]*bary).sum(axis=-1)
 old=project(U[0]);mass=np.zeros(cx.size)
 area=dy[:,None]*dx
 ix=np.arange(cx.size).reshape(cx.shape)
 p=np.r_[ix[:,:-1].ravel(),ix[:-1].ravel()];r=np.r_[ix[:,1:].ravel(),ix[1:].ravel()]
 rows=np.r_[p,r];cols=np.r_[r,p]
 dt=1/(2*n*sub)
 hist=[];C=[];tot=0.
 for it in range(2*n):
  new=project(U[it+1])
  for s in range(1,sub+1):
   a=np.exp(2*(old+(new-old)*(s/sub))/(8.314*300))
   cap=(a*area).ravel()
   hx=2*ell**2*dy[:,None]/(dx[:-1]/a[:,:-1]+dx[1:]/a[:,1:])
   hy=2*ell**2*dx/(dy[:-1,None]/a[:-1]+dy[1:,None]/a[1:])
   g=np.r_[hx.ravel(),hy.ravel()]
   b=np.zeros_like(cap)
   b[:len(dx)]=2*ell**2*dx*a[0]/dy[0]*(cx[0]<10.)
   K=coo_matrix((-np.r_[g,g],(rows,cols)),shape=(len(b),len(b))).tocsc()
   G=K+diags(cap/dt+b-K@np.ones_like(b))
   rhs=mass/dt+b
   v=splu(G,permc_spec='MMD_AT_PLUS_A').solve(rhs)
   c=(v*a.ravel()).reshape(a.shape)
   mass=cap*v
   tot+=dt*np.sum(b*(1-v))
   err=abs(tot-mass.sum())/mass.sum()
   res=abs(G@v-rhs).max()/abs(rhs).max()
   assert max(err,res)<1e-8 and min(c.min(),v.min())>=-1.e-10
   C.append(c[zone])
   hist.append(dict(tau=len(C)*dt,mass=float(mass.sum()),balance=float(err),residual=float(res),mean=float(C[-1].mean()),min_c=float(c.min()),max_y=float(v.max())))
  old=new
 C=np.asarray(C);weights=np.repeat(Wf/sub,sub,axis=0)
 moment=float(np.sum(C*weights)/C.shape[1])
 np.savez_compressed(str(case)+'.npz',c=C,w=weights)
 outcome=dict(h=j,n=n,side=side,div=div,sub=sub,pad=pad,scale=scale,B=moment,D=log['load']['front'],peak=hist[n*sub-1]['mean'],end=hist[-1]['mean'],mass_peak=hist[n*sub-1]['mass'],mass_end=hist[-1]['mass'],history=hist)
 Path(str(case)+'.json').write_text(json.dumps(outcome,indent=2))
 print(case,moment,outcome['peak'],outcome['end'],flush=True)
cases=[(8,8,16,1,8),(16,8,16,1,8),(16,16,16,1,8),(16,16,32,1,8),(16,16,16,2,8),(16,16,16,1,12)]
if __name__=='__main__':
 for c in cases:solve_case(sys.argv[4],*c,float(sys.argv[5]))
