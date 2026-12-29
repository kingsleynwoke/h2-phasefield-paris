"""Sharp-slit postprocessing, no constitutive module imported."""
import csv,sys
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from fit import E,Y,exponent
r=Path(sys.argv[1])
assert __debug__
def dump(name,d):
 with (r/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=d[0]);w.writeheader();w.writerows(d)
data={};tests=[]
for j in (4,8,16):
 for side in ('up','down'):
  path=r/f'h{j}_{side}'
  with np.load(path/'mesh.npz') as mesh:x=mesh['x'];t=mesh['t']
  X=x[t];A=np.linalg.det(X[:,1:]-X[:,:1])/2
  B=np.linalg.inv(np.concatenate([np.ones((len(t),3,1)),X],axis=2))[:,1:,:]
  pick=((X[:,:,0]>=10-1e-10)&(X[:,:,0]<=10.1+1e-10)&(X[:,:,1]<=.1+1e-10)).all(axis=1)
  assert abs(A[pick].sum()-.01)<1.e-11
  idx=np.flatnonzero(np.linalg.norm(x-[10.05,0],axis=1)<1e-9).item()
  def mean(v):return float(np.average(v[pick],weights=A[pick]))
  for n in ([8,16] if j==16 else [8]):
   for phase in [1,2]:
    with np.load(path/f'S{n}_{phase*n}.npz') as raw:u=raw['u'].reshape(-1,2);p=raw['p'];s=raw['stress']
    assert np.min(p)>=0 and np.ptp(p,axis=1).max()<1.e-12
    G=(B@u[t]).transpose(0,2,1);sym=(G+G.transpose(0,2,1))/2
    second=.5*(G.transpose(0,2,1)@G)
    norm=lambda z:np.linalg.norm(z,axis=(1,2))
    kin=mean(norm(second))/mean(norm(sym))
    # tr(ep) = 0 and d = 0. Hydrostatic stress equals bulk modulus times volumetric strain.
    hy=E/(3*(1-2*.3))*np.trace(G,axis1=1,axis2=2)
    xx,yy,xy=s.T;zz=3*hy-xx-yy
    q=np.sqrt(1.5*((xx-hy)**2+(yy-hy)**2+(zz-hy)**2+2*xy**2))
    y=Y*(1+E*p[:,0]/Y)**exponent
    exc=float(max(0,(q/y-1).max()))
    assert exc<1e-7
    f=np.bincount(t.ravel(),np.repeat(A*hy/3,3),minlength=len(x))
    for scale in [.75,.375]:
     mat=A[:,None,None]*((np.eye(3)+1.)/12+(.05*scale)**2*(B.transpose(0,2,1)@B))
     ii,jj=np.broadcast_arrays(t[:,:,None],t[:,None,:])
     K=coo_matrix((mat.ravel(),(ii.ravel(),jj.ravel())),shape=(len(x),len(x))).tocsc()
     w=spsolve(K,f)
     avg=w[t].mean(axis=1)
     res=abs(K@w-f).max()/abs(f).max()
     err=abs(A@(avg-hy))/(A@abs(hy))
     assert res<1.e-8 and err<1.e-9
     data[j,side,n,phase,scale]=dict(h=j,side=side,n=n,phase=phase,scale=scale,point=w[idx],mean=mean(avg),raw=mean(hy),pmax=p.max(),pmean=mean(p[:,0]),kinematic=kin,yield_excess=exc,residual=res,integral=err)
def compare(tag,a,b):
 A=data[a];B=data[b]
 for key in ['point','mean']:
  diff=A[key]-B[key]
  ratio=abs(diff)/max(Y,abs(B[key]))
  tests.append(dict(test=tag,h=a[0],side=a[1],n=a[2],phase=a[3],scale=a[4],field=key,A=A[key],B=B[key],change_MPa=diff,scaled=ratio,below=ratio<=.05))
for key in data:
 j,side,n,phase,scale=key
 if j==8:compare('grid',key,(16,side,n,phase,scale))
 if j==16:
  if side=='up':compare('orientation',key,(j,'down',n,phase,scale))
  if n==8:compare('step',key,(j,side,16,phase,scale))
  if scale==.75:compare('length',key,(j,side,n,phase,.375))
dump('fields.csv',list(data.values()));dump('field_tests.csv',tests)
for k in ('grid','orientation','step','length'):
 g=[z for z in tests if z['test']==k]
 print(k,len(g),sum(z['below'] for z in g),'max',max(z['scaled'] for z in g),max(abs(z['change_MPa']) for z in g))
for k in ['kinematic','pmax','pmean','yield_excess','residual','integral']:
 v=[row[k] for row in data.values() if row['h']==16 and row['phase']==1];print(k,min(v),max(v))
