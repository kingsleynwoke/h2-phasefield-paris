"""One-way weighted transport diagnostic. Read only saved sharp-slit fields."""
from pathlib import Path
import numpy as np,sys,csv
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import splu,spsolve
assert __debug__
root,out=map(Path,sys.argv[1:]);out.mkdir(exist_ok=True,parents=True)
N=(np.ones((3,3))+np.eye(3)*3)/6
assert np.max(abs(N.sum(axis=1)-1))<1e-14
def write(name,d):
 with (out/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=d[0]);w.writeheader();w.writerows(d)
def compute(path,n):
 with np.load(path/'mesh.npz') as z:x=z['x'];t=z['t']
 with np.load(path/f'S{n}_{n}.npz') as raw:u=raw['u'].reshape(-1,2)
 X=x[t];A=np.linalg.det(X[:,1:]-X[:,:1])/2
 B=np.linalg.inv(np.concatenate([np.ones((len(t),3,1)),X],axis=2))[:,1:,:]
 L=B.transpose(0,2,1)@B
 pick=((X[:,:,0]>=10-1e-10)&(X[:,:,0]<=10.1+1e-10)&(X[:,:,1]<=.1+1e-10)).all(axis=1)
 assert abs(A[pick].sum()-.01)<1.e-11
 ids=np.broadcast_arrays(t[:,:,None],t[:,None,:])
 def mat(m):return coo_matrix(((A[:,None,None]*m).ravel(),tuple(i.ravel() for i in ids)),shape=(len(x),len(x))).tocsc()
 hy=210000/(3*.4)*np.trace(B@u[t],axis1=1,axis2=2)
 f=np.bincount(t.ravel(),np.repeat(A*hy/3,3),minlength=len(x))
 bc=(x[:,1]==0)&(x[:,0]<=10+1e-10)
 for scale in [.75,.375,0]:
  if scale>0:
   proj=spsolve(mat((np.eye(3)+1)/12+(.05*scale)**2*L),f)
   stress=proj[t]@N.T
  else:stress=np.repeat(hy[:,None],3,axis=1)
  a=np.exp(2*stress/(8.314*300))
  def gauge(y):return float(np.average((a[pick]*(y[t[pick]]@N.T)).mean(axis=1),weights=A[pick]))
  K=mat(.05**2*L*a.mean(axis=1)[:,None,None])
  M=mat(N.T@(a[:,:,None]*N)/3)
  one=np.ones(len(x))
  assert abs(one@(M@one)-A@a.mean(axis=1))<1e-8
  pos=K.maximum(0).tocsc();pos.setdiag(0);pos.eliminate_zeros()
  corr=K-pos+diags(pos@one)
  for scheme,m,k in [('consistent',M,K),('control',diags(M@one).tocsc(),corr.tocsc())]:
   for count in (16,32):
    G=m+k/count
    lu=splu(G[~bc][:,~bc])
    boundary=G@bc.astype(float)
    def advance(y):
     v=one.copy();v[~bc]=lu.solve((m@y-boundary)[~bc]);return v
    same=abs(advance(one)-one).max()
    assert same<1e-8
    y=bc.astype(float);init=one@(m@y);mass=init
    masserr=err=0.;state='COMPLETE';mn=0.;mx=1.
    for j in range(1,count+1):
     v=advance(y)
     r=m@(v-y)+k@v/count
     mass+=r[bc].sum()
     check=one@(m@v)
     masserr=max(masserr,abs(check-mass)/max(1e-30,abs(check)))
     err=max(err,abs(r[~bc]).max()/abs(m@v).max())
     mn=min(mn,v.min());mx=max(mx,v.max())
     if err>1e-8 or masserr>1e-8:state='BALANCE';break
     if mn< -1e-10 or mx>1+1e-10:state='BOUNDS';break
     y=v
    ok=state=='COMPLETE'
    yield dict(scale=scale,method=scheme,count=count,state=state,step=j,lo=mn,hi=mx,free=err,balance=masserr,constant=same,edges=pos.nnz//2 if scheme=='control' else 0,weight=pos.sum()/2 if scheme=='control' else 0,equilibrium=gauge(one),mean=gauge(y) if ok else None,initial=init,final=mass if ok else None,contact=init/mass if ok else None)
data={};tests=[]
for j in [4,8,16]:
 for side in ['up','down']:
  for n in ([8,16] if j==16 else [8]):
   for row in compute(root/f'h{j}_{side}',n):
    key=(j,side,n,row['scale'],row['method'],row['count'])
    data[key]=dict(h=j,side=side,n=n,**row)
   print(j,side,n,flush=True)
write('trials.csv',list(data.values()))
for key,z in data.items():
 h,side,n,scale,scheme,count=key
 def compare(tag,ix,new):
  other=list(key);other[ix]=new
  ref=data[tuple(other)]
  for name in ('equilibrium','mean'):
   if name=='equilibrium' and (scheme!='consistent' or count!=32 or tag=='time'):continue
   a,b=z[name],ref[name]
   change=a/b-1 if a!=None and b!=None else None
   tests.append(dict(test=tag,h=h,side=side,n=n,scale=scale,method=scheme if name=='mean' else 'direct',count=count,field=name,A=a,B=b,change=change,status='MISSING' if change==None else 'PASS' if abs(change)<=.05 else 'FAIL'))
 if h==8:compare('grid',0,16)
 if h==16:
  if side=='up':compare('orientation',1,'down')
  if n==8:compare('load',2,16)
  if count==16:compare('time',5,32)
  if scale==.75:compare('length',3,.375)
  if scale>0:compare('vs_raw',3,0)
write('comparisons.csv',tests)
for method in ('direct','consistent','control'):
 g=[z for z in data.values() if z['method']==method]
 if g:
  cs=[z['contact'] for z in g if z['contact']!=None]
  print(method,len(cs),'of',len(g),'range',min(cs,default=None),max(cs,default=None),'lo',min(z['lo'] for z in g))
 for tag in ('grid','orientation','load','time','length','vs_raw'):
  g=[z for z in tests if z['method']==method and z['test']==tag]
  if g:print(method,tag,sum(z['status']=='PASS' for z in g),'of',len(g),max([abs(z['change']) for z in g if z['change']!=None],default=None))
