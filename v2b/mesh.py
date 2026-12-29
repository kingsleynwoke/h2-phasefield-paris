"""Independent P1 problem with a locally graded mesh at each end of the stripe."""
import numpy as np
from pathlib import Path
import sys,csv
from scipy.spatial import Delaunay
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
def solve(n,depth,pad):
 h=1/n
 # Box -2-pad...pad, height pad. Grow outer cells without grading the seed itself.
 clouds=[]
 for i in range(-depth,int(np.log2(n))+1):
  dx=h*2**i
  if i<=0:
   a=dx*np.arange(-n,n+1)
   X,Y=np.meshgrid(a,a[n:])
   keep=(np.maximum(abs(X),Y)>.5*dx*n) if i>-depth else np.ones_like(X,dtype=bool)
   for x in (-2,0):clouds.append(np.c_[X[keep]+x,Y[keep]])
  else:
   r=min(2**i,pad)
   X,Y=np.meshgrid(np.arange(-2-r,r+dx/2,dx),np.arange(0,r+dx/2,dx))
   keep=np.maximum(abs(X+1)-1,Y)>r/2
   clouds.append(np.c_[X[keep],Y[keep]])
   if r==pad:break
 x=np.unique(np.vstack(clouds),axis=0)
 t=Delaunay(x).simplices
 X=x[t]
 B=np.concatenate((np.ones((len(t),3,1)),X),axis=2)
 area=np.linalg.det(B)/2
 assert area.min()>0 and abs(area.sum()-(2+2*pad)*pad)<1e-8
 grad=np.linalg.inv(B)[:,1:,:]
 k=area[:,None,None]*(grad.transpose(0,2,1)@grad+(np.eye(3)+1)/12)
 K=coo_matrix((k.ravel(),(t.repeat(3,axis=1).ravel(),np.tile(t,(1,3)).ravel())),shape=(len(x),len(x))).tocsr()
 line=x[:,1]==0;fixed=line&(x[:,0]>=-2)&(x[:,0]<=0)
 v=fixed.astype(float)
 free=~fixed
 v[free]=spsolve(K[free][:,free],(-K@v)[free])
 residual=abs((K@v)[free]).max()
 assert residual<1e-9 and v.min()>-1e-10 and v.max()<=1+1e-10
 ids=line&(x[:,0]>=0)
 xx=x[ids,0];d=v[ids]
 j=np.flatnonzero(d<.9)[0]
 x90=xx[j-1]+(xx[j]-xx[j-1])*(d[j-1]-.9)/(d[j-1]-d[j])
 return dict(n=n,depth=depth,pad=pad,h=h/(2**depth),nodes=len(x),energy=v@(K@v),x90=x90,d50=np.interp(.5,xx,d),residual=residual)
if __name__=='__main__':
 root=Path(sys.argv[1])
 ref=next(r for r in csv.DictReader(open(root/'reference.csv')) if r['L']=='2' and r['n']=='256')
 rows=[]
 for n,depth,pad in [(16,i,8) for i in [0,2,4,6,8,10]]+[(32,10,8),(32,10,16)]:
  r=solve(n,depth,pad)
  for k in ('x90','d50','energy'):r[k+'_relative']=r[k]/float(ref[k])-1
  rows.append(r);print(*(f'{x:.8g}' for x in r.values()),flush=True)
 with open(root/'mesh.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 for k in ('x90','d50'):
  print(k,abs(rows[-1][k]/rows[-2][k]-1)<.01,abs(rows[-1][k+'_relative'])<.05)
