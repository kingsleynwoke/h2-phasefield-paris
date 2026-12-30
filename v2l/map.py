"""Generate FE-to-cell and cell-to-quadrature maps. Run with matplotlib."""
from pathlib import Path
import numpy as np,sys,json
from matplotlib.tri import Triangulation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v2j'))
from surface import grid,a,ell,W
def build(root,out,name,div):
 src=root/json.loads((root/'c2run'/name/'history.json').read_text())['source']
 with np.load(src/'mesh.npz') as data:x,t=data['x'],data['t']
 X,Y,vol,zone,_=grid(div,2.4)
 tri=Triangulation(x[:,0],x[:,1],t)
 ind=tri.get_trifinder()(X,Y)
 assert min(ind)>=0
 pts=t[ind];loc=x[pts]
 basis=np.stack((np.ones(loc.shape[:2]),loc[:,:,0],loc[:,:,1]),axis=1)
 weights=np.linalg.solve(basis,np.c_[np.ones(len(X)),X,Y][:,:,None])[:,:,0]
 assert weights.min()>-1e-8 and max(abs(weights.sum(axis=1)-1))<1e-10
 q=((np.ones((3,3))+3*np.eye(3))/6)@x[t]
 def edges(v,start):
  a1=np.unique(v);edge=[start]
  for i in a1:edge.append(2*i-edge[-1])
  assert min(np.diff(edge))>0.
  return np.array(edge)
 xs=edges(X,-W/4);ys=edges(Y,0.)
 def lookup(xx,yy):
  return np.searchsorted(ys,yy,side='right')-1,np.searchsorted(xs,xx,side='right')-1
 ids=np.full((len(ys),len(xs)),-1,int)
 ids[lookup(X,Y)]=np.arange(len(X))
 ref=ids[lookup(q[:,:,0],q[:,:,1])]
 assert abs(xs[-1]-(a+2.4))<1e-9 and abs(ys[-1]-.6*W)<1e-9
 assert (ref[(q[:,:,0]>a)&(q[:,:,0]<a+2*ell)&(q[:,:,1]<2*ell)]>=0).all()
 np.savez_compressed(out/(name+'_d'+str(div)+'.npz'),weights=weights,pts=pts,ref=ref,X=X,Y=Y)
if __name__=='__main__':build(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
