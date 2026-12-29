"""Conforming local subdivisions of the V1F middle grids."""
from pathlib import Path
import numpy as np,sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v1f'))
import spatial_r1 as base
from mesh_c import make_mesh,boundary
def area2(x,t):
 v=x[t[:,1]]-x[t[:,0]];w=x[t[:,2]]-x[t[:,0]]
 return v[:,0]*w[:,1]-v[:,1]*w[:,0]
def edge(i,j):return (i,j) if i<j else (j,i)
def divide(x,t):
 ok=(abs(x[:,0]-6.35)<=.2+1.e-10)&(x[:,1]<=.15+1.e-10)&(x[:,1]>=-1e-10)
 e=np.unique(np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
 split=e[ok[e].all(axis=1)]
 mid=np.round(x[split].mean(axis=1),13)
 order=np.lexsort((mid[:,1],mid[:,0]))
 y=np.vstack((x,mid[order]))
 assert len(np.unique(y,axis=0))==len(y)
 indices={tuple(v):i+len(x) for i,v in enumerate(split[order])}
 def at(i,j):return indices.get(edge(i,j))
 child=[];parent=[]
 for n,(a,b,c) in enumerate(t):
  ab,bc,ca=at(a,b),at(b,c),at(c,a)
  count=sum(m is not None for m in [ab,bc,ca])
  if count==0:sub=[(a,b,c)]
  elif count==3:sub=[(a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca)]
  else:
   for _ in range(3):
    if ab is not None and ca is None:break
    a,b,c=b,c,a;ab,bc,ca=bc,ca,ab
   assert ab is not None and ca is None
   if count==1:sub=[(a,ab,c),(ab,b,c)]
   else:
    sub=[(ab,b,bc)]
    if np.linalg.norm(y[a]-y[bc])<=np.linalg.norm(y[c]-y[ab]):
     sub.extend([(a,ab,bc),(a,bc,c)])
    else:sub.extend([(a,ab,c),(ab,bc,c)])
  child.extend(sub);parent.extend([n]*len(sub))
 u=np.asarray(child,dtype=t.dtype)
 ar=area2(y,u)
 assert ar.min()>1e-14 and abs(np.bincount(parent,ar)-area2(x,t)).max()<1.e-11
 assert len(np.unique(u))==len(y)
 expected=set()
 for i,j in boundary(t):
  k=at(i,j)
  if k is None:expected.add(edge(i,j))
  else:expected.update([edge(i,k),edge(k,j)])
 assert set(map(tuple,boundary(u)))==expected
 return y,u
def meshes(div):
 assert div in (8,16)
 out=[]
 for side in ['up','down']:
  x,t,_=make_mesh(4,side);area=area2(x,t).sum()
  for j in range(1 if div==8 else 2):x,t=divide(x,t)
  assert abs(area2(x,t).sum()/area-1)<1e-11
  assert abs(x-[6.4,0]).max(axis=1).min()<1.e-10
  out.append((x,t))
 (x,t),(y,u)=out
 assert np.array_equal(x,y) and np.array_equal(boundary(t),boundary(u))
 return out
if __name__=='__main__':
 for div in [8,16]:
  for x,t in meshes(div):print(div,len(x),len(t),area2(x,t).min())
