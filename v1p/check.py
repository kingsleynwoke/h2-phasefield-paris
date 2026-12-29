"""Audit time, quadrature, admissibility and conservative fatigue multiplier bounds."""
import numpy as np
from pathlib import Path
import json,csv,sys
assert __debug__
root=Path(sys.argv[1])
def save(name,rows):
 with (root/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def trunc(c,w,t):
 p=np.argsort(c);a=c[p];b=w[p]
 cnt=np.searchsorted(a,t,'right')
 return np.r_[0,np.cumsum(a*b)][cnt]+t*np.r_[np.cumsum(b[::-1])[::-1],0][cnt]
def bound(c1,c0,w):
 pick=w>0
 x,y,z=c1[pick],c0[pick],w[pick]
 assert min(x.min(),y.min())>0
 t=np.unique(np.r_[x,y]);r=trunc(x,z,t)/trunc(y,z,t)
 lo=min(1.,r.min());hi=max(1.,r.max())
 for p in (0,len(t)//2,len(t)-1,r.argmin(),r.argmax()):
  val=(z*np.minimum(x,t[p])).sum()/(z*np.minimum(y,t[p])).sum()
  assert abs(val-r[p])<1e-9
 for k in (0,1e-6,.01,1,100,1e5):
  for b in (0,.1,10,1e6):
   val=(z*(1+b*x/(1+k*x))).sum()/(z*(1+b*y/(1+k*y))).sum()
   assert lo-1e-10<=val<=hi+1e-10
 return dict(low=lo,high=hi,low_at=t[r.argmin()],high_at=t[r.argmax()],knots=len(t))
if __name__=='__main__':
 V={};pairs=[];B=[];trials=[] 
 names=['B','peak','end','mass_peak','mass_end']
 for f in sorted(root.glob('h*.json')):
  z=json.loads(f.read_text());history=z.pop('history')
  key=tuple(z[k] for k in ['side','h','n','div','sub','pad','scale'])
  assert key not in V
  assert len(history)==z['n']*z['sub']*2 and abs(history[-1]['tau']-1)<1e-10
  z.update(balance=max(v['balance'] for v in history),residual=max(v['residual'] for v in history),min_c=min(v['min_c'] for v in history))
  assert min(z['B'],z['D'])>0 and z['min_c']>=0 and max(z['balance'],z['residual'])<1e-8
  with np.load(f.with_suffix('.npz')) as file:c=file['c'];w=file['w']
  assert abs(w.sum()/w.shape[1]-z['D'])<1e-9 and abs((c*w).sum()/w.shape[1]-z['B'])<1e-10
  assert np.max(abs(c.mean(axis=1)-[v['mean'] for v in history]))<1e-10
  V[key]=(z,c,w);trials.append(z)
 assert len(V)==24
 def pair(tag,key,index,other,tol=.05):
  a,c,w=V[key]
  dest=list(key);dest[index]=other
  b,d,v=V[tuple(dest)]
  for name in names:
   err=a[name]/b[name]-1
   pairs.append(dict(test=tag,side=key[0],scale=key[6],metric=name,A=a[name],B=b[name],relative=err,limit=tol,below=abs(err)<tol))
  if tag=='projection':
   assert np.array_equal(w,v)
   B.append(dict(side=key[0],h=key[1],n=key[2],div=key[3],sub=key[4],pad=key[5],ratio=a['B']/b['B'],**bound(c,d,w)))
 for key in V:
  side,h,n,d,s,pad,sc=key
  if h==8:pair('mech_mesh',key,1,16)
  elif n==8:pair('mech_phase',key,2,16)
  elif d==32:
   if side=='up':pair('orientation',key,0,'down')
  elif s==1 and pad==8:
   pair('FV_mesh',key,3,32)
   pair('subcycle',key,4,2)
   pair('buffer',key,5,12,.01)
  if sc==.375:pair('projection',key,6,.75)
 save('checks.csv',pairs);save('bounds.csv',B);save('summary.csv',trials)
 for tag in sorted(set(r['test'] for r in pairs)):
  t=[r for r in pairs if r['test']==tag]
  print(tag,len(t),sum(r['below'] for r in t),'max absolute changes in',names,[round(max(abs(r['relative']) for r in t if r['metric']==key)*100,4) for key in names])
 print('All refinement exceedances')
 for r in pairs:
  if r['test']!='projection' and not r['below']:print(r)
 for r in B:
  if r['div']==32:print(r)
 
