"""Exploratory area above a possible gate. No threshold selected for X70."""
import numpy as np
from pathlib import Path
import json,csv,sys
root=Path(sys.argv[1])
def tail(v,t):
 return (v.size-np.searchsorted(np.sort(v),t,side='right'))/v.size
def curve(k,h,n,side):
 w=root/f'h{h}_{side}_{k}{n}';z=json.loads((w/'path.json').read_text())
 with np.load(w/'cycle.npz') as data:
  I=data['front']
  E=data['energy'][:,I,:]*data['g'][I]-z['gate']
  assert I.sum()==8*h*h
  v=np.maximum(np.diff(np.maximum(E,0),axis=0),0).sum(axis=0).ravel()
 assert abs(v.mean()-z['load']['front'])<1e-10
 return v
def diff(a,b):
 t=np.unique(np.r_[0,a,b]);p=tail(a,t);q=tail(b,t)
 assert abs(p[:-1]@np.diff(t)-a.mean())<1e-9 and abs(q[:-1]@np.diff(t)-b.mean())<1e-9
 i=abs(p-q).argmax()
 return dict(maxgap=abs(p[i]-q[i]),A=p[i],B=q[i],at=t[i],signed=p[i]-q[i],area_difference=(p[:-1]-q[:-1])@np.diff(t),l1=np.abs(p[:-1]-q[:-1])@np.diff(t))
data={(k,h,n,s):curve(k,h,n,s) for h,n in [(8,8),(16,8),(16,16)] for s in ('up','down') for k in 'SRT'}
out=[]
for (k,h,n,s),a in data.items():
 def add(tag,b):out.append(dict(test=tag,kind=k,h=h,n=n,side=s,**diff(a,b)))
 if h==8:add('mesh',data[k,16,n,s])
 if h==16 and n==8:add('step',data[k,h,16,s])
 if h==16 and s=='up':add('orientation',data[k,h,n,'down'])
 if k!='S':add('versus_slit',data['S',h,n,s])
with (root/'activation.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
for tag in ('mesh','step','orientation','versus_slit'):
 for k in 'SRT':
  v=[r['maxgap'] for r in out if r['test']==tag and r['kind']==k]
  if v:print(tag,k,min(v),max(v))
