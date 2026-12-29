"""Separate fourth comparison, after observing both sides of 5%."""
import sys,json
from pathlib import Path
import numpy as np
from check import bound
main,root=map(Path,sys.argv[1:3])
allrows=[]
for side in ('up','down'):
 def read(sc):
  f=f'h16_{side}_n16_d32_s2_b8_{sc}'
  z=json.loads((root/(f+'.json')).read_text())
  old=json.loads((main/(f.replace('s2','s1')+'.json')).read_text())
  with np.load(root/(f+'.npz')) as file:c=file['c'];w=file['w']
  assert abs(z['B']-(c*w).sum()/w.shape[1])<1e-10
  assert len(z['history'])==64 and all(t['balance']<1e-8 and t['residual']<1e-8 and t['min_c']>=0 for t in z['history'])
  return z['B'],c,w,old['B']/z['B']-1
 a,x,w,d1=read(.375);b,y,v,d0=read(.75)
 assert np.array_equal(w,v)
 r=dict(side=side,small=a,large=b,ratio=a/b,time_small=d1,time_large=d0,**bound(x,y,w));allrows.append(r);print(r)
(root/'followup.json').write_text(json.dumps(allrows,indent=2))
