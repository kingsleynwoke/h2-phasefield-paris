"""Audit the V1N transport matrix, plus a separate audit of original V1M."""
from pathlib import Path
import csv,sys
r=Path(sys.argv[1])
def read(f):
 with f.open() as fp:return list(csv.DictReader(fp))
def num(x):
 try:return float(x)
 except ValueError:return x
A={};tests=[]
for g in ['up','down']:
 for sc in ['0','0.375','0.75']:
  for z in read(r/(g+'_'+sc+'.csv')):
   v={k:num(y) for k,y in z.items()}
   key=tuple(v[k] for k in ('h','side','n','scale','div','pad','nt','shift'))
   assert key not in A and v['side']==g and v['scale']==float(sc)
   assert v['lo']>=-1.e-10 and v['hi']<=1+1e-10 and max(v['constant'],v['balance'],v['residual'])<=1e-8
   A[key]=v
flat=read(r/'flat.csv')
assert len(A)==46 and len(flat)==5 and max(float(z['control_error']) for z in flat)<.02
def pair(tag,key,ix,new):
 k=list(key);k[ix]=new
 for obj in ['mean','inventory']:
  a=A[key][obj];b=A[tuple(k)][obj];limit=.01 if tag=='extent' else .05
  tests.append(dict(test=tag,side=key[1],scale=key[3],quantity=obj,A=a,B=b,shift=key[-1],error=a/b-1,limit=limit,status='PASS' if abs(a/b-1)<=limit else 'FAIL'))
for key in A:
 j,s,n,sc,d,p,nt,shift=key
 if shift:pair('sampling',key,7,0);continue
 if j==8:pair('mechanics',key,0,16);continue
 if n==8:pair('load',key,2,16);continue
 if d==8:pair('coarse',key,4,16);continue
 if d==16:pair('transport',key,4,32);continue
 if nt==32:pair('time',key,6,64);continue
 if p==12:pair('extent',key,5,8);continue
 if s=='up':pair('orientation',key,1,'down')
 if sc==.75:pair('length',key,3,.375)
 if sc>0:pair('raw',key,3,0)
with (r/'audit.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=tests[0]);w.writeheader();w.writerows(tests)
for sc in [.75,.375,0]:
 group=[q for q in tests if q['scale']==sc and q['test'] not in ['coarse','length','raw']]
 print(sc,sum(q['status']=='PASS' for q in group),'/',len(group),'declared checks')
 for tag in dict.fromkeys(q['test'] for q in tests):
  vals=[q for q in tests if q['scale']==sc and q['test']==tag]
  if vals:print(tag,*[round(100*max(abs(q['error']) for q in vals if q['quantity']==name),5) for name in ('mean','inventory')])
for g in ['up','down']:
 v=[A[16,g,16,sc,32,8,64,0] for sc in (.75,.375,0)]
 for name in ['mean','inventory']:
  print(g,name,[q[name] for q in v],100*(v[1][name]/v[0][name]-1))
print('max bal',max(z['balance'] for z in A.values()),'flat',max(float(z['control_error']) for z in flat))
