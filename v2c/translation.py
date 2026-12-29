"""Known translations of an exact semi-infinite surface trace. All lengths in mm."""
import sys,csv
from pathlib import Path
import numpy as np
from scipy.special import erfc,erfcinv
ell=.4
levels=[.90,.95,.99]
def save(path,rows):
 with open(path,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def cross(x,d,eta):
 i=np.argmax(d<eta,axis=1)
 assert np.all(i>0)
 r=np.arange(len(d))
 return x[i-1]+(x[i]-x[i-1])*(d[r,i-1]-eta)/(d[r,i-1]-d[r,i])
def measure(h,eta,shift):
 x=h*np.arange(-2,14)
 y=np.arange(4096)*h/4096+shift
 d=erfc(np.sqrt(np.maximum(0,(x[None,:]-y[:,None])/ell)))
 i=np.argmax((d<1)&(d>0),axis=1)
 inv=x[i]-ell*erfcinv(d[np.arange(len(y)),i])**2
 assert abs(inv-y).max()<1e-10
 return cross(x,d,eta),inv
if __name__=='__main__':
 dest=Path(sys.argv[1]);dest.mkdir(exist_ok=True)
 rows=[]
 for j in [8,16]:
  h=ell/j
  for eta in levels:
   old,start=measure(h,eta,0)
   for size in [.25,.5,1,2,1.5,2.5]:
    shift=size*(ell/8)
    end,ref=measure(h,eta,shift)
    err=end-old-shift
    if (shift/h).is_integer():assert abs(err).max()<1e-10
    v=abs(err)/shift
    control=max(abs(ref-start-shift));assert control<1e-10
    rows.append(dict(grid=j,level=eta,travel_um=1000*shift,cells=shift/h,minimum_ratio=min(1+err/shift),maximum_ratio=max(1+err/shift),
                    worst_relative=max(v),over_limit=int((v>.10).sum()),phases=len(v),passed=bool(max(v)<=.10),inverse_error_mm=control))
 save(dest/'translation.csv',rows)
 for r in rows:
  if r['level']==.9:print(r['grid'],r['travel_um'],r['minimum_ratio'],r['maximum_ratio'],r['over_limit'])
 print('passed',sum(r['passed'] for r in rows),len(rows),'max inverse error',max(r['inverse_error_mm'] for r in rows))
