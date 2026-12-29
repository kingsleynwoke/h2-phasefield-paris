"""One-point compliance rescaling. No modification of a solver input."""
from scipy.optimize import brentq
import numpy as np
from pathlib import Path
import csv,sys
def read(p):return list(csv.DictReader(p.open()))
def save(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def length(C):
 return 44.5*np.polynomial.polynomial.polyval(1/(1+np.sqrt(C)),[1.002,-4.0632,11.242,-106.04,464.33,-650.68])
def C(a):
 q=brentq(lambda v:length(v)-a,10,100,xtol=1.e-13)
 assert abs(length(q)-a)<1.e-9
 return q
def run(root,out):
 groups={};rows=[];tests=[];base=C(22.25)
 for p in sorted((root/'d2run').glob('*.csv')):
  for r in read(p):
   groups.setdefault((p.stem,r['kind']),[]).append((int(r['index']),float(r['inferred_mm'])))
 for r in read(root/'c2test/compliance.csv'):
  groups.setdefault((r['case'],'cyclic'),[]).append((int(r['cycle']),float(r['a_mm'])))
 result={}
 for (name,kind),pts in groups.items():
  g=base/C(pts[0][1])
  for idx,y in pts:
   a=length(g*C(y));diff=1000*(a-22.25)
   if idx==pts[0][0]:assert abs(diff)<1.e-6;diff=0.
   result[name,kind,idx]=diff
   rows.append(dict(case=name,kind=kind,index=idx,initial_scale=g,equivalent_modulus_GPa=g*187/.91,raw_um=1000*(y-pts[0][1]),scaled_um=diff,complete_intervals=int(max(0,diff)//280)))
 def test(label,A,B,idx,value,den):
  assert den>0
  err=abs(value/den-1)
  tests.append(dict(test=label,A=A,B=B,index=idx,error=err,passed=bool(err<.10)))
 for (name,kind,idx),v in result.items():
  if kind in ('S','R') and idx>0:test(kind,name,'release',idx,v,idx)
  if kind=='frozen' and idx>2:test(kind,name,'cyclic',idx,v,result[name,'cyclic',idx])
  if kind=='cyclic' and idx in (6,12):
   for old,new,tag in [('h8_','h16_','mesh'),('_up_R8','_down_R8','orientation'),('_R4','_R8','step')]:
    if old in name:
     other=name.replace(old,new)
     test(tag,name,other,idx,v,result[other,'cyclic',idx])
 assert len(groups)==18 and len(tests)==58
 save(out/'calibrated.csv',rows);save(out/'tests.csv',tests)
 for kind in ['S','R','frozen','cyclic']:
  g=[r for r in rows if r['kind']==kind]
  print(kind,'equivalent factor GPa',min(r['equivalent_modulus_GPa'] for r in g),max(r['equivalent_modulus_GPa'] for r in g))
  if kind in ['cyclic','frozen']:
   v=[r['scaled_um'] for r in g if r['index']==12]
   print(kind,'cycle 12',min(v),max(v),'percent of interval',max(v)/2.8)
 for tag in ['S','R','frozen','mesh','orientation','step']:
  g=[t for t in tests if t['test']==tag and (tag in ['S','R','frozen'] or t['index']==12)]
  print(tag,sum(t['passed'] for t in g),len(g),100*max(t['error'] for t in g))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
