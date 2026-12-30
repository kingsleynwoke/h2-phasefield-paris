"""Recompute both substitution orders and their interactions."""
import sys,csv
from pathlib import Path
def read(p):return list(csv.DictReader(p.open()))
def save(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def run(root,out):
 vals={};rows=[];comp=[]
 for j in (8,16):
  for side in ('up','down'):
   name=f'h{j}_{side}_R8.csv'
   data=read(root/'f2run'/name)
   if (root/'f2retry'/name).exists():
    dup=read(root/'f2retry'/name)
    assert len(data)==4
    for a,b in zip(data,dup):
     for key in ('A0','An','Af','A1'):
      assert abs(float(a[key])-float(b[key]))<1e-8
    data=dup
   assert len(data)==6
   ref={int(r['index']):float(r['inferred_mm']) for r in read(root/'d2run'/name) if r['kind']=='frozen'}
   for r in data:
    cyc=int(r['cycle']);R=float(r['R_over_ell'])
    a,b,c,d=[float(r[v]) for v in ['A0','A1','An','Af']]
    assert abs(a-ref[2])<1e-8 and abs(b-ref[cyc])<1e-8
    assert float(r['mechanical'])<1e-10 and float(r['replay'])<1e-8
    near=500*((c-a)+(b-d));far=500*((d-a)+(b-c));total=1000*(b-a)
    assert abs(near+far-total)<1e-6 and abs(near/total-float(r['share']))<1e-10
    assert max(abs(near-float(r['near_um'])),abs(far-float(r['far_um'])),abs(total-float(r['total_um'])),abs(1000*(a+b-c-d)-float(r['interaction_um'])))<1e-6
    vals[j,side,cyc,R]=(total,near,far)
    rows.append(dict(**r,above90=near/total>.9))
 for j in (8,16):
  for cyc in (6,12):
   for R in (.5,1.,2.):
    raw=[x-y for x,y in zip(vals[j,'up',cyc,R],vals[j,'down',cyc,R])]
    comp.append(dict(grid=j,cycle=cyc,R_over_ell=R,diagonal_um=raw[0],near_um=raw[1],far_um=raw[2]))
    if R==1:print(j,cyc,raw)
 for R in (.5,1.,2.):
  f=[float(r['share']) for r in rows if float(r['R_over_ell'])==R]
  print(R,min(f),max(f),sum(x>.9 for x in f),len(f))
 print('maximum interaction',max(abs(float(x['interaction_um'])) for x in rows))
 save(out/'shares.csv',rows);save(out/'differences.csv',comp)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
