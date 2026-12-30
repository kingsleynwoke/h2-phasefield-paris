"""Recompute exposure screens from the archived histories."""
from pathlib import Path
import json,csv,sys
def save(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def run(root,out):
 vals={};tests=[]
 for f in sorted(root.glob('*.json')):
  r=json.loads(f.read_text());n=r['n']
  g=r['grid'];s=r['side'];level=r['level'];mode=r['timing'];hz=r['hz']
  rows=list(csv.DictReader(f.with_suffix('.csv').open()))
  assert len(rows)==8*n and abs(r['sec']-(1 if mode=='compressed' else 4)/hz)<1e-10
  assert abs(r['initial_mass']+sum(float(p['reaction']) for p in rows)-r['total'])<1e-8*r['total']
  assert max(float(p['balance']) for p in rows)<1e-8 and max(float(p['res']) for p in rows)<1e-9
  assert min(float(p['min_y']) for p in rows)>=-1e-10 and min(float(p['min_c']) for p in rows)>=-1e-10
  assert r['sealed']<1e-8 and r['contact_pass']==(r['initial_mass']/r['total']<.1)
  vals[g,s,n,level,mode,hz]=r
 assert len(vals)==16
 def pick(s,j=16,n=4,d=.5,m='direct',f=1):return vals[j,s,n,d,m,f]
 def comp(label,s,A,B):
  t=dict(test=label,side=s)
  for key in ('total','c','theta'):
   v=A[key]/B[key]-1;t[key]=v;t[key+'_within_5pct']=abs(v)<.05
  tests.append(t);print(label,s,*[round(100*t[k],3) for k in ('total','c','theta')])
 for s in ('up','down'):
  b=pick(s)
  comp('mesh',s,pick(s,j=8),b)
  comp('phase',s,b,pick(s,n=8))
  for d in (.5,.9):comp('access'+str(d),s,pick(s,d=d),pick(s,d=0))
  for m in ['compressed','stretch']:comp(m,s,pick(s,m=m),b)
  comp('slow',s,pick(s,f=.1),b)
 for j in (8,16):comp('orientation'+str(j),'up/down',pick('up',j),pick('down',j))
 save(out/'summary.csv',list(vals.values()));save(out/'checks.csv',tests)
 print('contact passes',sum(r['contact_pass'] for r in vals.values()),'of',len(vals))
 print('activated',[(k,v['initial_nodes'],v['final_nodes']) for k,v in vals.items() if v['final_nodes']>v['initial_nodes']])
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
