"""Recompute V2J screens directly from all time traces."""
from pathlib import Path
import math,csv,json,sys
def read(p):
 with p.open() as f:return list(csv.DictReader(f))
def save(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def run(root,out):
 vals={};tests=[]
 half=read(root/'j2run/half.csv')
 assert len(half)==6 and all(abs(float(z['integral'])/float(z['exact'])-1)<.02 for z in half)
 for path in sorted((root/'j2run').glob('*.json')):
  r=json.loads(path.read_text());n=r['n']
  rows=read(path.with_suffix('.csv'))
  t=(1 if r['mode']=='compressed' else 4)/r['hz']
  assert len(rows)==8*n and abs(r['sec']-t)<1e-10
  assert r['sealed']<1e-8 and r['max_balance']<1e-8 and r['max_res']<1e-9
  net=0
  for i,q in enumerate(rows,1):
   p={k:float(v) for k,v in q.items()};assert all(map(math.isfinite,p.values()))
   assert abs(p['sec']-i*t/(8*n))<1e-10
   net+=p['exchange'];assert abs(net/p['total']-1)<1e-8
   assert p['balance']<1e-8 and p['res']<1e-9 and p['min_y']>=-1e-10
  assert all(r[k]==v for k,v in p.items())
  vals[r['side'],r['div'],r['pad'],r['level'],n,r['mode'],r['hz']]=r
 assert len(vals)==26,len(vals)
 def pick(s,j=16,b=2.4,g=0,n=4,m='direct',f=1):return vals[s,j,b,g,n,m,f]
 def comp(label,s,A,B,lim=.05):
  t=dict(test=label,side=s,limit=lim)
  for key in ('total','c','theta'):t[key]=A[key]/B[key]-1
  t['outcome']='diagnostic' if not lim else ('pass' if max(abs(t[k]) for k in ('total','c','theta'))<=lim else 'fail')
  tests.append(t);print(label,s,*[round(100*t[k],3) for k in ('total','c','theta')],t['outcome'])
 for s in ('up','down'):
  b=pick(s)
  comp('grid8/16',s,pick(s,8),b)
  comp('phase',s,b,pick(s,n=8))
  for hz in [1,.1]:comp('pad'+str(hz),s,pick(s,f=hz),pick(s,b=4.8,f=hz),.01)
  for g in (0,.9,.5):
   comp('grid16/32g'+str(g),s,pick(s,g=g),pick(s,32,g=g))
   if g:
    for j in (16,32):comp('access'+str(g)+'d'+str(j),s,pick(s,j,g=g),pick(s,j),0)
  for m in ['compressed','stretch']:comp(m,s,pick(s,m=m),b,0)
  comp('slow',s,pick(s,f=.1),b,0)
  iv=[json.loads(path.read_text()) for path in sorted((root/'i2run').glob('*.json'))]
  old,=[r for r in iv if (r['grid'],r['side'],r['n'],r['level'],r['timing'],r['hz'])==(16,s,4,0,'direct',1)]
  comp('V2I/V2J',s,old,b,0)
 for k in sorted(vals):
  if k[0]=='up':comp('orientation'+'_'.join(map(str,k[1:])),'up/down',vals[k],vals[('down',*k[1:])])
 for j in (16,32):
  for g in (.9,.5):
   q=[r for r in tests if r['test']=='access'+str(g)+'d'+str(j)]
   assert len(q)==2
   print('access',j,g,{m:(q[0][m]*q[1][m]>0 and min(abs(p[m]) for p in q)>.05) for m in ['total','c','theta']})
 save(out/'summary.csv',list(vals.values()));save(out/'checks.csv',tests)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
