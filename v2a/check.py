"""Convergence tests. Run on a clean copy of all result directories."""
from pathlib import Path
import numpy as np,json,csv,sys
root=Path(sys.argv[1]);out=Path(sys.argv[2])
def load(p):return json.loads(p.read_text())
def save(f,r):
 with (out/f).open('w',newline='') as h:
  w=csv.DictWriter(h,fieldnames=r[0]);w.writeheader();w.writerows(r)
trials=[];records={};tests=[]
for folder in ('a2test','a2rel','a2ext','a2fine'):
 for path in sorted((root/folder).glob('*/air.json')):
  z=load(path)
  assert z['status'] in ['COMPLETE','REJECT']
  trials.append(dict(directory=folder,case=path.parent.name,status=z['status'],count=len(z['steps']),detail=z.get('reason','')))
  if z['status']!='COMPLETE' or (folder=='a2test' and z['kind']=='R'):continue
  t=z['steps'];n=z['n'];j=z['j'];side=z['side'];kind=z['kind']
  assert len(t)==5*n and z['checks']['ok']
  assert min(np.diff([r['total'] for r in t]))>=-1.e-10
  def record(c,r,D):
   assert D>0
   records[c,j,n,side,kind]=dict(cycle=c,j=j,n=n,side=side,kind=kind,D=D,peak=r[-n-1]['opening_um'],valley=r[-1]['opening_um'],control=r[-1]['control'],dchange=r[-1]['control']-r[-2*n-1]['control'],Fmax=r[-1]['maxA'],active=r[-1]['activated'],front=r[-1]['advance'])
  record(2,t,z['D2'])
  if j>4 and '--early' not in sys.argv:
   v=load(root/'a2more'/path.parent.name/'history.json')
   assert v['status'] in ('COMPLETE','REJECT')
   trials.append(dict(directory='a2more',case=path.parent.name,status=v['status'],count=len(v['steps']),detail=v.get('reason','')))
   if (root/'a2retry'/path.parent.name/'history.json').exists():
    assert v['status']=='REJECT'
    v=load(root/'a2retry'/path.parent.name/'history.json')
    assert v['status'] in ['COMPLETE','REJECT']
    trials.append(dict(directory='a2retry',case=path.parent.name,status=v['status'],count=len(v['steps']),detail=v.get('reason','')))
   t=t+v['steps']
   if v['status']=='COMPLETE':
    assert len(v['steps'])==8*n
    record(6,t,v['steps'][-1]['Dcycle'])
  for r in t:
   assert r['mechanical']<1e-10 and r['damage']<1e-9 and r['local']<1e-9
   assert r['change']<1e-8 and r['replay']<1e-8 and r['balance']<.002
assert sum(k[0]==2 for k in records)==14
for f in sorted((root/'a2test').glob('*_R*/air.json')):
 x=load(f)['steps'];y=load(root/'a2ext'/f.parent.name/'air.json')['steps']
 print(f.parent.name,'paired steps',len(x),'max output difference',max([abs(a[k]-b[k]) for a,b in zip(x,y) for k in ['opening_um','total','control','maxA','advance']] or [None]))
for (c,j,n,side,kind),v in sorted(records.items()):
 def pair(test,j1,n1,s1,k1):
  key=(c,j1,n1,s1,k1)
  if key not in records:return
  ref=records[key]
  D=v['D']/ref['D']-1
  opening=max(abs(v[s]/ref[s]-1) for s in ('peak','valley'))
  ctrl=abs(v['control']-ref['control'])
  chg=abs(v['dchange']-ref['dchange'])
  tests.append(dict(cycle=c,j=j,n=n,side=side,kind=kind,test=test,D=D,opening=opening,ctrl=ctrl,chg=chg,energy_check=abs(D)<.05 if test!='R_over_S' else abs(D)>.05,opening_check=opening<.01,control_check=ctrl<.02))
 if j<16:pair('mesh',2*j,n,side,kind)
 if n==4:pair('step',j,8,side,kind)
 if side=='up':pair('orientation',j,n,'down',kind)
 if kind=='R':pair('R_over_S',j,n,side,'S')
save('paths.csv',list(records.values()));save('trials.csv',trials);save('tests.csv',tests)
for c in [2,6]:
 for name in ['mesh','step','orientation','R_over_S']:
  rr=[x for x in tests if x['cycle']==c and x['test']==name]
  if not rr:continue
  print(c,name,'count',len(rr),'D%,opening%,ctrl',[(round(min(x[k] for x in rr)*s,5),round(max(x[k] for x in rr)*s,5)) for k,s in [('D',100),('opening',100),('ctrl',1)]])
  if name!='R_over_S':
   print('failures',[(x['j'],x['kind'],x['side'],x['n']) for x in rr if not all(x[k] for k in ['energy_check','opening_check','control_check'])])
