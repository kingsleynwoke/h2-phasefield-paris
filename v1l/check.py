"""Audit all six mesh records and all prescribed comparisons. No silent omissions."""
import csv,sys,json
from pathlib import Path
import numpy as np
root=Path(sys.argv[1])
def save(name,rows):
 with (root/name).open('w',newline='') as f:
  c=csv.DictWriter(f,fieldnames=rows[0]);c.writeheader();c.writerows(rows)
def read(f):return json.loads(f.read_text())
assert __debug__
vals={};steps=[];cases=[];tests=[];bounds=[]
for i in [4,8,16]:
 for side in ['up','down']:
  w=root/f'h{i}_{side}';meta=read(w/'checks.json')
  assert max(meta['assembly'].values())<1.e-8 and meta['seed']<1.e-9 and meta['elastic']<1.e-8
  assert meta['ok']==(meta['Kerr']<=.03 and meta['spread']<=.01 and meta['Cerr']<=.03 and meta['zerr']<=.01)
  bounds.append(dict(h=i,side=side,**{k:v for k,v in meta.items() if isinstance(v,(int,float))}))
  with np.load(w/'mesh.npz') as z:x=z['x'];t=z['t'];d=z['d']
  assert d.max()==1 and d.min()>=0
  ids=[np.flatnonzero(np.linalg.norm(x-p,axis=1)<1.e-10).item() for p in ([0,0],[9.95,.05])]
  if side=='up':ref=x.copy()
  assert np.array_equal(ref,x)
  for n in ([8,16] if i==16 else [8]):
   for k in 'STR':
    j=read(w/f'{k}{n}.json')
    assert j['state'] in ['COMPLETE','REJECT']
    cases.append(dict(h=i,side=side,kind=k,n=n,state=j['state'],count=len(j['steps']),reason=j.get('reason','')))
    assert len(j['steps'])==(2*n if j['state']=='COMPLETE' else j['step']-1)
    for it,z in enumerate(j['steps'],1):
     f=1700/3*(it/n if it<=n else 1-(it-n)/(2*n))
     assert z['i']==it and abs(z['F']-f)<1e-10 and abs(z['reaction']/f-1)<.002
     assert z['closure']<.002 and z['mechanical']<1e-10 and z['local']<1e-9 and z['replay']<1e-8
     steps.append(dict(h=i,side=side,kind=k,n=n,**z))
     if it%n:continue
     with np.load(w/f'{k}{n}_{it}.npz') as raw:u=raw['u'];p=raw['p'];s=raw['stress']
     assert abs(p.max()-z['pmax'])<1e-12 and p.max()>0
     for r,key in zip(ids,['global_um','local_um']):
      assert abs(2000*u[2*r+1]-z[key])<1e-10 and z[key]>0
     # Rebuild reactions with saved stresses and independently calculated P1 basis gradients.
     X=x[t];B=np.linalg.inv(np.concatenate([np.ones((len(t),3,1)),X],axis=2))[:,1:,:]
     A=np.linalg.det(X[:,1:]-X[:,:1])/2
     v=np.bincount(t.ravel(),((s[:,2:3]*B[:,0,:]+s[:,1:2]*B[:,1,:])*A[:,None]).ravel(),minlength=len(x))
     tied=(x[:,1]==0)&(x[:,0]>=(9.9 if k=='T' else 10)-1.e-10)
     assert np.max(abs(u[1::2][tied]))==0 and abs(-v[tied].sum()/f-1)<1e-8
     vals[k,i,side,n,it//n]=z
def pair(tag,p,q):
 for phase in (1,2):
  for key,lim in [('global_um',.01),('local_um',.05)]:
   u=vals.get((*p,phase),{}).get(key);v=vals.get((*q,phase),{}).get(key)
   den=min(u,v) if tag=='orientation' and u and v else v
   e=(u-v)/den if u and v else None
   tests.append(dict(test=tag,kind=p[0],h=p[1],side=p[2],n=p[3],phase=['peak','valley'][phase-1],quantity=key,A=u,B=v,difference=e,limit=lim,status='MISSING' if e is None else 'PASS' if abs(e)<=lim else 'FAIL'))
for k in 'STR':
 for side in ['up','down']:
  pair('descriptive',(k,4,side,8),(k,8,side,8))
  pair('grid',(k,8,side,8),(k,16,side,8))
  pair('step',(k,16,side,8),(k,16,side,16))
  if k!='S':
   for n in (8,16):pair('slit',(k,16,side,n),('S',16,side,n))
 for n in (8,16):pair('orientation',(k,16,'up',n),(k,16,'down',n))
assert len(cases)==24 and len(tests)==128
save('cases.csv',cases);save('tests.csv',tests);save('checks.csv',bounds);save('steps.csv',steps)
print(len(steps),'increments',sum(r['state']=='COMPLETE' for r in cases),'complete of 24')
for k in 'STR':
 for tag in ('grid','orientation','step','slit'):
  R=[r for r in tests if r['test']==tag and r['kind']==k]
  if not R:continue
  print(k,tag,sum(r['status']=='PASS' for r in R),'/',len(R),[max([abs(r['difference']) for r in R if r['quantity']==key and r['difference']!=None],default=None) for key in ['global_um','local_um']])
 ok=all(row['ok'] for row in bounds) and all(t['status']=='PASS' for t in tests if t['kind'] in ('S',k) and t['test']!='descriptive') and all(z['state']=='COMPLETE' for z in cases if z['kind'] in ('S',k))
 print(k,'PASS' if ok else 'REVIEW')
