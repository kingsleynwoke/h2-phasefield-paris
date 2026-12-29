"""Audit matched direct attempts without counting cutbacks as new observations."""
import numpy as np, json, csv, hashlib, sys
from pathlib import Path
w,h=map(Path,sys.argv[1:3])
def read(p):return json.loads(p.read_text())
rows=[]
for k in ['slit_up','slit_down','diffuse_up','diffuse_down']:
 a=read(w/k/'result.json')
 assert a['theta']==0. and a['q']==a['by']==1. and max(a['elastic'],*a['assembly'].values())<1.e-8
 assert a['state'] in ['ACCEPT','REJECT']
 b=read(h/k/'r00033.json')
 with np.load(w/k/'initial.npz') as z,np.load(h/k/'initial.npz') as zz:
  assert all(np.array_equal(z[m],zz[m]) for m in ['x','t','free'])
  assert abs(z['d']-zz['d']).max()<1.e-10
  prev=z['d']
  for i,t in enumerate(a['accepted'],1):
   p=w/k/f'r{i:05}.npz'
   assert hashlib.sha256(p.read_bytes()).hexdigest()==t['sha256']
   with np.load(p) as data:
    assert np.all(data['u'][~z['free']]==0) and np.isfinite(data['u']).all()
    assert data['d'].max()<=1. and (data['d']-prev).min()>=-1.e-10
    prev=data['d']
   assert max(t['audit'].values())<1e-7 and t['info']['force_error']<.002
   assert abs(t['force']-read(h/k/f'r{i:05}.json')['key']['force'])<1e-10
   if i<=32:assert t['info']['A_max']==0.
   else:assert t['info']['A_away']>0.
 assert i==32+(a['state']=='ACCEPT')
 target=a.get('rejection',t)
 assert target['i']==33 and target['force']==b['key']['force'] and b['key']['depth']==0
 rows.append(dict(case=k,load=target['force'],uniform_accepted=b['ok'],uniform_reason=b.get('reason'),uncharged=a['state'],uncharged_reason=target.get('reason'),uncharged_peak_p=a['accepted'][31]['info']['p_away'],uncharged_max_damage_change=target['info'].get('damage_step'),uncharged_tip_change=target['info'].get('tip_advance')))
with (w/'air.csv').open('w',newline='') as fp:
 a=csv.DictWriter(fp,fieldnames=rows[0]);a.writeheader();a.writerows(rows)
print('Uncharged direct rejections:',sum(t['uncharged']=='REJECT' for t in rows))
