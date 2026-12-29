"""Recompute V1H diagnostics using only the saved fields and NumPy."""
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
def read(p):return json.loads(p.read_text())
def pin(x):
 # Independent normalized weights for the same 40 degree arc as verification/pin.py.
 r=x-[0,.275*25.4]
 a=np.arctan2(r[:,0],r[:,1])
 j=np.flatnonzero((abs(np.linalg.norm(r,axis=1)-.125*25.4)<1e-8)&(abs(a)<=np.pi/9+1e-9))
 j=j[np.argsort(a[j])]
 assert len(j)==17
 f=np.zeros_like(x)
 e=np.diff(x[j],axis=0)
 h=e[:,::-1]*[-.5,.5]
 f[j[1:]]+=h
 f[j[:-1]]+=h
 return f.ravel()/f[:,1].sum()
def one(folder):
 c=read(folder/'result.json')
 assert c['state'] in ('COMPLETE','REVIEW') and len(c['accepted'])==c['replayed']
 with np.load(folder/'initial.npz') as z:x,t,d0,free=(z[j] for j in ('x','t','d','free'))
 test=read(folder/'tests.json')
 assert max(test['elastic'],*test['assembly'].values())<1.e-8
 assert c['initial']['projected']<1e-9
 idx=np.argmin(np.linalg.norm(x-[6.5,0.],axis=1))
 assert np.linalg.norm(x[idx]-[6.5,0.])<1e-10 and d0[idx]==c['initial']['d']
 f=pin(x)
 tri=x[t]
 grad=np.linalg.inv(np.concatenate([np.ones((len(t),3,1)),tri],axis=2))[:,1:]
 ahead=tri[:,:,0].min(axis=1)>=6.45-1e-10
 dprev=d0
 for a in c['accepted']:
  p=folder/f"r{a['i']:05}.npz"
  meta=read(p.with_suffix('.json'))
  assert meta['ok'] and hashlib.sha256(p.read_bytes()).hexdigest()==meta['sha256']
  with np.load(p) as z:d=z['d'];u=z['u']
  assert (u[~free]==0).all() and (d>=dprev-1e-10).all() and d.max()<=1. and d[idx]==a['d']
  assert abs(a['R']-a['force'])/841.4233<.002 and max(a['audit'].values())<1e-7
  if a['phase']<=24:assert meta['info']['A_max']==0
  dprev=d
  if a not in [c['peak1'],c.get('valley1')]:continue
  L=grad[ahead]@u.reshape(-1,2)[t[ahead]]
  E=(L+L.transpose(0,2,1))*.5
  yield dict(case=folder.name,stage='peak' if a==c['peak1'] else 'valley',initial=d0[idx],control=d[idx],
             increment=d[idx]-d0[idx],line_increment=a['mean_d']-c['initial']['mean_d'],
             tip_increment_mm=a['tip']-c['initial']['tip'],A=a['A'],max_eyy_ahead=E[:,1,1].max(),
             pin_mm=2*float(f@u),replayed=c['replayed'],rejected=len(c['rejected']))
 if c['state']=='COMPLETE':assert c['valley1']['A']>0 and c['valley1']['p']>0
def run(root):
 names=['slit_up','slit_down','diffuse_up','diffuse_down']
 for side in ['up','down']:
  with np.load(root/('slit_'+side)/'initial.npz') as a,np.load(root/('diffuse_'+side)/'initial.npz') as b:
   assert all(np.array_equal(a[j],b[j]) for j in ['x','t'])
   assert (a['free']!=b['free']).sum()==8 and (b['d']==1.).sum()==9
 rows=[r for k in names for r in one(root/k)]
 checks=[]
 for stage in ['peak','valley']:
  by={row['case']:row for row in rows if row['stage']==stage}
  for i,j in [(0,2),(1,3),(0,1),(2,3)]:
   if names[i] not in by or names[j] not in by:
    checks.append(dict(stage=stage,left=names[i],right=names[j],difference=None,below_limit=None,relative_pin_change=None))
    continue
   l,r=by[names[i]],by[names[j]]
   v=abs(l['increment']-r['increment'])
   checks.append(dict(stage=stage,left=names[i],right=names[j],difference=v,below_limit=bool(v<.02),
     relative_pin_change=abs(l['pin_mm']-r['pin_mm'])/min(l['pin_mm'],r['pin_mm'])))
 controls=[]
 for name in names:
  case=read(root/name/'result.json')
  off=read(root/('off_'+name+'.json'))
  wt=read(root/('weighted_'+name+'.json'))
  assert off['ok'] and len(off['accepted'])==8
  for r in off['accepted']:
   fp=root/f"off_{name}_{r['phase']}.npz"
   assert hashlib.sha256(fp.read_bytes()).hexdigest()==r['sha256']
   assert r['info']['A_max']==0 and max(r['audit'].values())<1.e-7
  if wt['ok']:assert wt['projected']<1e-7 and wt['replay_mechanical']<1e-7 and wt['difference']<1.e-10
  a=case['accepted'][-1]
  assert len(case['accepted'])+len(case['rejected'])==len(list((root/name).glob('r[0-9]*.json')))
  controls.append(dict(case=name,state=case['state'],last_phase=a['phase'],last_load=a['force'],reason=case.get('reason'),accepted=case['replayed'],rejected=len(case['rejected']),off=off['ok'],weighted=wt['ok'],weight_reason=wt.get('reason')))
 with (root/'probe.csv').open() as fp: probes=list(csv.DictReader(fp))
 assert len(probes)==8
 for r in probes:
  gate=380.**2/(2*207000.*.79)
  gain=(max(float(r['psi_peak'])-gate,0)-max(float(r['psi_probe'])-gate,0))/(.3*(1-.89*.7930605251))
  assert abs(gain-float(r['Amax']))<1e-9 and float(r['mechanical'])<1e-10
  assert abs(next(t['pin_mm'] for t in rows if t['case']==r['case'] and t['stage']=='peak')-float(r['peak_pin_mm']))<1e-10
 for k,rr in [('seed',rows),('comparisons',checks),('controls',controls)]:
  with (root/(k+'.csv')).open('w',newline='') as fp:
   a=csv.DictWriter(fp,fieldnames=rr[0]);a.writeheader();a.writerows(rr)
 print(len(rows),'records,',sum(x['below_limit'] is True for x in checks),'of 8 below 0.02,',sum(x['below_limit'] is None for x in checks),'unavailable. V2 held.')
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('out',type=Path)
 run(p.parse_args().out)
