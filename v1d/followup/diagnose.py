"""Run from repository root with V1D source tree, e.g. python diagnose.py pathwork daudit/drive daudit/out replay"""
import sys,json,hashlib,inspect,shutil,csv
from pathlib import Path
src,drive,out=map(Path,sys.argv[1:4])
mode=sys.argv[4]
sys.path.insert(0,str(src.resolve()/'v1d'))
from pair import *
import roots,path
from model import fatigue
out.mkdir(exist_ok=True,parents=True)
def read(file):return json.loads(file.read_text())
def csvout(file,rows):
 with (out/file).open('w',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)
def replay():
 meta=read(drive/'source.json')
 for f,sha in meta['hashes'].items():
  assert hashlib.sha256((src/f).read_bytes()).hexdigest()==sha,f
 target=read(drive/'v1d.json')
 assert meta['commit']=='92b337b2d5d0e2a57421a42e980127567362b888'
 dest=out/'replayed'
 dest.mkdir(exist_ok=True)
 for f in [*drive.glob('t*.json'),*drive.glob('t*.npz'),drive/'mesh.npz']:shutil.copyfile(f,dest/f.name)
 assert len(list(dest.glob('t*.json')))==106
 import pair
 result=[];records=[];reject=[]
 orig=pair.replay_one
 last=[None,None]
 def keep(m,old,u,d,F,scale,down,info):
  s,check=orig(m,old,u,d,F,scale,down,info)
  j=int(scale!=1.)
  last[j]=s
  if not down:assert np.array_equal(old[2][:,:,8],s[2][:,:,8])
  if j==0:
   h=s[2];away=~m.collar[m.t].any(axis=1)
   ix=int(d.argmax())
   result.append(dict(F=F,dmax=float(d[ix]),x=m.x[ix,0],y=m.x[ix,1],p=h[away,:,4].max(),A=h[away,:,8].max(),Fmin=fatigue(h[away,:,8].max()),tip=info['tip'],max_dA=(h[:,:,8]-old[2][:,:,8]).max(),gamma=info['a_gamma']))
  return s,check
 pair.replay_one=keep
 rep=program(dest)
 for key in ['reason','state','accepted','rejected','replayed','cycles','last','last_rejection']:assert rep[key]==target[key],key
 assert abs(rep['max_error']-target['max_error'])<1e-10
 for f in sorted(dest.glob('t*.json')):
  r=read(f);key=dict(index=int(f.stem[1:]),**r['key'])
  if r['status']=='ACCEPTED':
   records.append(dict(**key,**result[len(records)],error=max(r['errors'].values()),outer=r['info'][0]['outer']))
  else:reject.append(dict(**key,reason=r['reason']))
 assert len(records)==90 and len(reject)==16
 csvout('accepted.csv',records);csvout('rejected.csv',reject)
 np.savez(out/'old.npz',**{v+str(j):a for j,s in enumerate(last) for v,a in zip('udh',s)})
 print('replay OK',rep['worst'],flush=True)
if mode=='replay':replay();sys.exit()
m=Model(*mesh());m.fe=Mechanics(m);m.fe.check(m)
with np.load(out/'old.npz') as z:prior=[tuple(z[c+str(j)] for c in 'udh') for j in (0,1)]
F0=read(drive/'t00105.json')['key']['force'];F1=read(drive/'t00106.json')['key']['force']
old=prior[0];idx=int(old[1].argmax())
if mode=='cap':
 with unloading():
  srcstep=inspect.getsource(solve.step)
  assert 'range(1,81)' in srcstep
  ns=vars(solve).copy()
  exec(srcstep.replace('range(1,81)','range(1,321)'),ns)
  j=int(sys.argv[5]);tr=[];a=dict(scale=scales[j],force=F1,trace=tr,success=False)
  try:
   sol,info=ns['step'](m,prior[j],scales[j],F1,False,trace=tr)
   record(m,sol,prior[j],info,F1,scales[j])
   chk,log=replay_one(m,prior[j],*sol[:2],F1,scales[j],False,info)
   assert np.array_equal(chk[2],sol[2])
   np.savez(out/f'cap{j}.npz',u=sol[0],d=sol[1],h=sol[2])
   a.update(success=True,info=info,checks=log)
  except Retry as e:a['reason']=str(e)
  write(out/f'cap{j}.json',a);print(j,len(tr),a.get('reason'),a.get('info'))
 sys.exit()
if mode=='compare':
 rr=[read(out/f'cap{j}.json') for j in (0,1)]
 if all(r['success'] for r in rr):
  sol=[tuple(np.load(out/f'cap{j}.npz')[c] for c in 'udh') for j in (0,1)]
  diff=differences(m,prior,sol,[r['info'] for r in rr])
  write(out/'cap_error.json',diff);print(max(diff.values()))
 sys.exit()
def probe(inc,label):
 # On a V1D rise the original kernel called with fat=False freezes A.
 # Use both independent material calls in that same mode.
 def freeze(e,d,h,s,unused):return model.material(e,d,h,s,False)
 solve.material=roots.material=freeze
 r,sol=path.advance(m,old,idx,F0,inc)
 a=dict(increment=float(inc),success=False)
 if sol is not None:
  assert np.array_equal(sol[2][:,:,8],old[2][:,:,8])
  check=roots.audit(m,old,sol,r['load'],False)
  r['audit']=check
  a.update(force=r['load'],d=sol[1][idx],success=check['ok'],outer=r['outer'])
 print(label,a,flush=True)
 write(out/(label+'.json'),r)
 return a,sol
if mode=='probe':
 for n in range(int(sys.argv[7])+int(sys.argv[5]),int(sys.argv[8])+1,int(sys.argv[6])):probe(n*.0005,'probe%02d'%n)
if mode=='half':
 for n in (19.5,20.5):probe(n*.0005,'half%d'%round(2*n))
if mode=='root':
 n=int(sys.argv[5])
 pts=[(0.,F0-F1)]+[(r['increase'],r['load']-F1) for r in [read(p) for p in sorted(out.glob('probe*.json'))] if r.get('audit',{}).get('ok')]
 lo,hi=[(a,b) for a,b in zip(pts,pts[1:]) if a[1]*b[1]<0][n]
 samples=[lo,hi]
 for it in range(10):
  (l,a),(r,b)=next((x,y) for x,y in zip(sorted(samples),sorted(samples)[1:]) if x[1]*y[1]<0)
  inc=l-a*(r-l)/(b-a)
  if len(samples)>=3:
   x,y=np.array(sorted(samples,key=lambda v:abs(v[1]))[:3]).T
   real=[float(t.real) for t in np.polynomial.Polynomial.fit(x,y,2).roots() if np.isreal(t) and l<t.real<r]
   if len(real)==1:inc=real[0]
  rr,sol=probe(inc,f'search{n}_{it}')
  if not rr['success']:break
  err=rr['force']-F1
  if abs(err)<1e-8:
   check=roots.audit(m,old,sol,F1,False)
   assert check['ok']
   write(out/f'root{n}.json',dict(target=F1,idx=idx,x=m.x[idx].tolist(),control=sol[1][idx],load_error=err,check=check,bracket=[lo,hi]))
   np.savez(out/f'root{n}.npz',u=sol[0],d=sol[1],h=sol[2])
   break
  samples.append((inc,err))
 assert (out/f'root{n}.json').exists()
if mode=='direction':
 def freeze(e,d,h,s,unused):return model.material(e,d,h,s,False)
 solve.material=roots.material=freeze
 sols=[tuple(np.load(out/f'root{j}.npz')[c] for c in 'udh') for j in (0,1)]
 change=sols[1][1]-sols[0][1]
 sep=abs(change).max()
 assert sep>1e-4
 v=np.maximum(change,0.);v/=v.max()
 result=dict(separation=sep,checks=[roots.directional(m,old,F1,sol,v) for sol in sols])
 write(out/'direction.json',result);print(result)
