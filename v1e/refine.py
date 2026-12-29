"""Reference specimen phase sensitivity, no continuation of a failed trajectory."""
import sys,json,hashlib,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v1d'))
from pair import Model,mesh,Mechanics,check,unit,unloading,step,replay_one,record,zero,P,Retry,write,law,N,dolfinx
import numpy as np
import path,roots,solve,model
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(p):return json.loads(p.read_text())
def rise(t):return float(P*(.75-.25*np.cos(2*np.pi*t)))
def trace(m,base,factor,limit=None):
 folder=base/f'j{24*factor}'
 folder.mkdir(parents=True,exist_ok=True)
 meta=folder/'result.json'
 rec=dict(state='INCOMPLETE',factor=factor,accepted=[],rejected=[],replayed=0)
 state=zero(m);count=0
 idx=int(np.argmin(np.linalg.norm(m.x-[6.4,0.],axis=1)))
 assert np.linalg.norm(m.x[idx]-[6.4,0.])<1e-10
 def trial(key):
  nonlocal state,count
  count+=1
  f=folder/f'r{count:05d}.json'
  data=f.with_suffix('.npz')
  arc=key['kind']=='arc';down=key['down']
  if f.exists():
   row=get(f);assert key==row['key']
   if row['ok']:assert digest(data)==row['sha256']
  else:
   row=dict(key=key,ok=False,trace=[])
   try:
    if arc:
     # Pass fat=False to mechanics on this dry (fixed A) diagnostic continuation.
     r,sol=path.advance(m,state,idx,key['force'],.005)
     row['trace']=r['trace']
     if not r['converged']:raise Retry(r['reason'])
     F=r['load'];info=r['info']
     info.update(change=r['trace'][-1]['change'],damage=r['trace'][-1]['projected'])
    else:
     F=key['force']
     with unloading():sol,info=step(m,state,1.,F,down,trace=row['trace'])
     record(m,sol,state,info,F,1.)
    if info['force_error']>=.002:raise Retry('reaction')
    with data.with_suffix('.part').open('wb') as fp:np.savez(fp,u=sol[0],d=sol[1])
    data.with_suffix('.part').replace(data)
    row.update(ok=True,F=F,info=info,sha256=digest(data))
   except Retry as e:row.update(reason=str(e))
   write(f,row)
  if not row['ok']:
   rec['rejected'].append(dict(i=count,**key,reason=row['reason']))
   print(folder.name,count,'reject',row['reason'],flush=True)
   raise Retry(row['reason'])
  F=row['F'];info=row['info']
  with np.load(data) as z:
   sol,audit=replay_one(m,state,z['u'],z['d'],F,1.,down,info)
  if not down:assert np.array_equal(sol[2][:,:,8],state[2][:,:,8])
  if arc:
   assert abs(sol[1][idx]-state[1][idx]-.005)<1e-8
   assert roots.audit(m,state,sol,F,False)['ok']
  else:assert F==key['force']
  ck=dict(i=count,force=F,d=float(sol[1][idx]),dmax=float(sol[1].max()),A=info['A_away'],p=info['p_away'],R=info['reaction'],audit=audit,kind=key['kind'],cycle=key['cycle'],phase=key['phase'])
  rec['accepted'].append(ck);rec['replayed']+=1;state=sol
  print(folder.name,count,key['kind'],key['cycle'],key['phase'],round(F,7),round(ck['d'],7),flush=True)
  if limit is not None and len(rec['accepted'])>=limit:raise InterruptedError()
  return ck
 def interval(cyc,i,l,r,dep=0):
  key=dict(kind='force',cycle=cyc,phase=i,left=float(l),right=float(r),depth=dep,force=rise(r) if cyc else float(P*.5*r),down=bool(cyc and i>24*factor))
  try:return trial(key)
  except Retry:
   if dep==10:raise
   mid=(l+r)/2
   interval(cyc,i,l,mid,dep+1)
   return interval(cyc,i,mid,r,dep+1)
 try:
  for i in range(1,9):valley=interval(0,i,(i-1)/8,i/8)
  grid=np.r_[.5*(1.-(1.-np.arange(24*factor+1)/(24*factor))**1.45),np.linspace(.5,1.,8*factor+1)[1:]]
  for cyc in [1,2,3]:
   for i in range(1,(32 if cyc<3 else 5)*factor+1):
    pt=interval(cyc,i,grid[i-1],grid[i])
    if i==24*factor:peak=pt
   if cyc<3:
    if max(abs(x['R']/peak['R']-.5) for x in [valley,pt])>.002:raise Retry('ratio')
    valley=pt;rec[f'valley{cyc}']=pt
    write(meta,rec)
  if valley['p']<=0 or valley['A']<=0:raise Retry('activation')
  if factor==1 and max(abs(valley['dmax']-.6671430607970331),abs(valley['A']-150.12271220079919))>=1e-7:raise Retry('V1D valley not reproduced')
  rec['switch']=pt;points=[pt];fall=False
  for i in range(1,81):
   # Original kernel with fatigue disabled equals U1 on a rising leg.
   def freeze(e,d,h,s,unused):return model.material(e,d,h,s,False)
   saved=solve.material
   try:
    solve.material=freeze
    pt=trial(dict(kind='arc',cycle=3,phase=i,force=pt['force'],down=False))
   finally:solve.material=saved
   points.append(pt)
   delta=pt['force']-points[-2]['force']
   if not .5*P<pt['force']<=P or abs(delta)<=1.e-5 or (fall and delta>0):raise Retry('irregular turn')
   fall=delta<0
   if len(points)>=5:
    dif=np.diff([x['force'] for x in points[-5:]])
    if min(dif[:2])>1.e-5 and max(dif[2:])< -1.e-5:
     rec.update(peak=points[-3],state='TURN');break
  else:raise Retry('turn not found')
 except Retry as e:rec.update(state='REVIEW',reason=str(e))
 except InterruptedError:pass
 write(meta,rec);return rec
def compare(cases):
 result=dict(cases=cases,state='REVIEW',V2=False)
 if any(r['state']=='INCOMPLETE' for r in cases):result['state']='INCOMPLETE'
 elif all(r['state']=='TURN' for r in cases):
  result.update(screen={},state='SCREEN_MET')
  for group,key,tol in [('valley2','dmax',.02),('peak','d',.02),('peak','force',.01)]:
   vals=np.array([r[group][key] for r in cases]);diff=abs(np.diff(vals))
   if key=='force':diff/=vals[1:]
   good=bool(diff[1]<tol and (diff[1]<diff[0] or diff[0]<tol))
   result['screen'][group+'_'+key]=dict(values=vals.tolist(),changes=diff.tolist(),limit=tol,ok=good)
   if not good:result['state']='REVIEW'
 return result
def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('out',type=Path);parser.add_argument('--pause',type=int);parser.add_argument('--factor',type=int,choices=[1,2,4])
 a=parser.parse_args()
 assert __debug__ and dolfinx.__version__=='0.10.0'
 m=Model(*mesh());m.fe=Mechanics(m)
 tests=dict(unit=unit(),kernel=check(),elastic=m.elastic_check(),assembly=m.fe.check(m))
 a.out.mkdir(exist_ok=True,parents=True)
 file=a.out/'mesh.npz'
 if file.exists():
  with np.load(file) as z:assert np.array_equal(z['t'],m.t) and np.array_equal(z['x'],m.x)
 else:
  with file.with_suffix('.part').open('wb') as fp:np.savez(fp,t=m.t,x=m.x)
  file.with_suffix('.part').replace(file)
 cases=[trace(m,a.out,f,a.pause) for f in ([a.factor] if a.factor else [1,2,4])]
 if a.factor:return
 result=compare(cases);result['tests']=tests
 write(a.out/'summary.json',result)
 print(result['state'],result.get('screen',{}),flush=True)
if __name__=='__main__':main()
