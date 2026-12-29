'''V1H. Fixed-grid comparison of precrack representations.'''
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v1f'))
from spatial_r1 import (Model,make_mesh,Mechanics,solve,zero,unloading,step,record,replay_one,
                        Retry,write,get,digest,rise,P,np,argparse,dolfinx)
end=6.45
class SeedModel(Model):
 def lengths(self,d):
  tip,g=super().lengths(d)
  return max(end,tip),end+g-self.g0
 def start(self,kind):
  u,d,h=zero(self)
  original=self.line.copy()
  x=self.x[original,0]
  assert abs(x[8]-end)<1e-10
  err=0.
  if kind=='slit':
   self.free[2*original[:8]+1]=True
   self.line=original[8:]
  else:
   assert kind=='diffuse'
   d[original[:9]]=1.
   # Start from the Dirichlet solve. Report the projected residual of the
   # final constrained solution rather than the starting iterate.
   K,f=self.damage(h,1.)
   free=(d==0)&~self.collar
   y=d.copy()
   y[free]=solve.spsolve(K[free][:,free],(f-K@d)[free])
   lo=d.copy()
   d=solve.damage(self,1.,h,lo,np.clip(y,lo,1.))[0]
   z=np.clip(d-(K@d-f)/K.diagonal(),lo,1.)
   z[self.collar]=0
   err=float(abs(z-d).max())
   assert err<1e-9 and np.all(d[original[:9]]==1.) and np.all(d[self.collar]==0)
  self.g0=super().lengths(d)[1]
  self.init= (u,d,h)
  self.err=err
def mean_d(m,d):
 x=m.x[m.line,0];v=d[m.line]
 l,r=6.475,6.525
 assert np.all(np.diff(x)>0) and x[0]<l<r<x[-1]
 u=np.r_[l,x[(x>l)&(x<r)],r];y=np.interp(u,x,v)
 return float(np.sum(np.diff(u)*(y[1:]+y[:-1])*.5)/(r-l))

def trace(m,base,factor,limit=None):
 assert factor==1
 folder=base
 folder.mkdir(parents=True,exist_ok=True)
 meta=folder/'result.json'
 rec=dict(state='INCOMPLETE',factor=factor,accepted=[],rejected=[],replayed=0)
 state=m.init;count=0
 idx=int(np.argmin(np.linalg.norm(m.x-[6.5,0.],axis=1)))
 assert np.linalg.norm(m.x[idx]-[6.5,0.])<1e-10
 rec.update(initial=dict(d=float(state[1][idx]),mean_d=mean_d(m,state[1]),tip=m.lengths(state[1])[0],projected=m.err))
 def trial(key):
  nonlocal state,count
  count+=1
  f=folder/f'r{count:05d}.json'
  data=f.with_suffix('.npz')
  down=key['down']
  if f.exists():
   row=get(f);assert key==row['key']
   if row['ok']:assert digest(data)==row['sha256']
  else:
   row=dict(key=key,ok=False,trace=[])
   try:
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
  assert F==key['force']
  ck=dict(i=count,force=F,d=float(sol[1][idx]),dmax=float(sol[1].max()),A=info['A_away'],p=info['p_away'],R=info['reaction'],audit=audit,kind=key['kind'],cycle=key['cycle'],phase=key['phase'])
  ck.update(mean_d=mean_d(m,sol[1]),tip=m.lengths(sol[1])[0])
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
  for cyc in [1]:
   for i in range(1,(32 if cyc<3 else 5)*factor+1):
    pt=interval(cyc,i,grid[i-1],grid[i])
    if i==24*factor:
     peak=pt
     assert peak['A']==0.
     rec['peak1']=peak
   if cyc<3:
    if max(abs(x['R']/peak['R']-.5) for x in [valley,pt])>.002:raise Retry('ratio')
    valley=pt;rec[f'valley{cyc}']=pt
    write(meta,rec)
  if valley['p']<=0 or valley['A']<=0:raise Retry('activation')
  rec['state']='COMPLETE'
 except Retry as e:rec.update(state='REVIEW',reason=str(e))
 except InterruptedError:pass
 write(meta,rec);return rec

if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('out',type=Path)
 p.add_argument('kind',choices=['slit','diffuse'])
 p.add_argument('side',choices=['up','down'])
 p.add_argument('--pause',type=int)
 a=p.parse_args()
 assert __debug__ and dolfinx.__version__=='0.10.0'
 x,t,stats=make_mesh(4,a.side)
 m=SeedModel(x,t)
 m.start(a.kind)
 m.fe=Mechanics(m)
 folder=a.out/(a.kind+'_'+a.side)
 folder.mkdir(exist_ok=True,parents=True)
 write(folder/'tests.json',dict(assembly=m.fe.check(m),elastic=m.elastic_check(),mesh=stats))
 np.savez(folder/'initial.npz',x=m.x,t=m.t,d=m.init[1],free=m.free)
 result=trace(m,folder,1,a.pause)
 print(result['state'],result.get('reason',''))
