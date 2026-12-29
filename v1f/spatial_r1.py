"""V1F spatial study. Force and inverse control adapted from V1E."""
import sys,json,hashlib,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v1d'))
from pair import Model,mesh,Mechanics,check,unit,unloading,step,replay_one,record,zero,P,Retry,write,law,N,dolfinx
import numpy as np
import path,roots,solve,model
from mesh_c import make_mesh,boundary
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(p):return json.loads(p.read_text())
def rise(t):return float(P*(.75-.25*np.cos(2*np.pi*t)))
from path import mechanical,damage,units,W,es
def first_inverse(m,state,idx,F0,increase):
    u,d,old=state
    h=old
    history=[]
    goal=float(d[idx]+increase)
    p0=p=F0/P
    trace=[]
    result=dict(target=goal,increase=float(increase),converged=False,trace=trace)
    try:
        for j in range(1,81):
            v,w,info=mechanical(m,1.,old,P*p,False,u,d)
            raw,active,projected,its=damage(m,1.,w,state[1],d)
            err=max(float(abs(v-u).max()/(W*es)),float(abs(raw-d).max()),
                    float((abs(w-h).max(axis=(0,1))/units).max()))
            target_err=float(abs(goal-d[idx]))
            trace.append(dict(it=j,load=P*p,d=d[idx],change=err,target_error=target_err,projected=projected,**info))
            if err<1e-8 and projected<1e-9 and info['local']<1e-9 and target_err<1e-8:
                record(m,(v,d,w),state,info,P*p,1.)
                if info['force_error']>=1e-8: raise Retry('reaction error')
                result.update(converged=True,load=p*P,increment=p*P-F0,info=info,outer=j)
                return result,(v,d,w)
            plateau=bool(raw[idx]<=state[1][idx]+1e-10)
            trace[-1]['plateau']=plateau
            if plateau:
                history.clear()
                p=min(1.,p+.005)
                d=raw
                u,h=v,w
                continue
            residual=np.r_[raw-d,.2*(goal-raw[idx])]
            mapped=np.r_[raw,p+residual[-1]]
            history.append((residual,mapped))
            history=history[-6:]
            candidate=mapped
            if len(history)>1:
                dr,dy=[np.diff(np.vstack(x),axis=0).T for x in zip(*history)]
                corr=dy@np.linalg.lstsq(dr,residual,rcond=1e-8)[0]
                if np.linalg.norm(corr)<=50.*np.linalg.norm(residual):
                    candidate=mapped-corr
            d=np.clip(candidate[:-1],state[1],1.)
            d[m.collar]=0.
            p=float(np.clip(candidate[-1],.5,1.))
            u,h=v,w
        raise Retry('coupled iteration limit')
    except Retry as exc:
        result.update(reason=str(exc))
        return result,None

def mean_d(m,d):
 x=m.x[m.line,0];v=d[m.line]
 l,r=6.375,6.425
 assert np.all(np.diff(x)>0) and x[0]<l<r<x[-1]
 u=np.r_[l,x[(x>l)&(x<r)],r];y=np.interp(u,x,v)
 return float(np.sum(np.diff(u)*(y[1:]+y[:-1])*.5)/(r-l))

def trace(m,base,factor,limit=None):
 assert factor==1
 folder=base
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
     # The surrounding continuation freezes A on the rising path.
     advance=first_inverse if key['phase']==1 else path.advance
     r,sol=advance(m,state,idx,key['force'],.005)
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
  for cyc in [1,2,3]:
   for i in range(1,(32 if cyc<3 else 5)*factor+1):
    pt=interval(cyc,i,grid[i-1],grid[i])
    if i==24*factor:peak=pt
   if cyc<3:
    if max(abs(x['R']/peak['R']-.5) for x in [valley,pt])>.002:raise Retry('ratio')
    valley=pt;rec[f'valley{cyc}']=pt
    write(meta,rec)
  if valley['p']<=0 or valley['A']<=0:raise Retry('activation')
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
keys=[(div,side) for div in [2,4,6] for side in ['up','down']]
def name(div,side):return f'h{div}_{side}'
def compare(cases):
 out=dict(state='INCOMPLETE',V2=False,refinement={},orientation={},cases=cases)
 if set(cases)!={name(*key) for key in keys} or any(v['state']=='INCOMPLETE' for v in cases.values()):return out
 out['state']='REVIEW'
 if any(c['state']!='TURN' or c['replayed']!=len(c['accepted']) for c in cases.values()):return out
 ok=True
 for group,key,lim in [('valley2','dmax',.02),('peak','d',.02),('peak','force',.01)]:
  def diff(a,b,paired=False):
   if key!='force':return abs(a-b)
   return abs(a-b)/(min(a,b) if paired else b)
  for side in ['up','down']:
   v=[cases[name(div,side)][group][key] for div in [2,4,6]]
   a,b=diff(*v[:2]),diff(*v[1:])
   good=b<lim and (b<a or a<lim)
   out['refinement'][f'{side}_{group}_{key}']=dict(values=v,changes=[a,b],limit=lim,ok=good)
   ok=ok and good
  for div in [2,4,6]:
   v=[cases[name(div,side)][group][key] for side in ['up','down']]
   delta=diff(*v,paired=True)
   out['orientation'][f'h{div}_{group}_{key}']=dict(values=v,change=delta,limit=lim,ok=delta<lim if div>2 else None)
   if div>2:ok=ok and delta<lim
 if ok:out['state']='SCREEN_MET'
 return out

def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('out',type=Path);parser.add_argument('--pause',type=int)
 a=parser.parse_args()
 assert __debug__ and dolfinx.__version__=='0.10.0'
 a.out.mkdir(exist_ok=True,parents=True)
 tests=dict(unit=unit(),kernel=check())
 cases={}
 for div in [2,4,6]:
  up=make_mesh(div,'up');down=make_mesh(div,'down')
  assert np.array_equal(up[0],down[0]) and np.array_equal(boundary(up[1]),boundary(down[1]))
  assert up[2]['squares']==down[2]['squares']==up[2]['flips']+down[2]['flips']
  for side,(x,t,stats) in zip(['up','down'],[up,down]):
   key=name(div,side);folder=a.out/key;folder.mkdir(exist_ok=True)
   m=Model(x,t);m.fe=Mechanics(m)
   tests[key]=dict(mesh=stats,nodes=len(x),elements=len(t),elastic=m.elastic_check(),assembly=m.fe.check(m))
   assert abs(mean_d(m,m.x[:,0])-6.4)<1e-10
   f=folder/'mesh.npz'
   if f.exists():
    with np.load(f) as z:assert np.array_equal(z['t'],m.t) and np.array_equal(z['x'],m.x)
   else:
    with f.with_suffix('.part').open('wb') as fp:np.savez(fp,t=m.t,x=m.x)
    f.with_suffix('.part').replace(f)
   c=trace(m,folder,1,a.pause)
   cases[key]=c
   result=compare(cases);result['tests']=tests
   write(a.out/'summary.json',result)
   print(key,c['state'],c.get('reason',''),c.get('peak',''),flush=True)
   del m
 print('V1F',result['state'],flush=True)
if __name__=='__main__':main()
