"""One fixed outer mesh. Four fresh histories and two archived baselines."""
from nested import meshes,base
import numpy as np,json,argparse
from pathlib import Path
levels=[4,8,16];sides=['up','down']
keys=[f'h{i}_{s}' for i in levels[1:] for s in sides]
def compare(cases,arch):
 result=dict(state='INCOMPLETE',V2=False,archived=arch,cases=cases,refinement={},orientation={})
 if set(cases)!=set(keys) or any(c['state']=='INCOMPLETE' for c in cases.values()):return result
 result['state']='REVIEW'
 if any(c['state']!='TURN' or c['replayed']!=len(c['accepted']) for c in cases.values()):return result
 assert all(c['state']=='TURN' and c['replayed']==c['accepted_count'] for c in arch.values())
 data={**cases,**arch};ok=True
 for group,key,lim in [('valley2','dmax',.02),('peak','d',.02),('peak','force',.01)]:
  def val(i,s):return data[f'h{i}_{s}'][group][key]
  for side in sides:
   v=[val(i,side) for i in levels]
   a,b=[abs(x-y)/(y if key=='force' else 1.) for x,y in zip(v,v[1:])]
   good=b<lim and (b<a or a<lim)
   result['refinement'][f'{side}_{group}_{key}']=dict(values=v,changes=[a,b],limit=lim,ok=good)
   ok=ok and good
  for i in levels:
   v=[val(i,s) for s in sides]
   delta=abs(v[0]-v[1])/(min(v) if key=='force' else 1.)
   result['orientation'][f'h{i}_{group}_{key}']=dict(values=v,change=delta,limit=lim,ok=delta<lim if i>4 else None)
   if i>4:ok=ok and delta<lim
 if ok:result['state']='SCREEN_MET'
 return result
def first_peak(m,folder,c):
 peaks=[r for r in c['accepted'] if r['kind']=='force' and r['cycle']==1 and r['phase']==24]
 if not peaks:return None
 peak=peaks[-1]
 assert peak['A']==0. and abs(peak['force']-base.P)<1e-8
 with np.load(folder/f"r{peak['i']:05}.npz") as z:strain=m.strain(z['u'])
 e=.5*(strain[:,0]+strain[:,1]+np.hypot(strain[:,0]-strain[:,1],strain[:,2]))
 X=m.x[m.t];mid=X.mean(axis=1)
 mask=(mid[:,0]>6.35)&(mid[:,0]<6.45)&(mid[:,1]<.1)
 assert abs(m.area[mask].sum()-.01)<1.e-10
 assert X[mask,:,0].min()>6.35-1.e-10 and X[mask,:,0].max()<6.45+1.e-10 and X[mask,:,1].max()<.1+1.e-10
 return dict(max_e=float(e.max()),mean_e=float(np.average(e[mask],weights=m.area[mask])),element_centre=mid[e.argmax()].tolist())
def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('out',type=Path);parser.add_argument('--pause',type=int)
 a=parser.parse_args()
 assert __debug__ and base.dolfinx.__version__=='0.10.0'
 a.out.mkdir(exist_ok=True,parents=True)
 arch=base.get(Path(__file__).with_name('base.json'))
 tests=dict(unit=base.unit(),kernel=base.check())
 cases={}
 for div in levels[1:]:
  for side,(x,t) in zip(sides,meshes(div)):
   key=f'h{div}_{side}';folder=a.out/key;folder.mkdir(exist_ok=True)
   m=base.Model(x,t);m.fe=base.Mechanics(m)
   tests[key]=dict(nodes=len(x),elements=len(t),elastic=m.elastic_check(),assembly=m.fe.check(m))
   assert abs(base.mean_d(m,m.x[:,0])-6.4)<1.e-10
   f=folder/'mesh.npz'
   if f.exists():
    with np.load(f) as z:assert np.array_equal(z['t'],m.t) and np.array_equal(z['x'],m.x)
   else:
    with f.with_suffix('.part').open('wb') as fp:np.savez(fp,t=m.t,x=m.x)
    f.with_suffix('.part').replace(f)
   c=base.trace(m,folder,1,a.pause)
   tests[key]['first_peak']=first_peak(m,folder,c)
   cases[key]=c
   result=compare(cases,arch);result['tests']=tests
   base.write(a.out/'summary.json',result)
   print(key,c['state'],c.get('reason',''),c.get('peak',''),flush=True)
   del m
 print('V1G',result['state'],flush=True)
if __name__=='__main__':main()
