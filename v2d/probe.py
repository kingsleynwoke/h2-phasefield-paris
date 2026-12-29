"""Small load, virgin mechanics, frozen damage, same CT as V2A."""
import sys,csv
from pathlib import Path
src=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(src/'v2a'),str(src/'v2c')]
from extended import *
from compliance import inferred
def run(root,out,j,side):
 z,checks=build(j,side);assert checks['ok']
 u0,seed,old=solve.zero(z)
 K,_=z.damage(old,1.)
 force=P*.001
 def compute(delta,d):
  z.line=z.base[z.x[z.base,0]>=a+delta-1.e-10]
  z.free[2*z.base+1]=True;z.free[2*z.line+1]=False
  assert abs(z.x[z.line[0],0]-a-delta)<1.e-10
  u,h,info=solve.mechanical(z,1.,old,force,False,u0.copy(),d)
  assert np.max(abs(h[:,:,:5]))==0 and info['local']<1e-9 and info['mechanical']<1e-10
  assert abs(info['reaction']/force-1)<.002
  stress=h[:,:,[9,10,12]].mean(axis=1)
  cell=np.einsum('eij,ei->ej',z.B,stress)*z.area[:,None]
  r=np.bincount(z.deg.ravel(),cell.ravel(),minlength=2*z.n)
  replay=max(abs((r-z.force*force/P)[z.free]))/force
  assert replay<1e-8
  return inferred(float(2*u[2*z.gauge+1]/force)),info['mechanical'],replay
 def relaxed(delta):
  d=np.zeros(z.n)
  d[z.base[(z.x[z.base,0]>=a-2*ell-1e-9)&(z.x[z.base,0]<=a+delta+1e-9)]]=1
  free=(d==0)&~z.collar
  v=d.copy();v[free]=spsolve(K[free][:,free],(-K@d)[free])
  q=solve.damage(z,1.,old,d,np.clip(v,d,1.))[0]
  if not delta:assert np.max(abs(q-z.seed))<1e-10
  return q
 name=f'h{j}_{side}_R8';meta=json.loads((root/'c2run'/name/'history.json').read_text())
 assert meta['status']=='COMPLETE'
 file=root/meta['source']
 with np.load(file/'mesh.npz') as data:
  assert np.array_equal(data['x'],z.x) and np.array_equal(data['t'],z.t)
 observed={int(r['cycle']):float(r['fit_um']) for r in csv.DictReader(open(root/'c2test/compliance.csv')) if r['case']==name}
 fields={2:file/'state5.npz',6:root/meta['parent']/'state6_16.npz',12:root/'c2run'/name/'state12_16.npz'}
 with open(out/(name+'.csv'),'x',newline='') as fh:
  w=csv.writer(fh);w.writerow(['grid','side','kind','index','inferred_mm','target_um','change_um','error_fraction','passed','mechanical','replay'])
  for kind in ['S','R','frozen']:
   for idx in ([2,6,12] if kind=='frozen' else ([0,25,50,100,200,400] if j==16 else [0,50,100,200,400])):
    if kind=='frozen':
     with np.load(fields[idx]) as data:d=data['d']
     delta=0;target=observed[idx]
    else:
     delta=idx/1000;target=idx
     d=seed if kind=='S' else relaxed(delta)
    estimate,err,replay=compute(delta,d)
    if idx==(2 if kind=='frozen' else 0):base=estimate
    change=1000*(estimate-base)
    rel=abs(change/target-1) if target else ''
    ok=bool(rel<.1 and change>0) if target else ''
    w.writerow([j,side,kind,idx,estimate,target,change,rel,ok,err,replay]);fh.flush()
    print(kind,idx,estimate,change,rel,ok,flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
