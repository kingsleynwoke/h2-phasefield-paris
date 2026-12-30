"""Two-region decomposition of the equivalent length in frozen elastic probes."""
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

 name=f'h{j}_{side}_R8';meta=json.loads((root/'c2run'/name/'history.json').read_text())
 assert meta['status']=='COMPLETE'
 file=root/meta['source']
 with np.load(file/'mesh.npz') as data:
  assert np.array_equal(data['x'],z.x) and np.array_equal(data['t'],z.t)
 observed={int(r['index']):float(r['inferred_mm']) for r in csv.DictReader(open(root/'d2run'/(name+'.csv'))) if r['kind']=='frozen'}
 fields={2:file/'state5.npz',6:root/meta['parent']/'state6_16.npz',12:root/'c2run'/name/'state12_16.npz'}
 def read(k):
  with np.load(fields[k]) as data:return data['d']
 pos=np.hypot(z.x[:,0]-a,z.x[:,1])
 with open(out/(name+'.csv'),'x',newline='') as fh:
  w=csv.writer(fh);w.writerow(['grid','side','cycle','R_over_ell','A0','A1','An','Af','total_um','near_um','far_um','share','interaction_um','mechanical','replay'])
  d0=read(2);A0,e0,r0=compute(0,d0);assert abs(A0-observed[2])<1e-8
  for k in (6,12):
   d1=read(k);A1,e1,r1=compute(0,d1);assert abs(A1-observed[k])<1e-8
   assert np.all(d1>=d0) and A1>A0
   for scale in [1.,.5,2.]:
    q=np.clip(2-pos/(ell*scale),0.,1.)
    An,en,rn=compute(0,d0+q*(d1-d0))
    Af,ef,rf=compute(0,d0+(1-q)*(d1-d0))
    near=.5*((An-A0)+(A1-Af));far=.5*((Af-A0)+(A1-An))
    err=abs(near+far-(A1-A0));assert err<1.e-9
    share=near/(A1-A0)
    w.writerow([j,side,k,scale,A0,A1,An,Af,(A1-A0)*1000,near*1000,far*1000,share,(A1-An-Af+A0)*1000,max(e0,e1,en,ef),max(r0,r1,rn,rf)])
    fh.flush();print(name,k,scale,share,near*1000,far*1000,flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
