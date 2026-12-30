"""Recompute the profiles of the geometric V2D controls, without the elastic probes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v2a'))
from extended import build,solve,ell,a,np,spsolve
def run(out):
 for j in (8,16):
  for side in ('up','down'):
   z,checks=build(j,side);assert checks['ok']
   _,_,old=solve.zero(z)
   K,_=z.damage(old,1.)
   fields={}
   for um in ([0,50,100,200,400] if j==8 else [0,25,50,100,200,400]):
    d=np.zeros(z.n)
    nodes=z.base[(z.x[z.base,0]>=a-2*ell-1e-9)&(z.x[z.base,0]<=a+um/1000+1e-9)]
    assert abs(z.x[nodes,0].max()-a-um/1000)<1e-9
    d[nodes]=1
    free=(d==0)&~z.collar
    v=d.copy();v[free]=spsolve(K[free][:,free],(-K@d)[free])
    q=solve.damage(z,1.,old,d,np.clip(v,d,1.))[0]
    assert np.max(abs(q[nodes]-1))<1e-12
    fields['s'+str(um)]=q
    if um==0:assert np.max(abs(q-z.seed))<1e-10
    print(j,side,um,(q-z.seed).min(),flush=True)
   np.savez_compressed(out/f'h{j}_{side}_R8.npz',x=z.x,t=z.t,**fields)
if __name__=='__main__':run(Path(sys.argv[1]))
