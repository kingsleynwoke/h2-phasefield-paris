"""Exploratory one-way unload. Compare four peak states at identical force.
Do not update the accepted histories. No alternative law is solved here."""
from seed import *
import csv,os
def run(root,kind,side):
 name=kind+'_'+side
 folder=root/name
 with np.load(folder/'initial.npz') as z:m=SeedModel(z['x'],z['t'])
 m.start(kind)
 m.fe=Mechanics(m)
 u,d,h=m.init
 for j in range(1,33):
  p=folder/f'r{j:05}.json'
  a=get(p)
  assert a['ok'] and not a['key']['down'] and a['sha256']==digest(p.with_suffix('.npz'))
  with np.load(p.with_suffix('.npz')) as z:u=z['u'];d=z['d']
  h,_,err=solve.material(m.strain(u),d[m.t]@solve.N.T,h,1.,False)
  assert err<1e-9 and (h[:,:,8]==0).all()
 assert a['F']==P
 dq=d[m.t]@solve.N.T
 g=1.e-6+.999999*(1.-dq)**2
 X=solve.N@m.x[m.t]
 ahead=X[:,:,0]>=end
 pin=m.force/P
 for t in (0.515625,0.5625):
  F=rise(t)
  with unloading():v,w,info=solve.mechanical(m,1.,h,F,True,u,d)
  A=w[:,:,8]
  i=np.unravel_index(A.argmax(),A.shape)
  assert abs(info['reaction']-F)<.002*P and info['mechanical']<1e-10
  def drive(test):
   b=w.copy()
   b[:,:,8]=test
   K,r=m.damage(b,1.)
   dd=np.clip(d-(K@d-r)/K.diagonal(),d,1.)-d
   dd[m.collar]=0
   return float(dd.max())
  yield dict(case=name,phase=t,load=F,drop=(P-F)/P,peak_pin_mm=2*float(u@pin),
             peak_control=d[np.argmin(np.linalg.norm(m.x-[6.5,0],axis=1))],
             Amax=A[i],x=X[i][0],y=X[i][1],d=dq[i],g=g[i],psi_peak=h[i][13],psi_probe=w[i][13],
             ahead=A[ahead].max(),weighted_max=(A*g).max(),projected=drive(A),no_fatigue=drive(0*A),
             weighted_projected=drive(A*g),mechanical=info['mechanical'],local=info['local'])
if __name__=='__main__':
 root=Path(sys.argv[1])
 rows=[r for k in ['slit','diffuse'] for s in ['up','down'] for r in run(root,k,s)]
 with (root/'probe.csv').open('w',newline='') as fp:
  a=csv.DictWriter(fp,fieldnames=rows[0]);a.writeheader();a.writerows(rows)
