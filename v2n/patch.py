"""Finite region test of frozen energy using the original 3-point quadrature."""
import sys,json,csv
import numpy as np
from pathlib import Path
N=(np.ones((3,3))+3*np.eye(3))/6
ell=.4
def compute(root,folder):
 log=json.loads((folder/'history.json').read_text())
 src=root/json.loads((root/'c2run'/log['name']/'history.json').read_text())['source']
 with np.load(src/'mesh.npz') as data:x,t=data['x'],data['t']
 dist=np.linalg.norm(x-[22.25,0],axis=1)
 t=t[np.min(dist[t],axis=1)<ell]
 basis=np.concatenate([np.ones((len(t),3,1)),x[t]],axis=2)
 w=np.linalg.det(basis)[:,None]/6
 B=np.linalg.inv(basis)[:,1:,:]
 def grad(u):return np.einsum('eij,ej->ei',B,u[t])
 def dot(u,v):return np.sum(u*v,axis=1)[:,None]
 out=[]
 with np.load(src/'mesh.npz') as data:ix=np.min(dist[data['t']],axis=1)<ell
 for path in sorted(folder.glob('state*.npz'),key=lambda f:int(f.stem[5:])):
  with np.load(path) as p:h,d,theta=(p['h'][ix],p['d'],p['theta'][ix])
  F=60*(2/(1+np.maximum(1.,h[:,:,8])))**2
  q=1-log['coefficients'][1]*theta
  H=h[:,:,6]*.999999
  def energy(u,k):
   y=u[t]@N.T;g=grad(u)
   return np.sum(w*(H*(1-y)**2+.5*k*F*(y**2/ell+ell*dot(g,g))))
  for f in (.25,.5,1.):
   v=(1-d)*np.maximum(0,1-dist/(f*ell))
   dq=d[t]@N.T;vq=v[t]@N.T
   L=w*F*dq*vq/ell;G=w*F*ell*dot(grad(d),grad(v));S=np.sum(2*w*H*(1-dq)*vq)
   assert S>0 and L.sum()>0
   avg=np.sum(L*q)/L.sum()
   actual=np.sum(q*(L+G))-S;flat=avg*np.sum(L+G)-S;none=np.sum(L+G)-S
   gap=np.sum(G*(q-avg))
   assert abs(actual-flat-gap)<1e-8 and actual>=-1e-6
   if log['mode']=='null':assert abs(gap)<1e-12
   def err(k,r):
    E=energy(d,k)
    def fd(s):return (energy(d+s*v,k)-E)/s
    return abs(2*fd(.0005)-fd(.001)-r)
   test=max(err(q,actual),err(avg,flat),err(1.,none))
   assert test<1e-7
   out.append(dict(case=folder.name,phase=int(path.stem[5:]),radius=f,scalar=avg,actual=actual,flat=flat,none=none,
     local=np.sum(q*L),gradient=np.sum(q*G),source=S,gap=gap,normalised=gap/S,check=test,reversal=bool(actual>1e-6 and flat<-1e-6)))
 return out
if __name__=='__main__':
 root=Path(sys.argv[1]);out=Path(sys.argv[2])
 for p in sorted((root/'l2run').glob('*/history.json')):
  log=json.loads(p.read_text());dest=out/(p.parent.name+'.csv')
  if log['status']!='COMPLETE' or dest.exists():continue
  rows=compute(root,p.parent)
  with dest.open('w',newline='') as f:
   writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
  print(p.parent.name,[(round(r['normalised'],3),round(r['actual'],3),round(r['flat'],3)) for r in rows if r['radius']==.5])
