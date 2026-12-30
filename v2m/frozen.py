"""Re-equilibrate the saved field for three choices of cohesion factor."""
from pathlib import Path
import numpy as np,sys,json,csv
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
def solve(K,f,d,collar):
 diag=K.diagonal()
 def map_(x):
  r=x-(K@x-f)/diag; y=np.clip(r,d,1.);y[collar]=0
  return y,(r<=d)|(r>=1)|collar,abs(y-x).max()
 z,active,err=map_(d)
 if err<1e-12:return d,err
 for it in range(60):
  free=~active;u=z.copy()
  if free.any():u[free]=spsolve(K[free][:,free],f[free]-K[free][:,active]@u[active])
  z,active,err=map_(u)
  if err<1e-11:
   u=np.clip(u,d,1.);u[collar]=0
   error=map_(u)[2];assert error<1e-9
   return u,error
 raise ValueError(f'active set {err}')
def run(root,folder):
 log=json.loads((folder/'history.json').read_text())
 src=root/json.loads((root/'c2run'/log['name']/'history.json').read_text())['source']
 with np.load(src/'mesh.npz') as data:x,t,line=(data[k] for k in ('x','t','line'))
 with np.load(src/'state5.npz') as p:d0=p['d']
 i=line[1];m=len(x);X=x[t]
 collar=np.hypot(x[:,0],x[:,1]-.275*44.5)<=1.6*44.5/8
 area=np.linalg.det(X[:,1:]-X[:,:1])/2
 grad=np.stack([X[:,[1,2,0],1]-X[:,[2,0,1],1],X[:,[2,0,1],0]-X[:,[1,2,0],0]],axis=2)/(2*area[:,None,None])
 N=np.full((3,3),1/6);np.fill_diagonal(N,2/3)
 def mat(e):return coo_matrix((e.ravel(),(t.repeat(3,axis=1).ravel(),np.tile(t,(1,3)).ravel())),shape=(m,m)).tocsr()
 def mass(w):return mat(N.T@((w*area[:,None]/3)[:,:,None]*N))
 values=[]
 for path in sorted(folder.glob('state*.npz'),key=lambda f:int(f.stem[5:])):
  with np.load(path) as p:h,d,theta=(p[k] for k in ('h','d','theta'))
  H=mass(2*.999999*h[:,:,6]);rhs=H@np.ones(m)
  F=60*(2/(1+np.maximum(1.,h[:,:,8])))**2
  q=1-log['coefficients'][1]*theta
  def terms(Q):
   L=mass(Q/.4)
   B=mat((.4*Q.mean(axis=1)*area)[:,None,None]*(grad@grad.transpose(0,2,1)))
   return L,B
  L,B=terms(F*q);L0,B0=terms(F)
  qbar=(L@d)[i]/(L0@d)[i]
  gap=(B@d)[i]-qbar*(B0@d)[i]
  row=dict(case=folder.name,phase=int(path.stem[5:]),qbar=qbar,gradient_difference=gap,history_change=d[i]-d0[i])
  assert 0<qbar<=1
  for k,K in [('actual',H+L+B),('flat',H+qbar*(L0+B0)),('remove',H+L0+B0)]:
   u,err=solve(K,rhs,d,collar)
   row[k+'_reaction']=(K@d-rhs)[i]
   row[k+'_increase']=u[i]-d[i];row[k+'_max']=max(u-d);row[k+'_projected']=err
   assert np.all(u>=d)
  assert abs(row['actual_reaction']-row['flat_reaction']-gap)<1e-8
  assert row['actual_max']<1e-7
  row['reversal']=bool(row['history_change']<1e-8 and row['actual_reaction']>1e-6 and row['flat_reaction']<-1e-6 and row['flat_increase']>1e-7)
  values.append(row)
 assert len(values)==2
 return values
if __name__=='__main__':
 root=Path(sys.argv[1]);out=Path(sys.argv[2])
 for p in sorted((root/'l2run').glob('*/history.json')):
  log=json.loads(p.read_text())
  target=out/(p.parent.name+'.csv')
  if log['status']!='COMPLETE' or log['mode']=='null' or target.exists():continue
  rows=run(root,p.parent)
  with target.open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
  for r in rows:print(r['case'],r['phase'],r['reversal'],r['flat_reaction'],r['flat_increase'],r['actual_max'],flush=True)
