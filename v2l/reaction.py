"""Reassemble phase-field reactions at saved peak and valley states independently of DOLFINx."""
import numpy as np,csv,sys,json
from pathlib import Path
N=(np.ones((3,3))+3*np.eye(3))/6
def analyse(root,folder):
 log=json.loads((folder/'history.json').read_text())
 name=log['name'];xi,xc,xf=log['coefficients']
 src=root/json.loads((root/'c2run'/name/'history.json').read_text())['source']
 with np.load(src/'mesh.npz') as data:x,t,line,zone=(data[k] for k in ('x','t','line','zone'))
 with np.load(src/'state5.npz') as p:d0=p['d'];h0=p['h']
 X=x[t];B=np.concatenate((np.ones((len(t),3,1)),X),axis=2)
 area=np.linalg.det(B)/2;grad=np.linalg.inv(B)[:,1:,:]
 assert min(area)>0 and abs(area[zone].sum()-.64)<1e-9
 i=line[1]
 assert abs(x[line[0],0]-22.25)<1e-8
 rows=[]
 for path in sorted(folder.glob('state*.npz'),key=lambda f:int(f.stem[5:])):
  with np.load(path) as p:h,d,theta=(p[k] for k in ('h','d','theta'))
  assert np.min(d-d0)>=0 and min(theta.ravel())>=-1e-10
  de=d[t];gd=np.einsum('eij,ej->ei',grad,de);dq=de@N.T
  F=(2/(1+np.maximum(1.,h[:,:,8])))**2
  Q0=60*F;Q=(1-xc*theta)*Q0
  def at(v):return v[t==i].sum()
  def assemble(q):
   W=q*area[:,None]/3
   loc=at((W*dq/.4)@N)
   diff=at(.4*W.sum(axis=1)[:,None]*np.einsum('ei,eij->ej',gd,grad))
   return loc,diff
  l,g=assemble(Q);a,b=assemble(Q0)
  source=at((-2*.999999*(1-dq)*h[:,:,6]*area[:,None]/3)@N)
  r=l+g+source
  # The saved theta is the last transported state, within 1e-8 of the input.
  assert r>=-1e-6
  def mean(v):return area[zone]@v[zone].mean(axis=-1)/.64
  row=dict(case=folder.name,phase=int(path.stem[5:]),initial=d0[i],d=d[i],change=d[i]-d0[i],
      at_lower_since_start=bool(d[i]==d0[i]),local=l,gradient=g,source=source,reaction=r,
      rest_no_qc=a+b+source,delta_local=l-a,delta_gradient=g-b,mean_theta=mean(theta),peak_theta=theta.max(),
      mean_D=12.5*mean(h[:,:,8]-h0[:,:,8]),max_d_change=np.max(d-d0),max_strain_p=h[:,:,4].max())
  rows.append(row)
 return rows
def run(root,out):
 rows=[]
 for p in sorted((root/'l2run').glob('*/history.json')):
  if json.loads(p.read_text())['status']!='COMPLETE':continue
  rr=analyse(root,p.parent);assert len(rr)==2
  for r in rr:print(r['case'],r['phase'],r['at_lower_since_start'],*[round(r[k],6) for k in ['reaction','rest_no_qc','delta_local','delta_gradient','mean_D']])
  rows+=rr
 with (out/'reaction.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
