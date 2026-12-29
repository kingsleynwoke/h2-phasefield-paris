"""Recompute crack observables independently of solver from the archived fields."""
from pathlib import Path
import numpy as np,sys,json,csv
def save(out,name,rows):
 with open(out/name,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
ell=.4;G=60.;a=22.25;W=44.5;N=(np.ones((3,3))+3*np.eye(3))/6
def analyse(root,more):
 z=json.loads((root/'air.json').read_text())
 assert z['status']=='COMPLETE'
 n=z['n'];j=z['j'];side=z['side'];kind=z['kind']
 with np.load(root/'mesh.npz') as data:
  x,t,line,zone,d0=[data[k] for k in ('x','t','line','zone','initial')]
 X=x[t]
 B=np.concatenate((np.ones((len(t),3,1)),X),axis=2)
 area=np.linalg.det(B)/2
 grad=np.linalg.inv(B)[:,1:,:]
 collar=np.hypot(x[:,0],x[:,1]-.275*W)<=.2*W
 def at(d,h,cycle,stage):
  H,A=h[:,:,6],h[:,:,8]
  Q=G*(2/(1+np.maximum(1.,A)))**2
  v=d[t]@N.T
  slope=np.einsum('eij,ej->ei',grad,d[t])
  dd=(slope**2).sum(axis=1)[:,None]
  def integrate(y):return 2*area@y.mean(axis=1)
  D=integrate(v)/(2*ell);gamma=integrate(v*v/ell+ell*dd)/2
  source=integrate(.999999*H*(1-v)**2/G)
  corr=integrate((1-Q/G)*(v*(1-v)/ell-ell*dd))/2
  # Apply the weak residual to every nodal test first, then contract.
  f=(Q*v/ell-2*.999999*H*(1-v))@N/3
  f+=ell*Q.mean(axis=1)[:,None]*np.einsum('eij,ei->ej',grad,slope)
  r=np.bincount(t.ravel(),(f*area[:,None]).ravel(),minlength=len(x))*(1-d)/G
  free=r[~collar].sum();boundary=r[collar].sum()
  defect=D-gamma-source-corr-free-boundary
  assert abs(defect)<1e-9 and abs(d[collar]).max()==0.
  ix=np.flatnonzero(d[line]<.9)[0]
  front=0.
  if ix:
   l,u=line[ix-1],line[ix]
   front=x[l,0]-a+(x[u,0]-x[l,0])*(d[l]-.9)/(d[l]-d[u])
  return dict(grid=j,n=n,side=side,kind=kind,cycle=cycle,stage=stage,
      D=D,Gamma=gamma,history=source,Qterm=corr,free=free,collar=boundary,error=defect,
      front=front,control=d[line[j//2]],total=12.5*A[zone].mean(),active=(A[zone]>1).mean(),
      maxA=A.max(),minQ=Q.min(),maxH=H.max())
 vals=[at(d0,np.zeros((len(t),3,9)),0,'initial')]
 events=[(root/f'state{i}.npz',i//2,'valley' if i%2 else 'peak',z['steps'][n*i-1]) for i in range(1,6)]
 if (more/'history.json').exists():
  cont=json.loads((more/'history.json').read_text())
  for r in cont['steps']:
   if r['phase']%n:continue
   cyc=int(np.ceil(r['N']))
   events.append((more/f"state{cyc}_{r['phase']}.npz",cyc,'valley' if r['phase']==2*n else 'peak',r))
 for f,cyc,stage,r in events:
  with np.load(f) as data:
   val=at(data['d'],data['h'],cyc,stage)
   assert abs(val['total']-r['total'])<1e-9 and abs(val['front']-r['advance'])<1e-10
   if 'dSurface' in r:assert abs(val['Gamma']-vals[5]['Gamma']-r['dSurface'])<1e-9
   assert abs(val['control']-r['control'])<1.e-10
   assert max(r['mechanical'],r['local'],r['damage'],r['replay'])<1.e-8
   vals.append(val)
 assert abs(vals[5]['total']-vals[3]['total']-z['D2'])<1e-9
 return vals
if __name__=='__main__':
 root=Path(sys.argv[1]);out=Path(sys.argv[2])
 cases=sorted([*(root/'a2test').glob('h*_S*'),*(root/'a2ext').glob('h*_R*'),*(root/'a2fine').glob('h16_*')])
 assert len(cases)==14
 V=[];summ=[]
 for path in cases:
  rows=analyse(path,root/'a2more'/path.name);V+=rows
  at2=rows[5];f=rows[-1]
  last=f['cycle']
  obs={k:f[k]-at2[k] for k in ['front','D','Gamma','history','Qterm','free','collar']}
  summ.append(dict(case=path.name,last=last,stage=f['stage'],offset=rows[0]['front'],D2=at2['total']-rows[3]['total'],Dlast=f['total']-rows[-3]['total'],**obs))
  print(path.name,last,f['stage'],*(round(x,7) for x in list(summ[-1].values())[3:]))
 save(out,'extrema.csv',V);save(out,'changes.csv',summ)
 print('closure',max(abs(v['error']) for v in V))
