"""Read accepted state checkpoints and raw increments without fitting rates."""
from pathlib import Path
import numpy as np,json,csv,sys,itertools
base=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(base/'v2c'),str(base/'v2e')]
from compliance import inferred,slope
from calibrate import C,length
from translation import cross,levels,save,ell
def measure_paths(root,out):
 vals={};summ=[];tests=[];traces=[]
 for file in sorted((root/'g2run').glob('*/history.json')):
  c=file.parent;z=json.loads(file.read_text())
  p=root/z['source'];parent=root/z['parent'];a=json.loads((p/'air.json').read_text())
  j,n,side=a['j'],a['n'],a['side']
  with np.load(p/'mesh.npz') as data:x,t,line=data['x'],data['t'],data['line']
  X=x[t];B=np.concatenate((np.ones((len(t),3,1)),X),axis=2)
  area=np.linalg.det(B)/2;grad=np.linalg.inv(B)[:,1:,:]
  def obs(f):
   with np.load(f) as data:d=data['d']
   v=d[t]
   loc=2*area@((v.sum(axis=1)**2+(v**2).sum(axis=1))/12)/ell
   gr=2*ell*area@((np.einsum('eij,ej->ei',grad,v)**2).sum(axis=1))
   return np.array([loc,gr,(loc+gr)/2,area@v.mean(axis=1)/ell]+[cross(x[line,0],d[line][None,:],level)[0] for level in levels])
  def estimate(leg):
   F=np.array([v['force'] for v in leg]);u=np.array([v['opening_um'] for v in leg])/1000
   mid=slice(n//4,3*n//4+1)
   assert len(leg)==n+1 and abs(F[0]/F[-1]-2)<1e-10
   return np.array([inferred(slope(F,u)),inferred((u[0]-u[-1])/(F[0]-F[-1])),inferred(slope(F[mid],u[mid]))])
  ref=estimate(a['steps'][-n-1:])
  scale=C(22.25)/C(ref[0])
  old=json.loads((parent/'history.json').read_text())
  anchor=obs(parent/f'state12_{2*n}.npz');pre=estimate(old['steps'][-n-1:])
  for v in z['steps']:
   assert v['mechanical']<1e-10 and v['damage']<1e-9 and v['local']<1e-9
   assert v['change']<1e-8 and v['replay']<1e-8 and v['balance']<.002
   assert v['dd']<=.05 and v['dFront']<=ell/4
  total=len(z['steps'])//(2*n)
  for k in range(13,13+total):
   i=2*n*(k-12);last=z['steps'][i-1]
   assert last['N']==k and last['phase']==2*n
   tip=obs(c/f'state{k}_{2*n}.npz');u=estimate(z['steps'][i-n-1:i])
   assert abs(tip[2]-anchor[2]-(last['dSurface']-old['steps'][-1]['dSurface']))<1e-9
   assert abs(tip[4]-22.25-last['advance'])<1e-10
   changes=list(1000*(tip-anchor))+list(1000*(u-pre))+[1000*(length(scale*C(u[0]))-length(scale*C(pre[0])))]
   fields=['local','gradient','Gamma','M','d90','d95','d99','loadline','secant','middle','scaled']
   row=dict(case=c.name,cycle=k,D=last['Dcycle'],peak=z['steps'][i-1-n]['opening_um'],valley=last['opening_um'],control=last['control'],peakstrain=max(r['maxstrain'] for r in z['steps'][i-2*n:i]),**dict(zip(fields,changes)))
   traces.append(row)
  status=dict(case=c.name,status=z['status'],last=12+total,attempts=len(z['steps']),recovered=len(z['events']),reason=z.get('reason',''))
  summ.append(status);print(status)
  if z['status']=='COMPLETE':
   assert total==12
   vals[j,side,n]=row
   for key,ref in [('secant','loadline'),('middle','loadline'),('d95','d90'),('d99','d90')]:
    error=abs(row[key]/row[ref]-1) if row[ref]>0 else float('inf')
    tests.append(dict(test='within',case_A=c.name,case_B=c.name,quantity=key,reference=ref,error=error,limit=.1,passed=bool(error<=.1 and row[key]>0)))
 for a,b in itertools.permutations(vals,2):
  if sum(i!=k for i,k in zip(a,b))!=1 or a[0]>b[0] or a[2]>b[2] or (a[1]=='down' and b[1]=='up'):continue
  test='mesh' if a[0]!=b[0] else ('step' if a[2]!=b[2] else 'diagonal')
  A=vals[a];B=vals[b]
  for key in ['D','peak','valley','control']+fields:
   lim={'D':.05,'peak':.01,'valley':.01,'control':.02}.get(key,.1)
   err=abs(A[key]-B[key]) if key=='control' else (abs(A[key]/B[key]-1) if B[key]>0 else float('inf'))
   ok=bool(err<=lim and A[key]>0) if lim==.1 else bool(err<lim)
   tests.append(dict(test=test,case_A=A['case'],case_B=B['case'],quantity=key,reference=key,error=err,limit=lim,passed=ok))
 for name,col in [('status',summ),('windows',traces),('checks',tests)]:
  if col:save(out/(name+'.csv'),col)
 if len(vals)!=6:print('Incomplete grid. Missing trajectories excluded from pair counts.')
 else:assert len(tests)==129
if __name__=='__main__':measure_paths(Path(sys.argv[1]),Path(sys.argv[2]))
