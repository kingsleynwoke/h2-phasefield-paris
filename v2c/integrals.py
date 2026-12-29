from translation import *
import json,itertools
from splitmesh import solve
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v2b'))
from reference import segment
def reference(dest):
 rows=[];fe=[]
 for z in [2,4,8]:
  for n in [128,256]:
   def g(x):return segment(x,n)['energy']
   def delta(h):return (g(z+h)-g(z-h))/(2*h)
   g0=g(z);a=delta(.02);b=delta(.01)
   loc=z*(4*b-a)/3;gr=2*g0-loc
   rows.append(dict(length=z,n=n,energy=g0,coarse=a,fine=b,L2=loc,G2=gr))
   print(rows[-1],flush=True)
  for key in ('L2','G2'):assert abs(rows[-1][key]-rows[-2][key])<1e-5
 save(dest/'segment.csv',rows)
 for pad in [8,16]:
  v=solve(32,10,pad)
  for key in ('L2','G2'):
   v[key+'_relative']=v[key]/rows[1][key]-1
   assert abs(v[key+'_relative'])<.01
  print(v,flush=True);fe.append(v)
 save(dest/'graded.csv',fe)
def specimen(root,dest):
 cases=[];tests=[];values={}
 for f in sorted((root/'c2run').glob('*/history.json')):
  c=f.parent;l=json.loads(f.read_text());p=root/l['source'];parent=root/l['parent']
  z=json.loads((p/'air.json').read_text());n=z['n'];j=z['j'];side=z['side']
  with np.load(p/'mesh.npz') as data:x,t=data['x'],data['t']
  X=x[t];B=np.concatenate((np.ones((len(t),3,1)),X),axis=2)
  area=np.linalg.det(B)/2;grad=np.linalg.inv(B)[:,1:,:]
  def obs(file):
   with np.load(file) as data:d=data['d'][t]
   loc=2*area@((d.sum(axis=1)**2+(d**2).sum(axis=1))/12)/ell
   gr=2*ell*area@((np.einsum('eij,ej->ei',grad,d)**2).sum(axis=1))
   return np.array([loc,gr,(loc+gr)/2,area@d.mean(axis=1)/ell])
  start=obs(p/'state5.npz')
  for k,folder in [(6,parent),(12,c)]:
   result=json.loads((folder/'history.json').read_text())
   if result['status']!='COMPLETE':continue
   v=obs(folder/f'state{k}_{2*n}.npz')-start
   assert abs(v[2]-result['steps'][-1]['dSurface'])<1e-9
   entry=dict(case=c.name,cycle=k,L2=1000*v[0],G2=1000*v[1],energy=1000*v[2],M=1000*v[3])
   values[k,j,n,side]=entry;cases.append(entry)
 for a,b in itertools.permutations(values,2):
  if a[0]!=b[0] or sum(i!=k for i,k in zip(a,b))!=1:continue
  if a[1]>b[1] or a[2]>b[2] or (a[3]=='down' and b[3]=='up'):continue
  test='mesh' if a[1]!=b[1] else ('step' if a[2]!=b[2] else 'diagonal')
  A=values[a];B=values[b]
  for key in ('L2','G2','energy','M'):
   v=abs(A[key]/B[key]-1) if B[key]>0 else float('inf')
   tests.append(dict(cycle=a[0],test=test,case_A=A['case'],case_B=B['case'],measure=key,error=v,passed=bool(v<=.10 and A[key]>0)))
 save(dest/'integrals.csv',cases);save(dest/'integral_tests.csv',tests)
if __name__=='__main__':
 root=Path(sys.argv[1]);dest=Path(sys.argv[2])
 if '--specimen' not in sys.argv:reference(dest)
 specimen(root,dest)
