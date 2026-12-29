"""Load-line elastic-equivalent lengths. CRES Eq. 5.2 with V1K plane strain convention."""
from translation import *
import json,itertools
def inferred(K):
 assert K>0
 u=1/(1+np.sqrt(187000/.91*K))
 return 44.5*np.polynomial.polynomial.polyval(u,[1.002,-4.0632,11.242,-106.04,464.33,-650.68])
def slope(x,y):
 return (x-x.mean())@y/((x-x.mean())@(x-x.mean()))
def run(root,dest):
 rows=[];tests=[];values={}
 for f in sorted((root/'c2run').glob('*/history.json')):
  c=f.parent;l=json.loads(f.read_text());p=root/l['source'];parent=root/l['parent']
  ref=json.loads((parent/'history.json').read_text())
  z=json.loads((p/'air.json').read_text());n=z['n'];j=z['j'];side=z['side']
  steps=z['steps']+ref['steps']+l['steps']
  for k in range(2,13):
   end=n*(2*k+1)
   if len(steps)<end:break
   pts=steps[end-n-1:end]
   x=np.array([v['force'] for v in pts]);y=np.array([v['opening_um'] for v in pts])/1000
   assert np.allclose(x,np.linspace(x[0],x[0]/2,n+1),atol=1.e-10,rtol=0.)
   m=slice(n//4,3*n//4+1)
   a=np.array([inferred(slope(x,y)),inferred((y[0]-y[-1])/(x[0]-x[-1])),inferred(slope(x[m],y[m]))])
   if k==2:base=a
   diff=1000*(a-base)
   r=dict(case=c.name,cycle=k,a_mm=a[0],fit_um=diff[0],secant_um=diff[1],middle_um=diff[2],secant_error_um=abs(diff[1]-diff[0]),middle_error_um=abs(diff[2]-diff[0]))
   rows.append(r);values[k,j,n,side]=r
   if k in [6,12]:
    for v in ('secant','middle'):
     err=r[v+'_error_um']/diff[0] if diff[0]>0 else float('inf')
     tests.append(dict(cycle=k,test=v,case_A=c.name,case_B=c.name,error=err,passed=bool(err<.10)))
 for a,b in itertools.permutations(values,2):
  if a[0] not in [6,12] or a[0]!=b[0] or sum(i!=k for i,k in zip(a,b))!=1:continue
  if a[1]>b[1] or a[2]>b[2] or (a[3]=='down' and b[3]=='up'):continue
  test='mesh' if a[1]!=b[1] else ('step' if a[2]!=b[2] else 'diagonal')
  A=values[a];B=values[b]
  v=abs(A['fit_um']/B['fit_um']-1) if B['fit_um']>0 else float('inf')
  tests.append(dict(cycle=a[0],test=test,case_A=A['case'],case_B=B['case'],error=v,passed=bool(v<.10 and A['fit_um']>0)))
 save(dest/'compliance.csv',rows);save(dest/'compliance_tests.csv',tests)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
