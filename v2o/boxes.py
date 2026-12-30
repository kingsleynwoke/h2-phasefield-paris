"""Translation screening of stored P1 fields on the regular CT patch."""
from pathlib import Path
import numpy as np,csv,sys,json
ell=.4
def save(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def volumes(data,first,last,j,side):
 x,t=data['x'],data['t'];h=ell/j
 ids=np.flatnonzero((abs(x[:,0]-22.25)<=.8+1e-8)&(x[:,1]<=.8+1e-8)).reshape(4*j+1,2*j+1)
 assert np.max(abs(x[ids,0]-22.25-h*np.arange(-2*j,2*j+1)[:,None]))<1e-9
 assert np.max(abs(x[ids,1]-h*np.arange(2*j+1)))<1e-9
 def slices(z):
  a,b,c,d=z[:-1,:-1],z[1:,:-1],z[:-1,1:],z[1:,1:]
  L=h*(a+c)/2;R=h*(b+d)/2
  M=h*((a+b+c+d)/8+(a+d if side=='up' else b+c)/4)
  # Exact quadratics in x/h with Bernstein coefficients L,P,R.
  P=2*M-(L+R)/2
  integ=h*(L+P+R)/3
  return np.stack((L,P,R),axis=-1),integ
 def ref(d):
  X=x[t].mean(axis=1)-[22.25,0];i,k=np.floor(X.T/h).astype(int);i+=2*j
  mask=(i>=0)&(i<4*j)&(k>=0)&(k<2*j);I=(i*2*j+k)[mask]
  assert np.all(np.bincount(I)==2)
  return (h*h/2*np.bincount(I,d[t[mask]].mean(axis=1))).reshape(4*j,2*j)
 S,Q=slices(first[ids]);_,Z=slices(last[ids])
 err=max(abs(Q-ref(first)).max(),abs(Z-ref(last)).max());assert err<1e-10
 assert np.min(last-first)>=-1e-12
 return S,Q,Z,h,err
def screen(S,Q,Z,h,err,j,nx,ny):
 ix=np.linspace(j,4*j,nx+1).round().astype(int)
 def aggregate_y(v):return v.reshape(len(v),ny,-1,*v.shape[2:]).sum(axis=2)
 def boxes(v):return np.diff(np.vstack([np.zeros(ny),np.cumsum(aggregate_y(v),axis=0)])[ix],axis=0)
 observed=boxes(Z-Q);signal=observed.sum();assert signal>0
 # Coefficients for flux into each box across moving vertical faces.
 V=aggregate_y(S)
 rate=np.diff(-V[ix[None,:]-np.arange(1,j+1)[:,None],:,::-1],axis=1).reshape(j,nx*ny,3)
 mass=h*rate.sum(axis=-1)/3
 cum=np.vstack([np.zeros(nx*ny),mass.cumsum(axis=0)])
 ctrl=max(np.max(abs(cum[k].reshape(nx,ny)-boxes(np.roll(Q,k,axis=0)-Q))) for k in range(j+1))
 assert ctrl<1e-9
 # On each interval the sum of absolute derivatives is bounded by the
 # maximum of the sums at the three Bernstein control vectors.
 lip=abs(rate).sum(axis=1).max(axis=1)
 best=float('inf');best_s=0;lower=[]
 for k in range(j):
  n=max(1,int(np.ceil(h*lip[k]/(.0018*signal))))
  L,P,R=rate[k].T
  low=float('inf')
  for start in range(0,n+1,2048):
   w=np.arange(start,min(start+2048,n+1),dtype=float)[:,None]/n
   diff=cum[k]-observed.ravel()+h*w*(L+w*((P-L)+w*(R-2*P+L)/3))
   obj=abs(diff).sum(axis=1)/signal
   a=int(np.argmin(obj));low=min(low,obj[a])
   if obj[a]<best:best=obj[a];best_s=h*(k+w[a,0])
  lower.append(low-h*lip[k]/(2*n*signal))
 lb=max(0,min(lower));assert best-lb<.001 and best<=1+1e-9
 return dict(nx=nx,ny=ny,signal=signal,lower=lb,upper=best,sample_um=1000*best_s,reject=bool(lb>.10),mass_check=err,shift_check=ctrl)
def run(root,out):
 tests=[]
 for group in ('g2run','l2run'):
  for file in sorted((root/group).glob('*/history.json')):
   z=json.loads(file.read_text())
   if z['status']!='COMPLETE' or z.get('mode')=='null':continue
   name=z.get('name',file.parent.name)
   ref=json.loads((root/'c2run'/name/'history.json').read_text())
   mesh=root/ref['source'];j,s,n=name.split('_');j=int(j[1:]);n=int(n[1:])
   def load(p):
    with np.load(p) as f:return f['d']
   v2=mesh/'state5.npz';v12=root/'c2run'/name/f'state12_{2*n}.npz'
   windows=[('air2_12',v2,v12),('air12_24',v12,file.parent/f'state24_{2*n}.npz')] if group=='g2run' else [('gas2_3',v2,file.parent/f'state{2*n}.npz')]
   for label,l,r in windows:
    with np.load(mesh/'mesh.npz') as data:v=volumes(data,load(l),load(r),j,s)
    for x,y in [(1,1),(1,4),(6,4),(12,8)]:
     row=dict(case=file.parent.name,window=label,**screen(*v,j,x,y));tests.append(row)
     if x==6:print(label,file.parent.name,round(row['lower'],4),round(row['upper'],4),round(row['sample_um'],3),flush=True)
 assert len(tests)==96
 save(out/'boxes.csv',tests)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
