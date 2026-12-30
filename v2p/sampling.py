"""Resampled forward translation. Profile is held constant behind the new tip."""
from pathlib import Path
import numpy as np,sys,json,csv
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v2o'))
from forward import check,volumes,save
def operator(v,side,nx,ny):
 S,Q,Z,h,err,j=v
 assert 2*j%nx==0 and 2*j%ny==0
 def boxes(g):return g.reshape(nx,2*j//nx,ny,2*j//ny).sum(axis=(1,3)).ravel()
 old=Q[2*j:]
 input_mesh=Q.copy();input_mesh[:2*j]=h*S[2*j,:,0]
 bank=np.stack([boxes(input_mesh[2*j-k:4*j-k]-old) for k in range(j+1)])
 assert np.diff(bank,axis=0).min()>-1e-12
 signal=boxes(Z[2*j:]-old)
 return bank,signal
def minimise(A,b):
 assert b.min()>=-1e-12 and b.sum()>0
 E,w=1.,0.
 for j,(p,q) in enumerate(zip(A[:-1],A[1:])):
  if np.maximum(p-b,0.).sum()>E*b.sum():break
  mask=q!=p
  roots=(b-p)[mask]/(q-p)[mask]
  t=np.r_[0.,roots[(roots>0)&(roots<1)],1.]
  value=abs(p-b+t[:,None]*(q-p)).sum(axis=1)/b.sum()
  k=value.argmin()
  if value[k]<E:E=value[k];w=j+t[k]
 return E,w
def cover(A,b,allow):
 # Entries are monotone. Between adjacent nodes the excess and
 # overlap are piecewise linear, changing slope at matched box values.
 budget=allow*b.sum()
 def excess(r):return np.maximum(r-b,0).sum()
 assert excess(A[0])<=budget and excess(A[-1])>budget
 j=np.flatnonzero([excess(r)>budget for r in A])[0]-1
 p=A[j];q=A[j+1];mask=p!=q
 roots=(b-p)[mask]/(q-p)[mask]
 t=np.unique(np.r_[0.,roots[(roots>0)&(roots<1)],1.])
 val=p+t[:,None]*(q-p)
 f=np.maximum(val-b,0).sum(axis=1)
 ix=np.flatnonzero(f>budget)[0]
 k=ix-1;a=(budget-f[k])/(f[ix]-f[k])
 x=t[k]+a*(t[ix]-t[k]);pred=p+x*(q-p)
 if budget==0:
  # Select the first threatened inequality directly. A last-bit
  # difference at a breakpoint must not shorten a zero-budget step.
  mask=q>b
  x=min((b-p)[mask]/(q-p)[mask]);pred=p+x*(q-p)
 assert abs(excess(pred)-budget)<1.e-10
 left,right=0.,1.
 for _ in range(56):
  mid=.5*(left+right)
  if excess(p+mid*(q-p))<=budget:left=mid
  else:right=mid
 assert abs(x-left)<1e-8 and -.00000001<=x<=1.00000001
 if len(b)==1:assert abs(pred.sum()/b.sum()-(1+allow))<1e-8
 return np.minimum(b,pred).sum()/b.sum(),j+x
def run(root,out):
 tests=[];controls=[]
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
    first=load(l);last=load(r)
    with np.load(mesh/'mesh.npz') as data:
     v=volumes(data,first,last,j,s);x=data['x'];h=.4/j
     ids=np.flatnonzero((abs(x[:,0]-22.25)<=.8+1e-8)&(x[:,1]<=.8+1e-8)).reshape(4*j+1,2*j+1)
     assert np.diff(first[ids],axis=0)[2*j-1:].max()<=1.e-12
     for nx,ny in [(1,1),(1,4),(4,4),(8,8)]:
      bank,signal=operator((*v,j),s,nx,ny)
      E,w=minimise(bank,signal)
      C0,u=cover(bank,signal,0);C1,z1=cover(bank,signal,.1)
      tests.append(dict(case=file.parent.name,window=label,nx=nx,ny=ny,min_error=E,shift_um=1000*h*w,reject=bool(E>.1),exact_cover=C0,exact_um=1000*h*u,relaxed_cover=C1,relaxed_um=1000*h*z1))
     for shift in [.01,.25,.5,.75,1.5]:
      shifted=first.copy()
      pos=np.maximum(0,np.arange(2*j+1)-shift);k=pos.astype(int);t=(pos-k)[:,None]
      shifted[ids[2*j:]]=(1-t)*first[ids[2*j+k]]+t*first[ids[2*j+k+1]]
      vc=volumes(data,first,shifted,j,s)
      A,b=operator((*vc,j),s,4,4);E,w=minimise(A,b)
      i=int(shift);err=abs(A[i]+(shift-i)*(A[i+1]-A[i])-b).max()
      assert E<1e-8 and abs(w-shift)<1e-6 and err<1e-10
      alt=check(*vc,j,4,4,'flat')
      controls.append(dict(case=file.parent.name,window=label,prescribed=shift,inferred=w,error=E,mismatch=err,continuous_low=alt['lower'],continuous_high=alt['upper'],excluded=alt['reject']))
 assert len(controls)==120 and len(tests)==96
 save(out/'test.csv',tests);save(out/'control.csv',controls)
 for w in ['air2_12','air12_24','gas2_3']:
  for nx,ny in [(1,1),(1,4),(4,4),(8,8)]:
   r=[u for u in tests if u['window']==w and u['nx']==nx and u['ny']==ny]
   print(w,nx,ny,sum(v['reject'] for v in r),*[tuple(round(float(g(v[k] for v in r)),5) for g in (min,max)) for k in ['min_error','exact_cover','relaxed_cover']])
 print('controls',len(controls),max(abs(r['prescribed']-r['inferred']) for r in controls),max(r['error'] for r in controls),sum(r['excluded'] for r in controls))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
