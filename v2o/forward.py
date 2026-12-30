"""Interval exclusion for sub-cell translations, including irreversible alternatives."""
from boxes import *
def check(S,Q,Z,h,err,j,nx,ny,kind):
 start=j if kind=='rigid' else 2*j
 ix=np.linspace(start,4*j,nx+1).round().astype(int)
 def aggregate_y(v):return v.reshape(len(v),ny,-1,*v.shape[2:]).sum(axis=2)
 def boxes(v):return np.diff(np.vstack([np.zeros(ny),np.cumsum(aggregate_y(v),axis=0)])[ix],axis=0)
 observed=boxes(Z-Q);signal=observed.sum();assert signal>0
 if kind=='flat':
  Q=Q.copy();S=S.copy()
  S[:2*j]=S[2*j,:,:1][None,:,:];Q[:2*j]=h*S[2*j,:,0]
 V=aggregate_y(S)
 rate=np.diff(-V[ix[None,:]-np.arange(1,j+1)[:,None],:,::-1],axis=1).reshape(j,nx*ny,3)
 mass=h*rate.sum(axis=-1)/3
 cum=np.vstack([np.zeros(nx*ny),mass.cumsum(axis=0)])
 ctrl=max(np.max(abs(cum[k].reshape(nx,ny)-boxes(np.roll(Q,k,axis=0)-Q))) for k in range(j+1))
 assert ctrl<1e-9
 best=1.;best_s=0.;lower=1.;visits=0
 for k in range(j):
  sel=np.repeat(ix[:-1]>=2*j+k,ny) if kind=='witness' else np.ones(nx*ny,dtype=bool)
  assert sel.any()
  lip=abs(rate[k,sel]).sum(axis=0).max()*h/signal
  L,P,R=rate[k,sel].T
  diff=cum[k,sel]-observed.ravel()[sel]
  def score(w):
   return abs(diff+h*w*(L+w*((P-L)+w*(R-2*P+L)/3))).sum()/signal
  stack=[(0.,1.)]
  while stack:
   a,b=stack.pop();w=(a+b)/2;visits+=1
   value=score(w)
   if value<best:best=value;best_s=(k+w)*h
   lb=value-lip*(b-a)/2
   if lb>=best-.0001:lower=min(lower,lb)
   else:stack.extend([(w,b),(a,w)])
   if visits>2000000 or b-a<1e-15:raise RuntimeError('resolution')
 lower=max(0,min(lower,best))
 assert 0<=best-lower<.001
 return dict(model=kind,nx=nx,ny=ny,signal=signal,lower=lower,upper=best,sample_um=1000*best_s,reject=bool(lower>.10),mass_check=err,shift_check=ctrl,visits=visits)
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
     v=volumes(data,first,last,j,s);x=data['x']
     ids=np.flatnonzero((abs(x[:,0]-22.25)<=.8+1e-8)&(x[:,1]<=.8+1e-8)).reshape(4*j+1,2*j+1)
     assert np.diff(first[ids],axis=0)[2*j-1:].max()<=1.e-12
     for k in [1,2,4]:
      shifted=first.copy()
      shifted[ids[2*j:]]=first[ids[np.maximum(2*j,np.arange(2*j,4*j+1)-k)]]
      vc=volumes(data,first,shifted,j,s)
      row=check(*vc,j,4,4,'flat')
      assert row['upper']<.001 and abs(row['sample_um']-1000*k*.4/j)<.1
      controls.append(dict(case=file.parent.name,window=label,cells=k,**row))
    for model in ['rigid','witness','flat']:
     w=6 if model=='rigid' else 4
     for a,b in [(1,1),(1,4),(w,4),(2*w,8)]:
      # The one-box witness can become empty and carries no information.
      if model=='witness' and a==1:continue
      row=dict(case=file.parent.name,window=label,**check(*v,j,a,b,model));tests.append(row)
      if a==w:print(label,file.parent.name,model,round(row['lower'],5),round(row['sample_um'],3),flush=True)
 assert len(tests)==240 and len(controls)==72
 save(out/'forward.csv',tests);save(out/'positive.csv',controls)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
