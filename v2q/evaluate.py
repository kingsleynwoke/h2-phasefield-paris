"""Known geometric advances with re-solved fields. Run from archive root."""
from pathlib import Path
import numpy as np,sys,csv
base=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(base/'v2p'),str(base/'v2o')]
from sampling import operator,minimise,volumes,save,check

def fit(bank,b):
 best=(1.,0.)
 for k,(u,v) in enumerate(zip(bank,bank[1:])):
  ii=(v!=u)
  r=((b-u)[ii]/(v-u)[ii]).clip(0,1)
  for t in np.r_[0.,r,1.]:
   best=min(best,(abs((1-t)*u+t*v-b).sum()/b.sum(),k+t))
 return best

def run(root,src,out):
 rows=[];continuous=[]
 for file in sorted(src.glob('h*_R8.npz')):
  j,side,_=file.stem.split('_');j=int(j[1:])
  with open(root/'d2run'/(file.stem+'.csv')) as f:
   elast={int(r['index']):float(r['change_um']) for r in csv.DictReader(f) if r['kind']=='R'}
  with np.load(file) as F:
   d=F['s0']
   for um,C in elast.items():
    if not um:continue
    q=F['s'+str(um)];v=volumes(F,d,q,j,side)
    _,Q,Z,h,err=v;k=round(um/(h*1000));assert abs(k*h*1000-um)<1e-10
    key=dict(case=file.stem,um=um,elastic_um=C,elastic_ok=abs(C/um-1)<=.1,minimum=float((q-d).min()))
    result=check(*v,j,4,4,'flat')
    continuous.append(dict(**key,**result))
    for nx,ny in [(1,1),(1,4),(4,4),(8,8)]:
     def boxes(g):return g.reshape(nx,2*j//nx,ny,2*j//ny).sum(axis=(1,3)).ravel()
     A,b=operator((*v,j),side,nx,ny)
     B=np.array([boxes(Q[2*j-i:4*j-i]-Q[2*j:]) for i in range(j+1)])
     for name,bank in [('flat',A),('wake',B)]:
      E,t=fit(bank,b)
      if name=='flat':
       E0,t0=minimise(bank,b)
       assert abs(E-E0)<1e-10 and abs(t-t0)<1e-6
      true=abs(bank[k]-b).sum()/b.sum()
      rows.append(dict(**key,method=name,nx=nx,ny=ny,true_error=true,fit_error=E,estimated_um=t*h*1000,relative=t/k-1,admit=E<=.10,recover=abs(t/k-1)<=.10,both=E<=.10 and abs(t/k-1)<=.10))
 assert len(rows)==144 and len(continuous)==18
 save(out/'release.csv',rows);save(out/'continuous.csv',continuous)
 for method in ('flat','wake'):
  for nx,ny in [(1,1),(1,4),(4,4),(8,8)]:
   r=[a for a in rows if (a['method'],a['nx'],a['ny'])==(method,nx,ny)]
   print(method,nx,ny,*[sum(a[k] for a in r) for k in ('admit','recover','both','elastic_ok')],*[tuple(round(g(a[k] for a in r),6) for g in (min,max)) for k in ('fit_error','relative','true_error')])
 print('continuous excluded',sum(a['reject'] for a in continuous))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
