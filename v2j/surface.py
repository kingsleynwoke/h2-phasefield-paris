"""Finite-volume surface-entry control on two intersecting boundary strips."""
from pathlib import Path
import numpy as np,json,sys
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import cg,spsolve
from scipy.linalg import solve_banded
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v2i'))
from activity import geom,mass,alpha,eta,beta,DL,W,a,ell,save
def half(div,n,pad=2.4):
 h=ell/div;N=round(pad/h);dt=4/(8*n)
 r=DL*dt/h**2
 M=np.zeros((3,N));M[1]=1+2*r;M[1,0]+=r;M[1,-1]-=r
 M[0,1:]=-r;M[2,:-1]=-r
 v=np.zeros(N);uptake=0
 for k in range(8*n):
  v[0]+=2*r;v=solve_banded((1,1),M,v)
  uptake+=2*h*r*(1-v[0])
 ref=2*np.sqrt(4*DL/np.pi)
 assert abs(uptake-h*sum(v))<1e-10
 return dict(div=div,n=n,H=h,integral=uptake,exact=ref,error=uptake/ref-1,passed=bool(abs(uptake/ref-1)<.02))
def expand(length,h,cap=.4):
 # Geometric grading, preserving the requested end point.
 w=[];left=length
 while left>1.45*h:
  w.append(h);left-=h;h=min(cap,h*1.25)
 w.append(left)
 return np.cumsum(w)
def grid(div,pad):
 h=ell/div;l=-W/4
 def normal():
  return np.r_[np.linspace(0,2*ell,2*div+1),2*ell+expand(pad-2*ell,h)]
 across=a-2*ell-(l+pad)
 X=np.r_[l+normal(),l+pad+np.linspace(0,across,int(np.ceil(across/.4))+1)[1:-1],
         a-np.linspace(2*ell,0,2*div+1)[:-1],a+normal()]
 Y=np.r_[normal(),pad+expand(.6*W-pad,.4)]
 dx=np.diff(X);dy=np.diff(Y)
 assert dx.min()>0 and dy.min()>0 and pad<=4.8
 xx,yy=np.meshgrid(X[:-1]+dx/2,Y[:-1]+dy/2)
 inside=(xx<l+pad)|(yy<pad)
 Z=np.full(xx.shape,-1,int);Z[inside]=np.arange(inside.sum())
 x=xx[inside];y=yy[inside]
 H,V=np.meshgrid(dx,dy);u=H[inside];v=V[inside]
 west=Z[:,0];base=Z[0,:]
 pairs=[]
 for A,B,H1 in [(Z[:,:-1],Z[:,1:],True),(Z[:-1],Z[1:],False)]:
  ok=(A>=0)&(B>=0);i=A[ok];j=B[ok]
  pairs.append((i,j,(u if H1 else v)[i]/2,(u if H1 else v)[j]/2,(v if H1 else u)[i]))
 i,j,ri,rj,b=[np.concatenate(q) for q in zip(*pairs)]
 vol=u*v;zone=vol*((x>a)&(x<a+2*ell)&(y<2*ell))
 assert abs(zone.sum()-4*ell**2)<1e-9 and abs(vol.sum()-(.6*W+a-l)*pad)<1e-8
 zone/=zone.sum()
 def matrix(A,end=None):
  conduct=DL*b/(ri/A[i]+rj/A[j])
  L=coo_matrix((np.r_[conduct,conduct,-conduct,-conduct],(np.r_[i,j,i,j],np.r_[i,j,j,i])),shape=(len(x),len(x))).tocsr()
  source=np.zeros_like(A)
  if end is not None:
   source[west]+=2*DL*v[west]*A[west]/u[west]
   fraction=np.clip((end-X[:-1])/dx,0.,1.)
   source[base]+=2*DL*dx*fraction*A[base]/v[base]
  return L+diags(source),source
 return x,y,vol,zone,matrix
def template(root,side):
 from matplotlib.tri import Triangulation
 name=f'h16_{side}_R8';meta=json.loads((root/'c2run'/name/'history.json').read_text())
 src=root/meta['source'];parent=root/meta['parent']
 with np.load(src/'mesh.npz') as data:
  _,_,_,_,fields,x=geom(data);t=data['t'];line=data['line']
 tri=Triangulation(x[:,0],x[:,1],t)
 states=[]
 for f in [src/'state5.npz']+[parent/f'state{k}_{r}.npz' for k in range(3,7) for r in (8,16)]:
  with np.load(f) as d:states.append(fields(d))
 def generate(div,pad):
  X,Y,vol,zone,matrix=grid(div,pad)
  ind=tri.get_trifinder()(X,Y)
  assert min(ind)>=0
  pts=t[ind];loc=x[pts]
  basis=np.stack((np.ones(loc.shape[:2]),loc[:,:,0],loc[:,:,1]),axis=1)
  weights=np.linalg.solve(basis,np.c_[np.ones(len(X)),X,Y][:,:,None])[:,:,0]
  assert weights.min()>-1e-8 and max(abs(weights.sum(axis=1)-1))<1e-10
  target=[np.einsum('eij,ij->ei',s[:2,pts],weights) for s in states]
  def at(k,r,threshold):
   s,N=target[k]+r*(target[k+1]-target[k]);tip=a
   if threshold:
    d=(1-r)*states[k][2,line]+r*states[k+1][2,line]
    b=np.flatnonzero(d<threshold)[0];assert b
    tip=x[line[b-1],0]+(x[line[b],0]-x[line[b-1],0])*(d[b-1]-threshold)/(d[b-1]-d[b])
   return s,N,tip
  return vol,zone,matrix,at
 return generate
def one(vol,matrix,s,N,tip,dt,old,y):
 A=np.exp(alpha*s);L,b=matrix(A,tip);y=y.copy()
 for it in range(30):
  c=A*y;now=mass(c,N)
  F=vol*(now-old)+dt*(L@y-b)
  err=max(abs(F/vol))
  if err<1.e-10:break
  diag=vol*A*(1+N*beta/(1+beta*c)**2)
  K=dt*L+diags(diag)
  dy,flag=cg(K,-F,rtol=2e-11,atol=0.,maxiter=220,M=diags(1/K.diagonal()).tocsr())
  if flag:dy=spsolve(K,-F)
  y+=dy
  if min(y)<-1.e-10 and it==0:y[:]=0.
  elif min(y)<-1.e-10:raise ValueError('negative Newton state')
 else:raise ValueError('transport limit')
 assert min(c.min(),y.min(),now.min())>=-1.e-10
 return y,now,c,dt*b*(1-y),err
def run(root,out,side,group):
 build=template(root,side)
 def series(div,pad,cases):
  vol,zone,matrix,at=build(div,pad)
  s,N,_=at(0,0,0)
  v=np.ones_like(s);m=mass(np.exp(alpha*s),N)
  y,old,_,_,_=one(vol,matrix,s,N,None,.125,m,v)
  assert max(abs(y-1))<1e-8
  y,m1,_,_,_=one(vol,matrix,*at(0,1,0)[:2],None,.125,old,y)
  check=abs((vol@m1)/(vol@m)-1);assert check<1e-8
  for n,level,f,mode in cases:
   key=f'{side}_d{div}_b{int(10*pad)}_g{int(10*level)}_n{n}_{mode}_hz{int(10*f)}'
   if (out/(key+'.json')).exists():continue
   intervals=2 if mode=='stretch' else 8
   nn=n*8//intervals;seconds=(1 if mode=='compressed' else 4)/f;dt=seconds/(n*8)
   y=old=np.zeros_like(s);net=absolute=0.;rows=[]
   for k in range(intervals):
    for sub in range(1,nn+1):
     s,N,tip=at(k,sub/nn,level)
     y,old,c,df,res=one(vol,matrix,s,N,tip,dt,old,y)
     net+=sum(df[df!=0]);absolute+=sum(abs(df[df!=0]))
     amount=vol@old;rel=abs(amount-net)/max(absolute,amount,1.e-12*vol.sum())
     assert rel<1e-8
     rows.append(dict(sec=(len(rows)+1)*dt,total=amount,c=zone@c,theta=zone@(eta*c/(1+eta*c)),res=res,balance=rel,min_y=y.min(),entry_um=1000*(tip-a),exchange=df.sum()))
   last=rows[-1];assert abs(last['sec']-seconds)<1.e-10
   save(out/(key+'.csv'),rows)
   r=dict(side=side,div=div,pad=pad,level=level,n=n,hz=f,mode=mode,cells=len(vol),sealed=check,max_res=max(p['res'] for p in rows),max_balance=max(p['balance'] for p in rows),**last)
   print(key,r['cells'],r['total'],r['c'],r['theta'],flush=True)
   (out/(key+'.json')).write_text(json.dumps(r,indent=2))
 base=(4,0,1,'direct');slow=(4,0,.1,'direct')
 ext=[(4,g,1,'direct') for g in (.9,.5)]
 if group=='primary':
  series(8,2.4,[base]);series(16,2.4,[base,(8,0,1,'direct'),*ext,slow,(4,0,1,'compressed'),(4,0,1,'stretch')]);series(16,4.8,[base,slow])
 elif group=='fine':series(32,2.4,[base,*ext])
if __name__=='__main__':
 root=Path(sys.argv[1]);out=Path(sys.argv[2])
 if sys.argv[3]=='half':
  results=[half(d,n) for d in (8,16,32) for n in (4,8)]
  print(results);save(out/'half.csv',results)
 else:run(root,out,sys.argv[3],sys.argv[4])
