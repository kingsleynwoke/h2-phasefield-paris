"""Conservative one-way activity transport using stored evolving CT fields."""
from pathlib import Path
import numpy as np,sys,json,csv
from scipy.sparse import coo_matrix,diags,triu
from scipy.sparse.linalg import cg,factorized,spsolve
from scipy.sparse.csgraph import connected_components
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v2h'))
from inventory import C0,R,NL,DL,save
ell=.4;W=44.5;a=W/2
ce=C0(5.5,300,'original')
beta=np.exp(48000/(R*300))*ce/NL
alpha=2/(R*300)
eta=np.exp(51500/(R*300))*ce/NL
def geom(data):
 x,t=data['x'],data['t'];n=len(x);X=x[t]
 h=np.concatenate((np.ones((len(t),3,1)),X),axis=2)
 area=np.linalg.det(h)/2;grad=np.linalg.inv(h)[:,1:,:]
 assert min(area)>0
 def mat(loc):return coo_matrix((loc.ravel(),(t.repeat(3,axis=1).ravel(),np.tile(t,(1,3)).ravel())),shape=(n,n)).tocsr()
 k=mat(area[:,None,None]*(grad.transpose(0,2,1)@grad))
 mass=mat(area[:,None,None]*(np.eye(3)+1)/12)
 edge=triu(k,1).tocoo();i,j=edge.row,edge.col
 assert edge.data.max()<1e-10
 w=DL*np.maximum(-edge.data,0.)
 v=mass@np.ones(n)
 weight=np.bincount(t[data['zone']].ravel(),area[data['zone']].repeat(3)/3,minlength=n)
 assert abs(sum(weight)-4*ell**2)<1e-8
 weight/=sum(weight)
 slot=(np.abs(x[:,0]+W/4)<1e-8)|((np.abs(x[:,1])<1e-8)&(x[:,0]<=a+1.e-9))
 I,J=t.ravel(),np.roll(t,1,axis=1).ravel()
 def access(d,level):
  if level==0:return slot
  eligible=slot|(d>=level)
  pairs=eligible[I]&eligible[J]
  graph=coo_matrix((np.ones(pairs.sum()),(I[pairs],J[pairs])),shape=(n,n))
  _,q=connected_components(graph,directed=False)
  return eligible&np.isin(q,q[slot])
 def diffusion(A):
  g=.5*w*(A[i]+A[j])
  return coo_matrix((np.r_[g,g,-g,-g],(np.r_[i,j,i,j],np.r_[i,j,j,i])),shape=(n,n)).tocsr()
 proj=factorized((mass+(.75*ell)**2*k).tocsc())
 def fields(state):
  h=state['h'];d=state['d']
  sig=h[:,:,9:12].mean(axis=(1,2))
  nt=(10**(23.26-2.33*np.exp(-5.5*h[:,:,4]))).mean(axis=1)/ce
  def rhs(u):return np.bincount(t.ravel(),(area*u/3).repeat(3),minlength=n)
  s=proj(rhs(sig))
  assert abs(v@s-area@sig)<1e-9*(area@np.abs(sig))
  nt_node=rhs(nt)/v
  assert abs(v@nt_node-area@nt)<1e-9*(area@nt)
  return np.stack((s,nt_node,d))
 return v,weight,access,diffusion,fields,x
def mass(c,N):return c+N*beta*c/(1+beta*c)
def step(v,diffusion,s,N,gas,dt,old,y):
 A=np.exp(alpha*s);L=dt*diffusion(A)
 free=~gas
 y=y.copy();y[gas]=1.
 for it in range(25):
  c=A*y;now=mass(c,N)
  F=v*(now-old)+L@y
  err=np.max(abs(F[free])/v[free])
  if err<1e-10:break
  diag=v*A*(1+N*beta/(1+beta*c)**2)
  K=(L+diags(diag))[free][:,free].tocsr()
  dy,flag=cg(K,-F[free],rtol=5e-12,atol=0.,maxiter=250,M=diags(1/K.diagonal()).tocsr())
  if flag:dy=spsolve(K,-F[free])
  y[free]+=dy
  if y.min()<-1e-10 and it==0:
   # The mass law is concave. Zero is a subsolution of the free problem.
   y[free]=0.
  elif y.min()<-1e-10:raise ValueError('negative Newton iterate')
 else:raise ValueError('transport limit')
 assert min(y.min(),now.min())>=-1e-10
 return y,now,c,F,err,it
def solve(root,dest,j,side):
 name=f'h{j}_{side}_R8'
 par=json.loads((root/'c2run'/name/'history.json').read_text())
 src=root/par['source'];parent=root/par['parent']
 with np.load(src/'mesh.npz') as data:v,weight,access,diffusion,fields,x=geom(data)
 files=[src/'state5.npz']+[parent/f'state{k}_{r}.npz' for k in range(3,7) for r in (8,16)]
 states=[]
 for f in files:
  with np.load(f) as data:states.append(fields(data))
 S,N,d=states[0]
 y=np.ones_like(S);m0=mass(np.exp(alpha*S),N)
 closed=np.zeros(len(v),bool)
 y,old,c,F,e,it=step(v,diffusion,S,N,closed,.125,m0,y)
 assert max(abs(y-1.))<1e-8
 y,m1,c,F,e,it=step(v,diffusion,*states[1][:2],closed,.125,old,y)
 sealed=abs((v@m1)/(v@m0)-1);assert sealed<1e-8
 def run(level,n,timing,hz):
  key=f'{name}_g{int(level*10)}_n{n}_{timing}_hz{int(hz*10)}'
  hist=[];s,NT,d=states[0]
  boundary=access(d,level);y=boundary.astype(float)
  old=mass(np.exp(alpha*s)*y,NT);net=absolute=instant=v@old
  n0=sum(boundary);t=0.
  cycles=1 if timing=='stretch' else 4
  perleg=n*4 if timing=='stretch' else n
  sec=(1 if timing=='compressed' else 4)/hz
  dt=sec/(2*cycles*perleg)
  for a1 in range(cycles*2):
   for k in range(1,perleg+1):
    r=k/perleg
    s,NT,d=states[a1]+r*(states[a1+1]-states[a1])
    gas=access(d,level);new=gas&~boundary
    assert np.all(gas[boundary])
    y,now,c,F,e,it=step(v,diffusion,s,NT,gas,dt,old,y)
    feed=sum(F[gas]);net+=feed;absolute+=sum(abs(F[gas]))
    amount=v@now
    rel=abs(amount-net)/max(absolute,amount,1e-12*v.sum())
    assert rel<1e-8
    t+=dt
    hist.append(dict(sec=t,total=amount,c=weight@c,theta=weight@(eta*c/(1+eta*c)),res=e,balance=rel,min_y=y.min(),min_c=c.min(),peak_y=y.max(),added=int(sum(new)),reaction=feed,new_reaction=F[new].sum(),gas=int(gas.sum()),iterations=it))
    boundary=gas;old=now
  assert abs(t-sec)<1e-10
  save(dest/(key+'.csv'),hist)
  detail=dict(grid=j,side=side,level=level,n=n,timing=timing,hz=hz,sec=t,initial_nodes=int(n0),final_nodes=int(boundary.sum()),initial_mass=instant,contact_fraction=instant/amount,contact_pass=bool(instant/amount<.1),sealed=sealed,total=amount,c=hist[-1]['c'],theta=hist[-1]['theta'],max_res=max(r['res'] for r in hist),max_balance=max(r['balance'] for r in hist),new_reaction=sum(r['new_reaction'] for r in hist))
  print(key,detail,flush=True)
  (dest/(key+'.json')).write_text(json.dumps(detail,indent=2))
 run(.5,4,'direct',1.)
 if j==16:
  run(.5,8,'direct',1.)
  run(0,4,'direct',1.)
  run(.9,4,'direct',1.)
  run(.5,4,'compressed',1.)
  run(.5,4,'stretch',1.)
  run(.5,4,'direct',.1)
if __name__=='__main__':solve(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
