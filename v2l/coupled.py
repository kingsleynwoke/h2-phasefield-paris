"""One independent case per process. Coupled P1 mechanics and cell-centred activity."""
import sys,json,ctypes,os,subprocess
from pathlib import Path
src=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(src/'v2a'),str(src/'v2j')]
from recover import *
import air,surface
def bind(z,xi,xc,xf):
 assert all(0<=v<1 for v in (xi,xc,xf))
 # Reuse the V2A hardening law and tangent, with separate factors per quadrature point.
 code=air.c
 sig='double Y0,double by,double Tf){'
 assert code.count(sig)==1
 code=code.replace(sig,'double Y0,const double *bys,const double *Tfs){').replace('const double *e=strain','double by=bys[j], Tf=Tfs[j]; const double *e=strain')
 file=Path(m.tmp.name)/'spatial.c';file.write_text(code)
 subprocess.run([os.environ.get('CC','cc'),'-O3','-fPIC','-shared',str(file),'-lm','-o',str(file.with_suffix('.so'))],check=True)
 call=ctypes.CDLL(str(file.with_suffix('.so'))).update
 arr=m.kernel.argtypes[1]
 call.argtypes=m.kernel.argtypes[:-2]+[arr,arr];call.restype=ctypes.c_double
 z.theta=np.zeros((len(z.t),3))
 def material(strain,d,old,scale,fat):
  assert scale==1. and fat
  out=np.empty_like(old);C=np.zeros((len(d),3,3))
  err=call(3*len(d),strain,d,old,out,C,Y,1-xi*z.theta,T*(1-xf*z.theta))
  if not(0<=err<1e-9) or not np.isfinite(out).all() or not np.isfinite(C).all():raise m.Retry(f'local {err}')
  return out,C,err
 def damage(h,scale):
  assert scale==1.
  H=2*.999999*h[:,:,6]
  Q=G*(1-xc*z.theta)*fatigue(h[:,:,8])
  K=(m.N.T@((H+Q/ell)[:,:,None]*m.N)+ell*Q.sum(axis=1)[:,None,None]*z.grad2)*z.area[:,None,None]/3
  rhs=np.bincount(z.t.ravel(),((H@m.N)*z.area[:,None]/3).ravel(),minlength=z.n)
  return m.matrix(z.t,K,z.n),rhs
 z.damage=damage;solve.material=material
def diff(u,d,h,v,b,w):
 return max(float(abs(v-u).max()/(W*m.es)),float(abs(b-d).max()),float((abs(w-h).max(axis=(0,1))/m.units).max()))
def init(root,out,name,div,xi,xc,xf):
 item=json.loads((root/'c2run'/name/'history.json').read_text())
 mesh=root/item['source'];z0=json.loads((mesh/'air.json').read_text())
 z,ck=build(z0['j'],z0['side']);assert ck['ok']
 with np.load(mesh/'mesh.npz') as data:
  assert np.array_equal(data['x'],z.x) and np.array_equal(data['t'],z.t)
  *_,fields,_=surface.geom(data)
 with np.load(mesh/'state5.npz') as f:u,d,h=f['u'].astype(np.longdouble),f['d'],f['h']
 X,Z,vol,zone,matrix=surface.grid(div,2.4)
 with np.load(out/(name+'_d'+str(div)+'.npz')) as data:
  pts,wt,ref=data['pts'],data['weights'],data['ref']
  assert np.allclose(data['X'],X,rtol=0,atol=1e-12) and np.allclose(data['Y'],Z,rtol=0,atol=1e-12)
  assert abs(np.einsum('eji,ej->ei',z.x[pts],wt)-np.c_[X,Z]).max()<1e-10
 def flux(w,d,dt,M0,y):
  s,N=np.einsum('eij,ij->ei',fields(dict(h=w,d=d))[:2,pts],wt)
  y,M,c,df,res=surface.one(vol,matrix,s,N,a,dt,M0,y)
  theta=surface.eta*c/(1+surface.eta*c)
  return y,M,np.r_[theta,0.][ref],dict(exchange=df.sum(),gross=abs(df).sum(),mass=vol@M,theta=zone@theta,concentration=zone@c,residual=res)
 z.flux=flux;z.xf=xf;z.xi=xi
 S=z.strain(u)*2;D=d[z.t]@m.N.T
 A=m.material(S,D,h,1.,True);K,r=z.damage(h,1.)
 bind(z,xi,xc,xf)
 B=solve.material(S,D,h,1.,True);K1,r1=z.damage(h,1.)
 assert all(np.array_equal(i,j) for i,j in zip(A,B)) and (K-K1).nnz==0 and np.array_equal(r,r1)
 return z,ck,(u,d,h,np.zeros_like(X),np.zeros_like(X),z.theta.copy()),z0['n'],root/item['parent']
def mean(z,f):return np.average(f[z.zone].mean(axis=1),weights=z.area[z.zone])
def diag(z,old,new,force,theta):
 u,d,w=new[:3];o=old[2]
 # Replay the air diagnostics with the local fatigue divisor factored out.
 delta=w[:,:,8]-o[:,:,8];q=1-z.xf*theta
 assert np.min(delta)>=0
 b=w.copy();b[:,:,8]=o[:,:,8]+q*delta
 r=diagnostics(z,old[:3],(u,d,b),force,True)
 yy=Y*(1-z.xi*theta)*(1+E*w[:,:,4]/Y)**.1
 assert np.max(abs(w[:,:,14]-yy))<1e-9*Y
 assert np.max(abs(w[:,:,5]-o[:,:,5]-yy*(w[:,:,4]-o[:,:,4])))<1e-9
 dev=w[:,:,9:12]-w[:,:,9:12].mean(axis=-1,keepdims=True)
 eq=np.sqrt(1.5*((dev**2).sum(axis=-1)+2*w[:,:,12]**2))
 assert (eq-yy).max()<1e-9*Y and (abs((eq-yy)*(w[:,:,4]-o[:,:,4]))).max()<1e-9*Y
 r.update(total=T*mean(z,w[:,:,8]),maxA=w[:,:,8].max(),activated=mean(z,w[:,:,8]>1))
 return r
def step(z,old,F,dt,trace):
 u,d,h,y,M0,theta=old;history=[]
 for j in range(1,81):
  z.theta=theta
  v,w,info=solve.mechanical(z,1.,old[2],F,True,u,d)
  raw,active,projected,its=solve.damage(z,1.,w,old[1],d)
  y,M,next_theta,entry=z.flux(w,d,dt,M0,y)
  err=diff(u,d,h,v,raw,w);dev=abs(next_theta-theta).max()
  trace.append(dict(sweep=j,err=err,occupancy=dev,projected=projected,**info,**entry))
  if err<1e-8 and dev<1e-8 and projected<1e-9 and info['local']<1e-9:
   new=(v,d,w,y,M,next_theta);result=diag(z,old,new,F,theta)
   fe=mean(z,next_theta)
   return new,dict(**result,**trace[-1],dmax=max(d-old[1]),zoneFE=fe,transfer=fe/entry['theta']-1)
  r=raw-d
  history.append((r,raw));history=history[-6:]
  candidate=raw
  if len(history)>1:
   dr,dy=[np.diff(np.vstack(x),axis=0).T for x in zip(*history)]
   coef=np.linalg.lstsq(dr,r,rcond=1e-8)[0];corr=dy@coef
   if np.linalg.norm(corr)<=50.*np.linalg.norm(r):candidate=raw-corr
  d=np.clip(candidate,old[1],1.);d[z.collar]=0.
  u,h,theta=v,w,next_theta
 raise m.Retry('outer limit')
def run(root,out,name,div,mode,bisect=0):
 xi,xc,xf={'null':(0.,0.,0.),'common':(.15,.89,.89),'cohesion':(.15,.89,0.)}[mode]
 dest=out/(name+'_d'+str(div)+'_'+mode+('_retry' if bisect else ''));dest.mkdir(exist_ok=False)
 z,ck,state,n,parent=init(root,out,name,div,xi,xc,xf)
 r=diagnostics(z,state[:3],state[:3],.5*P,False)
 log=dict(status='RUNNING',name=name,div=div,mode=mode,coefficients=[xi,xc,xf],checks=ck,start=r,steps=[],rejected=[],recoveries=events)
 tip=r['advance'];net=gross=sec=0.
 def write():
  (dest/'tmp').write_text(json.dumps(log,indent=2,default=float,allow_nan=False));(dest/'tmp').replace(dest/'history.json')
 write();v=np.arange(1,n+1)/n
 def take(F0,F,dt,level):
  nonlocal state,net,gross,sec,tip
  trace=[]
  try:
   new,res=step(z,state,F,dt,trace)
   res.update(dt=dt,sec=sec+dt,dFront=res['advance']-tip,depth=level)
   res['mass_error']=abs(res['mass']-net-res['exchange'])/max(gross+res['gross'],res['mass'])
   assert res['mass_error']<1e-8 and res['residual']<1e-9
   if res['dmax']>.05 or res['dFront']>ell/4:
    trace[-1].update(trial=res.copy());raise m.Retry('increment')
  except m.Retry as e:
   log['rejected'].append(dict(sec=sec,F=F,dt=dt,level=level,reason=str(e),trace=trace));write()
   if level>=bisect or str(e)!='increment':raise
   take(F0,(F0+F)/2,dt/2,level+1);take((F0+F)/2,F,dt/2,level+1);return
  state=new;net+=res['exchange'];gross+=res['gross'];sec+=dt;tip=res['advance']
  log['steps'].append(res);write()
  print(sec,res['sweep'],res['dmax'],res['theta'],res['transfer'],flush=True)
 f0=.5*P
 for i,F in enumerate(.5*P*np.r_[1+v,2-v],1):
  try:take(f0,F,.5/n,0)
  except m.Retry as e:
   log.update(status='REJECT',reason=str(e));write();print(log['status'],e);return
  f0=F
  if i in (n,2*n):
   np.savez_compressed(dest/f'state{i}.npz',**dict(zip(['u','d','h','y','M','theta'],state)))
   if mode=='null':
    with np.load(parent/f'state3_{i}.npz') as prev:err=diff(*state[:3],prev['u'],prev['d'],prev['h'])
    log['steps'][-1]['air_parity']=err;write();assert err<1.e-8
 assert abs(sec-1.)<1e-10
 log.update(status='COMPLETE',D=log['steps'][-1]['total']-r['total']);write()
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]),sys.argv[5],int(sys.argv[6]) if len(sys.argv)>6 else 0)
