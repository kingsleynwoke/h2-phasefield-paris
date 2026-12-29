"""Direct loading. Damage, work and fatigue committed only at accepted states."""
from air import *
def diagnostics(z,old,state,force,fat):
 u,d,w=state
 S=w[:,:,[9,10,12]].mean(axis=1)
 f=np.einsum('eij,ei->ej',z.B,S)*z.area[:,None]
 r=np.bincount(z.deg.ravel(),f.ravel(),minlength=2*z.n)
 err=max(abs((r-z.force*force/P)[z.free]))/P
 reaction=abs(-r[2*z.line+1].sum()/force-1)
 assert err<1e-8 and reaction<.002 and abs(u[~z.free]).max()==0.
 assert d.min()>=0 and d.max()<=1 and np.all(d>=old[1])
 assert np.all(w[:,:,[4,5,6,8]]>=old[2][:,:,[4,5,6,8]])
 assert abs(w[:,:,6]-np.maximum(old[2][:,:,6],w[:,:,13])).max()<1e-10
 g=1.e-6+.999999*(1.-d[z.t]@m.N.T)**2
 gate=Y**2/(2*E*.79)
 delta=np.maximum(0,g*w[:,:,13]-np.maximum(old[2][:,:,7],gate))/T if fat else 0
 assert abs((w[:,:,8]-old[2][:,:,8])-delta).max()<1e-10
 area=np.average(w[z.zone,:,8].mean(axis=1),weights=z.area[z.zone])*T
 line=d[z.line];ix=np.flatnonzero(line<.9)
 assert len(ix)
 advance=0.;k=ix[0]
 if k:
  x=z.x[z.line,0];advance=x[k-1]-a+(x[k]-x[k-1])*(line[k-1]-.9)/(line[k-1]-line[k])
 ux,uy,t=z.strain(u).T
 return dict(force=force,opening_um=float(2000*u[2*z.gauge+1]),replay=err,balance=reaction,
     total=area,maxA=w[:,:,8].max(),activated=np.average((w[z.zone,:,8]>1).mean(axis=1),weights=z.area[z.zone]),
     control=d[z.control],tip_d=d[z.line[0]],advance=advance,maxp=w[:,:,4].max(),
     maxstrain=max(.5*(ux+uy+np.hypot(ux-uy,t))))
def run(out,j,n,side,kind):
 assert kind in ('S','R') and side in ('up','down')
 out=Path(out)/f'h{j}_{side}_{kind}{n}';out.mkdir(parents=True,exist_ok=False)
 z,checks=build(j,side)
 log=dict(j=j,n=n,side=side,kind=kind,checks=checks,status='START',steps=[])
 def write():
  (out/'tmp').write_text(json.dumps(log,indent=2,default=float,allow_nan=False));(out/'tmp').replace(out/'air.json')
 write();assert checks['ok']
 state=solve.zero(z)
 if kind=='R':state[1][:]=z.seed
 lo=state[1].copy()
 np.savez_compressed(out/'mesh.npz',x=z.x,t=z.t,zone=z.zone,line=z.line,initial=lo)
 ramp=np.arange(1,n+1)/n
 for i,F in enumerate(P*.5*np.r_[ramp,1+ramp,2-ramp,1+ramp,2-ramp],1):
  old=state
  trace=[]
  try:state,info=solve.step(z,old,1.,F,i>n,trace=trace)
  except m.Retry as e:
   log.update(status='REJECT',step=i,force=F,reason=str(e),trace=trace);write()
   print('rejected',i,e,flush=True);return
  d=state[1];r=diagnostics(z,old,state,F,i>n)
  log['steps'].append(dict(i=i,**info,**r));write()
  if i%n==0:
   np.savez_compressed(out/f'state{i//n}.npz',u=state[0],d=d,h=state[2])
   print(i,kind,'mean',r['total'],'maxA',r['maxA'],'control',r['control'],'da',r['advance'],flush=True)
   if i==3*n:prev=d.copy()
 idx=np.unique(z.t[z.zone])
 log.update(status='COMPLETE',D2=log['steps'][-1]['total']-log['steps'][3*n-1]['total'],
    change=d[z.control]-prev[z.control],max_change=max(d[idx]-prev[idx]),control_initial=lo[z.control],
    max_new=max(d[idx]-lo[idx]))
 write()
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],sys.argv[5])
