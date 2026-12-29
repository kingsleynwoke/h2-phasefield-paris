"""Translation equivariance tests. Synthetic profiles use dimensionless shape choices."""
from translation import *
profiles={'AT2':lambda z:erfc(np.sqrt(np.maximum(z,0))),
 'logistic':lambda z:1/(1+np.exp(12*z)),
 'ramp':lambda z:np.clip(1-2*z,0,1),
 'exponential':lambda z:np.exp(-np.maximum(z,0)*5)}
def nested(x,d,eta):
 # Interpolate just the threshold element on a 64-fold nested mesh.
 i=np.argmax(d<eta,axis=1);idx=np.arange(len(d))
 xi=x[i-1];xf=x[i]
 a=d[idx,i-1];b=d[idx,i];p=np.arange(65)/64
 v=a[:,None]+(b-a)[:,None]*p
 v[:,-1]=b
 j=np.argmax(v<eta,axis=1)
 assert min(j)>0
 return xi+(xf-xi)*(p[j-1]+(v[idx,j-1]-eta)/(v[idx,j-1]-v[idx,j])/64)
def run(dest):
 rows=[];phase=[];negative=0.
 for name,profile in profiles.items():
  for j in [8,16]:
   h=ell/j;x=np.arange(-16,18)*h
   start=np.arange(4096)/4096
   def nodes(y):return profile((np.arange(-16,18)[None,:]-y[:,None])/j)
   d=nodes(start)
   for eta in levels:
    before=cross(x,d,eta)
    assert np.min(np.diff(before))>=-1e-12
    negative=max(negative,max(abs(nested(x,d,eta)-before)))
    for size in [.25,.5,1,2,1.5,2.5,np.sqrt(2)/5,np.pi/6,np.sqrt(3)]:
     shift=size*ell/8;d1=nodes(start+size*j/8);after=cross(x,d1,eta)
     negative=max(negative,max(abs(nested(x,d1,eta)-after)))
     for m in [1,2,4,8,16,32,64]:
      obs=(after-before).reshape(m,-1).mean(axis=0)
      worst=max(abs(obs-shift))
      q=shift*m/h
      if abs(round(q)-q)<1e-10:assert worst<1e-10,(name,j,eta,size,m,worst)
      assert worst<=h/m+1e-10
      rows.append(dict(suite='aligned' if size*4==int(size*4) else 'extra',profile=name,grid=j,level=eta,travel_um=1e3*shift,offsets=m,max_error_um=1e3*worst,relative=worst/shift,passed=bool(worst/shift<=.1)))
      if name=='AT2' and j==8 and eta==.90 and size==.25 and m in [1,2,4]:
       for k in range(0,len(obs),4):
        phase.append(dict(offsets=m,phase=k/4096,ratio=obs[k]/shift))
 assert negative<1e-10
 print('nested maximum deviation',negative)
 save(dest/'phase.csv',rows);save(dest/'example.csv',phase)
 for m in [1,2,4,8,16,32,64]:
  part=[r for r in rows if r['offsets']==m]
  at=[r for r in part if r['profile']=='AT2']
  print('aligned,extra',[(len(q),sum(r['passed'] for r in q),max(r['relative'] for r in q)) for q in [[r for r in part if r['suite']==s] for s in ('aligned','extra')]])
  print(m,'AT2',sum(r['passed'] for r in at),len(at),'all',sum(r['passed'] for r in part),len(part),'max',max(r['relative'] for r in part))
if __name__=='__main__':run(Path(sys.argv[1]))
