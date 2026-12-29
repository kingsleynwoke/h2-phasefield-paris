"""Cross-check FEniCSx histories. Added beta interval analysis is post hoc."""
import csv,sys,json
from pathlib import Path
import numpy as np
assert __debug__
root=Path(sys.argv[1])
def save(name,rows):
 with (root/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def driver(z,folder):
 with np.load(folder/'cycle.npz') as data:
  I=data['front']
  E=data['energy'][:,I,:]*data['g'][I]
  W=data['work'][:,I,:]*data['g'][I]
 assert np.all(np.diff(W,axis=0)>=0)
 E-=z['gate']
 denom=E[0].size
 def check(b):
  return np.maximum(np.diff(np.maximum(E+b*W,0),axis=0),0).sum()/denom
 # For 0<=b<=1, each increment is max(0,min(A+B*b,C+D*b)).
 # A=E1, B=W1, C=E1-E0, D=W1-W0, with E=g*psi-e and W=g*Wp.
 # Start at the last zero, switch when E0+b*W0 becomes positive.
 A,B=E[1:],W[1:];C,D=np.diff(E,axis=0),np.diff(W,axis=0)
 def start(a,b):
  return np.divide(-a,b,out=np.where(a>0,-np.inf,np.inf),where=b>0)
 t=np.maximum(0,np.maximum(start(A,B),start(C,D)))
 cross=start(E[:-1],W[:-1])
 slope=np.where(cross>t,B,D)
 knots=np.concatenate([t.ravel(),np.where(cross>t,cross,np.inf).ravel()])
 change=np.concatenate([slope.ravel(),(D-B).ravel()])/denom
 ok=(knots>=0)&(knots<1)&(change!=0)
 knots=knots[ok];change=change[ok]
 a=np.argsort(knots);knots=knots[a];change=change[a]
 y0=check(0)
 assert abs(y0-z['load']['front'])<1e-10
 xx=np.unique(np.r_[0,knots,1])
 grad=np.r_[0,np.cumsum(change)][np.searchsorted(knots,xx[:-1],side='right')]
 yy=y0+np.r_[0,np.cumsum(grad*np.diff(xx))]
 for b in [0,.03,.15,.23,.5,.75,1]:
  assert abs(check(b)-np.interp(b,xx,yy))<1e-9
 return xx,yy
rows=[];tests=[];series={};envelope=[]
for j,n in [(8,8),(16,8),(16,16)]:
 for side in ['up','down']:
  for k in 'SRT':
   w=root/f'h{j}_{side}_{k}{n}';z=json.loads((w/'path.json').read_text())
   assert z['state']=='COMPLETE' and len(z['steps'])==4*n and len(z['reproduction'])==2 and max(z['reproduction'])<1e-7
   steps=z['steps']
   for step in steps:assert step['balance']<.002 and step['replay']<1e-8 and step['local']<1e-9 and step['mechanical']<1e-10
   q=dict(h=j,n=n,side=side,kind=k,peak=steps[3*n-1]['global_um'],valley=steps[-1]['global_um'],near_peak=steps[3*n-1]['local_um'],near_valley=steps[-1]['local_um'],replay=max(z['reproduction']),**{a+'_'+r:z[a][r] for a in ('load','first','unload','weighted') for r in ('front','inner','wake')})
   rows.append(q)
   series[j,n,side,k]=(q,driver(z,w))
def compare(key,index,value,tag):
 other=list(key);other[index]=value
 a,(x,y)=series[key];b,(u,v)=series[tuple(other)]
 for field in ('load_front','peak','valley'):
  d=a[field]/b[field]-1
  tol=.05 if field=='load_front' else .01
  tests.append(dict(test=tag,h=key[0],n=key[1],side=key[2],kind=key[3],quantity=field,diff=d,tolerance=tol,within=abs(d)<tol))
 knots=np.unique(np.r_[x,u]);f=np.interp(knots,x,y)/np.interp(knots,u,v)-1
 envelope.append(dict(test=tag,h=key[0],n=key[1],side=key[2],kind=key[3],low=f.min(),high=f.max(),beta_low=knots[f.argmin()],beta_high=knots[f.argmax()],count=len(f)))
for key in series:
 j,n,s,k=key
 if j==8:compare(key,0,16,'mesh')
 if j==16 and n==8:compare(key,1,16,'step')
 if j==16 and s=='up':compare(key,2,'down','orientation')
 if k!='S' and j==16:compare(key,3,'S','vs_S')
save('paths.csv',rows);save('tests.csv',tests);save('beta.csv',envelope)
for k in 'SRT':
 for tag in ('mesh','step','orientation','vs_S'):
  group=[r for r in tests if r['kind']==k and r['test']==tag]
  if not group:continue
  sub=[r for r in envelope if r['kind']==k and r['test']==tag]
  print(k,tag,'max global',max(abs(r['diff']) for r in group if r['quantity']!='load_front'),'energy',[r['diff'] for r in group if r['quantity']=='load_front'],'beta',min(r['low'] for r in sub),max(r['high'] for r in sub))
