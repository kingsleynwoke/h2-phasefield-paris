"""Audit V1K with pure Python. Outputs only derived comparisons; no private data."""
import csv,math,json,sys,itertools,statistics
from pathlib import Path
w=Path(sys.argv[1])
def read(n):
 with (w/n).open() as f:return list(csv.DictReader(f))
def write(n,t):
 with (w/n).open('w',newline='') as f:
  a=csv.DictWriter(f,fieldnames=t[0]);a.writeheader();a.writerows(t)
def Y(x):return (2+x)*(.886+x*(4.64+x*(-13.32+x*(14.72-5.6*x))))/(1-x)**1.5
def z(C):
 u=1/(1+math.sqrt(C))
 return 1.002+u*(-4.0632+u*(11.242+u*(-106.04+u*(464.33-650.68*u))))
def root(f,l=.2,r=.85):
 assert f(l)*f(r)<0
 for _ in range(90):
  m=(l+r)/2
  if f(l)*f(m)>0:l=m
  else:r=m
 return (l+r)/2
out=json.load((w/'results.json').open())
assert len(out)==28 and len(set((x['name'],x['mode'],x['scale']) for x in out))==28
summary=[];cases=[]
for i,x in enumerate(out):
 a,W=x['a'],x['W'];t=a/W;P=x['p'];K=P/math.sqrt(W*1000)*Y(t)
 C=210000*x['v_peak']/P
 Cn=C/(1 if x['mode']=='stress' else .91)
 assert max(abs(z(Cn)-x['inferred_z']),abs(x['Kmax']-K),abs(z(C)-x['raw_z']),abs(z(x['target'])-t))<1e-10
 assert abs(Cn/x['Cbar']-1)<1e-11
 assert abs(max(abs(x[k]/K-1) for k in ('K1','K2'))-x['Kerr'])<1e-10
 assert abs(max(x['K1'],x['K2'])/min(x['K1'],x['K2'])-1-x['spread'])<1e-10
 if i%2:
  b=out[i-1]
  assert x['scale']==1.5 and x['name']==b['name'] and x['mode']==b['mode'] and x['cells']>b['cells']
  delta=max(abs(b[k]/x[k]-1) for k in ('K1','K2','Cbar'))
  assert abs(delta-x['change'])<1e-12
  isX=x['name'].startswith('X70')
  u=4/math.pi*(K/509)**2*1000 if isX else None
  cases.append(dict(name=x['name'],mode=x['mode'],z=t,a_mm=a,ligament_mm=W-a,ligament_screen_mm=u,
    dK=K/2,peak_N_per_mm=P,opening_range_um=x['v_range']*1000,equiv_a_mm=W*z(Cn),direct_E_a_mm=W*z(C),
    apparent_E_over_E=x['target']/C,relative_change=delta))
 assert x['ok']==(x['residual']<1e-8 and x['assembly']<1e-8 and x['closure']<.002 and x['spread']<=.01 and x['Kerr']<=.03 and abs(z(Cn)-t)<=.01 and abs(Cn/x['target']-1)<=.03 and (not i%2 or delta<=.01))
for key,tol in [('Kerr',.03),('Cerr',.03),('zerr',.01),('spread',.01),('change',.01),('assembly',1e-8),('residual',1e-8),('closure',.002)]:
 x=max(out,key=lambda a:a.get(key,-1))
 summary.append(dict(quantity=key,max=x[key],limit=tol,name=x['name'],mode=x['mode'],level=x['scale']))
write('maxima.csv',summary);write('coordinates.csv',cases)
envelope=[]
for ext,d0 in itertools.product((3.2,3.25),(8.,9.)):
 W=44.5;a0=(.963-.438)*25.4+ext;p=2*d0*math.sqrt(W*1000)/Y(a0/W)
 for dk in (14,16,18,20):
  t=root(lambda t:p*Y(t)/math.sqrt(1000*W)-2*dk)
  envelope.append(dict(extension=ext,start_dK=d0,peak_N_per_mm=p,dK=dk,z=t,a_mm=t*W,below_link=t<=.70))
write('conditional.csv',envelope)
# Published Figure 6, 1356 x 1716 rendering, p.215 of NIST 921512.
# Coordinates from grayscale source, top of dark bars. See digits.py.
bars=[]
rr=read('frequency_points.csv')
for name,y1,y2 in [('X52',993,995),('X70A',987,981),('X70B',985,978)]:
 b=1025;top=890;scale=.0008/(b-top)
 # Illustrative pixel sensitivity, not a statistical confidence interval.
 ratios=[(b+i-y2-j)/(b+i-y1-k) for i,j,k in itertools.product((-2,2),repeat=3)]
 s={float(r['f']):float(r['r'])*1000 for r in rr if r['steel']==name and float(r['P'])==5.5 and float(r['K'])==14}
 bars.append(dict(steel=name,y1=y1,y01=y2,mm_cycle_1=(b-y1)*scale,mm_cycle_01=(b-y2)*scale,ratio=(b-y2)/(b-y1),
  low=min(ratios),high=max(ratios),other_compilation=s[.1]/s[1.] if s else None))
write('bars.csv',bars)
m=read('legacy_rates.csv')
a=[float(r['K14']) for r in m if r['grade']=='70' and r['label']!='Air']
assert '1 Hz' in m[-2]['label'] and '0.1 Hz' in m[-1]['label']
ratio=a[1]/a[0]
print('Archived grade curve at 14',ratio)
for row in bars:print(row)
print('Met',sum(x['ok'] for x in out),'of',len(out),'maxima',[(r['quantity'],round(r['max'],7)) for r in summary])
print('All unadjusted plane strain inversions failing length screen',sum(abs(x['raw_z']-x['z'])>.01 for x in out if x['mode']=='strain'))
print('CRES inferred a18 range',min(x['a_mm'] for x in envelope if x['dK']==18),max(x['a_mm'] for x in envelope if x['dK']==18))
print('X70 strain nominal start',cases[5])
