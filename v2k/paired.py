"""Finite-window bound conditional on ideal sink and step entry. Inputs in PROTOCOL.md."""
import csv,math,sys
from pathlib import Path
src=Path(__file__).resolve().parent
sys.path.insert(0,str(src.parent/'v2h'))
from inventory import NT,Nmax,NA,R,save
e=1.602176634e-19
def run(out):
 tests=[];data=list(csv.DictReader((src/'paired.csv').open()))
 assert len(data)==22
 for r in data:
  T=float(r['T_C'])+273.15
  l=float(r['mm'])*1e-3;D=float(r['D_cm2_s'])*1e-4
  t=l*l/(6*D);J=float(r['uA_cm2'])*.01/e
  ppm=J*l/D*1.008e-3*1e6/(NA*7870)
  delta=ppm/float(r['ppm'])-1
  for law,dl in [('Eq1',7.23e-8*math.exp(-5690/(R*T))),('old',6.4e-9)]:
   for factor in [1.,.95,1.05]:
    L=l*factor;d=L*L/(6*t);C=J*L/dl
    req=max(0,C*(.37*dl/d-1)/3)
    chk=max(0,2*(.37*J*L*t-C*L**2/6)/L**2)
    assert abs(chk/req-1)<1e-10
    q=dict(**r,ppm_calc=ppm,ppm_error=delta,ppm_check=abs(delta)<=.03,flux=J,t63_s=t,law=law,DL=dl,factor=factor,CL=C,minimum=req)
    for k,N in [('zero',NT),('max',Nmax)]:
     delay=max(0,.37*t-L**2/(6*dl)*(1+3*N/C))
     assert abs(delay-max(0,(req-N)*L/(2*J)))<1e-10*t
     q.update({k+'_ratio':req/N,k+'_compatible':req<=N,k+'_seconds':delay})
    tests.append(q)
 save(out/'bounds.csv',tests)
 def span(T,key):return (min(r[key] for r in T),max(r[key] for r in T))
 primary=[r for r in tests if r['law']=='Eq1' and r['factor']==1]
 print('ppm_check',sum(r['ppm_check'] for r in primary),len(primary),span(primary,'ppm_error'))
 for name in ['X70','HBQ','HAZ']:
  for label,T in [('main',primary),('all',tests)]:
   S=[r for r in T if r['material']==name]
   print(name,label,len(S),*[sum(r[k+'_compatible'] for r in S) for k in ['zero','max']])
   for key in ['minimum','zero_ratio','max_ratio','zero_seconds','max_seconds']:print(key,*span(S,key))
if __name__=='__main__':run(Path(sys.argv[1]))
