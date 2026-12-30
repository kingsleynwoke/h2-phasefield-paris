"""Cross-check V2L–N records. No solution of field equations here."""
from pathlib import Path
import csv,sys,json,math,itertools
def read(p):
 with p.open() as f:return list(csv.DictReader(f))
def save(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def run(root,out):
 vals={};tests=[];patch={};repl=[];stats=[];spatial=[];nchecks=[]
 manifest=read(out/'reaction.csv')
 for p in sorted((root/'l2run').glob('*/history.json')):
  log=json.loads(p.read_text());name=p.parent.name
  if log['status']!='COMPLETE':
   print(name,log['status']);continue
  j,side,n=log['name'].split('_');j=int(j[1:]);n=int(n[1:])
  k=(j,side,n,log['div'],log['mode'])
  t=log['steps'];v=t[-1];peak=t[n-1]
  assert not log['rejected'] and len(t)==2*n and log['checks']['ok']
  assert abs(v['sec']-1)<1e-10
  net=gross=0
  for i,q in enumerate(t,1):
   assert abs(q['sec']-i/(2*n))<1e-10
   net+=q['exchange'];gross+=q['gross']
   assert abs(q['mass']-net)<1e-8*gross
   assert max(q['err'],q['occupancy'],q['replay'],q['mass_error'])<1e-8
   assert max(q['projected'],q['local'],q['residual'])<1e-9 and q['balance']<.002 and q['mechanical']<1e-10
   assert q['dmax']<=.05 and q['dFront']<=.1
  if k[-1]=='null':assert max(peak['air_parity'],v['air_parity'])<1e-8
  row=dict(case=name,D=log['D'],peak=peak['opening_um'],valley=v['opening_um'],control=v['control'],mass=v['mass'],theta=v['theta'],
   advance_peak_um=1000*(peak['advance']-log['start']['advance']),advance_um=1000*(v['advance']-log['start']['advance']),
   transfer=max(abs(r['transfer']) for r in t),mass_error=max(r['mass_error'] for r in t),sweeps=max(r['sweep'] for r in t),strain=max(r['maxstrain'] for r in t))
  row['transfer_ok']=row['transfer']<.05
  vals[k]=row
  reaction=[r for r in manifest if r['case']==name]
  assert len(reaction)==2
  for a,q in zip(reaction,[peak,v]):
   assert abs(float(a['mean_D'])-q['total']+log['start']['total'])<1e-9
   assert abs(float(a['mean_theta'])-q['zoneFE'])<1e-9
  if k[-1]!='null':
   mm=read(root/'m2run'/(name+'.csv'));assert len(mm)==2
   for a,b in zip(reaction,mm):
    assert a['phase']==b['phase'] and abs(float(a['reaction'])-float(b['actual_reaction']))<1e-8
    assert abs(float(a['rest_no_qc'])-float(b['remove_reaction']))<1e-8
   repl+=mm
  for q in read(root/'n2run'/(name+'.csv')):
   phase='peak' if int(q['phase'])==n else 'valley'
   patch[k,phase,float(q['radius'])]=float(q['normalised'])
   spatial.append(q)
 for a,b in itertools.permutations(vals,2):
  dif=[i for i in range(5) if a[i]!=b[i]]
  if len(dif)!=1 or 'null' in (a[-1],b[-1]):continue
  i=dif[0]
  if i in (0,2,3) and a[i]>b[i] or i==1 and a[1]=='down' or i==4 and a[4]!='common':continue
  test=['mesh','orientation','phase','transport','law'][i];A=vals[a];B=vals[b]
  for key,lim in dict(D=.05,peak=.01,valley=.01,control=.02,mass=.05,theta=.05).items():
   err=A[key]-B[key] if key=='control' else A[key]/B[key]-1
   ok=(err>.05 if key=='D' else '') if test=='law' else abs(err)<lim
   tests.append(dict(test=test,A=A['case'],B=B['case'],quantity=key,difference=err,limit=lim,passed=ok))
  if test=='law':continue
  for phase,R in itertools.product(('peak','valley'),(.25,.5,1.)):
   err=patch[a,phase,R]/patch[b,phase,R]-1
   nchecks.append(dict(test=test,A=A['case'],B=B['case'],phase=phase,radius=R,error=err,passed=abs(err)<.1))
 save(out/'summary.csv',list(vals.values()));save(out/'checks.csv',tests)
 save(out/'frozen.csv',repl);save(out/'patch.csv',spatial);save(out/'patch_checks.csv',nchecks)
 print('completed',len(vals),'transfer passes',sum(r['transfer_ok'] for r in vals.values()))
 for key in ['D','peak','valley','control','mass','theta']:
  t=[r for r in tests if r['test']!='law' and r['quantity']==key]
  print(key,len(t),sum(r['passed'] for r in t),max(abs(r['difference']) for r in t))
 print('law differences',[(r['A'],r['difference']) for r in tests if r['test']=='law' and r['quantity']=='D'])
 print('reversals',sum(r['reversal']=='True' for r in repl),len(repl))
 for R in [.25,.5,1.]:
  t=[r for r in nchecks if r['radius']==R]
  print(R,len(t),sum(r['passed'] for r in t),max(abs(r['error']) for r in t))
  for phase in ('peak','valley'):
   v=[v for (k,p,r),v in patch.items() if k[-1]!='null' and p==phase and r==R]
   print(phase,min(v),max(v))
 print('patch reversals',sum(r['reversal']=='True' for r in spatial),'energy check',max(float(r['check']) for r in spatial))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
