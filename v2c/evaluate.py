"""Audit threshold motion using stored mid-plane traces and independent checkpoints."""
from translation import *
import json,itertools
def read(p):return json.loads((p/'history.json').read_text())
def run(root,dest):
 traces=[];rows=[];cases=[];tests=[]
 final={}
 for folder in sorted((root/'c2run').glob('*/history.json')):
  c=folder.parent;name=c.name;log=read(c)
  p=root/log['source'];parent=root/log['parent'];z=json.loads((p/'air.json').read_text())
  n=z['n'];j=z['j'];side=z['side']
  with np.load(p/'mesh.npz') as data:
   line=data['line'];x=data['x'][line,0]-22.25
  assert abs(x[0])<1e-12 and np.all(np.diff(x)>0)
  def profile(f):
   with np.load(f) as data:return data['d'][line]
  q0=profile(p/'state5.npz')
  obs=[(2,q0,z['steps'][-1])]
  hist=read(parent)
  for k in range(3,7):
   obs.append((k,profile(parent/f'state{k}_{2*n}.npz'),hist['steps'][(k-2)*2*n-1]))
  for v in log['steps']:
   q=np.array(v['line']);t=v['N'];obs.append((t,q,v))
   if v['phase']==2*n:
    assert np.array_equal(q,profile(c/f'state{int(t)}_{2*n}.npz'))
   assert v['mechanical']<1e-10 and v['damage']<1e-9 and v['local']<1e-9
   assert v['change']<1e-8 and v['replay']<1e-8 and v['balance']<.002
   assert v['dd']<=.05 and v['dFront']<=ell/4
  tip={};exits={};D={};ids=np.array([j//8,j//4,3*j//8,j//2])
  assert np.max(abs(x[ids]-ell*np.arange(1,5)/8))<1e-10
  prev=q0
  for t,q,v in obs:
   assert np.all(q>=prev) and q[0]==1
   prev=q
   for level in levels:
    k=np.flatnonzero(q<level)[0]
    pos=cross(x,q[None,:],level)[0]
    if k==1:assert abs(pos-x[1]*(1-level)/(1-q[1]))<1e-10
    else:exits.setdefault(level,t)
    if level==.9:assert abs(v['advance']-pos)<1.e-10
    tip.setdefault(level,pos)
    D[level]=pos-tip[level]
    traces.append(dict(case=name,N=t,eta=level,edge=k,x_um=1000*pos,travel_um=1000*D[level],first_value=q[1]))
   if int(t)==t:
    inv=1000*ell*(erfcinv(q0[ids])**2-erfcinv(q[ids])**2)
    rows.append(dict(case=name,N=t,e90=D[.9]*1000,e95=D[.95]*1000,e99=D[.99]*1000,inv125=inv[0],inv250=inv[1],inv375=inv[2],inv500=inv[3],Dcycle=v.get('Dcycle',z['D2']),opening=v['opening_um'],control=v['control'],peakstrain=v['maxstrain']))
  last=obs[-1][0]
  cases.append(dict(case=name,status=log['status'],last=last,reason=log.get('reason',''),fallbacks=len(log['events']),first_exit90=exits.get(.9,''),first_exit95=exits.get(.95,''),first_exit99=exits.get(.99,''),maxstrain=max((v['maxstrain'] for v in log['steps']),default=None)))
  if log['status']=='COMPLETE':
   assert last==12 and len(log['steps'])==12*n
   val=rows[-1].copy();val['peak']=log['steps'][-1-n]['opening_um']
   final[j,n,side]=val
   for e in ('e95','e99'):
    tests.append(dict(test='level',case_A=name,case_B=name,quantity=e,error=abs(val[e]/val['e90']-1),limit=.10))
  print(cases[-1]);print(rows[-1])
 for a,b in itertools.permutations(final,2):
  if sum(i!=k for i,k in zip(a,b))!=1:continue
  if a[0]>b[0] or a[1]>b[1] or (a[2]=='down' and b[2]=='up'):continue
  test='mesh' if a[0]!=b[0] else ('step' if a[1]!=b[1] else 'diagonal')
  A=final[a];B=final[b]
  for key,limit in zip(('Dcycle','peak','opening','control','e90','e95','e99'),(.05,.01,.01,.02,.1,.1,.1)):
   v=abs(A[key]-B[key]) if key=='control' else abs(A[key]/B[key]-1)
   tests.append(dict(test=test,case_A=A['case'],case_B=B['case'],quantity=key,error=v,limit=limit))
 for t in tests:t['passed']=t['error']<=t['limit'] if t['quantity'].startswith('e') else t['error']<t['limit']
 for key,data in [('traces',traces),('valleys',rows),('status',cases),('tests',tests)]:
  if data:save(dest/(key+'.csv'),data)
 if len(final)!=6:print('Incomplete grid. Withhold extension.')
 else:print('Full grid.',len(tests),'comparisons, failures',sum(not r['passed'] for r in tests))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
