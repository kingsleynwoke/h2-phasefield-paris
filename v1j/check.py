"""Reconcile 12 new diffuse trials with four prior direct attempts."""
import csv,json,sys,hashlib
from pathlib import Path
w=Path(sys.argv[1])
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
j=w/'jtest'
out=[]
for side in ('up','down'):
 key='diffuse_'+side
 air=read(w/'itest'/key/'result.json')
 H=read(w/'htest'/key/'r00033.json')
 for cs in ('00','01','10','11'):
  f=j/(cs+'_'+side)
  rep=read(f/'result.json')
  assert rep['side']==side and rep['cs']==cs and len(rep['peak'])==32
  assert rep['qc']==1-int(cs[0])*.89*.7930605251 and rep['by']==1-int(cs[1])*.15*.7930605251
  src=w/'itest'/key if cs=='00' else w/'htest'/key if cs=='11' else f
  for i,t in enumerate(rep['peak'],1):
   assert t['sha256']==sha(src/f'r{i:05}.npz')
   assert t['info']['A_max']==0 and max(t['audit'].values())<1.e-7 and t['force']==air['accepted'][i-1]['force']
  for bit in ('0','1'):
   label=cs+bit
   if label=='000':
    r=air['accepted'][32]
    assert air['state']=='ACCEPT'
    ack=True
   elif label=='111':
    r=H
    assert H['key']['depth']==0 and not H['ok']
    ack=False
   else:
    r=rep['attempts'][label]
    assert r['qf']==1-int(bit)*.89*.7930605251 and r['load']==H['key']['force']
    ack=r['ok']
    if ack:assert sha(f/('drop'+bit+'.npz'))==r['sha256'] and max(r['audit'].values())<1e-7
   reason=r.get('reason','')
   info=r.get('info',{})
   if ack:assert info['damage_step']<=.05 and info['force_error']<.002 and info['tip_advance']<=.0125
   else:assert reason
   result='accepted' if ack else 'step limit' if 'step too large' in reason else 'solver limit'
   out.append(dict(side=side,CSF=label,result=result,accepted=ack,reason=reason,source='V1I' if label=='000' else 'V1H' if label=='111' else 'V1J',damage_step=info.get('damage_step'),tip_advance=info.get('tip_advance'),peak_p=rep['peak'][-1]['info']['p_away'],peak_d=rep['peak'][-1]['info']['d_max']))
with (j/'factors.csv').open('w',newline='') as fp:
 a=csv.DictWriter(fp,fieldnames=out[0]);a.writeheader();a.writerows(out)
for i,name in enumerate('CSF'):
 iso='0'*i+'1'+'0'*(2-i)
 off=[v for v in out if v['CSF'][i]=='0']
 def flip(x):return x[:i]+'1'+x[i+1:]
 y={(v['side'],v['CSF']):v['accepted'] for v in out}
 pairs=[(v['accepted'],y[v['side'],flip(v['CSF'])]) for v in off]
 print(name,'sufficient',all(not v['accepted'] for v in out if v['CSF']==iso),'necessary',all(v['accepted'] for v in off),'accept to reject',pairs.count((True,False)),'reject to accept',pairs.count((False,True)))
