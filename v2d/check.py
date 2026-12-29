"""Check the matrix of prescribed releases separately from the damage-only probes."""
from pathlib import Path
import csv,sys
def run(root):
 data=[]
 for j in [8,16]:
  for side in ['up','down']:
   rows=list(csv.DictReader((root/f'h{j}_{side}_R8.csv').open()))
   assert len(rows)==(15 if j==16 else 13)
   for kind in ('S','R','frozen'):
    group=[r for r in rows if r['kind']==kind]
    assert [int(r['index']) for r in group]==([2,6,12] if kind=='frozen' else ([0,25,50,100,200,400] if j==16 else [0,50,100,200,400]))
    for r in group:
     assert int(r['grid'])==j and r['side']==side
     assert float(r['mechanical'])<1e-10 and float(r['replay'])<1e-8
     v=1000*(float(r['inferred_mm'])-float(group[0]['inferred_mm']))
     assert abs(v-float(r['change_um']))<1e-10
     if r['error_fraction']:
      e=abs(v/float(r['target_um'])-1)
      assert abs(e-float(r['error_fraction']))<1e-10 and (str(e<.1 and v>0)==r['passed'])
   data.extend(rows)
 print('total',len(data))
 for kind in ('S','R','frozen'):
  bias=[1000*(float(r['inferred_mm'])-22.25) for r in data if r['kind']==kind and not r['error_fraction']]
  v=[r for r in data if r['kind']==kind and r['error_fraction']]
  d=[float(r['error_fraction'])*100 for r in v]
  print(kind,'reference relative to initial geometric tip (um)',min(bias),max(bias),'error percent',min(d),max(d),'met',sum(r['passed']=='True' for r in v),'of',len(v))
 for k in [6,12]:
  r=[r for r in data if r['kind']=='frozen' and r['index']==str(k)]
  vals=[float(t['change_um']) for t in r]
  print(k,vals,'fine orientation percent',100*abs(vals[2]/vals[3]-1))
if __name__=='__main__':run(Path(sys.argv[1]))
