"""Recheck observables with separate recovery trajectories where available."""
from account import *
root=Path(sys.argv[1]);out=Path(sys.argv[2])
cases=sorted([*(root/'a2test').glob('h*_S*'),*(root/'a2ext').glob('h*_R*'),*(root/'a2fine').glob('h16_*')])
assert len(cases)==14
V=[];summ=[]
for path in cases:
 more=root/'a2more'/path.name
 if (root/'a2retry'/path.name/'history.json').exists():more=root/'a2retry'/path.name
 if more.exists():assert json.loads((more/'history.json').read_text())['status'] in ('COMPLETE','REJECT')
 rows=analyse(path,more);V+=rows
 at2=rows[5];f=rows[-1];last=f['cycle']
 obs={k:f[k]-at2[k] for k in ['front','D','Gamma','history','Qterm','free','collar']}
 summ.append(dict(case=path.name,last=last,stage=f['stage'],offset=rows[0]['front'],D2=at2['total']-rows[3]['total'],Dlast=f['total']-rows[-3]['total'],**obs))
 print(path.name,last,f['stage'],*(round(x,7) for x in list(summ[-1].values())[3:]))
save(out,'extrema.csv',V);save(out,'changes.csv',summ)
print('closure',max(abs(v['error']) for v in V))
