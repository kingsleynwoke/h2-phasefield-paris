"""Reproduce the V1 single-step diagnostic on an unmodified V1 checkpoint."""
from experiment import record
from solve import *
from assembly import Mechanics
import json

if __name__=="__main__":
    if not __debug__: raise RuntimeError("Enable assertions")
    root=Path(sys.argv[1])
    with np.load(root/"mesh.npz") as mesh_data:
        m=Model(mesh_data["x"],mesh_data["t"])
    m.fe=Mechanics(m)
    row=json.loads((root/"trials.jsonl").read_text().splitlines()[-1])
    assert not row["accepted"] and row["cycle"]==1 and row["interval"]==12
    snap=np.load(root/"last_accepted.npz")
    assert row["left"]==json.loads(str(snap["meta"]))["right"]
    F=P*(.75-.25*np.cos(2*np.pi*row["right"]))
    old=[[snap[key+suffix] for key in ("u","d","h")] for suffix in ("","p")]
    solved=[]
    infos=[]
    for state,scale in zip(old,(1.,k)):
        sol,info=step(m,state,scale,F,True)
        record(m,sol,state,info,F,scale)
        solved.append(sol)
        infos.append(info)
    fields=compare(m,*solved,*old)
    fields["reaction"]=abs(infos[0]["reaction"]-k*infos[1]["reaction"])/P
    assert max(fields.values())<1.e-5
    print(json.dumps(dict(cases=infos,transformed=fields),allow_nan=False))
