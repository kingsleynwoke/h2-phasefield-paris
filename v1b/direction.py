from pathlib import Path
import numpy as np,sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v1a'))
from solve import Model,mechanical,ell
from assembly import Mechanics
def run(root):
    mesh=np.load(root/'run/mesh.npz')
    m=Model(mesh['x'],mesh['t'])
    m.fe=Mechanics(m)
    z=np.load(root/'run/last_accepted.npz')
    F=json.loads((root/'probe/inverse/decision.json').read_text())['target']
    fields=[np.load(root/f'probe/inverse/case_{i}.npz') for i in range(2)]
    v=fields[1]['d']-fields[0]['d']
    v/=abs(v).max()
    gauss=np.exp(-np.sum((m.x-m.x[v.argmax()])**2,axis=1)/ell**2)
    out=[]
    for i,c in enumerate(fields):
        u,d=c['u'],c['d']
        def evaluate(x):
            _,h,info=mechanical(m,1.,z['h'],F,True,u,x)
            assert info['mechanical']<1e-10 and info['local']<1e-9
            return h,info
        h,base=evaluate(d)
        K,b=m.damage(h,1.)
        R=K@d-b
        pr=np.clip(d-R/K.diagonal(),z['d'],1.)
        pr[m.collar]=0.
        assert abs(pr-d).max()<1e-9
        for label,vec in [('signed',v),('forward',v.clip(0)),('gaussian',gauss)]:
            data=[]
            for e in [1.e-4,5.e-5,2.5e-5]:
                x=np.clip(d+e*vec,z['d'],1.)
                x[m.collar]=0.
                q=x-d
                norm=q@(K@q)
                assert norm>0
                t,log=evaluate(x)
                rec=dict(epsilon=e,denom=norm,mechanical=log['mechanical'],negative_nodes=int((q<0).sum()),
                    projected_base=abs(pr-d).max(),base_work=q@R,constrained=int((x==z['d']).sum()))
                for kind,idx in [('updated',[]),('fixed_Q',[8]),('fixed_H',[6]),('both',[6,8])]:
                    hh=t.copy()
                    hh[:,:,idx]=h[:,:,idx]
                    L,g=m.damage(hh,1.)
                    rec[kind]=float(q@(L@x-g-R)/norm)
                assert abs(rec['both']-1)<1e-6
                data.append(rec)
            vals=np.array([r['updated'] for r in data])
            resolved=min(abs(vals))>1.e-5 and min(vals)*max(vals)>0 and abs(vals[1]-vals[2])<=.05*abs(vals[2])
            out.append(dict(root=i,direction=label,resolved=bool(resolved),data=data))
            print(i,label,vals, bool(resolved),flush=True)
    return out
if __name__=='__main__':
    Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
