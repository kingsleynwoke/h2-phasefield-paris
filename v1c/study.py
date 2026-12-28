"""Run V1C, or audit a partial checkpoint without advancing any simulation."""
from run_c import *
from batch import verify
from mesh_c import boundary
import argparse
LEVELS=(2,4,6)
SIDES=('up','down')
PLAN=[(d,s) for d in LEVELS for s in SIDES]

def mesh_check(div):
    x,t,i=make_mesh(div,'up')
    y,u,j=make_mesh(div,'down')
    assert i['squares']==j['squares']==i['flips']+j['flips']
    assert np.array_equal(x,y) and np.array_equal(boundary(t),boundary(u))

def extract(folder,s):
    z=np.load(folder/'mesh.npz')
    ix=int(z['idx'])
    x=z['x']
    assert np.linalg.norm(x[ix]-[6.375,0])<1e-10
    line=np.flatnonzero((x[:,1]==0)&(x[:,0]>=6.35-1e-10)&(x[:,0]<=6.4+1e-10))
    line=line[np.argsort(x[line,0])]
    a=x[line,0]
    assert abs(a[0]-6.35)<1e-10 and abs(a[-1]-6.4)<1e-10
    observations={}
    for e in s['records']:
        if e['kind']=='preload' and abs(e['load']-P/2)<1e-8:key='preload'
        elif e['kind']=='rise' and abs(e['load']-620.)<1e-8:key='switch'
        elif s.get('peak',{}).get('index')==e['index']:key='turn'
        else:continue
        d=np.load(folder/('r%05d.npz'%e['index']))['d']
        assert e['d']==d[ix] and e['d_max']==d.max()
        avg=float(np.diff(a)@((d[line][1:]+d[line][:-1])*.5)/ell)
        observations[key]=dict(**e,location=x[d.argmax()].tolist(),mean=avg)
    return observations

def review(folder):
    s=json.loads((folder/'result.json').read_text())
    z=np.load(folder/'mesh.npz')
    x,t,meta=make_mesh(s['div'],s['orientation'])
    assert np.array_equal(x,z['x']) and np.array_equal(t,z['t']) and s['grid']==meta
    if s['state']=='RUNNING':
        rows=[]
        trials=sorted(folder.glob('r[0-9][0-9][0-9][0-9][0-9].json'))
        for i,p in enumerate(trials,1):
            e=json.loads(p.read_text())
            assert e['key']['index']==i
            if e['ok']:
                rows.append(dict(index=i,kind=e['key']['kind'],load=e['load'],d=e['d'],d_max=e['info']['d_max'],A=e['A']))
        s.update(records=rows,accepted=len(rows),rejected=len(trials)-len(rows),state='INCOMPLETE')
    audit=verify(folder,s)
    assert audit['replayed']==s['accepted']
    if s['state']=='PAIR':
        assert s['test']['pair'] and s['test']['separation']>1e-4
        assert all(b['accepted'] and b['check']['ok'] and abs(b['load_error'])<1e-8 for b in s['test']['branches'])
    obs=extract(folder,s)
    return dict(**{k:v for k,v in s.items() if k not in ('records','kernel','assembly')},audit=audit,observations=obs)

def compare(a,b,orientation=False):
    diffs={}
    for stage in ('preload','switch','turn'):
        if stage not in a or stage not in b:continue
        u,v=a[stage],b[stage]
        diffs[stage]={key:abs(u[key]-v[key]) for key in ('d','d_max','A','mean')}
        if stage=='turn':
            den=min(u['load'],v['load']) if orientation else v['load']
            diffs[stage]['relative_load']=abs(u['load']-v['load'])/den
    return diffs

def decision(cases):
    def get(d,s):return cases.get(f'h{d}_{s}',{}).get('observations',{})
    thresholds=[('turn','relative_load',.01),('turn','d',.02),('switch','d',.02)]
    grids={}
    for s in SIDES:
        diffs=[compare(get(i,s),get(j,s)) for i,j in [(2,4),(4,6)]]
        flags={}
        for stage,metric,lim in thresholds:
            x,y=[d.get(stage,{}).get(metric) for d in diffs]
            flags[stage+'_'+metric]=None if x is None or y is None else y<lim and (y<x or x<lim)
        grids[s]=dict(differences=diffs,checks=flags)
    orient={}
    for d in LEVELS:
        diffs=compare(get(d,'up'),get(d,'down'),True)
        flags={}
        for stage,metric,lim in thresholds:
            x=diffs.get(stage,{}).get(metric)
            flags[stage+'_'+metric]=None if x is None else x<lim
        orient[str(d)]=dict(differences=diffs,checks=flags)
    finished=len(cases)==6 and all(item['state'] in ('PAIR','REVIEW') for item in cases.values())
    ok=finished and all(i['state']=='PAIR' for i in cases.values()) and all(
        all(g['checks'].values()) for g in [*grids.values(),orient['4'],orient['6']])
    return dict(state=('SCREEN_MET' if ok else 'REVIEW') if finished else 'INCOMPLETE',
                mesh=grids,orientation=orient,cases=cases,V2=False)

def execute(root,audit_only=False):
    assert __debug__ and dolfinx.__version__=='0.10.0'
    root.mkdir(exist_ok=True,parents=True)
    items={}
    for d in LEVELS:mesh_check(d)
    for d,s in PLAN:
        name=f'h{d}_{s}'
        print('Checking',name,flush=True)
        if not audit_only:run(root,d,s)
        if not (root/name/'result.json').exists():continue
        result=review(root/name)
        items[name]=result
        print(name,result['state'],result['accepted'],result.get('peak'),flush=True)
        write(root/('checkpoint.json' if audit_only else 'summary.json'),decision(items))
    return decision(items)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--audit-only',action='store_true')
    opt=parser.parse_args()
    print('V1C',execute(opt.root,opt.audit_only)['state'])
