"""One reproducible set of diagnostics. A controlled stop is a scientific result, not a pass."""
from sweep import *
from roots import audit
import argparse

def verify(folder,result):
    z=np.load(folder/'mesh.npz')
    m=Model(z['x'],z['t'])
    idx=node(m)
    state=zero(m)
    prior=None
    worst={key:0. for key in ['local','mechanical','damage','force_error']}
    count=0
    before=0.
    for entry in result['records']:
        f=folder/('r%05d'%entry['index'])
        r=json.loads(f.with_suffix('.json').read_text())
        assert r['ok'] and r['key']['index']==entry['index'] and r['load']==entry['load']
        assert 1<=len(r['trace'])<=80
        last=r['trace'][-1]
        assert last['change']<1e-8 and last['projected']<1e-9 and last['local']<1e-9 and last['mechanical']<1e-10
        sol=reconstruct(m,state,f.with_suffix('.npz'),entry['kind']!='preload')
        if entry['kind']=='preload':
            assert np.max(sol[2][:,:,8])==0 and abs(entry['load']-.5*P*r['key']['right'])<1e-10
        if entry['kind']=='arc':
            assert abs(sol[1][idx]-r['key']['right'])<1e-8
        if entry['kind']=='rise':
            assert abs(entry['load']-load(r['key']['right']))<1e-10
        checked=audit(m,state,sol,entry['load'],entry['kind']!='preload')
        assert checked['ok'] and entry['A']==sol[2][:,:,8].max() and entry['d']==sol[1][idx]
        for k in worst:worst[k]=max(worst[k],float(checked[k]))
        state=sol
        count+=1
        if 'test' in result and entry['index']==result['test']['predecessor']['index']:prior=sol
    if 'test' in result and result['test']['pair']:
        for j in (0,1):
            sol=reconstruct(m,prior,folder/f'root_{j}.npz',True)
            assert audit(m,prior,sol,result['test']['target'])['ok']
    return dict(replayed=count,maxima=worst)

def reduce_results(items):
    def group(levels):
        if not all(name in items and 'peak' in items[name] for name in levels):
            return dict(state='INCOMPLETE')
        peaks=[items[n]['peak'] for n in levels]
        metrics={}
        for key in ['load','d','A']:
            v=np.array([p[key] for p in peaks])
            diff=abs(np.diff(v))
            if key=='load':diff/=v[1:]
            metrics[key]=diff.tolist()
        good=all(metrics[k][1]<limit and (metrics[k][1]<metrics[k][0] or metrics[k][0]<limit)
                 for k,limit in [('load',.01),('d',.02)])
        return dict(state='WITHIN' if good else 'OUTSIDE',order=levels,differences=metrics)
    m=group(['h2_t24','h4_t24','h6_t24'])
    t=group(['h4_t12','h4_t24','h4_t48'])
    pair=bool(len(items)==5 and all(v['state']=='PAIR' for v in items.values()))
    status='PERSISTENCE_SCREEN_MET' if pair and m['state']==t['state']=='WITHIN' else 'REVIEW'
    return dict(state=status if len(items)==5 else 'INCOMPLETE',all_pairs=pair,mesh=m,early_phase=t,cases=items,
                V2=False,scope='First rise only. No physical stability or life inference.')

def execute(root,cases=CASES):
    results={}
    for div,phases in cases:
        name=f'h{div}_t{phases}'
        print('Checking',name,flush=True)
        s=run(root,div,phases)
        if s['state'] not in ['PAIR','REVIEW']:raise RuntimeError('No terminal case state')
        audit_log=verify(root/name,s)
        write(root/name/'replay.json',audit_log)
        results[name]={k:v for k,v in s.items() if k not in ('records','kernel','assembly')}
        results[name]['audit']=audit_log
        write(root/'summary.json',reduce_results(results))
        print('FINISHED',name,s['state'],s.get('peak'),s.get('reason') or s.get('test',{}).get('reason'),flush=True)
    return reduce_results(results)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--coarse-only',action='store_true')
    a=p.parse_args()
    print('V1B',execute(a.out,CASES[:1] if a.coarse_only else CASES)['state'],flush=True)
