"""Fresh first rises, followed by irreversible diagnostic continuation and fixed-history tests."""
from mesh_c import make_mesh
from path import *
from solve import step,zero
from check import check
import dolfinx,scipy,traceback,hashlib
CASES=[(2,24),(4,24),(6,24),(4,12),(4,48)]
class Unresolved(Exception):pass

def load(t):
    return float(P*(.75-.25*np.cos(2*np.pi*t)))

def snapshot(dest,sol):
    tmp=dest.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez(f,u=sol[0],d=sol[1])
    tmp.replace(dest)

def reconstruct(m,state,path,fat):
    with np.load(path) as a:u,d=a['u'],a['d']
    h,_,_=material(m.strain(u),d[m.t]@N.T,state[2],1.,fat)
    return u,d,h

def run(root,div,side,stop_after=None):
    phases=24
    assert (div,phases) in CASES
    name=f'h{div}_{side}'
    folder=root/name
    folder.mkdir(parents=True,exist_ok=True)
    file=folder/'result.json'
    if file.exists() and json.loads(file.read_text())['state']!='RUNNING':
        return json.loads(file.read_text())
    summary=dict(case=name,div=div,phases=phases,state='RUNNING',dolfinx=dolfinx.__version__,
                 numpy=np.__version__,scipy=scipy.__version__)
    write(file,summary)
    assert __debug__ and dolfinx.__version__.startswith('0.10.')
    kernel=check()
    x,tri,stats=make_mesh(div,side)
    summary.update(orientation=side,grid=stats)
    m=Model(x,tri)
    idx=node(m)
    ec=m.elastic_check()
    m.fe=Mechanics(m)
    summary.update(kernel=kernel,mesh=[m.n,len(m.t)],elastic=ec,assembly=m.fe.check(m))
    write(file,summary)
    mesh=folder/'mesh.npz'
    if mesh.exists():
        z=np.load(mesh)
        assert np.array_equal(m.x,z['x']) and np.array_equal(m.t,z['t'])
    else:
        with (folder/'mesh.tmp').open('wb') as f:np.savez(f,x=m.x,t=m.t,force=m.force,idx=idx)
        (folder/'mesh.tmp').replace(mesh)
    state=zero(m)
    records=[]
    path=[]
    rising=True
    count=0
    F0=0.
    def trial(kind,left,right,depth=0):
        nonlocal state,F0,count,rising
        count+=1
        stem=folder/f'r{count:05}'
        fields=stem.with_suffix('.npz')
        log=stem.with_suffix('.json')
        key=dict(kind=kind,left=float(left),right=float(right),depth=depth,index=count)
        if log.exists():
            r=json.loads(log.read_text())
            assert r['key']==key
            if r['ok']:
                sol=reconstruct(m,state,fields,kind!='preload')
                assert sol[1][idx]==r['d'] and sol[2][:,:,8].max()==r['A']
        else:
            r=dict(key=key,ok=False,trace=[])
            try:
                if kind=='arc':
                    res,sol=advance(m,state,idx,F0,right-left)
                    r['trace']=res['trace']
                    if not res['converged']: raise Retry(res['reason'])
                    F,info=res['load'],res['info']
                else:
                    F=right*P*.5 if kind=='preload' else load(right)
                    sol,info=step(m,state,1.,F,kind!='preload',trace=r['trace'])
                    record(m,sol,state,info,F,1.)
                r.update(ok=True,load=F,d=sol[1][idx],A=sol[2][:,:,8].max(),info=info)
                snapshot(fields,sol)
            except Retry as e:r['reason']=str(e)
            write(log,r)
            print(name,count,kind,depth,r.get('reason','accepted'),round(r.get('load',0),7),round(r.get('d',0),6),flush=True)
        if not r['ok']:
            if depth==10:raise Unresolved('Ten halvings exhausted, '+r['reason'])
            mid=.5*(left+right)
            trial(kind,left,mid,depth+1)
            trial(kind,mid,right,depth+1)
            return
        state=sol
        F0=r['load']
        if kind=='arc':
            if not .5*P<F0<P: raise Unresolved('Force outside the requested range')
            if F0<=records[-1]['load']:rising=False
        entry=dict(index=count,kind=kind,load=F0,d=r['d'],A=r['A'],d_max=r['info']['d_max'],
                   time=None if kind=='preload' or not rising else at_load(F0))
        records.append(entry)
        if kind=='arc':
            path.append(entry)
            if len(path)>100:raise Unresolved('Path search exhausted')
            if F0<=records[-2]['load']:
                if len(path)<3:raise Unresolved('Reversal without two preceding increases')
                if len(path)>=4 and records[-2]['load']<=records[-3]['load']:
                    v=np.diff([p['load'] for p in records[-5:]])
                    if min(v[:2])>1.e-4 and max(v[2:])< -1.e-4:raise Found()
                    raise Unresolved('Reversal inside load tolerance')
            elif not rising:raise Unresolved('Single decrease only')
            if r['d']>=.60 or len(path)>=100:raise Unresolved('No resolved turn within search')
        if stop_after and len(records)==stop_after:raise Paused()
    class Paused(Exception):pass
    class Found(Exception):pass
    try:
        try:
            for j in range(1,9):trial('preload',(j-1)/8,j/8)
            assert state[2][:,:,8].max()==0.
            end=at_load(620.)
            times=.5*(1.-(1.-np.arange(phases+1)/phases)**1.45)
            times=np.r_[times[times<end],end]
            for a,b in zip(times,times[1:]):trial('rise',a,b)
            while True:
                x=float(state[1][idx])
                trial('arc',x,x+(.02 if x<.32 else .005))
        except Found:
            peak=records[-3]
            summary.update(peak=peak)
            write(file,summary)
            from roots import qualify
            prior=zero(m)
            for item in records[:-4]:
                prior=reconstruct(m,prior,folder/('r%05d.npz'%item['index']),item['kind']!='preload')
            summary['test']=qualify(m,idx,prior,records[-5:],folder)
            summary.update(state='PAIR' if summary['test']['pair'] else 'REVIEW')
        except Paused:
            return dict(state="PAUSED",count=len(records))
    except Unresolved as exc:summary.update(state='REVIEW',reason=str(exc))
    summary.update(records=records,accepted=len(records),rejected=count-len(records))
    write(file,summary)
    return summary
