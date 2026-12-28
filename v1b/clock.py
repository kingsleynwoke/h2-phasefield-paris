from path import *
from solve import zero,step
def main(root,out):
    out.mkdir(exist_ok=False,parents=True)
    mesh=np.load(root/'run/mesh.npz')
    m=Model(mesh['x'],mesh['t'])
    m.fe=Mechanics(m)
    valid=[r for r in map(json.loads,(root/'run/trials.jsonl').read_text().splitlines()) if r['accepted']]
    initial=zero(m)
    for r in valid[:-1]:
        f=np.load(root/'run'/r['fields'])
        u,d=f['u0'],f['d0']
        h,_,_=material(m.strain(u),d[m.t]@N.T,initial[2],1.,r['cycle']>0)
        initial=(u,d,h)
    ref=np.load(root/'run/last_accepted.npz')
    left,right=valid[-1]['left'],valid[-1]['right']
    info=dict(left=left,right=right,series=[])
    def distance(x,y):
        return dict(d=float(abs(x[1]-y[1]).max()),A=float(abs(x[2][:,:,8]-y[2][:,:,8]).max()),
                    u=float(abs(x[0]-y[0]).max()/(W*es)))
    prev=None
    for n in (1,2,4):
        state=initial
        test=dict(n=n,steps=[],passed=False)
        info['series'].append(test)
        try:
            for j in range(1,n+1):
                t=left+(right-left)*j/n
                F=P*(.75-.25*np.cos(2*np.pi*t))
                r=dict(time=t,force=F,trace=[])
                test['steps'].append(r)
                new,log=step(m,state,1.,F,True,trace=r['trace'])
                record(m,new,state,log,F,1.)
                state=new
                r['info']=log
                np.savez(out/f'level{n}_{j}.npz',u=state[0],d=state[1])
            test.update(passed=True,versus_saved=distance(state,(ref['u'],ref['d'],ref['h'])))
            if prev is not None:test['versus_previous']=distance(state,prev)
            if n==1:assert max(test['versus_saved'].values())<1.e-8
            prev=state
        except Retry as exc:
            test['reason']=str(exc)
            prev=None
        print(n,test['passed'],test.get('versus_saved'),test.get('reason'),flush=True)
        write(out/'results.json',info)
    info['local_agreement']=all(t['passed'] for t in info['series']) and all(
       all(t['versus_previous'][key]<limit for t in info['series'][1:])
       for key,limit in [('u',.001),('d',.001),('A',.1)])
    write(out/'results.json',info)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
