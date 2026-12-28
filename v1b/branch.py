from path import *
def local(root,dest):
    dest.mkdir(exist_ok=False,parents=True)
    mesh=np.load(root/'run/mesh.npz')
    m=Model(mesh['x'],mesh['t'])
    m.fe=Mechanics(m)
    z=np.load(root/'run/last_accepted.npz')
    idx=node(m)
    for count in (4,8):
        state=tuple(z[key] for key in ('u','d','h'))
        F0=json.loads(str(z['meta']))['trials'][0]['target']
        records=[]
        results=dict(count=count,F0=F0,d0=state[1][idx],records=records,state='RUNNING')
        rising=True
        for j in range(count):
            info,next_state=advance(m,state,idx,F0,.02/count)
            records.append(info)
            if not info['converged']:
                results.update(state='REVIEW')
                break
            rising=rising and info['increment']>0.
            info['rising_time']=at_load(info['load']) if rising else None
            state=next_state
            F0=info['load']
            np.savez(dest/f'branch_{count}_{j}.npz',u=state[0],d=state[1])
            write(dest/f'branch_{count}.json',results)
            print(count,j+1,info['target'],F0,info['increment'],flush=True)
        else:
            diffs=np.array([r['increment'] for r in records])
            turn=any(min(diffs[i-2:i])>1.e-4 and max(diffs[i:i+2])< -1.e-4 for i in range(2,len(diffs)-1))
            results.update(state='COMPLETE',turn=turn)
        write(dest/f'branch_{count}.json',results)
if __name__=='__main__':local(Path(sys.argv[1]),Path(sys.argv[2]))
