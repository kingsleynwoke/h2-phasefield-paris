"""V1 companion check. Use a fresh output directory for each attempt."""
import argparse, datetime, json, traceback, time, platform
from solve import *
from check import check
from run import write
import scipy

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

class Stop(Exception):
    pass

def record(m,state,old,info,force,scale):
    u,d,h=state
    tip,gamma=m.lengths(d)
    oldtip=m.lengths(old[1])[0]
    near=m.collar[m.t].any(axis=1)
    info.update(p_collar=float(h[near,:,4].max()),p_away=float(h[~near,:,4].max()),
         A_away=float(h[~near,:,8].max()),tip=tip,a_gamma=gamma,tip_advance=tip-oldtip,
         d_max=float(d.max()),damage_step=float((d-old[1]).max()),
         p_max=float(h[:,:,4].max()),A_max=float(h[:,:,8].max()),
         W_max=float(h[:,:,5].max()),active_lower=int(np.count_nonzero(d==old[1])),
         upper=int(np.count_nonzero(d==1.)),target=force/scale,
         force_error=abs(info['reaction']*scale-force)/P)
    if np.min(d-old[1])<-1e-10 or d.min()<0 or d.max()>1 or np.any(d[m.collar]!=0):
        raise Retry('irreversibility or damage constraints')
    if min((h[:,:,j]-old[2][:,:,j]).min() for j in (4,5,6,8)) < -1e-10:
        raise Retry('decreasing history')
    if info['damage_step']>.05 or tip-oldtip>ell/4:
        raise Retry('damage or crack step too large')

def snap(out,key,s,meta):
    path=out/(key+'.npz')
    tmp=out/(key+'.part')
    with tmp.open('wb') as f:
        np.savez_compressed(f,u=s[0][0],d=s[0][1],h=s[0][2],up=s[1][0],dp=s[1][1],
                            hp=s[1][2],meta=json.dumps(meta),names=names)
    tmp.replace(path)

def program(out,smoke=False):
    if not __debug__: raise RuntimeError("Enable assertions")
    out.mkdir(exist_ok=True,parents=True)
    file=out/'v1.json'
    if file.exists() or (out/'trials.jsonl').exists(): raise FileExistsError('Use a new folder')
    rep=dict(stage="V1A",algorithm="Anderson-5",state="RUNNING",start=now(),accepted=0,rejected=0,cycles=0,
             python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__,
             uniform_c=1.,theta=theta,q=q,k=k,by=by,transport=False,smoke=smoke,
             max_errors={},max_difference=None,max_R_error=0.,limit=1.e-5)
    write(file,rep)
    s=last=None
    def emit(row,new):
        # A converged endpoint plus its accepted predecessor reconstructs all local
        # histories. Preserve the independent displacement and damage fields.
        if new:
            name='fields_%05d.npz'%(rep['accepted']+rep['rejected'])
            payload={key+str(j):v[r] for j,v in enumerate(new) for r,key in enumerate(('u','d'))}
            np.savez(out/name,**payload)
            row['fields']=name
        with (out/'trials.jsonl').open('a') as jf:
            jf.write(json.dumps(row,allow_nan=False)+'\n')
        write(file,rep)
    try:
        rep['kernel']=check()
        m=Model(*mesh())
        np.savez(out/'mesh.npz',x=m.x,t=m.t,peak_force=m.force,damage_collar=m.collar,
                 displacement_free=m.free,quadrature=N)
        rep.update(nodes=m.n,triangles=len(m.t))
        if not smoke:
            import dolfinx
            rep['dolfinx']=dolfinx.__version__
            rep['elastic_crosscheck']=m.elastic_check()
            from assembly import Mechanics
            m.fe=Mechanics(m)
            rep['nonuniform_crosscheck']=m.fe.check(m)
            print("DOLFINx nonuniform checks",rep['nonuniform_crosscheck'],flush=True)
        print('Mesh',m.n,len(m.t),'elastic check',rep.get('elastic_crosscheck','local smoke only'),flush=True)
        s=[zero(m),zero(m)]
        phases=np.r_[.5*(1.-(1.-np.arange(25)/24)**1.45),np.linspace(.5,1.,9)[1:]]
        assert len(phases)==33 and np.all(np.diff(phases)>0)
        ratio_peak=None
        last=None
        def interval(left,right,cycle,stage,depth=0):
            nonlocal s,last
            fatigue_on=cycle>0
            f=float(P*(.75-.25*np.cos(2*np.pi*right)) if fatigue_on else P*.5*right)
            row=dict(cycle=cycle,interval=stage,left=left,right=right,halvings=depth,
                 t=cycle-1+right if fatigue_on else 0.,dt=right-left if fatigue_on else 0.,
                 trials=[],iterations=[],transport=False)
            new=[]
            try:
                for old,scale in zip(s,(1.,k)):
                    row['iterations'].append([])
                    trial,info=step(m,old,scale,f,fatigue_on,trace=row['iterations'][-1])
                    new.append(trial)
                    row['trials'].append(info)
                    record(m,trial,old,info,f,scale)
            except Retry as e:
                rep['rejected']+=1
                row.update(accepted=False,reason=str(e))
                emit(row,new)
                print('Cutback',cycle,stage,depth,str(e),flush=True)
                if depth>=10:
                    if len(new)==2: snap(out,'rejected',new,row)
                    raise Stop('Ten halvings exhausted at cycle %d interval %d: %s'%(cycle,stage,e))
                mid=(left+right)*.5
                interval(left,mid,cycle,stage,depth+1)
                interval(mid,right,cycle,stage,depth+1)
                return
            diff=compare(m,new[0],new[1],s[0],s[1])
            diff['reaction']=float(abs(row['trials'][0]['reaction']-k*row['trials'][1]['reaction'])/P)
            for key,val in diff.items():
                rep['max_errors'][key]=max(val,rep['max_errors'].get(key,0.))
            if not np.isfinite(list(diff.values())).all(): raise ArithmeticError('Nonfinite comparison')
            high=max(diff.values())
            rep['max_difference']=max(high,rep['max_difference'] or 0.)
            if not np.isfinite(high) or high>=1.e-5:
                rep['rejected']+=1
                row.update(accepted=False,errors=diff,reason='companion mismatch')
                emit(row,new)
                snap(out,'mismatch',new,row)
                raise Stop('Transformed field mismatch in '+max(diff,key=diff.get))
            s=new
            rep['accepted']+=1
            row.update(accepted=True,errors=diff)
            last={key:value for key,value in row.items() if key!='iterations'}
            rep['time_s']=row['t']
            emit(row,new)
        for i in range(1,9):
            interval((i-1)/8,i/8,0,i)
            print('Preload',i,'of 8, max error',rep['max_difference'],flush=True)
        snap(out,'preload',s,last)
        assert all(np.max(v[2][:,:,8])==0 for v in s)
        start_force=np.array([v['reaction'] for v in last['trials']])
        for cycle in range(1,11):
            for i in range(1,33):
                interval(float(phases[i-1]),float(phases[i]),cycle,i)
                if i%4==0 or i==1:
                    print('Cycle',cycle,'phase',i,'of 32, maximum discrepancy',rep['max_difference'],
                          'peak damage',last['trials'][0]['d_max'],flush=True)
                if smoke and i==2:
                    rep.update(state='SMOKE_ONLY',reason='Local test stops after two loading increments')
                    return
                if i==24:
                    ratio_peak=np.array([v['reaction'] for v in last['trials']])
                    snap(out,'peak_%02d'%cycle,s,last)
                if i==32:
                    valley=np.array([v['reaction'] for v in last['trials']])
                    ratios=np.r_[start_force/ratio_peak,valley/ratio_peak]
                    rep['max_R_error']=max(rep['max_R_error'],float(abs(ratios-.5).max()))
                    if rep['max_R_error']>.002: raise Stop('Load ratio outside audit tolerance')
                    start_force=valley
                    rep['cycles']=cycle
                    snap(out,'valley_%02d'%cycle,s,last)
                    write(file,rep)
        assert rep['cycles']==10 and rep['time_s']==10. and rep['accepted']>=328
        active=all(v[2][:,:,4].max()>0 and v[2][:,:,8].max()>0 for v in s)
        rep.update(state='PASS' if active else 'INCONCLUSIVE',active=bool(active))
    except Stop as e:
        rep.update(state='REVIEW',reason=str(e))
    except BaseException:
        rep.update(state='ERROR',traceback=traceback.format_exc())
        raise
    finally:
        rep['ended']=now()
        write(file,rep)
        if s is not None and last is not None and rep['state']!='PASS':
            snap(out,'last_accepted',s,last)
        print('V1A',rep['state'],rep.get('reason',''),'maximum discrepancy',rep['max_difference'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--smoke',action='store_true',help='local shortened test, cannot return PASS')
    args=p.parse_args()
    program(args.out,args.smoke)
