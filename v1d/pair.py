"""Restartable independent specimen pair, prescribed uniform hydrogen, U1 hypothesis."""
import sys,json,argparse,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v1c'))
from unload import unloading,unit,model,solve,law
from model import E,Y,T,k,q,ws,mesh,N,P,Model
from experiment import record
from check import check
from assembly import Mechanics
from path import write,Retry
from solve import zero,step,compare
import dolfinx

class Stop(Exception):pass
class Pause(Exception):pass
scales=(1.,k)

def b(h,scale):
    return np.maximum(h[:,:,13]-(Y/scale)**2/(2*E*.79),0.)

def differences(m,old,new,info):
    diff=compare(m,*new,*old)
    diff.update(b=float(abs(b(new[0][2],1.)-q*b(new[1][2],k)).max()/ws),
                reaction=float(abs(info[0]['reaction']-k*info[1]['reaction'])/P))
    return diff

def replay_one(m,old,u,d,F,scale,down,info):
    assert np.all(u[~m.free]==0) and info['mechanical']<1e-10 and info['damage']<1e-9 and info['change']<1e-8
    h,_,err=model.material(m.strain(u),d[m.t]@N.T,old[2],scale,False)
    assert err<1e-9
    if down:h[:,:,8]+=np.maximum(b(old[2],scale)-b(h,scale),0.)/(T*(q if scale==1. else 1.))
    S=h[:,:,[9,10,12]]
    def assemble(B,S):
        a=np.einsum('eji,eqj->ei',B,S)*m.area[:,None]/3.
        return np.bincount(m.deg.ravel(),a.ravel(),minlength=len(u))
    f=assemble(m.B,S)
    y=m.force*F/(P*scale)
    denom=np.maximum(assemble(abs(m.B),abs(S))+abs(y),1.e-12)
    residual=float((abs(f-y)/denom)[m.free].max())
    K,g=m.damage(h,scale)
    test=np.clip(d-(K@d-g)/K.diagonal(),old[1],1.)
    test[m.collar]=0.
    proj=float(abs(test-d).max())
    R=float(-f[2*m.line+1].sum())
    assert residual<1e-7 and proj<1e-7 and abs(R-info['reaction'])*scale/P<1e-10
    audit=dict(reaction=R,mechanical=residual,damage=proj,local=err)
    record(m,(u,d,h),old,audit,F,scale)
    assert audit['force_error']<.002
    # Retain exactly the original order of arithmetic for future constitutive solves.
    h2,_,_=law(m.strain(u),d[m.t]@N.T,old[2],scale,down)
    delta=float(abs(h[:,:,8]-h2[:,:,8]).max())
    assert delta<1e-10 and abs(h2[:,:,8].max()-info['A_max'])<1e-10
    return (u,d,h2),dict(mechanical=residual,projected=proj,increment=delta)

def program(out,pause=None):
    assert __debug__ and dolfinx.__version__=='0.10.0'
    out.mkdir(exist_ok=True,parents=True)
    rep=dict(stage='V1D',state='RUNNING',accepted=0,rejected=0,cycles=0,time_s=0.,
             replayed=0,max_error=0.,max_R_error=0.,worst={},fields={},V2=False,unit=unit(),kernel=check())
    m=Model(*mesh())
    m.fe=Mechanics(m)
    rep.update(elastic=m.elastic_check(),assembly=m.fe.check(m))
    if (out/'mesh.npz').exists():
        with np.load(out/'mesh.npz') as z:assert np.array_equal(m.x,z['x']) and np.array_equal(m.t,z['t'])
    else:
        with (out/'mesh.part').open('wb') as f:np.savez(f,x=m.x,t=m.t,force=m.force)
        (out/'mesh.part').replace(out/'mesh.npz')
    meta=out/'v1d.json'
    state=[zero(m),zero(m)]
    count=0
    write(meta,rep)
    def interval(cycle,phase,a,r,depth=0):
        nonlocal state,count
        count+=1
        F=float(P*(.75-.25*np.cos(2*np.pi*r)) if cycle else P*.5*r)
        down=bool(cycle and phase>24)
        key=dict(cycle=cycle,phase=phase,left=a,right=r,depth=depth,force=F,down=down)
        log=out/('t%05d.json'%count)
        data=log.with_suffix('.npz')
        raw=None
        if log.exists():
            row=json.loads(log.read_text())
            assert row['key']==key
        else:
            row=dict(key=key,traces=[],info=[],status='ACCEPTED')
            raw=[]
            try:
                for old,scale in zip(state,scales):
                    row['traces'].append([])
                    sol,info=step(m,old,scale,F,down,trace=row['traces'][-1])
                    raw.append(sol)
                    record(m,sol,old,info,F,scale)
                    if info['force_error']>=.002:raise Retry('reaction')
                    row['info'].append(info)
            except Retry as e:row.update(status='CUTBACK',reason=str(e))
            if row['status']=='ACCEPTED':
                dif=differences(m,state,raw,row['info'])
                assert all(np.isfinite(list(dif.values())))
                row.update(errors=dif)
                if max(dif.values())>=1.e-5:row.update(status='MISMATCH',reason=max(dif,key=dif.get))
            if raw:
                with data.with_suffix('.part').open('wb') as f:
                    np.savez(f,**{name+str(j):sol[i] for j,sol in enumerate(raw) for i,name in enumerate(('u','d'))})
                data.with_suffix('.part').replace(data)
                row['sha256']=hashlib.sha256(data.read_bytes()).hexdigest()
            write(log,row)
        if row['status']!='ACCEPTED':
            rep['rejected']+=1
            rep['last_rejection']=dict(**key,reason=row['reason'])
            write(meta,rep)
            print(row['status'],key,row['reason'],flush=True)
            if row['status']=='MISMATCH':raise Stop('Companion mismatch in '+row['reason'])
            if depth==10:raise Stop('Ten halvings exhausted at '+log.name)
            mid=(a+r)*.5
            interval(cycle,phase,a,mid,depth+1)
            interval(cycle,phase,mid,r,depth+1)
            return
        assert hashlib.sha256(data.read_bytes()).hexdigest()==row['sha256']
        new=[]
        with np.load(data) as z:
            for j,scale in enumerate(scales):
                assert 1<=len(row['traces'][j])==row['info'][j]['outer']<=80
                sol,checks=replay_one(m,state[j],z['u'+str(j)],z['d'+str(j)],F,scale,down,row['info'][j])
                if raw is not None:assert np.array_equal(raw[j][2],sol[2])
                if not cycle or (cycle==1 and not down):assert sol[2][:,:,8].max()==0.
                for field,value in checks.items():rep['worst'][field]=max(rep['worst'].get(field,0.),value)
                new.append(sol)
        errors=differences(m,state,new,row['info'])
        for field,value in errors.items():
            assert abs(value-row['errors'][field])<1e-10 and value<1e-5
            rep['fields'][field]=max(rep['fields'].get(field,0.),value)
        state=new
        rep.update(accepted=rep['accepted']+1,replayed=rep['replayed']+1,
                   time_s=cycle-1+r if cycle else 0.,last=key,max_error=max(rep['max_error'],max(errors.values())))
        write(meta,rep)
        if raw is not None or count%20==0:print(count,cycle,phase,round(F,5),row['info'][0]['d_max'],rep['max_error'],flush=True)
        if pause==rep['accepted']:raise Pause()
        return np.array([info['reaction'] for info in row['info']])
    try:
        with unloading():
            for i in range(1,9):valley=interval(0,i,(i-1)/8,i/8)
            grid=np.r_[.5*(1.-(1.-np.arange(25)/24)**1.45),np.linspace(.5,1.,9)[1:]]
            for cycle in range(1,11):
                for i in range(1,33):
                    R=interval(cycle,i,float(grid[i-1]),float(grid[i]))
                    if i==24:peak=R
                rep['max_R_error']=max(rep['max_R_error'],float(abs(np.r_[valley/peak,R/peak]-.5).max()))
                if rep['max_R_error']>.002:raise Stop('Ratio outside tolerance')
                valley=R
                rep['cycles']=cycle
                write(meta,rep)
        assert rep['accepted']==rep['replayed']>=328 and rep['time_s']==10.
        away=~m.collar[m.t].any(axis=1)
        active=all(s[2][away,:,j].max()>0 for s in state for j in (4,8))
        rep['state']='PAIR_COMPLETE' if active else 'INCONCLUSIVE'
    except Stop as e:rep.update(state='REVIEW',reason=str(e))
    except Pause:rep['state']='INCOMPLETE'
    write(meta,rep)
    print(rep['state'],rep.get('reason',''),rep['cycles'],'cycles',flush=True)
    return rep
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--pause',type=int)
    args=parser.parse_args()
    program(args.out,args.pause)
