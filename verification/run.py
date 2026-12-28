"""Run V0. One fresh folder per attempt. Never resumes old solution fields."""
from pathlib import Path
import argparse
import datetime as dt
import json
import platform
import sys
import traceback
import numpy as np
import scipy
import ct
from transport import Reference,transport


def clock():
    for nl in (12,24,48):
        up = .5*(1-(1-np.arange(nl+1)/nl)**1.45)
        phases = np.r_[up,np.linspace(.5,1,nl//3+1)[1:]]
        for f in (1.,.1,.01):
            for J in (1,2,4,640,724):
                times = np.tile(np.diff(phases)/f,J)
                assert np.all(times>0) and abs(times.sum()*f/J-1)<1e-12
    x = np.exp(-.5)
    z = 0.
    for _ in range(4):
        z = x*x*z+x*(1-x)
    assert abs(z-x*(1-x)*(1-x**8)/(1-x*x))<1e-12
    assert abs(z-x**4*(1-x**4))>1e-3
    return dict(repeated=float(z),stretched=float(x**4*(1-x**4)),ok=True)


def write(file,data):
    temp = file.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    temp.replace(file)


def compare(one,two):
    fields = {k:float(np.max(abs(np.array(val["y"])-two["transport"][k]["y"])))
              for k,val in one["transport"].items()}
    assert one["elastic"].keys()==two["elastic"].keys()
    ratios = {}
    for mode,cases in one["elastic"].items():
        a = np.array([v["C"] for v in cases])
        b = np.array([v["C"] for v in two["elastic"][mode]])
        ratios[mode] = float(np.max(abs(a/b-1)))
    return dict(field_errors=fields,compliance_errors=ratios,
                ok=max(fields.values())<1e-8 and max(ratios.values())<1e-6)


def main(out,engine):
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    out.mkdir(exist_ok=True,parents=True)
    file = out/(engine+'.json')
    if file.exists():
        raise FileExistsError('Use a new attempt directory')
    rep = dict(engine=engine,python=platform.python_version(),scipy=scipy.__version__,
               numpy=np.__version__,started=dt.datetime.now(dt.timezone.utc).isoformat(),
               state='RUNNING')
    write(file,rep)
    def emit(row):
        with (out/(engine+'.jsonl')).open('a') as f:
            f.write(json.dumps(row,allow_nan=False)+'\n')
        if row.get('stage')=='intensity':
            print(row['mode'],row['z'],'peak K',round(row['estimates'][-1],5),
                  'relative error',format(row['error'],'.2%'),'PASS' if row['ok'] else 'FAIL',flush=True)
        elif row.get('step')==10:
            print(row['stage'],'mass error',row['mass_error'],flush=True)
    try:
        if engine=='fenics':
            import dolfinx
            import fenics_backend as fe
            rep['dolfinx'] = dolfinx.__version__
            backend,assembly = fe.Transport,fe.elasticity
            reference = json.loads((out/'reference.json').read_text())
            assert reference['state']=='COMPLETE'
        else:
            backend,assembly = Reference,ct.scipy_assembly
        import material
        rep['local_max_error'] = float(material.error)
        rep['clock'] = clock()
        rep['transport'] = transport(backend,emit)
        rep['transport_ok'] = all(r['ok'] for r in rep['transport'].values())
        write(file,rep)
        if not rep['transport_ok']:
            rep.update(state='STOPPED',reason='Transport gate failed')
            return
        rep['elastic'] = {}
        for mode in ('rigid','bearing','rotating'):
            if mode!='rigid' and rep['rigid_ok']:
                break
            rep['elastic'][mode] = ct.campaign(assembly,emit,mode)
            rep[mode+'_ok'] = all(r['ok'] for r in rep['elastic'][mode])
            write(file,rep)
        if engine=='fenics':
            rep['comparison'] = compare(reference,rep)
            rep['primary_pass'] = (rep['rigid_ok'] and reference['rigid_ok']
                                   and rep['comparison']['ok'])
        rep['state'] = 'COMPLETE'
    except BaseException:
        rep.update(state='ERROR',traceback=traceback.format_exc())
        raise
    finally:
        rep['ended'] = dt.datetime.now(dt.timezone.utc).isoformat()
        write(file,rep)
        print(engine,rep['state'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('engine',choices=['reference','fenics'])
    args = parser.parse_args()
    main(args.out,args.engine)

