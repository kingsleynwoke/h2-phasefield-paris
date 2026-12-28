"""V0b. See V0B_PROTOCOL.md. Units are N, mm, MPa and MPa sqrt(m)."""
import argparse
import datetime as dt
import traceback
import json
from pathlib import Path
import numpy as np
import scipy
from scipy.sparse.linalg import spsolve
from scipy.spatial import Delaunay
from scipy.spatial import cKDTree
import ct
from ct import W, E, NU, P, CY, R, MU, LAM
from run import write


def geometry(a,scale):
    # Graded bands. A radial patch around each hole controls the loading arc.
    h = .05/6/scale
    xmin, xmax, ymax = -.25*W, W, .60*W
    out = []
    last = None
    for level in range(6):
        step = h * 2**level
        margin = .17 + 3.5*(step-h)
        lo, hi = .25*W-.5-margin, .50*W+margin
        if level == 5:
            lo,hi,margin = xmin,xmax,ymax
        x = a+np.arange(np.ceil((lo-a)/step),np.floor((hi-a)/step)+1)*step
        y = np.arange(int(margin/step)+1)*step
        if level == 5:
            x = np.r_[xmin,x[(x>xmin+step*.5)&(x<xmax-step*.5)],xmax]
            y = np.r_[y[y<ymax-step*.5],ymax]
        xx, yy = np.meshgrid(x,y)
        keep = np.ones_like(xx,dtype=bool)
        if last:
            left,right,top = last
            keep &= (xx<left-.49*step)|(xx>right+.49*step)|(yy>top+.49*step)
        keep &= np.hypot(xx,yy-CY)>R+.535/scale
        out.append(np.column_stack([xx[keep], yy[keep]]))
        last = x[0],x[-1],y[-1]
    for dr,count in [(0,144),(.15,144),(.36,96)]:
        dr,count = dr/scale,int(count*scale)
        t = 2*np.pi*np.arange(count)/count
        out.append(np.column_stack([(R+dr)*np.cos(t), CY+(R+dr)*np.sin(t)]))
    x = np.unique(np.round(np.vstack(out),12),axis=0)
    tri = Delaunay(x).simplices
    cent = x[tri].mean(axis=1)
    tri = tri[np.hypot(cent[:,0],cent[:,1]-CY)>R]
    assert len(np.unique(tri)) == len(x)
    assert np.min(np.linalg.norm(x-[a,0],axis=1))<1e-10
    return x, tri


def load(x,scale,mode):
    pin = np.flatnonzero(abs(np.hypot(x[:,0],x[:,1]-CY)-R)<1e-8)
    n = int(144*scale)
    assert len(pin)==n
    radial = (x[pin]-[0.,CY])/R
    f = np.zeros_like(x)
    if mode=='cosine':
        f[pin] = radial*np.maximum(0.,radial[:,1,None])
    else:
        assert mode=='arc40'
        angle = np.arctan2(radial[:,0],radial[:,1])
        arc = pin[abs(angle)<np.deg2rad(20)+1e-9]
        arc = arc[np.argsort(angle[abs(angle)<np.deg2rad(20)+1e-9])]
        assert len(arc)==n//9+1
        edges = np.diff(x[arc],axis=0)
        half = np.column_stack((-edges[:,1],edges[:,0]))*.5
        f[arc[:-1]] += half
        f[arc[1:]] += half
    f *= P/f[:,1].sum()
    assert abs(f[:,1].sum()/P-1)<1e-12
    moment = np.sum(x[:,0]*f[:,1]-(x[:,1]-CY)*f[:,0])/(P*R)
    return f.ravel(),float(abs(f[:,0].sum())/P),float(moment)


def domain_K(x,t,u,a):
    # On a P1 cell all gradients are constant. Integrate the nodal cutoff exactly.
    X = x[t]
    basis = np.concatenate((np.ones((len(t),3,1)),X),axis=2)
    area = np.linalg.det(basis)/2
    assert area.min()>0
    grad = np.linalg.inv(basis)[:,1:,:]
    du = (grad@u[t]).transpose(0,2,1)
    eps = .5*(du+du.transpose(0,2,1))
    sigma = 2*MU*eps+LAM*np.trace(eps,axis1=1,axis2=2)[:,None,None]*np.eye(2)
    energy = .5*(eps*sigma).sum(axis=(1,2))
    term = np.einsum("nij,ni->nj",sigma,du[:,:,0])
    term[:,0] -= energy
    radius = np.linalg.norm(x-[a,0],axis=1)
    ans = []
    for lo,hi in ((.5,2.),(2.5,4.5)):
        s = np.clip((radius-lo)/(hi-lo),0.,1.)
        q = 1-3*s**2+2*s**3
        dq = np.einsum("nij,nj->ni",grad,q[t])
        J = 2*np.sum(area*(term*dq).sum(axis=1))
        ans.append(to_K(J))
    return ans


def to_K(G):
    if not np.isfinite(G) or G<=0:
        raise ArithmeticError('Invalid energy release')
    return float(np.sqrt(E/(1-NU**2)*G/1000))


def solve(assembly,x,t,a,scale,mode,center):
    K,y = assembly(x,t)
    f,fx,m = load(y,scale,mode)
    ligament = np.flatnonzero((abs(y[:,1])<1e-10)&(y[:,0]>=a-1e-9))
    gauge = ligament[np.argmax(y[ligament,0])]
    assert abs(y[gauge,0]-W)<1e-10
    free = np.ones(len(f),bool)
    free[2*ligament+1] = False
    free[2*gauge] = False
    u = np.zeros_like(f)
    u[free] = spsolve(K[free][:,free],f[free])
    internal = K@u
    closure = abs(internal[2*ligament+1].sum()/P+1)
    residual = np.max((abs(internal-f)/(abs(K)@abs(u)+abs(f)+1e-12))[free])
    work = f@u
    if not np.isfinite(work) or work<=0:
        raise ArithmeticError('Invalid work')
    balance = abs((internal@u)/work-1)
    good = closure<.002 and max(residual,fx,abs(m),balance)<1e-7
    row = dict(C=float(2*work/P**2),moment_over_PR=m,horizontal=fx,
               force_error=float(closure),residual=float(residual),work_error=float(balance),ok=bool(good))
    if center:
        distances,idx = cKDTree(y).query(x)
        assert distances.max()<1e-10 and len(np.unique(idx))==len(x)
        row['domain_K'] = domain_K(x,t,u.reshape(-1,2)[idx],a)
    return row


def case(assembly,scale,mode,z,emit):
    a = z*W
    x,t = geometry(a,scale)
    rows = []
    for offset in (0.,-.025,.025,-.0125,.0125):
        row = solve(assembly,ct.deform(x,a,offset),t,a+offset,scale,mode,offset==0.)
        rows.append(row)
        emit(dict(stage='elastic',mode=mode,scale=scale,z=z,offset=offset,
                  nodes=len(x),triangles=len(t),**row))
    C = [r['C'] for r in rows]
    values = [to_K(P**2/2*(C[i+1]-C[i])/(2*h)) for i,h in ((1,.025),(3,.0125))]
    values.extend(rows[0]['domain_K'])
    nominal = float(ct.nominal(z))
    error = max(abs(v/nominal-1) for v in values)
    spread = max(values)/min(values)-1
    ok = (all(r['ok'] for r in rows) and error<=.03 and spread<=.01
          and abs(values[0]/values[1]-1)<=.01)
    result = dict(mode=mode,scale=scale,z=z,C=C,K=values,nominal=nominal,
                  error=error,spread=spread,ok=ok,checks_ok=all(r['ok'] for r in rows))
    emit(dict(stage='intensity',**result))
    print('CONTROL' if mode=='cosine' else 'PRIMARY',mode,scale,z,'K (C1,C2,J1,J2)',np.round(values,5),'max error',format(error,'.3%'),
          'spread',format(spread,'.3%'),'PASS' if ok else 'FAIL',flush=True)
    return result


def difference(a,b):
    return float(np.max(abs(np.asarray(a)/np.asarray(b)-1)))


def summary(cases):
    maps = {(r['mode'],r['scale'],r['z']):r for r in cases}
    assert len(maps)==len(cases)==9
    mesh = [difference(maps['arc40',1.,z]['K'],maps['arc40',1.5,z]['K'])
            for z in (.25,.375,.48)]
    ok = max(mesh)<.01 and all(r['ok'] if r['mode']=='arc40' else r['checks_ok'] for r in cases)
    return dict(mesh_changes=mesh,ok=ok)


def compare(one,two):
    assert len(one)==len(two)==9
    for a,b in zip(one,two):
        assert all(a[k]==b[k] for k in ('mode','scale','z'))
    c,k = [max(difference(a[key],b[key]) for a,b in zip(one,two)) for key in ('C','K')]
    return dict(compliance=c,K=k,ok=c<1e-6 and k<1e-5)


def extra(assembly,emit):
    rows = []
    for z,tab in ((.30,5.63),(.40,7.27)):
        a = z*W
        x,t = geometry(a,1.5)
        row = solve(assembly,x,t,a,1.5,'arc40',True)
        values = row['domain_K']
        nominal = float(ct.nominal(z))
        error = max(abs(v/nominal-1) for v in values)
        spread = max(values)/min(values)-1
        Y = [float(v*np.sqrt(1000*W)/P) for v in values]
        ok = row['ok'] and error<=.03 and spread<=.01
        row.update(stage='extra',z=z,scale=1.5,mode='arc40',nominal=nominal,
                   Y=Y,table=tab,error=error,spread=spread,ok=ok)
        rows.append(row)
        emit(row)
        print('additional arc40',z,'K',np.round(values,5),'max error',format(error,'.3%'),
              'PASS' if ok else 'FAIL',flush=True)
    return rows


def compare_extra(first,second):
    assert [r['z'] for r in first]==[r['z'] for r in second]==[.30,.40]
    c,k = [max(difference(a[key],b[key]) for a,b in zip(first,second)) for key in ('C','domain_K')]
    return dict(compliance=c,K=k,ok=c<1e-6 and k<1e-5)


def main(out,engine):
    if not __debug__:
        raise RuntimeError('Assertions required')
    out.mkdir(exist_ok=True,parents=True)
    file = out/(engine+'.json')
    log = out/(engine+'.jsonl')
    if file.exists() or log.exists():
        raise FileExistsError('Use a new attempt directory')
    rep = dict(stage='V0b',engine=engine,cases=[],state='RUNNING',
               started=dt.datetime.now(dt.timezone.utc).isoformat(),
               scipy=scipy.__version__,numpy=np.__version__)
    def emit(row):
        with log.open('a') as f:
            f.write(json.dumps(row,allow_nan=False)+'\n')
    write(file,rep)
    try:
        if engine=='fenics':
            import dolfinx
            import fenics_backend
            rep['dolfinx'] = dolfinx.__version__
            assembly = fenics_backend.elasticity
            ref = json.loads((out/'reference.json').read_text())
            assert ref['state']=='COMPLETE' and ref['stage']=='V0b'
        else:
            assembly = ct.scipy_assembly
        for mode,scale in (('arc40',1.),('arc40',1.5),('cosine',1.)):
            for z in (.25,.375,.48):
                rep['cases'].append(case(assembly,scale,mode,z,emit))
                write(file,rep)
        rep['summary'] = summary(rep['cases'])
        rep['additional'] = extra(assembly,emit)
        rep['extra_ok'] = all(r['ok'] for r in rep['additional'])
        if engine=='fenics':
            rep['comparison'] = compare(ref['cases'],rep['cases'])
            rep['extra_comparison'] = compare_extra(ref['additional'],rep['additional'])
            rep['primary_pass'] = (ref['summary']['ok'] and rep['summary']['ok']
                                   and rep['comparison']['ok'])
            rep['release_ok'] = (rep['primary_pass'] and ref['extra_ok'] and rep['extra_ok']
                                 and rep['extra_comparison']['ok'])
        rep['state'] = 'COMPLETE'
        print(engine,rep['summary'])
    except BaseException:
        rep.update(state='ERROR',traceback=traceback.format_exc())
        raise
    finally:
        rep['ended'] = dt.datetime.now(dt.timezone.utc).isoformat()
        write(file,rep)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('engine',choices=['reference','fenics'])
    args = parser.parse_args()
    main(args.out,args.engine)
