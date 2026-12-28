"""Sharp-slit CT compliance verification. mm, N, MPa. Serial upper half."""
import numpy as np
from scipy.spatial import Delaunay
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

W, E, NU, P = 25.4, 207000., .30, 2 * 420.71165
CY, R = .275 * W, .125 * W
MU = E/(2*(1+NU))
LAM = E*NU/((1+NU)*(1-2*NU))


def check_isotropic():
    # A uniaxial stress state must give axial strain 1/E and lateral strain -nu/E.
    # This identity is independent of both finite element assemblers.
    eps = np.array([1.,-NU,-NU])/E
    sig = 2*MU*eps + LAM*eps.sum()
    error = float(np.max(np.abs(sig-[1.,0.,0.])))
    if not error < 1e-12:
        raise ArithmeticError(f"Isotropic elastic identity failed: {error=}, {LAM=}, {MU=}")
    return error


check_isotropic()


def geometry(a):
    # Graded bands. A radial patch around each hole controls the loading arc.
    h = .05/6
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
        keep &= np.hypot(xx,yy-CY)>R+.535
        out.append(np.column_stack([xx[keep], yy[keep]]))
        last = x[0],x[-1],y[-1]
    for dr,count in [(0,144),(.15,144),(.36,96)]:
        t = 2*np.pi*np.arange(count)/count
        out.append(np.column_stack([(R+dr)*np.cos(t), CY+(R+dr)*np.sin(t)]))
    x = np.unique(np.round(np.vstack(out),12),axis=0)
    tri = Delaunay(x).simplices
    cent = x[tri].mean(axis=1)
    tri = tri[np.hypot(cent[:,0],cent[:,1]-CY)>R]
    assert len(np.unique(tri)) == len(x)
    assert np.min(np.linalg.norm(x-[a,0],axis=1))<1e-10
    return x, tri


def deform(x, a, offset):
    # Identical connectivity and tip patch on both sides of the derivative.
    y = x.copy()
    r = np.linalg.norm(x-[a,0],axis=1)
    z = np.clip((r-.10)/1.9,0,1)
    y[:,0] += offset*(1-3*z**2+2*z**3)
    return y


def stiffness(x,tri):
    a,b,c = x[tri].transpose(1,0,2)
    det = (b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(c[:,0]-a[:,0])*(b[:,1]-a[:,1])
    if det.min() <= 1e-13:
        raise ValueError('Degenerate or inverted triangle')
    grad = np.stack((b-c,c-a,a-b),axis=1)[:,:,[1,0]]*[1.,-1.]/det[:,None,None]
    B = np.zeros((len(tri),3,6))
    B[:,0,::2] = B[:,2,1::2] = grad[:,:,0]
    B[:,1,1::2] = B[:,2,::2] = grad[:,:,1]
    D = np.array([[LAM+2*MU,LAM,0],[LAM,LAM+2*MU,0],[0,0,MU]])
    Ke = (B.transpose(0,2,1) @ D @ B)*(det[:,None,None]*.5)
    deg = (2*tri[:,:,None]+np.arange(2)).reshape(-1,6)
    i,j = np.broadcast_arrays(deg[:,:,None],deg[:,None,:])
    return coo_matrix((Ke.ravel(),(i.ravel(),j.ravel())),shape=(2*len(x),)*2).tocsr()


def solve(K,x,a,mode):
    ligament = np.flatnonzero((abs(x[:,1])<1e-10)&(x[:,0]>=a-1e-9))
    pin = np.flatnonzero(abs(np.hypot(x[:,0],x[:,1]-CY)-R)<1e-8)
    assert len(pin)==144 and len(ligament)>2
    b = np.zeros(K.shape[0])
    fixed = np.zeros_like(b,dtype=bool)
    fixed[2*ligament+1] = True
    aux = np.zeros_like(b)
    if mode in ('rigid','rotating'):
        fixed[2*pin] = fixed[2*pin+1] = True
        aux[2*pin+1] = 1.
        rhs = -K@aux
    else:
        assert mode=='bearing'
        fixed[2*ligament[-1]] = True
        normal = (x[pin]-[0.,CY])/R
        f = normal*np.maximum(0.,normal[:,1,None])
        b.reshape(-1,2)[pin] = f*(P/f[:,1].sum())
        rhs = b
    free = ~fixed
    if mode=='rotating':
        rot = np.zeros_like(aux)
        rot[2*pin] = -(x[pin,1]-CY)
        rot[2*pin+1] = x[pin,0]
        sol = spsolve(K[free][:,free], np.column_stack((rhs,-K@rot))[free])
        aux[free],rot[free] = sol.T
        aux -= rot * (rot@(K@aux))/(rot@(K@rot))
    else:
        aux[free] = spsolve(K[free][:,free],rhs[free])
    if mode in ('rigid','rotating'):
        aux *= P/np.sum((K@aux)[2*pin+1])
    force = K@aux
    closure = abs(force[2*ligament+1].sum()+P)/P
    residual = np.max((abs(force-b)/(abs(K)@abs(aux)+abs(b)+1e-12))[free])
    moment = np.sum(x[pin,0]*force[2*pin+1]-(x[pin,1]-CY)*force[2*pin])/(P*R)
    comp = 2*float(aux@force)/P**2
    if not np.isfinite([comp,closure,residual]).all() or comp<=0:
        raise ArithmeticError('Invalid elastic solution')
    return dict(C=comp, moment_over_PR=float(moment), force_error=float(closure), residual=float(residual),
                ok=bool(closure<.002 and residual<1e-7 and (mode!="rotating" or abs(moment)<1e-7)))


def nominal(z):
    Y = (2+z)/(1-z)**1.5*(.886+4.64*z-13.32*z**2+14.72*z**3-5.6*z**4)
    return P*Y/np.sqrt(1000*W)


def campaign(assembly,emit,mode):
    results = []
    for z in (.25,.375,.48):
        a = z*W
        x0,t = geometry(a)
        vals = []
        for delta in (.025,.0125):
            pair = []
            for side in (-1,1):
                x = deform(x0,a,side*delta)
                K,coords = assembly(x,t)
                row = solve(K,coords,a+side*delta,mode)
                del K
                emit(dict(stage='elastic',mode=mode,z=z,offset=side*delta,
                          nodes=len(x),triangles=len(t),**row))
                pair.append(row)
            G = P**2/2*(pair[1]['C']-pair[0]['C'])/(2*delta)
            if not np.isfinite(G) or G<=0:
                raise ArithmeticError('Nonpositive energy release rate')
            k = float(np.sqrt(E/(1-NU**2)*G/1000))
            vals.append((k,all(p['ok'] for p in pair),[p['C'] for p in pair]))
        error = max(abs(v[0]/nominal(z)-1) for v in vals)
        spread = abs(vals[0][0]/vals[1][0]-1)
        result = dict(stage='intensity',mode=mode,z=z,nominal=float(nominal(z)),
                      estimates=[v[0] for v in vals],C=[v[2] for v in vals],
                      error=float(error),spread=float(spread),
                      ok=bool(error<=.03 and spread<=.01 and all(v[1] for v in vals)))
        emit(result)
        results.append(result)
    return results


def scipy_assembly(x,t):
    return stiffness(x,t),x

