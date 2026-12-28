"""V1 plane strain P1 operators. See PROTOCOL.md for inputs and release rules."""
import ctypes as ctlib
import os, subprocess, sys, tempfile, shlex
from pathlib import Path
import numpy as np
from scipy.spatial import Delaunay, cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'verification'))
from pin import load, W, P, R, CY, E
from transport import N

ell=.05
a=.25*W
theta=.7930605251
q=1-.89*theta
k=np.sqrt(q)
by=1-.15*theta
G=30.
T=.30
Y=380.
names='ep_xx ep_yy ep_zz ep_xy p Wp H alpha A s_xx s_yy s_zz s_xy psi_plus Y'.split()
es=Y/E
ws=Y*es
units=np.array([es]*5+[ws]*3+[1.]+[Y]*4+[ws,Y])
power=np.array([1]*5+[2]*3+[0]+[1]*4+[2,1])
def fatigue(A):
    return (2./(1.+np.maximum(1.,A)))**1.25

def build():
    tmp=tempfile.TemporaryDirectory()
    target=Path(tmp.name)/'kernel.so'
    subprocess.run(shlex.split(os.environ.get("CC","cc"))+['-std=c11','-O3','-fPIC','-shared',
                   str(HERE/'return.c'),'-lm','-o',str(target)],check=True)
    lib=ctlib.CDLL(str(target))
    call=lib.update
    array=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    call.argtypes=[ctlib.c_int]+[array]*5+[ctlib.c_double]*3
    call.restype=ctlib.c_double
    return call,tmp
kernel,tmp=build()

class Retry(Exception):
    pass

def material(strain,d,old,scale,fat):
    n=len(strain)
    assert strain.shape==(n,3) and d.shape==(n,3) and old.shape==(n,3,15)
    out=np.empty_like(old)
    mod=np.zeros((n,3,3))
    err=kernel(3*n,strain,d,old,out,mod,Y/scale,by,(T*(q if scale==1. else 1.)) if fat else 0.)
    if not (0<=err<1e-9) or not np.isfinite(out).all() or not np.isfinite(mod).all():
        raise Retry(f'local residual or status {err}')
    return out,mod,err

def mesh():
    # Rectangular bands, V edges and collar are explicit. Delaunay connectivity is
    # accepted only if all actual exterior edges and the exact polygon area agree.
    h=ell/4
    L=.024*W
    H=.012*W
    left=-W*.25
    top=.6*W
    def profile(x):
        return np.clip(.5*(a-x),0,H)
    cloud=[]
    prev=None
    for level in range(7):
        step=h*2**level
        margin=(step-h)*2/(.8-h)
        lo=a-.5-margin
        hi=W*.5+margin
        up=.16+margin
        if level==6:
            lo,hi,up=left,W,top
        xx=a+np.arange(np.ceil((lo-a)/step),np.floor((hi-a)/step)+1)*step
        yy=np.arange(int(np.ceil(up/step))+1)*step
        if level==6:
            xx=np.r_[left,xx[(xx>left+.45*step)&(xx<W-.45*step)],W]
            yy=np.r_[yy[yy<top-.45*step],top]
        x,y=np.meshgrid(xx,yy)
        take=(y>=profile(x)+.4*step)|((x>=a)&(y==0))
        if prev is not None:
            l,r,u=prev
            take &= (x<l-.48*step)|(x>r+.48*step)|(y>u+.48*step)
        take &= np.hypot(x,y-CY)>R+.52+step*.48
        cloud.append(np.c_[x[take],y[take]])
        prev=xx[0],xx[-1],yy[-1]
    wall=np.r_[np.linspace(left,a-L-1.6,22,endpoint=False),
                np.linspace(a-L-1.6,a-L,17,endpoint=False),np.linspace(a-L,a,50)]
    cloud.append(np.c_[wall,profile(wall)])
    for dr,n in [(0,144),(.15,144),(.35,96),(.6,72)]:
        t=2*np.pi*np.arange(n)/n
        cloud.append(np.c_[(R+dr)*np.cos(t),CY+(R+dr)*np.sin(t)])
    x=np.unique(np.round(np.vstack(cloud),12),axis=0)
    tri=Delaunay(x).simplices
    cent=x[tri].mean(axis=1)
    tri=tri[(np.hypot(cent[:,0],cent[:,1]-CY)>R)&(cent[:,1]>profile(cent[:,0])+1e-11)]
    assert len(np.unique(tri))==len(x)
    X=x[tri]
    det=np.linalg.det(X[:,1:]-X[:,:1])
    target=(W-left)*top-H*(a-left-.5*L)-72*R**2*np.sin(2*np.pi/144)
    assert min(det)>1e-14 and abs(det.sum()*.5/target-1)<1e-9
    edges,cnt=np.unique(np.sort(np.vstack([tri[:,[i,(i+1)%3]] for i in range(3)])),axis=0,return_counts=True)
    assert cnt.max()==2
    ex=x[edges[cnt==1]].mean(axis=1)
    boundary=np.min(abs(np.c_[ex[:,0]-left,ex[:,0]-W,ex[:,1]-top,ex[:,1]-profile(ex[:,0]),
                                np.hypot(ex[:,0],ex[:,1]-CY)-R*np.cos(np.pi/144)]),axis=1)
    assert boundary.max()<1e-9
    assert np.linalg.norm(x[edges[:,1]]-x[edges[:,0]],axis=1).max()<=1.6
    return x,tri

def matrix(t,ke,n):
    i,j=np.broadcast_arrays(t[:,:,None],t[:,None,:])
    return coo_matrix((ke.ravel(),(i.ravel(),j.ravel())),shape=(n,n)).tocsr()

class Model:
    def __init__(self,x,t):
        self.x,self.t=x,t
        self.n=len(x)
        X=x[t]
        B=np.concatenate((np.ones((len(t),3,1)),X),axis=2)
        self.area=np.linalg.det(B)*.5
        grad=np.linalg.inv(B)[:,1:,:]
        self.grad2=grad.transpose(0,2,1)@grad
        b=self.B=np.zeros((len(t),3,6))
        b[:,0,::2]=b[:,2,1::2]=grad[:,0]
        b[:,1,1::2]=b[:,2,::2]=grad[:,1]
        self.deg=(2*t[:,:,None]+np.arange(2)).reshape(-1,6)
        self.force,fx,m=load(x,1.,'arc40')
        assert fx<1e-10 and abs(m)<1e-10
        self.line=np.flatnonzero(abs(x[:,1])<1e-10)
        self.line=self.line[np.argsort(x[self.line,0])]
        assert abs(x[self.line[0],0]-a)<1e-10
        self.free=np.ones(2*self.n,bool)
        self.free[2*self.line+1]=False
        self.free[2*self.line[-1]]=False
        self.collar=np.hypot(x[:,0],x[:,1]-CY)<=1.6*R
    def strain(self,u):
        return np.einsum("eij,ej->ei",self.B,u[self.deg])
    def stiff(self,C):
        return matrix(self.deg,(self.B.transpose(0,2,1)@C@self.B)*self.area[:,None,None],2*self.n)
    def damage(self,h,scale):
        H=2*.999999*h[:,:,6]
        Q=G*(q if scale==1. else 1.)*fatigue(h[:,:,8])
        K=(N.T@((H+Q/ell)[:,:,None]*N)+ell*Q.sum(axis=1)[:,None,None]*self.grad2)*self.area[:,None,None]/3
        rhs=np.bincount(self.t.ravel(),((H@N)*self.area[:,None]/3).ravel(),minlength=self.n)
        return matrix(self.t,K,self.n),rhs
    def lengths(self,d):
        v=d[self.line]
        tip=a
        if v[0]>=.9:
            i=np.flatnonzero(v<.9)
            if not len(i): return W,np.inf
            j=i[0]; x=self.x[self.line,0]
            tip=x[j-1]+(x[j]-x[j-1])*(v[j-1]-.9)/(v[j-1]-v[j])
        de=d[self.t]
        gamma=self.area@(((de@N.T)**2).mean(axis=1)/ell+
               ell*np.einsum('ei,eij,ej->e',de,self.grad2,de))
        return float(tip),float(a+gamma)
    def elastic_check(self):
        import fenics_backend
        A,y=fenics_backend.elasticity(self.x,self.t)
        dist,order=cKDTree(y).query(self.x)
        assert dist.max()<1e-10 and len(np.unique(order))==self.n
        ids=(2*order[:,None]+np.arange(2)).ravel()
        A=A[ids][:,ids]
        _,C,_=material(np.zeros((len(self.t),3)),np.zeros((len(self.t),3)),np.zeros((len(self.t),3,15)),1.,False)
        D=self.stiff(C)-A
        err=float(abs(D).sum(axis=1).max()/abs(A).sum(axis=1).max())
        print("Undamaged stiffness relative error",err,"limit",1e-8,flush=True)
        if not err<1e-8:
            raise ArithmeticError(f"Elastic cross-check failed: relative error {err:.12g}, limit 1e-8")
        return err
