"""Three band resolutions with a common polygonal fixture, V slot and outer grid."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v1b"))
from path import *
from model import a
from pin import R,CY
from scipy.spatial import Delaunay
def make_mesh(div,side):
    assert div in (2,4,6)
    # Rectangular bands, V edges and collar are explicit. Delaunay connectivity is
    # accepted only if all actual exterior edges and the exact polygon area agree.
    h=ell/div
    L=.024*W
    H=.012*W
    left=-W*.25
    top=.6*W
    def profile(x):
        return np.clip(.5*(a-x),0,H)
    cloud=[]
    prev=None
    levels={2:5,4:6,6:7}[div]
    for level in range(levels+1):
        step=min(.8,h*2**level)
        margin=(step-h)*2/(.8-h)
        lo=a-.5-margin
        hi=W*.5+margin
        up=.16+margin
        if level==levels:
            lo,hi,up=left,W,top
        xx=a+np.arange(np.ceil((lo-a)/step),np.floor((hi-a)/step)+1)*step
        yy=np.arange(int(np.ceil(up/step))+1)*step
        if level==levels:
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
                np.linspace(a-L-1.6,a-L,17,endpoint=False),np.linspace(a-L,a,1+int(np.ceil(L*np.sqrt(1.25)/h)))]
    cloud.append(np.c_[wall,profile(wall)])
    for dr,n in [(0,144),(.15,144),(.35,96),(.6,72)]:
        t=2*np.pi*np.arange(n)/n
        cloud.append(np.c_[(R+dr)*np.cos(t),CY+(R+dr)*np.sin(t)])
    x=np.unique(np.round(np.vstack(cloud),12),axis=0)
    tri=Delaunay(x).simplices
    cent=x[tri].mean(axis=1)
    tri=tri[(np.hypot(cent[:,0],cent[:,1]-CY)>R)&(cent[:,1]>profile(cent[:,0])+1e-11)]
    tri,stats=orient(x,tri,h,side)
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
    return x,tri,stats


def boundary(tri):
    e=np.vstack((tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]))
    u,n=np.unique(np.sort(e,axis=1),axis=0,return_counts=True)
    assert n.max()==2
    return u[n==1]

def orient(x,tri,h,side):
    assert side in ('up','down')
    ref=boundary(tri)
    loc=(x[:,0]>=a-.15-1e-10)&(x[:,0]<=a+.15+1e-10)&(x[:,1]<=.15+1e-10)
    ids=np.flatnonzero(loc)
    coord=(x[ids]-[a,0])/h
    point={tuple(np.rint(v).astype(int)):int(i) for v,i in zip(coord,ids) if abs(v-np.rint(v)).max()<1e-8}
    cells={tuple(sorted(tri[i])):i for i in np.flatnonzero(loc[tri].all(axis=1))}
    mesh=tri.copy()
    used=set()
    count=flips=0
    for (i,j),ll in point.items():
        lr=point.get((i+1,j));ur=point.get((i+1,j+1));ul=point.get((i,j+1))
        if None in (lr,ur,ul):continue
        up=[[ll,lr,ur],[ll,ur,ul]]
        down=[[ll,lr,ul],[lr,ur,ul]]
        for mode,old in [('up',up),('down',down)]:
            pair=[cells.get(tuple(sorted(c))) for c in old]
            if None in pair: continue
            assert not used.intersection(pair)
            used.update(pair)
            mesh[pair]=up if side=='up' else down
            count+=1
            flips+=int(side!=mode)
            break
    assert count>0 and np.array_equal(boundary(mesh),ref)
    Y=x[mesh]
    det=np.linalg.det(Y[:,1:]-Y[:,:1])
    v=Y[:,[1,2,0]]-Y
    w=Y[:,[2,0,1]]-Y
    angle=np.arctan2(det[:,None],(v*w).sum(axis=-1))
    flank=ref[(abs(x[ref,1]-.5*(a-x[ref,0]))<1e-10).all(axis=1)]
    assert len(flank)==int(np.ceil(.024*W*np.sqrt(1.25)/h))
    return mesh,dict(squares=count,flips=flips,wall_segments=len(flank),min_angle_deg=float(np.rad2deg(angle.min())))
if __name__=='__main__':
    for div in [2,4,6]:
        x,t,r=make_mesh(div,'up')
        y,u,s=make_mesh(div,'down')
        assert np.array_equal(x,y) and np.array_equal(boundary(t),boundary(u))
        assert r['squares']==s['squares']==r['flips']+s['flips']
        print(div,len(x),r,s,flush=True)
