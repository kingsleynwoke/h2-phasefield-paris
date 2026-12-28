"""Three band resolutions with a common polygonal fixture, V slot and outer grid."""
from path import *
from model import a
from pin import R,CY
from scipy.spatial import Delaunay
def make_mesh(div):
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


if __name__=="__main__":
    from model import mesh
    for div in [2,4,6]:
        x,t=make_mesh(div)
        if div==4:
            assert all(np.array_equal(i,j) for i,j in zip(mesh(),(x,t)))
        m=Model(x,t)
        idx=node(m)
        m.fe=Mechanics(m)
        print(div,m.n,len(m.t),m.x[idx],m.area.min(),m.elastic_check(),m.fe.check(m),flush=True)
