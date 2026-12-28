"""Exploratory spatial averages at the 620 N/mm switch. No added release criteria."""
from study import *
from model import a
def zone(folder):
    z=np.load(folder/'mesh.npz')
    m=Model(z['x'],z['t'])
    state=zero(m)
    for f in sorted(folder.glob('r?????.json')):
        row=json.loads(f.read_text())
        if not row['ok']:continue
        state=reconstruct(m,state,f.with_suffix('.npz'),row['key']['kind']!='preload')
        if abs(row['load']-620.)<1e-8:break
    assert abs(row['load']-620.)<1e-8
    A=state[2][:,:,8]
    assert abs(A.max()-row['A'])<1e-10
    x=N@m.x[m.t]
    mask=np.linalg.norm(x-[a,0],axis=2)<=ell
    weight=m.area[:,None]*mask/3
    ij=np.unravel_index(A.argmax(),A.shape)
    return dict(max_A=float(A.max()),location=x[ij].tolist(),area=float(weight.sum()),
                A_mean=float((A*weight).sum()/weight.sum()),mean_F=float((fatigue(A)*weight).sum()/weight.sum()))
if __name__=='__main__':
    root=Path(sys.argv[1])
    out={}
    for d,side in PLAN:
        name=f'h{d}_{side}'
        out[name]=zone(root/name)
        print(name,out[name],flush=True)
    write(root/'zone.json',out)
