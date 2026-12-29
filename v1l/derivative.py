"""Post-run derivative and stress test for the fitted kernel. Synthetic unit-test strains only."""
from run_l import m, E, Y, exponent, np
material=m.material
es=Y/E
by=1.
def check():
    rng=np.random.default_rng(42)
    n=48
    d=rng.uniform(0.,.75,(n,3))
    d[:8]=0.
    h=np.zeros((n,3,15))
    err=stress=flow=yield_err=0.
    mu=E/2.6
    lam=E*.3/(1.3*.4)
    for amplitude in (.0003,.012,-.009,.006):
        x=rng.normal(size=(n,3))*amplitude
        v,C,local=material(x,d,h,1.,False)
        D=np.zeros_like(C)
        for j in range(3):
            dx=np.eye(3)[j]*1e-8
            r,s=[material(x+sign*dx,d,h,1.,False)[0] for sign in (-1,1)]
            D[:,:,j]=(s-r).mean(axis=1)[:,[9,10,12]]/(2.e-8)
        err=max(err,float(abs(D-C).max()/E))
        def tensor(a):
            b=np.zeros((n,3,3,3))
            for j in range(3): b[:,:,j,j]=a[:,:,j]
            b[:,:,0,1]=b[:,:,1,0]=a[:,:,3]
            return b
        ep=tensor(v[:,:,:4])
        e=-ep.copy()
        e[:,:,0,0]+=x[:,0,None];e[:,:,1,1]+=x[:,1,None]
        e[:,:,0,1]+=x[:,2,None]/2;e[:,:,1,0]+=x[:,2,None]/2
        w,V=np.linalg.eigh(e)
        g=1.e-6+.999999*(1-d)**2
        tr=w.sum(axis=-1)
        S=(lam*np.where(tr>=0,g*tr,tr)[:,:,None,None]*np.eye(3)
           +2*mu*(V*np.where(w>=0,g[:,:,None]*w,w)[:,:,None,:])@V.swapaxes(-1,-2))
        stress=max(stress,float(abs(S-tensor(v[:,:,9:13])).max()/Y))
        dev=S-np.trace(S,axis1=-2,axis2=-1)[:,:,None,None]*np.eye(3)/3
        vm=np.sqrt(1.5*np.sum(dev**2,axis=(-1,-2)))
        dp=v[:,:,4]-h[:,:,4]
        assert dp.min()>=0 and np.abs(np.trace(ep,axis1=-2,axis2=-1)).max()<1.e-12
        diff=ep-tensor(h[:,:,:4])-1.5*dev*(dp/vm)[:,:,None,None]
        flow=max(flow,float(abs(diff).max()/es))
        ys=Y*by*(1.+v[:,:,4]/es)**exponent
        yield_err=max(yield_err,float(np.where(dp>0,abs(vm-ys),np.maximum(vm-ys,0.)).max()/Y))
        assert np.max(abs(v[:,:,5]-h[:,:,5]-dp*ys))<1e-10
        assert np.max(abs(v[:8,:,9:13]))>0
        h=v
    info=dict(tangent_over_E=err,stress=stress,flow=flow,yield_residual=yield_err)
    print("Constitutive checks",info,flush=True)
    assert err<1e-5 and max(stress,flow,yield_err)<1e-8 and np.max(h[:,:,8])==0 and np.max(h[:,:,4])>0
    return info
if __name__=="__main__": check()
