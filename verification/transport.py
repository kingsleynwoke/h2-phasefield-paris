"""Conservative backward Euler activity formulation. Serial P1 triangles."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import connected_components

RT = 8.314*300.
CE = 140*np.exp(-28600/RT)*np.sqrt(5.5*np.exp(5.5e6*1.584e-5/RT))*6.02214e23
BETA = np.exp(48000/RT)*CE/5.1e29
AH = 2000/(RT*1000)
D, DT = .0127, .1
N = (np.ones((3,3))+3*np.eye(3))/6


def inventory(c,p):
    return c + 10**(23.26-2.33*np.exp(-5.5*p))/CE * (BETA*c)/(1+BETA*c)


def accessible(t,slot,d):
    eligible = (d>=.5) | slot
    i,j = t.ravel(),np.roll(t,1,axis=1).ravel()
    mask = eligible[i]&eligible[j]
    adj = coo_matrix((np.ones(mask.sum()),(i[mask],j[mask])),shape=(len(d),)*2)
    _,labels = connected_components(adj,directed=False)
    return eligible & np.isin(labels,labels[slot])


def check_access(x,t):
    left = np.isclose(x[:,0],0.)
    path = (x[:,0]<=.300001)&np.isclose(x[:,1],.5)
    island = np.isclose(x[:,0],.5)&np.isclose(x[:,1],.5)
    d = (path|island).astype(float)
    connected = accessible(t,left,d)
    assert island.sum()==1 and path.sum()==7
    return bool(np.array_equal(connected,path|left))


class Reference:
    def __init__(self,gradient):
        i,j = np.meshgrid(np.arange(21),np.arange(21))
        self.x = np.c_[i.ravel(),j.ravel()]/20
        ll = np.arange(441).reshape(21,21)[:-1,:-1].ravel()
        t = self.cells = np.vstack([np.c_[ll,ll+1,ll+22],np.c_[ll,ll+22,ll+21]])
        self.weight = 1/(2*20**2*3)
        xy = self.x[t]
        self.w = np.exp(AH*gradient*(xy[:,:,0]@N.T))
        basis = np.concatenate((np.ones((len(t),3,1)),xy),axis=2)
        grad = np.linalg.inv(basis)[:,1:,:]
        self.diff = self.weight*D*self.w.sum(axis=1)[:,None,None]*(grad.transpose(0,2,1)@grad)
        self.ij = np.broadcast_arrays(t[:,:,None],t[:,None,:])

    def assemble(self,y,old,p,prev):
        t = self.cells
        c,co = self.w*(y[t]@N.T),self.w*(old[t]@N.T)
        M = inventory(c,p)
        F = self.weight*((M-inventory(co,prev))@N)/DT
        F += np.einsum('eij,ej->ei',self.diff,y[t])
        cap = 1+10**(23.26-2.33*np.exp(-5.5*p))*BETA/CE/(1+BETA*c)**2
        jac = self.diff+self.weight/DT*(N.T@((cap*self.w)[:,:,None]*N))
        mat = coo_matrix((jac.ravel(),tuple(v.ravel() for v in self.ij)),shape=(len(y),)*2)
        return np.bincount(t.ravel(),F.ravel(),minlength=len(y)),mat.tocsr(),float(self.weight*M.sum())


def transport(backend,emit):
    report = {}
    for case in ('sealed','equilibrium','uptake'):
        model = backend(100. if case=='equilibrium' else 0.)
        x = model.x
        gas = np.isclose(x[:,0],0.) & (case!='sealed')
        free = ~gas
        y = np.full(len(x),.25 if case=='uptake' else 1.)
        initial = model.assemble(y,y,0.,0.)[2]
        uptake = throughput = p = 0.
        ok = check_access(x,model.cells)
        for k in range(1,11):
            prev,old = p,y.copy()
            p = .015*k if case=='sealed' else 0.
            y[gas] = 1.
            for it in range(31):
                r,K,total = model.assemble(y,old,p,prev)
                residual = np.max(abs(r[free]))
                if residual<1e-13:
                    break
                if it==30:
                    raise RuntimeError(f'{case} nonlinear solve reached cap')
                dy = spsolve(K[free][:,free],-r[free])
                factor = 1.
                for _ in range(20):
                    if np.min(y[free]+factor*dy)>=0:
                        break
                    factor *= .5
                else:
                    raise ArithmeticError('No positive activity step')
                y[free] += factor*dy
            addition = DT*r[gas].sum()
            uptake += addition
            throughput += abs(addition)
            mass = abs(total-initial-uptake)/max(throughput,abs(total),1e-12)
            ok &= bool(mass<1e-6 and np.isfinite(y).all() and y.min()>=-1e-12)
            if case=='equilibrium':
                ok &= bool(np.max(abs(y-1))<1e-8 and abs(uptake)<1e-8)
            emit(dict(stage=case,step=k,p=p,t=k*DT,iterations=it,residual=float(residual),
                      y_min=float(y.min()),y_max=float(y.max()),mass_error=float(mass),
                      inventory=float(total),net_in=float(uptake),ok=ok))
        if case=='sealed':
            ok &= bool(np.max(abs(y-.153981857))<1e-6)
        if case=='uptake':
            ok &= bool(uptake>0 and y.min()<.99 and np.mean(y)>.25)
        order = np.lexsort((np.round(x[:,0],10),np.round(x[:,1],10)))
        report[case] = dict(ok=ok,y=y[order].tolist(),access=check_access(x,model.cells))
    return report
