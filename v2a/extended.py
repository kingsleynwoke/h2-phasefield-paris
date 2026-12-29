"""Preserve sub-ulp displacement updates in regions of near-rigid translation."""
from air import *
from cycle import run
assert np.finfo(np.longdouble).eps<np.finfo(float).eps
base_zero=solve.zero
def extended_zero(z):
 u,d,w=base_zero(z)
 return u.astype(np.longdouble),d,w
def relative_strain(self,u):
 v=u[self.deg].reshape(-1,3,2)
 dv=np.ascontiguousarray((v[:,1:]-v[:,:1]).reshape(-1,4),dtype=float)
 return np.einsum('eij,ej->ei',self.B[:,:,2:],dv)
solve.zero=extended_zero
m.Model.strain=relative_strain
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],sys.argv[5])
