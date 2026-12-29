"""Reevaluate the same P1 strains with nodal differences. Original acceptance criteria unchanged."""
from air import *
def relative_strain(self,u):
 v=u[self.deg].reshape(-1,3,2)
 return np.einsum('eij,ej->ei',self.B[:,:,2:],(v[:,1:]-v[:,:1]).reshape(-1,4))
m.Model.strain=relative_strain
from cycle import run
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],sys.argv[5])
