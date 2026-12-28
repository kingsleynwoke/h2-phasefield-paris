"""DOLFINx 0.10.x assembly for the independent V0 check. Serial real scalars."""
import numpy as np
from mpi4py import MPI
from scipy.sparse import csr_matrix
import ufl
from basix.ufl import element
from dolfinx import mesh, fem
from ct import LAM, MU
from transport import Reference, CE, BETA, D, DT, AH


def assemble(form):
    op = fem.assemble_matrix(form)
    op.scatter_reverse()
    return csr_matrix(op.to_scipy().tocsr(),copy=True)


def elasticity(x,t):
    el = element("Lagrange","triangle",1,shape=(2,))
    domain = mesh.create_mesh(MPI.COMM_SELF, np.ascontiguousarray(t,dtype=np.int64),
                              ufl.Mesh(el), np.ascontiguousarray(x,dtype=np.float64))
    V = fem.functionspace(domain,el)
    u,v = ufl.TrialFunction(V),ufl.TestFunction(V)
    def eps(f):
        return ufl.sym(ufl.grad(f))
    stress = 2*MU*eps(u)+LAM*ufl.div(u)*ufl.Identity(2)
    K = assemble(fem.form(ufl.inner(stress,eps(v))*ufl.dx))
    coords = V.tabulate_dof_coordinates()[:,:2].copy()
    assert K.shape==(2*len(coords),)*2 and len(coords)==len(x)
    return K,coords


class Transport:
    def __init__(self,gradient):
        # Fix connectivity explicitly, even across library changes to diagonal defaults.
        grid = Reference(gradient)
        geom = element("Lagrange","triangle",1,shape=(2,))
        m = mesh.create_mesh(MPI.COMM_SELF, np.ascontiguousarray(grid.cells,dtype=np.int64),
                             ufl.Mesh(geom), np.ascontiguousarray(grid.x,dtype=np.float64))
        V = fem.functionspace(m,("Lagrange",1))
        self.x = V.tabulate_dof_coordinates()[:,:2].copy()
        self.cells = np.vstack([V.dofmap.cell_dofs(i) for i in
                                range(m.topology.index_map(2).size_local)])
        self.y,self.old = fem.Function(V),fem.Function(V)
        self.n,self.no = fem.Constant(m,0.0),fem.Constant(m,0.0)
        w = ufl.exp(AH*gradient*ufl.SpatialCoordinate(m)[0])
        def M(y,n):
            c = w*y
            return c+n*(BETA*c)/(1+BETA*c)
        value = M(self.y,self.n)
        v = ufl.TestFunction(V)
        dx = ufl.Measure('dx',domain=m,metadata={'quadrature_degree':2})
        residual = ((value-M(self.old,self.no))*v/DT+
                    D*w*ufl.dot(ufl.grad(self.y),ufl.grad(v)))*dx
        self.jac = fem.form(ufl.derivative(residual,self.y,ufl.TrialFunction(V)))
        self.r = fem.form(residual)
        self.mass = fem.form(value*dx)

    def assemble(self,y,old,p,prev):
        self.y.x.array[:] = y
        self.old.x.array[:] = old
        for z,plastic in ((self.n,p),(self.no,prev)):
            z.value = np.float64(10**(23.26-2.33*np.exp(-5.5*plastic))/CE)
        r = fem.assemble_vector(self.r)
        return r.array.copy(),assemble(self.jac),float(fem.assemble_scalar(self.mass))

