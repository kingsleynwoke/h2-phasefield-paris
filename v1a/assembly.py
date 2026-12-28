"""DOLFINx serial Newton assembly. A P1 triangle has constant B, so the exact
three-point quadrature sum uses the mean stress and tangent, never mean damage."""
import numpy as np
from scipy.spatial import cKDTree
from mpi4py import MPI
from basix.ufl import element
import ufl
from dolfinx import mesh,fem
from fenics_backend import assemble


class Mechanics:
    def __init__(self,m):
        el=element('Lagrange','triangle',1,shape=(2,))
        domain=mesh.create_mesh(MPI.COMM_SELF,np.ascontiguousarray(m.t,dtype=np.int64),
                                ufl.Mesh(el),np.ascontiguousarray(m.x,dtype=np.float64))
        V=fem.functionspace(domain,el)
        D=fem.functionspace(domain,('DG',0))
        def index(space,points):
            coords=space.tabulate_dof_coordinates()[:,:2]
            dist,idx=cKDTree(coords).query(points)
            assert len(coords)==len(points)==len(np.unique(idx)) and dist.max()<1e-9
            return idx
        self.ids=(2*index(V,m.x)[:,None]+np.arange(2)).ravel()
        self.cells=index(D,m.x[m.t].mean(axis=1))
        self.S=[fem.Function(D) for _ in range(3)]
        self.A=[fem.Function(D) for _ in range(9)]
        A=ufl.as_matrix([self.A[i:i+3] for i in (0,3,6)])
        def strain(u):
            return ufl.as_vector((u[0].dx(0),u[1].dx(1),u[0].dx(1)+u[1].dx(0)))
        v=strain(ufl.TestFunction(V))
        u=strain(ufl.TrialFunction(V))
        self.res=fem.form(ufl.dot(v,ufl.as_vector(self.S))*ufl.dx)
        self.jac=fem.form(ufl.dot(v,ufl.dot(A,u))*ufl.dx)

    def force(self,stress):
        for j,s in enumerate(self.S): s.x.array[self.cells]=stress[:,j]
        vec=fem.assemble_vector(self.res)
        return vec.array[self.ids].copy()

    def stiffness(self,C):
        for j,a in enumerate(self.A): a.x.array[self.cells]=C[:,j//3,j%3]
        K=assemble(self.jac)
        return K[self.ids][:,self.ids]

    def check(self,m):
        # Nonconstant artificial fields detect a cell permutation.
        rng=np.random.default_rng(814)
        S=rng.standard_normal((len(m.t),3))
        C=rng.standard_normal((len(m.t),3,3))
        K=m.stiff(C)
        err=float(abs(self.stiffness(C)-K).sum(axis=1).max()/abs(K).sum(axis=1).max())
        f=np.einsum('eij,ei->ej',m.B,S)*m.area[:,None]
        target=np.bincount(m.deg.ravel(),f.ravel(),minlength=2*m.n)
        ferr=float(abs(self.force(S)-target).max()/abs(target).max())
        if not (err<1.e-8 and ferr<1.e-8): raise ArithmeticError('Assembly comparison failed')
        return dict(matrix=err,force=ferr)
