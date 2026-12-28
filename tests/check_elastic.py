"""Run in the V1 environment. Test the actual V-notched mesh, or supply mesh.npz."""
import json,sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'v1'))
from model import Model,mesh,material,E
import ct, dolfinx
from assembly import Mechanics

if len(sys.argv)>1:
    z=np.load(sys.argv[1])
    m=Model(z['x'],z['t'])
else:
    m=Model(*mesh())
n=len(m.t)
# Invert the normal block of the unconstrained 3D compliance and then set e_zz=0.
nu=.30
S=((1+nu)*np.eye(3)-nu*np.ones((3,3)))/207000.
A=np.zeros((3,3))
A[:2,:2]=np.linalg.inv(S)[:2,:2]
A[2,2]=207000./(2*(1+nu))
_,C,_=material(np.zeros((n,3)),np.zeros((n,3)),np.zeros((n,3,15)),1.,False)
error=float(abs(C-A).max()/E)
K=m.stiff(C)
direct=float(abs(K-ct.stiffness(m.x,m.t)).sum(axis=1).max()/abs(K).sum(axis=1).max())
if not (error<1e-12 and direct<1e-8):
    raise ArithmeticError(f"{error=}, {direct=}")
print(json.dumps(dict(dolfinx=dolfinx.__version__,nodes=m.n,elements=n,
      uniaxial=ct.check_isotropic(),constitutive=error,direct=direct,
      elastic=m.elastic_check(),nonuniform=Mechanics(m).check(m)),indent=2))
