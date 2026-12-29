"""Matched doubled caps without weighting. Keep disallowed step metrics."""
import inspect
from weighted import run,solve,Path,sys
import weighted
scope=vars(solve).copy()
code=inspect.getsource(solve.damage).replace('range(1,31)','range(1,61)')
exec(code,scope)
code=inspect.getsource(solve.step).replace('range(1,81)','range(1,161)')
exec(code,scope)
weighted.step=scope['step']
code=inspect.getsource(run)
assert code.count("'weighted_'")==2
exec(code.replace("'weighted_'","'plain_'").replace("g=1.e-6+.999999*(1.-dq)**2","g=np.ones_like(dq)"),vars(weighted))
weighted.run(Path(sys.argv[1]),'diffuse',sys.argv[2])
