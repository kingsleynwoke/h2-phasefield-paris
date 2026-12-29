"""Iteration sensitivity only. Keep the failed weighted test. Double the two
iteration caps on the diffuse cases once, changing no residual or step tolerance.
Use a private process so the original solver remains unchanged."""
import inspect
from weighted import run,solve,Path,sys
import weighted
def longer(f,before,after,space):
 source=inspect.getsource(f)
 assert source.count(before)==1
 exec(source.replace(before,after),space)
 return space[f.__name__]
scope=vars(solve).copy()
scope['damage']=longer(solve.damage,'range(1,31)','range(1,61)',scope)
# The unloading law is temporarily installed in solve.material, which the
# original mechanical function reads from its own module globals.
weighted.step=longer(solve.step,'range(1,81)','range(1,161)',scope)
code=inspect.getsource(run)
assert code.count("'weighted_'")==2
exec(code.replace("'weighted_'","'budget_'"),vars(weighted))
weighted.run(Path(sys.argv[1]),'diffuse',sys.argv[2])
