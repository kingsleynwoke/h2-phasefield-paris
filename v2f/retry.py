"""Repeat using the previous converged displacement as a predictor only on failure."""
from region import *
original=solve.mechanical
last=None
def retry(z,scale,old,force,fat,u,d):
 global last
 try:
  result=original(z,scale,old,force,fat,u,d)
 except m.Retry as exc:
  print('Rejected zero start',str(exc),flush=True)
  if last is None:raise
  guess,prior=last
  for parts in (1,4,16):
   v=guess.copy()
   try:
    for i in range(1,parts+1):
     target=d if i==parts else prior+(i/parts)*(d-prior)
     result=original(z,scale,old,force,fat,v,target)
     v,h,info=result
     assert np.max(abs(h[:,:,:5]))==0 and info['local']<1e-9 and info['mechanical']<1e-10
     assert abs(info['reaction']/force-1)<.002
    print('Recovered at',parts,'subdivisions',flush=True)
    break
   except m.Retry as err:print('Retry failed',parts,str(err),flush=True)
  else:raise m.Retry('unresolved mechanical start')
 last=(result[0].copy(),d.copy())
 return result
solve.mechanical=retry
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),16,'up')
