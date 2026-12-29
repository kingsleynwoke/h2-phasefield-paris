"""Companion inverse solves in nominal reference force units. Use after diagnose.py replay and both reference searches."""
import sys,json,inspect
from pathlib import Path
src,drive,out=map(Path,sys.argv[1:4])
sys.path.insert(0,str(src.resolve()/'v1d'))
from pair import *
import path
def read(p):return json.loads(p.read_text())
m=Model(*mesh());m.fe=Mechanics(m);m.fe.check(m)
with np.load(out/'old.npz') as z:prior=[tuple(z[c+str(j)] for c in 'udh') for j in (0,1)]
F0=read(drive/'t00105.json')['key']['force'];F1=read(drive/'t00106.json')['key']['force']
old=prior[1];idx=int(old[1].argmax())
def search(n):
 # Adapt V1B reference inverse equations to member k with frozen A.
 code=inspect.getsource(path.advance)
 for a,b0 in [('mechanical(m,1.,old,P*p,True','mechanical(m,k,old,P*p,False'),('damage(m,1.,w','damage(m,k,w'),('abs(v-u).max()','abs(v-u).max()*k'),('/units','*(k**model.power)/units'),('state,info,P*p,1.)','state,info,P*p,k)')]:
  assert code.count(a)==1;code=code.replace(a,b0)
 ns=dict(vars(path),model=model,k=k)
 exec(code,ns)
 samples=[]
 def attempt(inc):
  r,sol=ns['advance'](m,old,idx,F0,inc)
  write(out/f'comp{n}_{len(samples)}.json',r)
  assert r['converged']
  info=r['info'];info.update(damage=r['trace'][-1]['projected'],change=r['trace'][-1]['change'])
  e=r['load']-F1;samples.append((inc,e))
  print(n,inc,e,flush=True)
  return sol,r['info'],e
 for x in read(out/f'root{n}.json')['bracket']:attempt(x[0])
 for it in range(10):
  (l,a),(r,b0)=next((x,y) for x,y in zip(sorted(samples),sorted(samples)[1:]) if x[1]*y[1]<0)
  inc=l-a*(r-l)/(b0-a)
  if len(samples)>=3:
   x,y=np.array(sorted(samples,key=lambda v:abs(v[1]))[:3]).T
   real=[float(t.real) for t in np.polynomial.Polynomial.fit(x,y,2).roots() if np.isreal(t) and l<t.real<r]
   if len(real)==1:inc=real[0]
  sol,info,e=attempt(inc)
  if abs(e)<1e-8:
   s,ck=replay_one(m,old,sol[0],sol[1],F1,k,False,info)
   assert np.array_equal(s[2],sol[2]) and np.array_equal(old[2][:,:,8],sol[2][:,:,8])
   assert ck['mechanical']<1e-10 and ck['projected']<1e-9 and abs(info['reaction']*k-F1)/P<1e-8
   write(out/f'paired{n}.json',dict(control=sol[1][idx],idx=idx,error=e,info=info,checks=ck))
   np.savez(out/f'paired{n}.npz',u=sol[0],d=sol[1],h=sol[2])
   return
 raise RuntimeError('No verified root')
if sys.argv[4]!='compare':search(int(sys.argv[4]));sys.exit()
def state(name):
 with np.load(out/(name+'.npz')) as z:return tuple(z[c] for c in 'udh')
matrix={}
for i in range(2):
 for j in range(2):
  new=[state(f'root{i}'),state(f'paired{j}')]
  info=[read(out/f'root{i}.json')['check'],read(out/f'paired{j}.json')['info']]
  diff=differences(m,prior,new,info)
  matrix[str(i)+str(j)]=diff
  print(i,j,max(diff.values()),max(diff,key=diff.get),diff['d'])
write(out/'matrix.json',matrix)
assert all(max(matrix[x].values())<1.e-5 for x in ['00','11'])
