"""Synthetic decision tests, never use as simulation inputs."""
from spatial_r1 import compare,name,keys
from copy import deepcopy
cases={name(*key):dict(state='TURN',accepted=[None],replayed=1,peak=dict(force=500.,d=.75),valley2=dict(dmax=.62)) for key in keys}
assert compare(cases)['state']=='SCREEN_MET'
for region,prop,change in [('peak','d',.021),('valley2','dmax',.021),('peak','force',5.)]:
 for d in [4,6]:
  z=deepcopy(cases);z[name(d,'up')][region][prop]+=change
  ans=compare(z)
  assert ans['state']=='REVIEW'
  assert not ans['orientation'][f'h{d}_{region}_{prop}']['ok']
z=deepcopy(cases);z['h2_down']['peak']['force']+=20.
assert compare(z)['state']=='SCREEN_MET'
z=deepcopy(cases);z['h6_down']['state']='REVIEW'
assert compare(z)['state']=='REVIEW'
z['h6_down']['state']='INCOMPLETE'
assert compare(z)['state']=='INCOMPLETE'
assert compare({})['state']=='INCOMPLETE'
print('V1F decision checks passed')
