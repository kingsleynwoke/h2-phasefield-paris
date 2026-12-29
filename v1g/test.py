from study import compare,keys
from copy import deepcopy
cases={k:dict(state='TURN',accepted=[None],replayed=1,peak=dict(force=500.,d=.75),valley2=dict(dmax=.62)) for k in keys}
arch={k:dict(state='TURN',accepted_count=1,replayed=1,peak=dict(force=525.,d=.71),valley2=dict(dmax=.6)) for k in ['h4_up','h4_down']}
assert compare(cases,arch)['state']=='SCREEN_MET'
for region,prop,change in [('peak','d',.021),('valley2','dmax',.021),('peak','force',5.)]:
 for d in [8,16]:
  z=deepcopy(cases);z[f'h{d}_up'][region][prop]+=change
  ans=compare(z,arch)
  assert ans['state']=='REVIEW' and not ans['orientation'][f'h{d}_{region}_{prop}']['ok']
z=deepcopy(cases);z['h16_down']['state']='REVIEW'
assert compare(z,arch)['state']=='REVIEW'
z['h16_down']['state']='INCOMPLETE'
assert compare(z,arch)['state']=='INCOMPLETE'
assert compare({},arch)['state']=='INCOMPLETE'
print('V1G decision checks passed')
