"""Artificial decision boundaries, never used as specimen data."""
from study import decision,PLAN
def sample():
    rows={}
    for d,side in PLAN:
        info=dict(d=0.,d_max=0.,A=0.,mean=0.,load=100.)
        obs={p:dict(info) for p in ('preload','switch','turn')}
        rows[f'h{d}_{side}']=dict(state='PAIR',observations=obs)
    return rows
if __name__=='__main__':
    rows=sample()
    assert decision(rows)['state']=='SCREEN_MET'
    rows['h2_down']['observations']['turn']['d']=.2
    assert decision(rows)['state']=='SCREEN_MET'
    for stage in ['turn','switch']:
        rows=sample()
        rows['h6_up']['observations'][stage]['d']=.02
        assert decision(rows)['state']=='REVIEW'
    rows=sample()
    for d in (2,4,6): rows[f'h{d}_down']['observations']['turn']['load']=101.
    assert decision(rows)['state']=='REVIEW'
    rows=sample()
    rows['h4_up']['state']='REVIEW'
    assert decision(rows)['state']=='REVIEW'
    del rows['h4_up']
    assert decision(rows)['state']=='INCOMPLETE'
    print('Synthetic decision checks passed')
