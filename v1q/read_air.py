"""Exploratory screen. Run with stock Python 3. No solver fit."""
import csv,math,itertools
from pathlib import Path
src=[
 ('modern_X52','10B',670,998,1101,1367,[1287.5,1274,1262.5,1251.5]),
 ('X70A','10C',205,531.5,155,419,[341,327.5,315.5,305]),
 ('X70A','12',212,559,742.5,1025.5,[942.5,927.5,914.5,903.5])]
def rate(y,t,b):
 return 10**(-6+4*(b-y)/(b-t))
out=[]
for heat,panel,left,right,top,bottom,trace in src:
 for dk,y in zip((14,16,18,20),trace):
  x=round(left+math.log10(dk/5)*(right-left))
  old=1.03e-8*(2.78/2.38)*dk**3
  q=rate(y,top,bottom)
  variation=[rate(y+dy,top+dt,bottom+db) for dy,dt,db in itertools.product((-2,2),(-1,1),(-1,1))]
  out.append([heat,panel,dk,x,y,q,min(variation),max(variation),old,old/q,old/max(variation)])
  print(heat,panel,dk,'%.3g %.3f %.3f'%(q,old/q,old/max(variation)))
for a,b in zip(out[4:8],out[8:]):
 print('X70A 10C/12 - 1',a[2],round(a[5]/b[5]-1,5))
 assert a[2]==b[2] and max(a[6],b[6])<min(a[7],b[7])
with Path(__file__).with_name('air.csv').open('w',newline='') as f:
 w=csv.writer(f)
 w.writerow('series panel dk_MPa_sqrt_m x_pixel y_pixel air_mm_cycle perturb_low perturb_high old_reference_mm_cycle old_over_air old_over_perturb_high'.split())
 w.writerows(out)
