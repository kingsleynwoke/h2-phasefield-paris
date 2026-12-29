"""Optional cross-check with the user's own renderings. No source PDFs required by check.py."""
import numpy as np
from PIL import Image
from pathlib import Path
import sys
w=Path(sys.argv[1])
a=np.array(Image.open(w/'fig6.png').convert('L'))
assert a.shape==(1716,1356)
# The first row with a median darker than 185 over five interior columns.
# Require next row to be dark to avoid detecting a line on the ordinate.
v=[]
for i in [447,530,660,745,876,959]:
 r=np.median(a[:,i-2:i+3],axis=1)
 v.append(next(y for y in range(967,1010) if r[y]<185 and r[y+1]<110))
print(v)
assert v==[993,995,987,981,985,978]
r,g,b=np.asarray(Image.open(w/'conn.png').convert('RGB')).astype(int).transpose(2,0,1)
for name,mask in [('H',(b>175)&(b-r>115)),('Air',(r<100)&(g<100)&(b<100))]:
 j,i=np.where(mask[1000:1190,593:767]);l,h=int(i.min()+593),int(i.max()+593)
 print(name,l,h,[10*2**((k-609)/112) for k in [l,h]])
