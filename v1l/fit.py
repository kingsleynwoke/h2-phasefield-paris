"""One-parameter proxy from a published tensile pair."""
import math
from scipy.optimize import brentq
E,Y,UTS=210000.,509.,609.
def tensile(n):
 def s(p):return Y*(1+p*E/Y)**n
 p=brentq(lambda p:n*(1-s(p)/E)-p-Y/E,0,1)
 return p,s(p),s(p)*math.exp(-p-s(p)/E)
exponent=brentq(lambda n:tensile(n)[2]-UTS,.01,.3)
assert abs(tensile(exponent)[2]-UTS)<1.e-7
if __name__=='__main__':print(exponent,tensile(exponent))
