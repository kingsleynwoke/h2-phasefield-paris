# Translation control and grid phase

Before evaluating the translation test, set 4096 equal starting phases over [0,h). Include an independent check using x_i minus ell times erfcinv(d_i) squared for the first node with d_i strictly between 0 and 1. This inverse must recover prescribed translations to 1e-10 mm. This is a manufactured-solution control. It assumes the unloaded semi-infinite trace exactly, so no calibrated crack length follows from applying it to loaded states.

For the loaded specimen, compare apparent shifts at four fixed physical locations shared by both meshes (x-a equal to 0.125, 0.25, 0.375 and 0.5 times ell). Record the range from the inverse trace. Failure of common translation of this shape should be distinguished from failure of discretisation. Never substitute this inverse for the measured crack position. The moving tip need not have this shape.
