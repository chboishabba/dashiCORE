"""Independent point-scoring oracle for the synthetic acceptance harness."""
import numpy as np
SHAPES=((0,4,7),(0,3,7),(0,3,6),(0,4,8),(0,2,7),(0,5,7),(0,4,7,10),(0,4,7,11),(0,3,7,10),(0,3,7,11),(0,3,6,10),(0,3,6,9),(0,4,7,9),(0,3,7,9),(0,2,4,7,10),(0,2,4,7,11),(0,2,3,7,10))
T=np.array([[int((p-r)%12 in s) for p in range(12)] for r in range(12) for s in SHAPES])
MASK=T@(1<<np.arange(12))
def exact_masks(c):
    if max(c)==0:return set()
    occ=np.minimum(1,c/max(c)/.3);v=np.abs(T-occ).sum(1)
    return set(map(int,MASK[v<=min(v)+1e-9]))
