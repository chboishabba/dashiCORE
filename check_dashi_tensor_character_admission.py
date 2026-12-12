"""Canonical packed tensor character admission; host only."""
from dataclasses import replace
import numpy as np
from gpu_dashi_metadata_admission import check_metadata
from gpu_dashi_swar_pipeline import compile_swar,compile_packed_dense
from gpu_dashi_geometric_tensor import compile_geometric
from gpu_dashi_fourier_plan import readonly

def main():
    good=bad=0
    def accept(op):
        nonlocal good
        assert check_metadata(op,set());good+=1
    def refuse(op,table=None,params=None):
        nonlocal bad
        o=replace(op,table=readonly(np.asarray(table,dtype=np.uint32)) if table is not None else op.table,
                  params=params if params is not None else op.params)
        try:check_metadata(o,set())
        except ValueError:bad+=1;return
        raise AssertionError("admitted malformed character "+op.kind)
    for depth in range(2,13):
        n=3**depth
        ks=tuple(sorted({0,1,2,8,n-1,n//2}))
        for compiler,width in ((compile_geometric,3),(compile_swar,4)):
            op=compiler(depth,ks).ops[0];accept(op)
            t=op.table.copy();t[:2]=0;refuse(op,t)
            t=op.table.copy();t[width:2*width]=t[:width];refuse(op,t)
            t=op.table.copy();t[2]=1<<(depth-2) if width==4 else 3**(depth-2)
            if width==4:t[3]=0
            refuse(op,t)
            params=list(op.params);params[0 if width==4 else 1]=2;refuse(op,params=tuple(params))
        op=compile_packed_dense(depth,998244353).ops[0];accept(op)
        t=op.table.copy();t[:2]=t[2:4];refuse(op,t)
    print(dict(positive=good,refusals=bad))
if __name__=="__main__":main()
