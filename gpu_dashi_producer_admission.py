"""Exact initialized-prefix dataflow for the original native plan routes.

Allocation capacity is not initialization. Each ordinary stage consumes a
prefix proved by its producer, then replaces its destination's logical
prefix. Immutable metadata and carry summary routes are explicit. Private
graph imports are declarations, not physical initialization receipts.
"""
from gpu_dashi_descriptor_admission import spans,fp_spans,need

def writers(kind):
    return {0} if kind=="fibre_edit" else {0,1} if kind=="fibre_edit_both" else {1,2} if kind=="carry_block_status" else {1}

def requirements(op,item_words,integer):
    return spans(op.kind,op.params,op.n,op.table,op.phase) if integer else fp_spans(op.kind,op.params,op.n,op.table,op.phase,item_words)

def check_flow(ops,routes,initial,final,output_words,item_words,integer,imports=None):
    """Keys identify logical buffer owners; values are initialized u32 words.

    imports maps (stage,binding) to (owner-key,declared-prefix). External
    data are checked against the declared prefix here, not a fence receipt.
    """
    imports=imports or {}
    state=dict(initial);receipts=[]
    need(len(ops)==len(routes),"route count")
    for i,(op,(src,dst,aux)) in enumerate(zip(ops,routes)):
        req=requirements(op,item_words,integer)
        need(req is not None,"unadmitted flow stage: "+op.kind)
        write=writers(op.kind)
        readwrite={0} if op.kind in ("fibre_edit","fibre_edit_both") else set()
        keys={0:src,1:dst}
        if aux>=0:keys[2]=aux
        for binding in req:
            if (i,binding) in imports:
                key,extent=imports[i,binding]
                keys[binding]=key
                if binding not in write or binding in readwrite or op.kind=="fibre_edit_both":
                    state.setdefault(key,extent)
                    need(req[binding]<=extent,"inconsistent imported prefix")
            if binding not in keys:
                # Metadata is immutable and available in full after upload.
                need(binding not in write,"missing output route")
                a=op.table if binding==2 or op.phase is None else op.phase
                need(a.nbytes>=4*req[binding],"metadata prefix: "+op.kind)
            elif binding not in write or binding in readwrite:
                need(state.get(keys[binding],0)>=req[binding],
                     "uninitialized producer prefix: "+op.kind+":"+str(binding))
        for binding in write:
            need(binding in req and binding in keys,"missing writer span")
            key=keys[binding]
            # Sparse writes preserve an already initialized prefix. Fine
            # edits replace individual words, not the entire imported input.
            if op.kind in ("fibre_edit","fibre_edit_both"):
                if binding==1:need(state.get(key,0)>=req[binding],"uninitialized fine edit target")
            else:state[key]=req[binding]
        receipts.append((op.kind,tuple(sorted(req.items()))))
    if final is not None:need(state.get(final,0)>=output_words,"uninitialized final result")
    return tuple(receipts),state
