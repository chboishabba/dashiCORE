"""Host-only exact descriptor requirements; independent expected span fixtures."""
from gpu_dashi_descriptor_admission import spans,fp_spans,admit,MASK

# Values that are not used for addressing are placeholders, not field or
# amplitude certificates. Extents below are in physical u32 words.
def fixtures():
    z=lambda n:[0]*n
    n=12;roots=z(n);idx=list(range(n));meta=z(4)+idx
    yield "ntt_tiled",(n,1,2,257),n,roots,meta,{0:n,1:n,2:n,3:16}
    yield "ntt_tiled",(n,1,2,257|8192),n,roots,meta,{0:24,1:12,2:12,3:16}
    yield "ntt_tiled",(n,1,2,257|2048),n,roots,meta+[7],{0:7,1:12,2:12,3:17}
    yield "ntt_tiled",(n,1,2,257|4096),n,roots,meta+z(n),{0:12,1:12,2:12,3:28}
    image=[MASK,0,MASK,1]+[MASK]*8
    yield "ntt_tiled",(n,1,2,257|16384),n,roots,meta+image,{0:2,1:12,2:12,3:28}
    yield "ntt_tiled",(n,1,2,1|32768),2,roots,meta+image+[1,2],{0:12,1:2,2:12,3:30}
    yield "ntt_two_forward",(n,1,2,257),24,roots,meta+[5,7],{0:12,1:24,2:12,3:18}
    dual=z(8)+idx+[5,7]
    yield "ntt_dual",(n,1,2,257),48,z(24),dual,{0:12,1:48,2:24,3:22}
    yield "ntt_dual",(n,1,2,257|65536),24,z(24),dual,{0:48,1:24,2:24,3:20}
    yield "ntt_fold",(5,17,16,0),5,[0],None,{0:9,1:5}
    yield "ntt_spectral_cut",(12,3,2,0),3,[17,0,2,3,11],None,{0:24,1:3,2:5}
    yield "dual_crt_signed",(8,7,0,0),32,z(6),None,{0:16,1:32,2:6}
    yield "dual_crt_group",(8,7,0,0),16,z(6),None,{0:16,1:16,2:2}
    yield "carry_init_status",(257,0,0,0),1036,[0],None,{0:1028,1:1036}
    for kind in ("carry_scan_status","carry_summary_status"):
        yield kind,(259,256,0,0),1036,[0],None,{0:1036,1:1036}
    yield "carry_block_status",(259,0,0,0),1036,[0],None,{0:1036,1:1036,2:8}
    yield "carry_emit_status",(259,0,0,0),260,[0],None,{0:1036,1:260}
    yield "carry_emit_blocks_status",(259,2,0,0),260,[0],None,{0:1036,1:260,2:8}
    yield "extension_project",(8,65,2,2),32,[17,64,1,65],None,{0:1040,1:32,2:4}
    yield "extension_project",(243,81,2,0),486,[17,64,0,81,3,1,81],None,{0:19683,1:486,2:7}
    yield "extension_join",(16,2,17,0),16,[0],None,{0:32,1:16}
    for kind,ops in (("extension_consume",1),("extension_product_consume",2)):
        yield kind,(8,3,1,0),3,z(8),[17,0,8,1,1,0,1,2],{0:8*ops,1:3,2:8,3:8}
        yield kind,(243,3,1,0),3,z(243),[17,0,243,0,3,0,0,0,3,27,2],{0:243*ops,1:3,2:243,3:11}
    yield "refine_field_project",(3,243,81,2),6,[17,64,0,81,3,1,81,0,2,242],None,{0:19683,1:6,2:10}
    t=[1,2,4,2,4,3,9,1,3,1]+z(8)
    yield "fibre_project",(27,3,9,3),72,t,z(243),{0:14,1:72,2:18,3:243}
    yield "refine_tensor_project",(2,3,9,3),54,t[:10]+[0,1],z(243),{0:14,1:54,2:12,3:243}
    # Two parents; noncontiguous siblings; last child of each omitted.
    meta=[0,1,0,1,0,1]+[0,2,1,3,MASK,MASK]+[0,3,6]+[0,2,4,1,3,5]
    yield "refine_finish",(6,2,9,0),54,meta,None,{0:72,1:54,2:21,3:18}
    yield "fibre_join",(6,3,0,0),12,[0],None,{0:36,1:12}
    yield "fibre_consume",(3,2,4,0),4,[0,0,0,3,0,0],z(243),{0:24,1:4,2:6,3:243}
    yield "fibre_cached_consume",(3,2,0,0),4,z(8),z(243),{0:27,1:4,2:8,3:243}
    yield "swar_phase",(257,5,64,3),30,z(20),z(243),{0:129,1:30,2:20,3:243}
    yield "swar_phase_reduce",(5,3,0,0),10,[0],None,{0:30,1:10}
    yield "packed_tensor_first",(9,17,0,0),162,z(18),z(243),{0:5,1:162,2:18,3:243}
    yield "eisenstein_tiled",(27,3,2,1),54,z(3),z(3),{0:54,1:54,3:3}
    yield "spectral_delta",(81,5,3,0),6,z(3),None,{0:11,1:6,2:3}
    yield "spectral_successor",(81,5,3,0),6,z(3),None,{0:14,1:6,2:3}
    yield "fibre_edit",(27,5,0,0),27,[0],None,{0:38}
    yield "fibre_edit_both",(27,5,0,14),27,[0],None,{0:49,1:14}
    yield "c9_crt",(9,0,0,0),9,z(11),z(11),{0:9,1:9,3:11}
    yield "c9_rank",(9,0,0,0),81,z(243),z(18),{0:5,1:81,2:243,3:18}
    yield "c9_rank_bounded",(9,0,0,0),18,z(243),z(18),{0:5,1:18,2:243,3:18}
    yield "packed_eisenstein",(3,65,4,0),8,z(24),None,{0:6,1:8,2:24}
    yield "rank20_eisenstein",(4,65,4,0),8,z(16),z(243),{0:4,1:8,2:16,3:243}
    yield "geometric_eisenstein",(5,9,4,0),8,z(12),z(243),{0:5,1:8,2:12,3:243}
    yield "crt_shell_project",(3,2,4,17),6,[17],None,{0:6,1:6}
    # n=3: DC singleton + three length-one scalar shell products.
    mt=[17,0,0,3,0]
    a=len(mt);mt+=[2,1,1,1,0,256,0,4,0,0,0,1,1,8,1,1,1,0,256,0,4,2,1,1,3,1]
    yield "crt_shell_ntt",(a,2,8,0),8,[1],mt,{0:6,1:8,2:1,3:a+26}
    mt2=[17,0,0,3,0];a=len(mt2);mt2+=[1,1,1,1,0,768,0,4,0,0,0,1,1,4,1,1,1,0,768,0,4,2,1,1,3,1]
    yield "crt_shell_ntt",(a,2,4,1),4,[1],mt2,{0:8,1:4,2:1,3:a+26}
    yield "crt_shell_finish",(3,2,2,0),3,[17,0,1,0,1,1,1],None,{0:4,1:3,2:7}
    yield "crt_shell_restore",(3,0,0,0),3,z(3),None,{0:3,1:3,2:3}

def fp_fixtures(w):
    z=lambda n:[0]*n
    yield "affine",(5,),5,[0,1,MASK,2,MASK],z(5),{0:3*w,1:5*w,2:5,3:5*w}
    yield "gather",(3,),3,[1,3,0],None,{0:4*w,1:3*w,2:3}
    yield "first",(12,3,3,0),12,z(12),list(range(12)),{0:12*w,1:12*w,2:12*w,3:12}
    yield "first",(12,3,3,2),12,z(12),[i|((i+1)<<16) for i in range(0,12,2)],{0:12*w,1:12*w,2:12*w,3:6}
    for k in ("stage","butterfly"):
        yield k,(12,12,4,0),12,z(12),None,{0:12*w,1:12*w,2:12*w}
    yield "fused",(12,1,0x12,2|256),12,z(12),list(range(12)),{0:12*w,1:12*w,2:12*w,3:12}
    yield "tiled",(12,2,0x12,2),12,z(12),None,{0:12*w,1:12*w,2:12*w}
    yield "tiled",(16,1,0x33,2|256|2048|8192),17,z(16),list(range(1,17)),{0:17*w,1:17*w,2:16*w,3:16}
    yield "tiled",(16,1,0x33,2|256|2048|4096),17,z(32),list(range(16)),{0:17*w,1:17*w,2:32*w,3:16}
    yield "batch_tiled",(12,2,0x12,2),36,z(12),None,{0:36*w,1:36*w,2:12*w}
    yield "selected",(2,3,0,12),2,z(12),[0,1,2,3,4,5,0,2,4,6,8,11],{0:6*w,1:2*w,2:12*w,3:12}

def main():
    positive=negative=0;kinds=set()
    def refused(fn):
        nonlocal negative
        try:fn()
        except ValueError:negative+=1;return
        raise AssertionError("expected refusal")
    def check(kind,req,want):
        nonlocal positive
        assert req==want,(kind,req,want)
        kinds.add(kind);infos=[(str(i),4*want.get(i,1)) for i in range(4)]
        assert admit(kind,infos,req,1<<32);positive+=1
        for i,n in req.items():
            bad=infos.copy();bad[i]=(bad[i][0],4*n-1);refused(lambda:admit(kind,bad,req,1<<32))
        writes={0} if kind=="fibre_edit" else {0,1} if kind=="fibre_edit_both" else {1,2} if kind=="carry_block_status" else {1}
        for i in req:
            for j in req:
                if i<j and (i in writes or j in writes):
                    bad=infos.copy();bad[j]=(bad[i][0],bad[j][1]);refused(lambda:admit(kind,bad,req,1<<32))
    for k,p,o,t,m,w in fixtures():check(k,spans(k,p,o,t,m),w)
    for size in (2,4):
        for k,p,o,t,m,w in fp_fixtures(size):check(k,fp_spans(k,p,o,t,m,size),w)
    assert not admit("new",[(i,4) for i in range(4)],None,128)
    refused(lambda:spans("ntt_tiled",(12,1,2,257),12,[0]*12,[0]*4+[12]*12))
    refused(lambda:spans("carry_emit_blocks_status",(259,1,0,0),260,[0]))
    refused(lambda:spans("fibre_project",(27,3,9,3),72,[1,2,4,3,0]+[0]*13,[0]*243))
    refused(lambda:spans("refine_finish",(6,2,9,0),54,[0,1,0,1,0,1]+[0,2,1,3,4,5]+[0,3,6]+[0,2,4,1,3,5]))
    print(dict(shader_kinds=len(kinds),positive=positive,refusals=negative))
if __name__=="__main__":main()
