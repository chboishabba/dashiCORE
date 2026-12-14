"""Host-only differential for actual batched credit packet and checkpoint.
Vectorized independent direct F/T reference. No Vulkan handles or fake
device acceptance. GPU readback parity is required by supervised runner.
"""
import json
from pathlib import Path
import subprocess
import shutil
import struct
import sys
import tempfile
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from gpu_dashi_x369_packet import validate_credit_packet,validate_weld_generation_packet,validate_history_discovery_packet

def table(p):
    # Independent direct oriented F/T recurrence; no reduced formula.
    n=39366;q=np.arange(n,dtype=np.int32)
    r=np.where(q<19683,-1,1);q=q%19683
    coeff=[]
    for _ in range(9):
        coeff.append(q%3-1);q=q//3
    a,b,t,u,A,B,U,e,f=coeff
    bal=lambda v:(v+1)%3-1
    result=[]
    for i in range(p["digits"]):
        hist=p["counts"][i*36:(i+1)*36]
        loss=np.zeros(n,dtype=np.uint32)
        for x in range(3):
            h=bal(r*bal(u*bal(a+b*r*(x-1))))
            H=bal(r*bal(U*bal(A+B*r*(x-1))))
            y=bal(e+f*h)
            for k in range(3):
                loss+=(y!=k-1).astype(np.uint32)*hist[3*x+k]
            for z in range(3):
                h2=bal(r*bal(t*r*H+u*bal(a+b*r*(z-1))))
                y2=bal(e+f*h2)
                for k in range(3):
                    loss+=(y2!=k-1).astype(np.uint32)*hist[9+9*x+3*z+k]
        result.append(loss)
    return np.stack(result).astype("<u4")

def quotient(p):
    # Enumerate every ORIGINAL member independently. The observable
    # map is many-to-one and both route signs must cover all classes.
    n=39366;q=np.arange(n,dtype=np.int32)
    r=np.where(q<19683,-1,1);q=q%19683
    coeff=[]
    for _ in range(9):
        coeff.append(q%3-1);q=q//3
    a,b,t,u,A,B,U,e,f=coeff
    bal=lambda v:(v+1)%3-1
    E=bal(e+f*r*u*a);V=bal(f*u*b);J=bal(E+f*t*r*U*A);K=bal(f*t*U*B)
    classes=(E+1)+3*(V+1)+9*(J+1)+27*(K+1)
    for s in (0,19683):
        assert set(classes[s:s+19683])==set(range(81))
    result=np.zeros((p["digits"],81),dtype="<u4")
    for i in range(p["digits"]):
        hist=p["counts"][i*36:(i+1)*36]
        for j in range(81):
            q=j;v=[]
            for _ in range(4):v.append(q%3-1);q//=3
            e,vv,k,kk=v
            hits=sum(hist[3*x+int(bal(e+vv*(x-1)))+1] for x in range(3))
            hits+=sum(hist[9+9*x+3*z+int(bal(k+kk*(x-1)+vv*(z-1)))+1]
                      for x in range(3) for z in range(3))
            result[i,j]=p["transitions"]-hits
    assert np.array_equal(result[:,classes],table(p))
    return result

def main(binary,artifact_dir):
    identity="9"*64;limits=["10000000","1000000000","24"]
    def call(*args):
        q=subprocess.run([str(binary),*map(str,args)],capture_output=True,text=True,check=True,timeout=45)
        return [json.loads(s) for s in q.stdout.splitlines()]
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);src=d/"source.tokens"
        row=lambda tokens:" ".join(map(str,[len(tokens)-1,*[v for x,y in zip(tokens,tokens[1:]) for v in [x,y,*([0]*65)]]]))
        src.write_text("X369PARALLEL2 2048 384 2\n"+row([0,2,0])+"\n"+row([2047,1024])+"\n")
        p=call("parallel-credit-plan",src,2)[0]
        validate_credit_packet(p)
        assert p["digits"]==7 and p["windows"]==2 and p["transitions"]==3
        bad=dict(p,counts=p["counts"][:]);bad["counts"][0]+=1
        try:validate_credit_packet(bad)
        except ValueError:pass
        else:raise AssertionError("bad histogram accepted")
        losses=quotient(p)
        f=d/"reference.u32";f.write_bytes(losses.tobytes())
        z=call("parallel-credit-commit",src,identity,2,f,d/"batch",*limits)[0]
        assert z["tokens"]==3 and z["verified_gpu_rows"]==7*81 and z["represented_member_rows"]==7*39366 and z["windows"]==2
        # Exercise the real disjoint-range CLI, not just the additive identity.
        p0=call("parallel-credit-range-plan",src,0,1)[0]
        p1=call("parallel-credit-range-plan",src,1,2)[0]
        validate_credit_packet(p0);validate_credit_packet(p1)
        assert p0["windows"]==p1["windows"]==1
        d0=d/"delta0.u32";d1=d/"delta1.u32";c0=d/"cumulative0.u32";c1=d/"cumulative1.u32"
        d0.write_bytes(quotient(p0).tobytes());d1.write_bytes(quotient(p1).tobytes())
        call("parallel-credit-merge-range",src,0,1,"-",d0,c0)
        call("parallel-credit-merge-range",src,1,2,c0,d1,c1)
        assert c1.read_bytes()==f.read_bytes()
        merged=call("parallel-credit-commit",src,identity,2,c1,d/"merged",*limits)[0]
        assert merged["trit_loss"]==z["trit_loss"] and merged["tokens"]==z["tokens"]
        broken=bytearray(d1.read_bytes());broken[0]^=1;d1.write_bytes(broken)
        rejected=subprocess.run([str(binary),"parallel-credit-merge-range",str(src),"1","2",str(c0),
            str(d1),str(d/"rejected.u32")],capture_output=True,timeout=45)
        assert rejected.returncode!=0 and not (d/"rejected.u32").exists()
        cp=d/"batch"/z["checkpoint"]
        call("parallel-generation-plan",src,identity,cp,16,artifact_dir,*limits,0,2)
        shutil.copyfile(src,artifact_dir/"block-source.tokens")
        shutil.copyfile(cp,artifact_dir/"block-model.x369")
        e=call("parallel-eval",src,identity,cp,0,*limits)[0]
        for key in ("tokens","trit_loss","exact","invalid"):
            assert e[key]==z[key]
        assert z["original_forward_calls"]==3
        # Distinct labels on the same recurrent input must not enter
        # the cache key. First and second predictions still come from
        # the original lowered model and are independently replayed.
        repeats=d/"repeated.tokens"
        episodes=[[0,2,0],[0,2,1],[0,1,2],[0,1,2047],[2047,1024]]
        repeats.write_text("X369PARALLEL2 2048 384 100\n"+"\n".join(row(x) for x in episodes*20)+"\n")
        repeated_packet=call("parallel-credit-plan",repeats,100)[0]
        repeated_table=d/"repeated.u32"
        repeated_table.write_bytes(quotient(repeated_packet).tobytes())
        fast=call("parallel-credit-commit",repeats,identity,100,repeated_table,d/"repeated-model",*limits)[0]
        slow=call("parallel-eval",repeats,identity,d/"repeated-model"/fast["checkpoint"],0,*limits)[0]
        for key in ("tokens","trit_loss","exact","invalid"):
            assert fast[key]==slow[key]
        # Operator regression: the quotient witness previously scored
        # 60 exact tokens while the saved bank's traceback scored 80.
        # Pin the existing restore behavior, not merely the loss.
        assert (fast["tokens"],fast["trit_loss"],fast["exact"],fast["invalid"])==(180,200,80,0)
        assert fast["first_contexts"]==2 and fast["second_contexts"]==2
        assert fast["original_forward_calls"]==4
        again=call("parallel-credit-commit",repeats,identity,100,repeated_table,d/"repeated-again",*limits)[0]
        assert (d/"repeated-model"/fast["checkpoint"]).read_bytes()==(d/"repeated-again"/again["checkpoint"]).read_bytes()
        for key in ("tokens","trit_loss","exact","invalid","original_forward_calls"):
            assert again[key]==fast[key]
        # Same logical source in the compact missing-support transport.
        # Direct byte/metric equality, not a second training objective.
        compact=d/"compact.tokens"
        payload=b"X369PARALLEL2M 2048 384 100\n"+b"".join(
            struct.pack("<B"+"H"*len(x),len(x)-1,*x) for x in episodes*20)
        compact.write_bytes(payload)
        assert call("parallel-credit-plan",compact,100)[0]==repeated_packet
        compact_result=call("parallel-credit-commit",compact,identity,100,repeated_table,d/"compact-model",*limits)[0]
        for key in ("tokens","trit_loss","exact","invalid","original_forward_calls"):
            assert compact_result[key]==fast[key]
        assert (d/"compact-model"/compact_result["checkpoint"]).read_bytes()==(d/"repeated-model"/fast["checkpoint"]).read_bytes()
        ordinary=call("parallel-eval",compact,identity,d/"compact-model"/compact_result["checkpoint"],0,*limits)[0]
        for key in ("tokens","trit_loss","exact","invalid"):
            assert ordinary[key]==fast[key]
        offset=payload.index(b"\n")+1
        for bad in (payload[:-1],payload+b"\x00",payload[:offset]+b"\x03"+payload[offset+1:],
                    payload[:offset+1]+b"\xff\xff"+payload[offset+3:]):
            compact.write_bytes(bad)
            q=subprocess.run([str(binary),"parallel-credit-plan",str(compact),"100"],capture_output=True,timeout=45)
            assert q.returncode!=0
        # Development labels must not change the learned contextual
        # receiver or any free-running sample. Same input seeds, different
        # terminal targets, same training prefix and checkpoint.
        dev=d/"quality-dev.tokens"
        dev.write_text("X369PARALLEL2 2048 384 4\n"+"\n".join(row(x) for x in ([0,2,0],[0,1,2],[2047,1024],[2,0,1]))+"\n")
        model_path=d/"repeated-model"/fast["checkpoint"]
        audit,quality,joint,projected=call("parallel-quality",repeats,dev,identity,model_path,*limits)
        base=call("parallel-eval",dev,identity,model_path,0,*limits)[0]
        assert quality["tokens"]==base["tokens"]==7 and quality["native_exact"]==base["exact"]
        assert quality["native_invalid"]==base["invalid"] and quality["candidate_invalid"]==0
        assert quality["train_candidate_exact"]>=quality["train_native_exact"]
        assert quality["candidate_completed"]==quality["prompt_count"]==3
        assert sum(quality["selection_counts"])==7
        dev.write_text("X369PARALLEL2 2048 384 4\n"+"\n".join(row(x) for x in ([0,2,2047],[0,1,0],[2047,0],[2,0,2047]))+"\n")
        _,changed,joint_changed,projected_changed=call("parallel-quality",repeats,dev,identity,model_path,*limits)
        assert changed["samples"]==quality["samples"]
        assert joint["train_exact"]>=joint["train_majority_exact"]
        assert joint["train_native_exact"]==fast["exact"]
        assert joint["development_invalid"]==0 and joint["reset_domain_admissible"]
        assert joint["development_tokens"]==7 and joint["development_native_exact"]==base["exact"]
        assert joint["unseen_context_tokens"]==2
        assert joint["maximum_reset_output"]<2048 and joint["maximum_two_token_output"]<2048
        assert joint_changed["classes"]==joint["classes"] and joint_changed["samples"]==joint["samples"]
        assert changed["train_candidate_exact"]==quality["train_candidate_exact"]
        assert projected["tokens"]==7 and projected["invalid"]==0
        assert projected["backoff_exact"]==audit["evaluation"]["two_token_backoff_exact"]
        assert projected["unseen_context_tokens"]==2
        assert projected_changed["samples"]==projected["samples"]
        assert projected_changed["selected_current_fibres"]==projected["selected_current_fibres"]
        assert projected["internal_validation_selected_exact"]>=projected["internal_validation_backoff_exact"]
        # A genuinely unseen previous-token fibre with a planted
        # cross-digit categorical relationship. Selection sees only
        # internal training groups; the external contexts never fit it.
        planted=d/"planted.tokens";external=d/"planted-dev.tokens"
        label=lambda p:p%3+3*(p//9%3)
        planted.write_text("X369PARALLEL2 2048 384 324\n"+"\n".join(
            row([p,1000,label(p)]) for p in range(81) for _ in range(4))+"\n")
        external.write_text("X369PARALLEL2 2048 384 162\n"+"\n".join(
            row([p,1000,label(p)]) for p in range(81,243))+"\n")
        packet=call("parallel-credit-plan",planted,324)[0]
        planted_table=d/"planted.u32";planted_table.write_bytes(quotient(packet).tobytes())
        z0=call("parallel-credit-commit",planted,identity,324,planted_table,d/"planted-model",*limits)[0]
        _,_,_,p0=call("parallel-quality",planted,external,identity,d/"planted-model"/z0["checkpoint"],*limits)
        assert p0["tokens"]==p0["unseen_context_tokens"]==324
        assert p0["selected_current_fibres"]==1 and p0["refined_predictions"]==162
        assert p0["exact"]==324 and p0["backoff_exact"]==180
        assert p0["internal_validation_selected_exact"]==56 and p0["internal_validation_backoff_exact"]==4
        # Separate inference checkpoint and packed F/T continuation.
        # No old V2 checkpoint reinterpretation or training stream on reopen.
        hist=d/"history.tokens";hist_dev=d/"history-dev.tokens";frozen=d/"history-model.x369"
        def history_wire(rows):
            return f"X369HISTORY1 81 {len(rows)} 5\n".encode()+b"".join(
                struct.pack("<I5H",g,*r) for g,r in rows)
        hist.write_bytes(history_wire([(g,[a,b,70,71,10+a+3*b])
            for g in range(8) for a in range(3) for b in range(3)]))
        hist_dev.write_bytes(history_wire([(100,[9,10,70,71,13]),(101,[11,9,70,71,12])]))
        expected=call("history-quality",hist,hist_dev,*limits)[0]
        old,live=call("history-persist-quality",hist,hist_dev,identity,frozen,*limits)
        assert old==expected and live["tokens"]==live["packed_ft_parity_tokens"]==8
        assert live["exact"]==old["exact"] and live["reopened_row_states"]==2
        assert live["projected_state_parity_tokens"]==8
        assert live["retained_history_sites"]<live["full_history_sites"]==40
        ages=live["last_live_lag_by_digit"]
        assert len(ages)==4 and all(1<=v<8 for v in ages)
        assert max(ages)==live["last_live_presence_lag"]
        assert live["retained_history_sites"]==sum(v+1 for v in ages)+max(ages)+1
        assert live["samples"]==old["samples"]
        hist.unlink()
        assert call("history-reopen-quality","-",hist_dev,identity,frozen,*limits)==[old,live]
        for invalid in ("a"*64,):
            q=subprocess.run([str(binary),"history-reopen-quality","-",str(hist_dev),invalid,str(frozen),*limits],
                capture_output=True,timeout=45)
            assert q.returncode!=0
        # Event memory: same last eight lexical inputs, distinct older
        # source tokens. Fit and validation group IDs are disjoint.
        event=d/"event.tokens";event_dev=d/"event-dev.tokens"
        def event_wire(rows):
            return f"X369HISTORY1 81 {len(rows)} 10\n".encode()+b"".join(
                struct.pack("<I10H",g,*r) for g,r in rows)
        event.write_bytes(event_wire([(g,[3*a,70,71,72,73,74,75,76,77,10+a])
            for g in range(20) for a in range(3) for _ in range(4)]))
        event_dev.write_bytes(event_wire([(100+a,[27+3*a,70,71,72,73,74,75,76,77,10+a])
            for a in range(3)]))
        evt=call("history-event-quality",event,event_dev,*limits)[0]
        assert evt["packed_ft_parity_tokens"]==evt["tokens"]==27
        assert evt["selected_fibres"]>=1 and evt["active_event_banks"][0]
        assert evt["older_context_tokens"]==evt["older_context_exact"]==3
        assert evt["gate_gain"]>evt["gate_loss"]
        assert evt["exact"]+evt["geometry_loss"]==evt["geometry_exact"]+evt["geometry_gain"]
        assert evt["exact"]+evt["suffix_loss"]==evt["long_suffix_exact"]+evt["suffix_gain"]
        confirmed=call("history-event-confirmed-quality",event,event_dev,*limits)[0]
        assert confirmed["confirmation_asset_counts"]==[4,4,12]
        assert confirmed["packed_ft_parity_tokens"]==confirmed["tokens"]==27
        assert confirmed["older_context_exact"]==confirmed["older_context_tokens"]==3
        assert confirmed["confirmed_leaves"]<confirmed["proposed_leaves"]
        assert confirmed["confirmation_gain"]>confirmed["confirmation_loss"]
        assert confirmed["exact"]+confirmed["suffix_loss"]==confirmed["long_suffix_exact"]+confirmed["suffix_gain"]
        fusion=call("history-fusion-quality",event,event_dev,*limits)[0]
        weld=call("history-weld-quality",event,event_dev,*limits)[0]
        assert weld["tokens"]==weld["packed_ft_parity_tokens"]==27
        assert weld["confirmed_event_exact"]==confirmed["exact"]
        assert weld["fusion_exact"]==fusion["exact"]
        assert weld["event_repeated_state_prompts_128"]==confirmed["repeated_state_prompts_128"]
        assert weld["event_unique_token_sum_128"]==confirmed["unique_token_sum_128"]
        assert weld["exact"]+weld["weld_vs_event_loss"]==weld["confirmed_event_exact"]+weld["weld_vs_event_gain"]
        assert weld["exact"]+weld["weld_vs_fusion_loss"]==weld["fusion_exact"]+weld["weld_vs_fusion_gain"]
        assert weld["base_weld_vs_event_gain"]+weld["base_weld_vs_event_loss"]<=weld["fusion_on_event_idle"]
        assert weld["exact"]+weld["recursive_loss"]==weld["base_weld_exact"]+weld["recursive_gain"]
        assert weld["older_context_exact"]==3
        combined=d/"combined.x369"
        assert call("history-weld-persist",event,event_dev,identity,combined,*limits)==[weld]
        assert call("history-weld-reopen","-",event_dev,identity,combined,*limits)==[weld]
        assert combined.with_suffix(".evidence").read_bytes()==event.read_bytes()
        assert combined.with_suffix(".credit").is_file()
        discovery_plan=d/"history-discovery.json"
        call("history-discovery-plan",event,discovery_plan,*limits)
        packet=json.loads(discovery_plan.read_text());validate_history_discovery_packet(packet)
        # Independent scalar reference on actual original frozen proposals;
        # this is a CPU fixture, NEVER an actual GPU receipt.
        scores=[]
        nil=0xffffffff
        for start,n,bank,digit,*leaves in packet["requests"]:
            gain=loss=diff=0
            for row in packet["rows"][start:start+n]:
                addr,base,target,weight=row[bank],row[3],row[4],row[5]
                pred=base if addr==nil else leaves[addr//3**digit%3]
                if pred==nil or pred==base:continue
                diff+=weight;gain+=weight*(pred==target);loss+=weight*(base==target)
            scores.append([gain,loss,diff])
        table_file=d/"discovery.u32";table_file.write_bytes(np.asarray(scores,dtype="<u4").tobytes())
        device_model=d/"discovery-model.x369"
        assert call("history-discovery-commit",event,event_dev,identity,table_file,device_model,*limits)==[weld]
        assert device_model.read_bytes()==combined.read_bytes()
        assert device_model.with_suffix(".credit").read_bytes()==combined.with_suffix(".credit").read_bytes()
        scores[0][0]^=1
        table_file.write_bytes(np.asarray(scores,dtype="<u4").tobytes())
        q=subprocess.run([str(binary),"history-discovery-commit",str(event),str(event_dev),identity,str(table_file),
            str(d/"discovery-refused.x369"),*limits],capture_output=True,timeout=45)
        assert q.returncode!=0 and not (d/"discovery-refused.x369").exists()
        plan=d/"weld-device-plan"
        call("history-weld-device-plan",identity,combined,plan,128,*limits,27,70,71,72,73,74,75,76,77)
        packet=json.loads((plan/"packet.json").read_text());oracle=json.loads((plan/"oracle.json").read_text())
        validate_weld_generation_packet(packet)
        assert len(oracle["outputs"][0])==128 and oracle["outputs"][0][0]==[10,1]
        assert len(oracle["histories"][0])==12
        bad=dict(packet,live_mask=8)
        try:validate_weld_generation_packet(bad)
        except ValueError:pass
        else:raise AssertionError("bad weld live bank admitted")
        # Counted disjoint-asset continuation exactly equals one-shot.
        old=d/"event-old.tokens";new=d/"event-new.tokens"
        old.write_bytes(event_wire([(g,[3*a,70,71,72,73,74,75,76,77,10+a])
            for g in range(10) for a in range(3) for _ in range(4)]))
        new.write_bytes(event_wire([(g,[3*a,70,71,72,73,74,75,76,77,10+a])
            for g in range(10,20) for a in range(3) for _ in range(4)]))
        first=d/"first.x369";extended=d/"extended.x369"
        call("history-weld-persist",old,event_dev,identity,first,*limits)
        assert call("history-credit-extend",first.with_suffix(".credit"),new,event_dev,identity,identity,extended,*limits,"disjoint-assets")==[weld]
        assert extended.read_bytes()==combined.read_bytes()
        assert extended.with_suffix(".credit").read_bytes()==combined.with_suffix(".credit").read_bytes()
        local=d/"local-extended.x369"
        assert call("history-credit-extend-local",first.with_suffix(".credit"),first,new,event_dev,
            identity,identity,local,*limits,"admitted-prior-disjoint-assets")==[weld]
        assert local.read_bytes()==combined.read_bytes()
        assert local.with_suffix(".credit").read_bytes()==combined.with_suffix(".credit").read_bytes()
        device_delta=d/"discovery-delta.json"
        call("history-credit-discovery-plan",first.with_suffix(".credit"),new,identity,device_delta,*limits)
        assert device_delta.read_bytes()==discovery_plan.read_bytes()
        scores[0][0]^=1 # restore the uncorrupted independent CPU reference
        table_file.write_bytes(np.asarray(scores,dtype="<u4").tobytes())
        device_extended=d/"device-extended.x369"
        assert call("history-credit-discovery-commit",first.with_suffix(".credit"),new,event_dev,
            identity,identity,table_file,device_extended,*limits)==[weld]
        assert device_extended.read_bytes()==combined.read_bytes()
        assert device_extended.with_suffix(".credit").read_bytes()==combined.with_suffix(".credit").read_bytes()
        local_plan=d/"discovery-local.json"
        call("history-local-discovery-plan",first.with_suffix(".credit"),first,new,identity,local_plan,*limits)
        # All original pair keys are touched in this fixture. The
        # local plan therefore equals full discovery, including order.
        assert local_plan.read_bytes()==device_delta.read_bytes()
        local_device=d/"local-device.x369"
        assert call("history-local-discovery-commit",first.with_suffix(".credit"),first,new,event_dev,
            identity,identity,table_file,local_device,*limits)==[weld]
        assert local_device.read_bytes()==combined.read_bytes()
        assert local_device.with_suffix(".credit").read_bytes()==combined.with_suffix(".credit").read_bytes()
        q=subprocess.run([str(binary),"history-credit-extend",str(first.with_suffix(".credit")),str(old),str(event_dev),
            identity,identity,str(d/"repeated.x369"),*limits,"disjoint-assets"],capture_output=True,timeout=45)
        assert q.returncode!=0 and not (d/"repeated.x369").exists()
        # Ordinary source projection remains the correctness reference.
        original=call("parallel-train",src,identity,d/"original",2,*limits,"-")
        assert original[-1]["trit_loss"]==z["trit_loss"]
        losses[0,0]^=np.uint32(1);f.write_bytes(losses.tobytes())
        q=subprocess.run([str(binary),"parallel-credit-commit",str(src),identity,"2",str(f),
            str(d/"refused"),*limits],capture_output=True,timeout=45)
        assert q.returncode!=0 and not (d/"refused").exists()
        print("384-wide cumulative consumer table, original training optimum, corrupt-row refusal PASS")
if __name__=="__main__":main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
