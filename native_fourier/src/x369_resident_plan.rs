//! Checked resident selected-port dispatch plan. This file creates no
//! Vulkan handles and submits no work. Existing host lifetime/admission
//! owners must consume these exact bindings and retire the single batch.
use crate::x369::{Decision,DevicePorts,Field,Pair,Port,execute_selected};

#[derive(Debug)]
pub struct Step{
    pub input:Vec<Pair>,
    /// Shader decision ABI: status, ordered expert IDs, orientations.
    pub decision:Vec<i32>,
    pub groups:[u32;3],
    pub push:[u32;4],
    pub expected_output:Vec<Pair>,
    pub expected_history:Vec<Pair>,
}
#[derive(Debug)]
pub struct ResidentPlan{
    pub device:DevicePorts,pub initial_history:Vec<Pair>,pub steps:Vec<Step>,
    pub static_bytes:usize,pub history_bytes:usize,pub step_payload_bytes:usize,
    pub shader_shared_bytes:usize,
}
impl ResidentPlan{
    pub fn prepare(history:&[Field],ports:&[Port],inputs:&[Field],decisions:&[Decision])
        ->Result<Self,&'static str>{
        if inputs.is_empty()||inputs.len()>4096||inputs.len()!=decisions.len()||
            history.is_empty()||history.len()!=ports.len(){return Err("resident selected carrier");}
        let width=inputs[0].width();
        let device=DevicePorts::lower(width,ports)?;
        let w=(width+31)/32;let experts=history.len();
        if history.iter().any(|v|v.width()!=width){return Err("resident history width");}
        let initial_history=history.iter().flat_map(|h|h.as_words().iter().copied()).collect();
        let mut h=history.to_vec();let mut steps=Vec::new();let mut step_payload_bytes=0usize;
        for (x,d) in inputs.iter().zip(decisions){
            if x.width()!=width{return Err("resident input width");}
            // Validate through original selected-port owner before lowering
            // metadata. Inactive histories and zero orientation guards are
            // already enforced there.
            let r=execute_selected(x,&h,ports,d)?;
            let k=d.ids.len();let mut decision=vec![0];
            decision.extend(d.ids.iter().map(|&v|v as i32));decision.extend_from_slice(&d.signs);
            let expected_output=r.unweighted.iter().flat_map(|v|v.as_words().iter().copied()).collect();
            let expected_history=r.next_history.iter().flat_map(|v|v.as_words().iter().copied()).collect();
            step_payload_bytes=step_payload_bytes.checked_add(8*w+4*(1+2*k)+8*w*k)
                .ok_or("resident payload overflow")?;
            steps.push(Step{input:x.as_words().to_vec(),decision,
                groups:[k as u32,1,1],push:[width as u32,w as u32,experts as u32,k as u32],
                expected_output,expected_history});
            h=r.next_history;
        }
        // Empty descriptor banks still need a four/eight-byte dummy
        // allocation; no shader instruction references those dummies.
        let static_bytes=device.descriptors.len()*16+device.gates.len()*24+
            (device.gather.len()*4).max(4)+(device.literals.len()*8).max(8);
        let history_bytes=8*w*experts;
        Ok(Self{device,initial_history,steps,static_bytes,history_bytes,step_payload_bytes,
            shader_shared_bytes:32*64*8})
    }
    /// Eight exact storage-buffer ranges for one step in shader order:
    /// input, resident history, decision, descriptors, gates, gather,
    /// output, literals. Offsets and device alignment remain host-owned.
    pub fn descriptor_ranges(&self,i:usize)->Result<[usize;8],&'static str>{
        let s=self.steps.get(i).ok_or("resident step index")?;
        Ok([s.input.len()*8,self.history_bytes,s.decision.len()*4,
            self.device.descriptors.len()*16,self.device.gates.len()*24,
            (self.device.gather.len()*4).max(4),s.expected_output.len()*8,
            (self.device.literals.len()*8).max(8)])
    }
    /// Compare diagnostic readbacks from the actual device, never substitute
    /// expected values on missing data. All stages required, including H.
    pub fn verify_readbacks(&self,outputs:&[Vec<Pair>],histories:&[Vec<Pair>])
        ->Result<(),&'static str>{
        if outputs.len()!=self.steps.len()||histories.len()!=self.steps.len(){
            return Err("resident readback coverage");
        }
        for ((y,h),s) in outputs.iter().zip(histories).zip(&self.steps){
            if y!=&s.expected_output||h!=&s.expected_history{return Err("resident packed parity");}
        }
        Ok(())
    }
}
/// Production dispatch metadata is independent of the CPU parity oracle.
/// The currently admitted explicit schedule uses only nonzero orientations.
/// Zero-orientation validity can depend on evolving history and must not be
/// assumed in a non-oracle schedule until the device guard exists.
#[derive(Debug)]
pub struct DispatchStep{pub input:Vec<Pair>,pub decision:Vec<i32>,pub push:[u32;4]}
#[derive(Debug)]
pub struct DispatchPlan{
    pub device:DevicePorts,pub initial_history:Vec<Pair>,pub steps:Vec<DispatchStep>,
}
impl DispatchPlan{
    pub fn prepare(history:&[Field],ports:&[Port],inputs:&[Field],decisions:&[Decision])
        ->Result<Self,&'static str>{
        if inputs.is_empty()||inputs.len()>4096||inputs.len()!=decisions.len()||
            history.is_empty()||history.len()!=ports.len(){return Err("production schedule shape");}
        let width=inputs[0].width();let w=(width+31)/32;let experts=ports.len();
        let device=DevicePorts::lower(width,ports)?;
        if history.iter().any(|v|v.width()!=width){return Err("production history width");}
        let mut steps=Vec::new();
        for (x,d) in inputs.iter().zip(decisions){
            if x.width()!=width||d.ids.is_empty()||d.ids.len()!=d.signs.len()||
                d.ids.iter().any(|&e|e>=experts)||d.signs.iter().any(|&s|s!=1&&s != -1)||
                d.ids.iter().copied().collect::<std::collections::BTreeSet<_>>().len()!=d.ids.len(){
                return Err("production decision");
            }
            let mut decision=vec![0];decision.extend(d.ids.iter().map(|&e|e as i32));
            decision.extend_from_slice(&d.signs);
            steps.push(DispatchStep{input:x.as_words().to_vec(),decision,
                push:[width as u32,w as u32,experts as u32,d.ids.len() as u32]});
        }
        Ok(Self{device,initial_history:history.iter().flat_map(|h|h.as_words().iter().copied()).collect(),steps})
    }
    /// Numeric-only bridge to the existing Vulkan host owner. The host
    /// validates all ranges again before device allocation.
    pub fn json(&self)->String{
        use std::fmt::Write;
        let d=&self.device;
        let gates=d.gates.iter().map(|g|[g.op,g.a,g.b,g.c,g.d,g.dst]).collect::<Vec<_>>();
        let mut out=format!("{{\"schema\":\"x369.dispatch.v1\",\"descriptors\":{:?},\"gates\":{:?},\"gather\":{:?},\"literals\":{:?},\"history\":{:?},\"steps\":[",
            d.descriptors,gates,d.gather,d.literals,self.initial_history);
        for (i,s) in self.steps.iter().enumerate(){
            if i>0{out.push(',');}
            write!(&mut out,"{{\"input\":{:?},\"decision\":{:?},\"push\":{:?}}}",s.input,s.decision,s.push).unwrap();
        }
        out.push_str("]}");out
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    use crate::x369::{Chart,Gate,Program};
    #[test]
    fn learned_port_plan_ranges_and_inactive_history(){
        let w=33;
        let f=||Program{width:w,arity:2,gates:vec![Gate::Input(0),Gate::Input(1),
            Gate::Gather{source:1,map:(0..w).rev().collect()},Gate::Add(0,2)],
            output:3,chart:Chart::BalancedResidue};
        let t=||Program{width:w,arity:3,gates:vec![Gate::Input(2)],output:0,chart:Chart::BalancedResidue};
        let ports=[Port{output:f(),history:t()},Port{output:f(),history:t()}];
        let a=Field::from_trits(&vec![1;w]).unwrap();let z=Field::from_trits(&vec![0;w]).unwrap();
        let p=ResidentPlan::prepare(&[z.clone(),a.clone()],&ports,&[a.clone(),z.clone()],
            &[Decision{ids:vec![0],signs:vec![1]},Decision{ids:vec![1],signs:vec![-1]}]).unwrap();
        assert_eq!(p.steps[0].push,[33,2,2,1]);
        assert_eq!(p.descriptor_ranges(0).unwrap()[..3],[16,32,12]);
        assert_eq!(&p.steps[0].expected_history[2..],a.as_words());
        let y=p.steps.iter().map(|s|s.expected_output.clone()).collect::<Vec<_>>();
        let mut h=p.steps.iter().map(|s|s.expected_history.clone()).collect::<Vec<_>>();
        assert!(p.verify_readbacks(&y,&h).is_ok());
        h[0][0][0]^=1;assert!(p.verify_readbacks(&y,&h).is_err());
        assert!(p.verify_readbacks(&y[..1],&h).is_err());
    }
    #[test]
    fn production_packet_does_not_need_oracle_results(){
        let w=3;
        let f=Program{width:w,arity:2,gates:vec![Gate::Input(0)],output:0,chart:Chart::BalancedResidue};
        let t=Program{width:w,arity:3,gates:vec![Gate::Input(2)],output:0,chart:Chart::BalancedResidue};
        let ports=[Port{output:f,history:t}];
        let a=Field::from_trits(&[1,0,-1]).unwrap();
        let d=[Decision{ids:vec![0],signs:vec![1]}];
        let p=DispatchPlan::prepare(&[a.clone()],&ports,&[a.clone()],&d).unwrap();
        assert_eq!(p.steps[0].push,[3,1,1,1]);assert!(!p.json().contains("expected"));
        assert!(DispatchPlan::prepare(&[a.clone()],&ports,&[a],&[Decision{ids:vec![0],signs:vec![0]}]).is_err());
    }

}

/// Real checkpoint generation for the currently admitted constant-route,
/// single-expert, all-missing radix chart. Readout is padded to the same
/// packed program carrier; the first lexical digits retain exact meaning.
/// This is not a dynamic multi-expert or live semantic generation claim.
pub struct GenerationPlan{
    device:DevicePorts,history:Vec<Pair>,prompt:Vec<Vec<Pair>>,
    orientation:i8,digits:usize,vocab:u32,steps:usize,
}
impl GenerationPlan{
    pub fn prepare(m:&crate::x369_task::TaskModel,vocab:u32,prompt:&[u32],steps:usize)
        ->Result<Self,&'static str>{
        use crate::x369::{Chart,Gate,Program};
        use crate::x369_task::Binding;
        if m.ports.len()!=1||m.route_features!=vec![vec![Binding::Constant(1)]]||
            m.router.width!=1||m.router.arity!=1||prompt.is_empty()||steps==0||steps>64||prompt.len()>64||
            prompt.len()+steps-1>64||!(2..=65536).contains(&vocab){
            return Err("resident generation requires constant single route and bounded prompt");
        }
        let w=m.ports[0].output.width;let d=m.readout.width;
        if d==0||d>11||d>w||m.readout.arity!=1||
            m.readout_features!=vec![(0..d).map(|site|Binding::History{expert:0,site}).collect::<Vec<_>>() ]||
            3u32.pow((d-1) as u32)>=vocab||3u32.pow(d as u32)<vocab{
            return Err("resident generation lexical readout chart");
        }
        let r=m.router.run(&[&Field::constant(1,1)?])?.trits()[0];
        if r!=1&&r != -1{return Err("resident generation empty route");}
        // Verify the actual codebook, rather than assuming numeric IDs
        // have a particular representation. Padding is absent evidence.
        for id in 0..vocab{
            let mut k=id;let mut x=(0..d).map(|_|{let t=(k%3) as i8-1;k/=3;t}).collect::<Vec<_>>();
            if m.output_codes.encode(id)?.trits()!=x{return Err("resident output radix code");}
            x.resize(w,0);
            if m.input_codes.encode(id)?.trits()!=x{return Err("resident input radix code");}
        }
        if m.output_codes.encode(vocab).is_ok()||m.input_codes.encode(vocab).is_ok(){
            return Err("resident codebook extent");
        }
        let mut readout=m.readout.clone();readout.width=w;readout.arity=2;
        for g in &mut readout.gates{
            match g{
                Gate::Input(i) if *i!=0=>return Err("resident readout input"),
                Gate::Literal(f)=>{let mut v=f.trits();v.resize(w,0);*f=Field::from_trits(&v)?;},
                Gate::Gather{map,..}=>{
                    if map.len()!=d||map.iter().any(|&i|i>=d){return Err("resident readout gather");}
                    map.resize(w,0);
                },
                _=>(),
            }
        }
        let dummy=Program{width:w,arity:3,gates:vec![Gate::Input(0)],output:0,chart:Chart::BalancedResidue};
        let port=Port{output:m.ports[0].output.clone(),history:m.ports[0].history.clone()};
        let device=DevicePorts::lower(w,&[port,Port{output:readout,history:dummy}])?;
        let history=Field::constant(w,0)?.as_words().to_vec();
        let prompt=prompt.iter().map(|&id|Ok(m.input_codes.encode(id)?.as_words().to_vec()))
            .collect::<Result<Vec<_>,&'static str>>()?;
        Ok(Self{device,history,prompt,orientation:r,digits:d,vocab,steps})
    }
    pub fn json(&self)->String{
        let d=&self.device;
        let gates=d.gates.iter().map(|g|[g.op,g.a,g.b,g.c,g.d,g.dst]).collect::<Vec<_>>();
        format!("{{\"schema\":\"x369.generation.v1\",\"width\":{},\"digits\":{},\"vocab\":{},\"steps\":{},\"orientation\":{},\"descriptors\":{:?},\"gates\":{:?},\"gather\":{:?},\"literals\":{:?},\"history\":{:?},\"prompt\":{:?}}}",
            d.width,self.digits,self.vocab,self.steps,self.orientation,d.descriptors,gates,d.gather,d.literals,self.history,self.prompt)
    }
    /// Separate CPU parity receipt, never used as input to the dispatch.
    pub fn oracle(m:&crate::x369_task::TaskModel,prompt:&[u32],steps:usize)->Result<String,&'static str>{
        if prompt.is_empty()||steps==0||steps>64||prompt.len()>64||prompt.len()+steps-1>64||m.ports.len()!=1{return Err("generation oracle shape");}
        let mut h=vec![Field::constant(m.ports[0].output.width,0)?];
        for &id in &prompt[..prompt.len()-1]{h=m.predict(id,&h)?.next_history;}
        let mut input=*prompt.last().unwrap();let mut rows=vec![[0u32,0u32];steps];
        for row in &mut rows{
            let p=m.predict(input,&h)?;
            if let Some(id)=p.token{*row=[id,1];input=id;h=p.next_history;}
            else{*row=[0,2];break;}
        }
        Ok(format!("{{\"outputs\":[{:?}],\"histories\":[{:?}]}}",rows,h[0].as_words()))
    }
}
