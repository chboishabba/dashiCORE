//! Native stage descriptors for the extension-aware DFT receiver.
//! This crate does not submit Vulkan commands. No GPU fallback is provided.
//! Original mathematical receiver: dashi_agda PR #1576.
pub const MAX_N: u32 = 1 << 20;
pub const MAX_RADIX: u32 = 16;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stage {
    pub n: u32,
    pub span: u32,
    pub radix: u32,
    pub normalize: u32,
}

#[derive(Debug)]
pub struct Plan {
    pub n: u32,
    pub gather: Vec<u32>,
    pub stages: Vec<Stage>,
    pub inverse: bool,
}

impl Plan {
    pub fn new(n: u32, radices: &[u32], inverse: bool) -> Result<Self, &'static str> {
        if n == 0 || n > MAX_N { return Err("unsupported length"); }
        let mut product = 1u32;
        for &r in radices {
            if !(2..=MAX_RADIX).contains(&r) { return Err("unsupported radix"); }
            product = product.checked_mul(r).ok_or("factor overflow")?;
        }
        if product != n { return Err("factor product mismatch"); }
        fn visit(out: &mut Vec<u32>, base: u32, stride: u32, rs: &[u32]) {
            if let Some((&r, rest)) = rs.split_first() {
                for j in 0..r { visit(out, base+j*stride, stride*r, rest); }
            } else { out.push(base); }
        }
        let mut gather = Vec::with_capacity(n as usize);
        visit(&mut gather, 0, 1, radices);
        let mut stages = Vec::with_capacity(radices.len());
        let mut span = 1;
        for &radix in radices.iter().rev() {
            span *= radix;
            stages.push(Stage { n, span, radix, normalize: u32::from(inverse && span == n) });
        }
        Ok(Self { n, gather, stages, inverse })
    }

    /// Host-generated phase table; not an error-certified phase producer.
    /// Direction is explicit, normalization is applied only at the final inverse stage.
    pub fn roots64(&self) -> Vec<[f64; 2]> {
        let sign = if self.inverse { 1.0 } else { -1.0 };
        (0..self.n).map(|k| {
            let a = sign * std::f64::consts::TAU * (k as f64) / self.n as f64;
            [a.cos(), a.sin()]
        }).collect()
    }
    pub fn roots32(&self) -> Vec<[f32; 2]> {
        self.roots64().into_iter().map(|v| [v[0] as f32, v[1] as f32]).collect()
    }
}

/// Explicit proxy weights. The native stage cost depends on radix and full
/// live array, not a measured GPU time. No hidden dispatch or buffer fallback.
#[derive(Clone, Copy)]
pub struct Weights { pub arithmetic: u64, pub movement: u64, pub dispatch: u64 }

pub fn choose_radices(n: u32, w: Weights) -> Result<Vec<u32>, &'static str> {
    if n == 0 || n > MAX_N { return Err("unsupported length"); }
    if w.arithmetic == 0 && w.movement == 0 && w.dispatch == 0 {
        return Err("empty cost model");
    }
    let mut best: Vec<Option<(u128, Vec<u32>)>> = vec![None; n as usize + 1];
    best[1] = Some((0, Vec::new()));
    for m in 2..=n {
        if n % m != 0 { continue; }
        for r in 2..=MAX_RADIX.min(m) {
            if m % r != 0 { continue; }
            if let Some((prev, rs)) = best[(m/r) as usize].as_ref() {
                // r complex products, r-1 adds, r input reads + one output write.
                // root table reads charged separately as r more elements.
                let work = n as u128 * ((2*r-1) as u128 * w.arithmetic as u128
                    + (2*r+1) as u128 * w.movement as u128) + w.dispatch as u128;
                let cost = *prev + work;
                let mut candidate = rs.clone();
                candidate.push(r);
                let replace = best[m as usize].as_ref().map_or(true, |(c, old)|
                    cost < *c || (cost == *c && candidate.as_slice() < old.as_slice()));
                if replace { best[m as usize] = Some((cost, candidate)); }
            }
        }
    }
    best[n as usize].take().map(|(_,rs)| rs).ok_or("no supported radix schedule")
}

#[cfg(test)]
mod tests {
    use super::*;
    fn mul(a:[f64;2],b:[f64;2])->[f64;2] {
        [a[0]*b[0]-a[1]*b[1], a[0]*b[1]+a[1]*b[0]]
    }
    fn check(n:u32, rs:&[u32], inverse:bool) {
        let p=Plan::new(n,rs,inverse).unwrap();
        let root=p.roots64();
        let x:Vec<_>=(0..n).map(|i| [((i*7+2)%13) as f64, ((i*3+1)%11) as f64]).collect();
        let mut indices=p.gather.clone();indices.sort_unstable();
        assert_eq!(indices,(0..n).collect::<Vec<_>>());
        let mut data:Vec<_>=p.gather.iter().map(|&j| x[j as usize]).collect();
        for s in p.stages {
            let m=s.span/s.radix;
            let mut out=vec![[0.0;2];n as usize];
            for i in 0..n {
                let base=i/s.span*s.span;let k=i%s.span;
                for j in 0..s.radix {
                    let v=mul(data[(base+j*m+k%m) as usize],root[(j*k*(n/s.span)%n) as usize]);
                    out[i as usize][0]+=v[0];out[i as usize][1]+=v[1];
                }
                if s.normalize!=0 { for v in &mut out[i as usize] {*v/=n as f64;} }
            }
            data=out;
        }
        for k in 0..n {
            let mut expected=[0.0;2];
            for j in 0..n {
                let v=mul(x[j as usize],root[(j*k%n) as usize]);
                expected[0]+=v[0];expected[1]+=v[1];
            }
            if inverse { for v in &mut expected {*v/=n as f64;} }
            for c in 0..2 { assert!((data[k as usize][c]-expected[c]).abs()<1e-8); }
        }
    }
    #[test] fn original_cyclic_output() {
        for rs in [vec![],vec![3],vec![2,3],vec![3,2],vec![3,3,3],vec![5,3,2],vec![13,3],vec![3,13],vec![16,5]] {
            let n=rs.iter().product();
            check(n,&rs,false);check(n,&rs,true);
        }
    }
    #[test] fn checked_plan_selection() {
        let w=Weights{arithmetic:1,movement:1,dispatch:100};
        let rs=choose_radices(19683,w).unwrap();
        assert_eq!(rs.iter().product::<u32>(),19683);
        assert!(Plan::new(19683,&rs,false).is_ok());
        assert!(choose_radices(17,w).is_err());
        assert!(Plan::new(9,&[3,2],false).is_err());
    }
}

// Exact packed support/sign consumers; separate from general complex amplitudes.
pub mod packed;

// Exact higher-root scalar execution of the existing stage plan.
pub mod cyclotomic;

// Original ramified E8 gather, dual labels and exact mixed-axis stages.
pub mod e8_smith;

/// Exact calibrated signed reference contrast receiver.
pub mod reference;

/// Downstream acoustic magnitude receiver; no device ownership.
pub mod audio;

/// Exact bounded acoustic observation consumer.
pub mod audio_bounds;

/// Costed consumer-relative acoustic reference acquisition.
pub mod audio_reference;

/// Causal PCM windows and explicit original-plan CPU reference backend.
pub mod audio_stream;

/// Approximate chord names, preserving equal-support aliases.
pub mod audio_chord_rank;

pub mod audio_real_fft;
pub mod audio_phase369;

pub mod audio_context;


/// Selected complex outputs of the ORIGINAL gather/stage plan.
/// Classical pruned Cooley–Tukey evaluation. Unlike a dense execution this
/// memoizes only the predecessor cells of requested outputs. Dense input
/// validation, root and gather construction remain charged. CPU reference,
/// not a Vulkan dispatch or a machine-error enclosure.
pub struct Selected64 {
    plan:Plan,roots:Vec<[f64;2]>,
}
#[derive(Clone,Copy,Debug,Default,PartialEq,Eq)]
pub struct SelectedWork {
    pub validated_inputs:usize,pub outputs:usize,pub states:usize,
    pub edges:usize,pub cache_hits:usize,
}
impl Selected64 {
    pub fn new(n:u32,radices:&[u32],inverse:bool)->Result<Self,&'static str>{
        let plan=Plan::new(n,radices,inverse)?;
        let roots=plan.roots64();
        Ok(Self{plan,roots})
    }
    pub fn plan(&self)->&Plan{&self.plan}
    pub fn execute(&self,input:&[[f64;2]],outputs:&[u32],budget:usize)
        ->Result<(Vec<[f64;2]>,SelectedWork),&'static str>{
        if budget==0||budget>16_000_000||input.len()!=self.plan.n as usize||
            outputs.len()>self.plan.n as usize||outputs.iter().any(|&k|k>=self.plan.n)||
            input.iter().flatten().any(|v|!v.is_finite()){
            return Err("selected complex domain")
        }
        let mut work=SelectedWork{validated_inputs:input.len(),outputs:outputs.len(),..SelectedWork::default()};
        let mut memo=std::collections::BTreeMap::new();
        let out=outputs.iter().map(|&k|self.fold(input,self.plan.stages.len(),k,budget,&mut memo,&mut work))
            .collect::<Result<Vec<_>,_>>()?;
        Ok((out,work))
    }
    fn fold(&self,x:&[[f64;2]],level:usize,i:u32,budget:usize,
        memo:&mut std::collections::BTreeMap<(usize,u32),[f64;2]>,
        w:&mut SelectedWork)->Result<[f64;2],&'static str>{
        selected_fold(&self.plan,x,level,i,budget,memo,w,[0.;2],
            &mut |mut v,a,k|{
                let b=self.roots[k as usize];
                v[0]+=a[0]*b[0]-a[1]*b[1];v[1]+=a[0]*b[1]+a[1]*b[0];
                Ok(v)
            },&mut |mut v,n|{
                if n!=1{v[0]/=n as f64;v[1]/=n as f64}
                if v.iter().any(|x|!x.is_finite()){return Err("selected complex range")}
                Ok(v)
            })
    }
}
#[cfg(test)]
mod selected_complex_tests{
    use super::*;
    #[test]fn original_plan_selected_forward_inverse_and_budget(){
        for rs in [vec![],vec![3],vec![3,3,3],vec![2,3,5],vec![9,3]]{
            let n: u32=rs.iter().product();
            let input:Vec<_>=(0..n).map(|i|[(i%7) as f64,(i%11) as f64]).collect();
            let outputs=if n==1{vec![0]}else{vec![n-1,0,n/3]};
            for inverse in [false,true]{
                let p=Selected64::new(n,&rs,inverse).unwrap();
                let (out,w)=p.execute(&input,&outputs,10000).unwrap();
                assert_eq!(w.outputs,outputs.len());assert_eq!(w.validated_inputs,n as usize);
                for (&k,v) in outputs.iter().zip(out){
                    let mut want=[0.;2];
                    for (j,&a) in input.iter().enumerate(){
                        let theta=std::f64::consts::TAU*j as f64*k as f64/n as f64*
                            if inverse{1.}else{-1.};
                        let b=[theta.cos(),theta.sin()];
                        want[0]+=a[0]*b[0]-a[1]*b[1];want[1]+=a[0]*b[1]+a[1]*b[0];
                    }
                    if inverse{want[0]/=n as f64;want[1]/=n as f64;}
                    assert!((v[0]-want[0]).abs()<1e-9&&(v[1]-want[1]).abs()<1e-9);
                }
                if n>1{assert!(p.execute(&input,&[0],1).is_err());}
            }
        }
    }
}


// One selected predecessor traversal for both approximate and bounded
// scalar carriers. Roots, arithmetic and inverse division are supplied by
// the carrier; all share the ORIGINAL gather and stage descriptors.
fn selected_fold<T:Copy>(p:&Plan,x:&[T],level:usize,i:u32,budget:usize,
    memo:&mut std::collections::BTreeMap<(usize,u32),T>,w:&mut SelectedWork,zero:T,
    add:&mut impl FnMut(T,T,u32)->Result<T,&'static str>,
    finish:&mut impl FnMut(T,u32)->Result<T,&'static str>)->Result<T,&'static str>{
    if let Some(&v)=memo.get(&(level,i)){w.cache_hits+=1;return Ok(v)}
    if w.states>=budget{return Err("selected complex budget")}
    w.states+=1;
    let out=if level==0{x[p.gather[i as usize] as usize]}else{
        let s=p.stages[level-1];let m=s.span/s.radix;
        let base=i/s.span*s.span;let k=i%s.span;let mut v=zero;
        for j in 0..s.radix{
            w.edges+=1;
            let a=selected_fold(p,x,level-1,base+j*m+k%m,budget,memo,w,zero,add,finish)?;
            v=add(v,a,j*k*(s.n/s.span)%s.n)?;
        }
        finish(v,if s.normalize!=0{s.n}else{1})?
    };
    memo.insert((level,i),out);Ok(out)
}

pub mod selected_bounds;

pub mod heisenberg;

pub mod heisenberg_sparse;

pub mod heisenberg_real;

// Original X369 packed source receiver and finite operator ports.
pub mod x369;
pub mod x369_learning;
pub mod x369_endpoint_learning;
pub mod x369_float_address;
pub mod x369_conditional_learning;
pub mod x369_junction_learning;
pub mod x369_resident_plan;
pub mod x369_constituent;
pub mod x369_task;
pub mod x369_credit_batch;
pub mod x369_block_section;
pub mod x369_h4_joint;
pub mod x369_task_gpu;
pub mod x369_consumer_residual;
