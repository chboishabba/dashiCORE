//! Native X369 receiver for the original coherent C3 route and selected ports.
//! Original Leech-LILA: Anatolii Kornienko; DASHI geometric extension.
//! Reuse packed::SignedWord, the original Agda support/phase/future square,
//! and Base369FiniteOperatorRelationalShellExact. No fitted FP migration.
use crate::packed::SignedWord;
use std::cmp::Ordering;

pub type Pair = [u32; 2]; // support, positive; literal std430 uvec2

fn words(width: usize) -> usize { (width + 31) / 32 }
fn valid(width: usize, word: usize) -> u32 {
    let left = width.saturating_sub(word*32);
    if left >= 32 { u32::MAX } else { (1u32 << left)-1 }
}
fn checked_bank(width: usize, rows: usize, bank: &[Pair]) -> bool {
    let n=words(width);
    bank.len()==rows*n && bank.iter().enumerate().all(|(i,p)|
        p[1]&!p[0]==0 && p[0]&!valid(width,i%n)==0)
}
fn signed(p: Pair) -> SignedWord {
    // Called only after bank validation.
    SignedWord { support:p[0] as u64, positive:p[1] as u64 }
}
fn first_sign(bank: &[Pair]) -> i32 {
    for p in bank {
        if p[0]!=0 {
            let bit=p[0]&p[0].wrapping_neg();
            return if p[1]&bit!=0 {1} else {-1};
        }
    }
    0
}

/// Exact sign using bounded Euclidean carry, not a wide integer.
/// Caller supplies per-bit terms within the declared route bound.
fn carry_sign(terms: impl Iterator<Item=i32>) -> i32 {
    let (mut c,mut nz)=(0i32,false);
    for term in terms {
        let v=c+term;
        nz|=v.rem_euclid(2)!=0;
        c=v.div_euclid(2);
    }
    if c<0 {-1} else if c>0 || nz {1} else {0}
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Decision {
    pub ids: Vec<usize>,
    pub signs: Vec<i32>,
}

/// Literal packet from LeechTransformer models/x369_ternary_source_route.py.
/// Coeff: channel, bit, word; offsets/partials: expert, bit, pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoeffLayout { DynamicPull, StaticTriad }

pub struct RoutePacket {
    pub layout: CoeffLayout,
    pub width: usize,
    pub experts: usize,
    pub top_k: usize,
    pub bits: usize,
    pub x: Vec<Pair>,
    pub history: Vec<Pair>,
    pub coefficient: Vec<Pair>,
    pub offsets: Vec<[i32;2]>,
}
impl RoutePacket {
    pub fn coefficient_rows(&self)->usize{
        match self.layout{CoeffLayout::DynamicPull=>3,CoeffLayout::StaticTriad=>6}
    }
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.width==0 || self.width>1<<20 || self.width%3!=0 ||
           self.experts==0 || self.experts>16 || self.top_k==0 ||
           self.top_k>self.experts || self.bits==0 || self.bits>512 {
            return Err("route dimensions");
        }
        if !checked_bank(self.width,1,&self.x) ||
           !checked_bank(self.width,self.experts,&self.history) ||
           !checked_bank(self.width,self.coefficient_rows()*self.bits,&self.coefficient) ||
           self.offsets.len()!=self.experts*self.bits ||
           self.offsets.iter().flatten().any(|v| !(-1..=1).contains(v)) {
            return Err("route layout, tail, or offset");
        }
        Ok(())
    }
    /// Dispatch shapes for the two actual Leech shaders. A Vulkan owner
    /// must separately admit physical limits, bind buffers and insert a
    /// compute-write to compute-read dependency; no submission here.
    pub fn dispatches(&self)->Result<[[u32;3];2], &'static str>{
        self.validate()?;
        Ok([[self.experts as u32,self.bits as u32,1],[1,1,1]])
    }
    pub fn partials(&self)->Result<Vec<[i32;2]>, &'static str>{
        self.validate()?;
        let n=words(self.width);
        let mut out=vec![[0;2];self.experts*self.bits];
        if self.layout==CoeffLayout::StaticTriad{
            let q=rotate_words(&self.x,self.width,false);
            for e in 0..self.experts {
                let h=&self.history[e*n..(e+1)*n];
                let h1=rotate_words(h,self.width,false);
                let h2=rotate_words(h,self.width,true);
                let products:[Vec<Pair>;3]=[h,h1.as_slice(),h2.as_slice()].map(|v|
                    q.iter().zip(v).map(|(&a,&b)|product_word(a,b)).collect());
                for b in 0..self.bits {
                    let mut v=[0,0];
                    for w in 0..n {
                        let get=|k|signed(self.coefficient[(k*self.bits+b)*n+w]);
                        v[0]+=get(0usize).sum_on(h[w][0] as u64);
                        for k in 0..3{v[0]+=signed(products[k][w]).dot(get(k+1));}
                        v[1]+=signed(self.x[w]).dot(get(4))+signed(h[w]).dot(get(5));
                    }
                    out[e*self.bits+b]=v;
                }
            }
            return Ok(out);
        }
        for e in 0..self.experts { for b in 0..self.bits {
            let mut v=[0,0];
            for w in 0..n {
                let h=signed(self.history[e*n+w]);
                let get=|k| signed(self.coefficient[(k*self.bits+b)*n+w]);
                v[0]+=get(0usize).sum_on(h.support)+h.dot(get(1));
                v[1]+=h.dot(get(2));
            }
            out[e*self.bits+b]=v;
        }}
        Ok(out)
    }
    pub fn decide(&self, p: &[[i32;2]]) -> Result<Decision,&'static str>{
        self.validate()?;
        let d=self.width as i32;
        let (score_bound,orientation_bound)=match self.layout{
            CoeffLayout::DynamicPull=>(2*d,d),CoeffLayout::StaticTriad=>(4*d,2*d)};
        if p.len()!=self.experts*self.bits || p.iter().any(|v|
            !(-score_bound..=score_bound).contains(&v[0]) || !(-orientation_bound..=orientation_bound).contains(&v[1])) {
            return Err("invalid partial buffer");
        }
        let at=|e:usize,b:usize,k:usize| {
            let i=e*self.bits+b; p[i][k]+self.offsets[i][k]
        };
        let compare=|e:usize,f:usize|carry_sign((0..self.bits).map(|b|at(e,b,0)-at(f,b,0)));
        let mut ids:Vec<_>=(0..self.experts).collect();
        ids.sort_by(|&e,&f| match compare(e,f) {
            -1=>Ordering::Greater, 1=>Ordering::Less, _=>Ordering::Equal
        });
        for i in 0..self.top_k.min(self.experts-1) {
            if compare(ids[i],ids[i+1])==0{return Err("source top-k tie");}
        }
        ids.truncate(self.top_k);
        let n=words(self.width);
        let signs=ids.iter().map(|&e|{
            let s=carry_sign((0..self.bits).map(|b|at(e,b,1)));
            if s!=0 {s} else {
                let x=first_sign(&self.x);
                if x!=0{x}else{first_sign(&self.history[e*n..(e+1)*n])}
            }
        }).collect();
        Ok(Decision{ids,signs})
    }
    /// Differential acceptance: actual returned partials and decisions,
    /// not just matching IDs, are compared to the independent CPU word path.
    pub fn verify_device(&self,p:&[[i32;2]],observed:&Decision)->Result<(),&'static str>{
        if self.partials()?.as_slice()!=p{return Err("device partial mismatch");}
        if &self.decide(p)?!=observed{return Err("device decision mismatch");}
        Ok(())
    }
}

// Exact packed permutation for the original interleaved C3 triads.
// Its shifts include cross-word neighbours and never populate padded bits.
fn rotate_words(bank:&[Pair],width:usize,inverse:bool)->Vec<Pair>{
    const M:[u32;3]=[0x49249249,0x92492492,0x24924924];
    bank.iter().enumerate().map(|(i,a)|{
        let lo=if i==0{[0;2]}else{bank[i-1]};
        let hi=bank.get(i+1).copied().unwrap_or([0;2]);
        let target=if inverse{0}else{2};
        let m=M[(target+3-(32*i)%3)%3];
        let f=|k:usize|{
            let c=a[k];
            let r=if inverse{(((c<<1)|(lo[k]>>31))&!m)|(((c>>2)|(hi[k]<<30))&m)}
                else{(((c>>1)|(hi[k]<<31))&!m)|(((c<<2)|(lo[k]>>30))&m)};
            r&valid(width,i)
        };
        [f(0),f(1)]
    }).collect()
}
fn product_word(a:Pair,b:Pair)->Pair{
    let s=a[0]&b[0];[s,s&!(a[1]^b[1])]
}

/// Canonical balanced-residue field; the original semantic TriTruth label
/// chart is separately shifted at the program boundary.
#[derive(Clone,Debug,PartialEq,Eq)]
pub struct Field { width: usize, data: Vec<Pair> }
impl Field {
    pub fn from_words(width:usize,data:Vec<Pair>)->Result<Self,&'static str>{
        if width==0 || width>1<<20 || !checked_bank(width,1,&data) {
            return Err("invalid field");
        }
        Ok(Self{width,data})
    }
    pub fn from_trits(xs:&[i8])->Result<Self,&'static str>{
        if xs.is_empty() || xs.len()>1<<20 || xs.iter().any(|x|!(-1..=1).contains(x)){
            return Err("invalid trits");
        }
        let mut out=vec![[0;2];words(xs.len())];
        for (i,&t) in xs.iter().enumerate(){
            if t!=0{out[i/32][0]|=1<<(i%32);}
            if t==1{out[i/32][1]|=1<<(i%32);}
        }
        Self::from_words(xs.len(),out)
    }
    pub fn width(&self)->usize{self.width}
    pub fn as_words(&self)->&[Pair]{&self.data}
    fn at(&self,i:usize)->i8{
        let p=self.data[i/32]; let b=1u32<<(i%32);
        if p[0]&b==0{0}else if p[1]&b!=0{1}else{-1}
    }
    pub fn trits(&self)->Vec<i8>{(0..self.width).map(|i|self.at(i)).collect()}
    fn constant(width:usize,t:i8)->Result<Self,&'static str>{
        if !(-1..=1).contains(&t){return Err("invalid constant");}
        Self::from_words(width,(0..words(width)).map(|i|{
            let v=valid(width,i);
            if t==0{[0,0]}else if t==1{[v,v]}else{[v,0]}
        }).collect())
    }
    pub fn neg(&self)->Self{
        Self{width:self.width,data:self.data.iter().map(|p|[p[0],p[0]^p[1]]).collect()}
    }
    pub fn add(&self,b:&Self)->Result<Self,&'static str>{
        if self.width!=b.width{return Err("field width mismatch");}
        let data=self.data.iter().zip(&b.data).enumerate().map(|(i,(a,b))|{
            let v=valid(self.width,i);
            let (ap,an,az)=(a[1],a[0]^a[1],v^a[0]);
            let (bp,bn,bz)=(b[1],b[0]^b[1],v^b[0]);
            let pos=(ap&bz)|(az&bp)|(an&bn);
            let neg=(an&bz)|(az&bn)|(ap&bp);
            [pos|neg,pos]
        }).collect();
        Ok(Self{width:self.width,data})
    }
    pub fn mul(&self,b:&Self)->Result<Self,&'static str>{
        if self.width!=b.width{return Err("field width mismatch");}
        let data=self.data.iter().zip(&b.data).map(|(a,b)|{
            let (ap,an,bp,bn)=(a[1],a[0]^a[1],b[1],b[0]^b[1]);
            let pos=(ap&bp)|(an&bn);let neg=(ap&bn)|(an&bp);
            [pos|neg,pos]
        }).collect();
        Ok(Self{width:self.width,data})
    }
    pub fn choose(&self,neg:&Self,zero:&Self,pos:&Self)->Result<Self,&'static str>{
        if [neg.width,zero.width,pos.width].iter().any(|&w|w!=self.width){
            return Err("select width mismatch");
        }
        let data=self.data.iter().enumerate().map(|(i,a)|{
            let (n,z,p)=(a[0]^a[1],valid(self.width,i)^a[0],a[1]);
            let f=|k| (n&neg.data[i][k])|(z&zero.data[i][k])|(p&pos.data[i][k]);
            [f(0usize),f(1)]
        }).collect();
        Ok(Self{width:self.width,data})
    }
    fn gather(&self,map:&[usize])->Result<Self,&'static str>{
        if map.len()!=self.width||map.iter().any(|&j|j>=self.width){
            return Err("gather outside original field");
        }
        // Explicit coordinate transport; charge every requested address.
        let mut out=vec![[0;2];words(self.width)];
        for (i,&j) in map.iter().enumerate(){
            let bit=1u32<<(j%32);let dst=1u32<<(i%32);
            if self.data[j/32][0]&bit!=0{out[i/32][0]|=dst;}
            if self.data[j/32][1]&bit!=0{out[i/32][1]|=dst;}
        }
        Ok(Self{width:self.width,data:out})
    }
    fn orient(&self,s:i32)->Result<Self,&'static str>{
        match s{-1=>Ok(self.neg()),0=>Self::constant(self.width,0),1=>Ok(self.clone()),
            _=>Err("invalid orientation")}
    }
}

/// Literal lowering of the existing finite compiler Expr. Select and
/// Gather are explicit equivalent operations, not extra opaque functions.
#[derive(Clone,Debug)]
pub enum Gate {
    Input(usize), Constant(i8), Add(usize,usize), Mul(usize,usize), Neg(usize),
    Choose{selector:usize,negative:usize,zero:usize,positive:usize},
    Gather{source:usize,map:Vec<usize>},
}
#[derive(Clone,Copy,Debug)]
pub enum Chart {
    BalancedResidue,
    // Original Base369TriTruthField codes low=0,mid=1,high=2.
    // Semantic SSP -1,0,+1 is mapped by +1 before field evaluation,
    // and by -1 afterwards. Do NOT silently identify those charts.
    OriginalTriTruth,
}
#[derive(Clone,Debug)]
pub struct Program {
    pub width:usize,pub arity:usize,pub gates:Vec<Gate>,pub output:usize,pub chart:Chart,
}
impl Program {
    pub fn run(&self,inputs:&[&Field])->Result<Field,&'static str>{
        if self.width==0||self.width>1<<20||inputs.len()!=self.arity||
           inputs.iter().any(|x|x.width!=self.width)||self.output>=self.gates.len(){
            return Err("program carrier");
        }
        let one=Field::constant(self.width,1)?;
        let mut bank:Vec<Field>=Vec::new();
        for g in &self.gates {
            let get=|i:usize|bank.get(i).ok_or("non-topological program");
            let f=match g{
                Gate::Input(i)=>{
                    let x=inputs.get(*i).ok_or("input index")?;
                    match self.chart{Chart::BalancedResidue=>(*x).clone(),
                        Chart::OriginalTriTruth=>x.add(&one)?}
                },
                Gate::Constant(v)=>Field::constant(self.width,*v)?,
                Gate::Add(a,b)=>get(*a)?.add(get(*b)?)?,
                Gate::Mul(a,b)=>get(*a)?.mul(get(*b)?)?,
                Gate::Neg(a)=>get(*a)?.neg(),
                Gate::Choose{selector,negative,zero,positive}=>get(*selector)?.choose(
                    get(*negative)?,get(*zero)?,get(*positive)?)?,
                Gate::Gather{source,map}=>get(*source)?.gather(map)?,
            };
            bank.push(f);
        }
        let out=&bank[self.output];
        match self.chart{Chart::BalancedResidue=>Ok(out.clone()),
            Chart::OriginalTriTruth=>out.add(&one.neg())}
    }
}

/// The original selected-only neural port shape:
/// F_e(canon_x, canon_h), then T_e(canon_h, canon_x, y_c).
/// Operator programs are directly native, NOT inferred from arbitrary
/// trained continuous FFN weights. No source softmax or history cap here.
pub struct Port {pub output:Program,pub history:Program}
#[derive(Debug)]
pub struct SelectedResult {pub unweighted:Vec<Field>,pub next_history:Vec<Field>}
pub fn execute_selected(x:&Field,h:&[Field],ports:&[Port],decision:&Decision)
    ->Result<SelectedResult,&'static str>{
    if h.len()!=ports.len()||h.iter().any(|v|v.width!=x.width)||
       decision.ids.is_empty()||decision.ids.len()!=decision.signs.len(){
        return Err("selected port shape");
    }
    let mut seen=vec![false;h.len()];
    let mut next=h.to_vec();let mut outputs=Vec::new();
    for (&e,&s) in decision.ids.iter().zip(&decision.signs){
        if e>=h.len()||seen[e]||!(-1..=1).contains(&s)||
            (s==0&&(first_sign(x.as_words())!=0||first_sign(h[e].as_words())!=0)){
            return Err("invalid selected port identity/orientation");
        }
        seen[e]=true;
        let cx=x.orient(s)?;let ch=h[e].orient(s)?;
        let y=ports[e].output.run(&[&cx,&ch])?;
        let updated=ports[e].history.run(&[&ch,&cx,&y])?;
        if y.width!=x.width||updated.width!=x.width{return Err("port output width");}
        outputs.push(y.orient(s)?);next[e]=updated.orient(s)?;
    }
    Ok(SelectedResult{unweighted:outputs,next_history:next})
}

#[cfg(test)]
mod tests{
    use super::*;
    fn bal(v:i8)->i8{(v+1).rem_euclid(3)-1}
    #[test] fn exact_fields_and_tail(){
        let xs:Vec<i8>=(0..33).map(|i|i%3-1).collect();
        for b in -1..=1 {
            let a=Field::from_trits(&xs).unwrap();let q=Field::constant(33,b).unwrap();
            assert_eq!(a.add(&q).unwrap().trits(),xs.iter().map(|&x|bal(x+b)).collect::<Vec<_>>());
            assert_eq!(a.mul(&q).unwrap().trits(),xs.iter().map(|&x|bal(x*b)).collect::<Vec<_>>());
            assert!(Field::from_words(33,a.as_words().to_vec()).is_ok());
        }
        assert!(Field::from_words(33,vec![[0,0],[2,0]]).is_err());
    }
    #[test] fn carry_and_original_source_chart(){
        assert_eq!(carry_sign([1,-1].into_iter()),-1);
        assert_eq!(carry_sign([-2,1].into_iter()),0);
        assert_eq!(carry_sign([-1,1].into_iter()),1);
        let x=Field::from_trits(&[-1,0,1]).unwrap();
        let p=Program{width:3,arity:1,gates:vec![Gate::Input(0),Gate::Constant(1),Gate::Add(0,1)],
            output:2,chart:Chart::OriginalTriTruth};
        assert_eq!(p.run(&[&x]).unwrap().trits(),vec![0,1,-1]);
    }
    #[test] fn actual_selected_port_order_and_history(){
        let mk=||Port{
            output:Program{width:3,arity:2,gates:vec![Gate::Input(0),Gate::Input(1),Gate::Mul(1,1),Gate::Add(0,2)],output:3,chart:Chart::BalancedResidue},
            history:Program{width:3,arity:3,gates:vec![Gate::Input(0),Gate::Input(1),Gate::Input(2),Gate::Mul(1,2),Gate::Add(0,3)],output:4,chart:Chart::BalancedResidue},
        };
        let x=Field::from_trits(&[1,0,-1]).unwrap();
        let h=vec![Field::from_trits(&[1,1,0]).unwrap(),Field::from_trits(&[-1,0,1]).unwrap(),Field::from_trits(&[0,1,0]).unwrap()];
        let dec=Decision{ids:vec![1,0],signs:vec![-1,1]};
        let got=execute_selected(&x,&h,&[mk(),mk(),mk()],&dec).unwrap();
        assert_eq!(got.next_history[2],h[2]);
        for (slot,(&e,&s)) in dec.ids.iter().zip(&dec.signs).enumerate(){
            let mut y=Vec::new();let mut nh=Vec::new();
            for (&a,&b) in x.trits().iter().zip(h[e].trits().iter()){
                let (cx,ch)=(s as i8*a,s as i8*b);
                let z=bal(cx+ch*ch);
                y.push(s as i8*z);nh.push(s as i8*bal(ch+cx*z));
            }
            assert_eq!(got.unweighted[slot].trits(),y);
            assert_eq!(got.next_history[e].trits(),nh);
        }
    }
    #[test] fn route_packet_and_ties(){
        let mut p=RoutePacket{layout:CoeffLayout::DynamicPull,width:3,experts:3,top_k:3,bits:2,x:vec![[0,0]],
            history:vec![[0,0],[1,1],[1,0]],coefficient:vec![[0,0];6],
            offsets:vec![[1,0],[1,0],[0,0],[1,0],[1,0],[0,0]]};
        let q=p.partials().unwrap();
        let d=p.decide(&q).unwrap();
        assert_eq!(d,Decision{ids:vec![0,1,2],signs:vec![0,1,-1]});
        assert!(p.verify_device(&q,&d).is_ok());
        p.offsets[0][0]=0;
        assert!(p.decide(&q).is_err());
    }
}


/// Literal std430 device program bank. No general runtime code injection:
/// compile only the existing closed Gate constructors into bounded buffers.
#[repr(C)]
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct DeviceGate {pub op:u32,pub a:u32,pub b:u32,pub c:u32,pub d:u32}
#[derive(Debug)]
pub struct DevicePorts {
    pub width:u32,
    // [gate offset, gate count, output register, chart] per output/history port.
    pub descriptors:Vec<[u32;4]>,
    pub gates:Vec<DeviceGate>,
    pub gather:Vec<u32>,
}
impl DevicePorts {
    pub fn lower(width:usize,ports:&[Port])->Result<Self,&'static str>{
        // 64 word lanes, 32 registers: 16 KiB shared register bank.
        if width==0 || width>2048 || ports.is_empty() || ports.len()>16 {
            return Err("device port carrier");
        }
        let mut bank=Self{width:width as u32,descriptors:Vec::new(),gates:Vec::new(),gather:Vec::new()};
        for p in ports {
            for (program,arity) in [(&p.output,2),(&p.history,3)] {
                let count=program.gates.len();
                if program.width!=width||program.arity!=arity||count==0||count>32||program.output>=count{
                    return Err("device program size");
                }
                bank.descriptors.push([bank.gates.len() as u32,count as u32,program.output as u32,
                    match program.chart{Chart::BalancedResidue=>0,Chart::OriginalTriTruth=>1}]);
                for (i,g) in program.gates.iter().enumerate(){
                    let reg=|r:usize|if r<i{Ok(r as u32)}else{Err("non-topological device program")};
                    let rec=match g{
                        Gate::Input(j)=>{if *j>=arity{return Err("input slot");}
                            DeviceGate{op:0,a:*j as u32,b:0,c:0,d:0}},
                        Gate::Constant(v)=>{if !(-1..=1).contains(v){return Err("constant");}
                            DeviceGate{op:1,a:if *v<0{2}else{*v as u32},b:0,c:0,d:0}},
                        Gate::Add(a,b)=>DeviceGate{op:2,a:reg(*a)?,b:reg(*b)?,c:0,d:0},
                        Gate::Mul(a,b)=>DeviceGate{op:3,a:reg(*a)?,b:reg(*b)?,c:0,d:0},
                        Gate::Neg(a)=>DeviceGate{op:4,a:reg(*a)?,b:0,c:0,d:0},
                        Gate::Choose{selector,negative,zero,positive}=>DeviceGate{op:5,
                            a:reg(*selector)?,b:reg(*negative)?,c:reg(*zero)?,d:reg(*positive)?},
                        Gate::Gather{source,map}=>{
                            if map.len()!=width||map.iter().any(|&v|v>=width){return Err("gather scope");}
                            let start=bank.gather.len() as u32;
                            bank.gather.extend(map.iter().map(|&v|v as u32));
                            DeviceGate{op:6,a:reg(*source)?,b:start,c:0,d:0}
                        }
                    };
                    bank.gates.push(rec);
                }
            }
        }
        Ok(bank)
    }
}

#[cfg(test)]
mod static_and_device_tests {
    use super::*;
    #[test] fn static_rotation_and_route(){
        for n in [3,30,33,63,66,96,99,384] {
            let x:Vec<i8>=(0..n).map(|i|((i*7+i/5)%3) as i8-1).collect();
            let a=Field::from_trits(&x).unwrap();
            let rot=Field::from_words(n,rotate_words(a.as_words(),n,false)).unwrap();
            let inv=Field::from_words(n,rotate_words(a.as_words(),n,true)).unwrap();
            assert_eq!(rot.trits(),x.chunks_exact(3).flat_map(|v|[v[1],v[2],v[0]]).collect::<Vec<_>>());
            assert_eq!(inv.trits(),x.chunks_exact(3).flat_map(|v|[v[2],v[0],v[1]]).collect::<Vec<_>>());
        }
        // Per-triad directed u=1,v=-1,w=1 and orientation x+h;
        // alpha=1. Four static rows can be compared to scalar oracle.
        let n=33;let a=Field::from_trits(&(0..n).map(|i|((i+i/4)%3) as i8-1).collect::<Vec<_>>()).unwrap();
        let h=Field::from_trits(&(0..n).map(|i|((2*i+i/3)%3) as i8-1).collect::<Vec<_>>()).unwrap();
        let mut coeff=Vec::new();
        for t in [1,1,-1,1,1,1]{coeff.extend_from_slice(Field::constant(n,t).unwrap().as_words());}
        let p=RoutePacket{layout:CoeffLayout::StaticTriad,width:n,experts:1,top_k:1,bits:1,
            x:a.as_words().to_vec(),history:h.as_words().to_vec(),coefficient:coeff,offsets:vec![[0,0]]};
        let (x,y)=(a.trits(),h.trits());
        let mut score=0i32;let mut orient=0i32;
        for (v,z) in x.chunks_exact(3).zip(y.chunks_exact(3)){
            for i in 0..3 {
                score+=z[i].abs() as i32+v[(i+1)%3] as i32*
                    (z[i] as i32-z[(i+1)%3] as i32+z[(i+2)%3] as i32);
                orient+=v[i] as i32+z[i] as i32;
            }
        }
        assert_eq!(p.partials().unwrap(),vec![[score,orient]]);
    }
    #[test] fn checked_device_program_bank(){
        let output=Program{width:33,arity:2,gates:vec![Gate::Input(0),
            Gate::Gather{source:0,map:(0..33).rev().collect()},Gate::Mul(0,1)],
            output:2,chart:Chart::BalancedResidue};
        let history=Program{width:33,arity:3,gates:vec![Gate::Input(2)],output:0,
            chart:Chart::OriginalTriTruth};
        let p=DevicePorts::lower(33,&[Port{output,history}]).unwrap();
        assert_eq!(std::mem::size_of::<DeviceGate>(),20);
        assert_eq!(p.descriptors,vec![[0,3,2,0],[3,1,0,1]]);
        assert_eq!(p.gather.len(),33);
        assert_eq!(p.gates[1],DeviceGate{op:6,a:0,b:0,c:0,d:0});
    }
}
