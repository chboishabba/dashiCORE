//! Block refinement for the actual two-transition reset law.
//! This is a discrete constraint-completion consumer, NOT the continuous
//! recurrent generation law or a trained probabilistic diffusion model.
//! Original class J+K*x+V*z comes from the selected native member.
//! Keep all nine root pairs until every anchor is checked; noninjective
//! transports must not be inverted. Missing is None, not a neutral trit.
use std::collections::BTreeMap;
fn bal(v:i32)->i32{(v+1).rem_euclid(3)-1}
/// Original root identity is kept even if two choices have the same
/// continuation signature. A tight bit means the higher digits equal
/// the corresponding digits of vocab-1; a cleared bit is permanently paid.
#[derive(Clone,Copy,Debug)]
struct RootMove { root:usize, equal:u64, greater:u64 }
struct RankedFibre {
    factors:Vec<Vec<RootMove>>,
    memo:BTreeMap<(usize,u64),u64>,
    initial:u64,
    state_cap:usize,
}
fn charge(work:&mut usize,n:usize,max:usize)->Result<(),&'static str>{
    *work=work.checked_add(n).ok_or("block section work overflow")?;
    if *work>max{return Err("block section work budget");} Ok(())
}
impl RankedFibre{
    fn count(&mut self,at:usize,tight:u64,work:&mut usize,max:usize)->Result<u64,&'static str>{
        charge(work,1,max)?;
        if at==self.factors.len(){return Ok(1);}
        if let Some(&n)=self.memo.get(&(at,tight)){return Ok(n);}
        let mut n=0u64;
        // Copy each move before recursion; do not clone the factor list.
        for i in 0..self.factors[at].len(){
            charge(work,1,max)?;
            let m=self.factors[at][i];
            if tight&m.greater==0{
                n=n.checked_add(self.count(at+1,tight&m.equal,work,max)?)
                    .ok_or("block section count overflow")?;
            }
        }
        if self.memo.len()>=self.state_cap{return Err("block continuation state budget");}
        self.memo.insert((at,tight),n);Ok(n)
    }
    fn unrank(&mut self,mut rank:u64,work:&mut usize,max:usize)->Result<Vec<usize>,&'static str>{
        if rank>=self.count(0,self.initial,work,max)?{return Err("block rank outside fibre");}
        let mut tight=self.initial;let mut roots=Vec::new();
        for at in 0..self.factors.len(){
            let mut chosen=None;
            for i in 0..self.factors[at].len(){
                charge(work,1,max)?;
                let m=self.factors[at][i];
                if tight&m.greater!=0{continue;}
                let next=tight&m.equal;
                let n=self.count(at+1,next,work,max)?;
                if rank<n{chosen=Some(m);break;}rank-=n;
            }
            let m=chosen.ok_or("block rank reconstruction")?;
            roots.push(m.root);tight&=m.equal;
        }
        Ok(roots)
    }
    fn rank(&mut self,roots:&[usize],work:&mut usize,max:usize)->Result<u64,&'static str>{
        if roots.len()!=self.factors.len(){return Err("block rank root shape");}
        let mut tight=self.initial;let mut rank=0u64;
        for (at,&root) in roots.iter().enumerate(){
            let mut chosen=false;
            for i in 0..self.factors[at].len(){
                charge(work,1,max)?;
                let m=self.factors[at][i];
                if tight&m.greater!=0{continue;}
                if m.root==root{tight&=m.equal;chosen=true;break;}
                rank=rank.checked_add(self.count(at+1,tight&m.equal,work,max)?)
                    .ok_or("block rank overflow")?;
            }
            if !chosen{return Err("block root outside fibre");}
        }
        Ok(rank)
    }
}
/// Min-plus continuation on the SAME vocabulary separator as counting.
/// Cost is number of changed original digit-root factors (not tokens).
/// Distinct equal-cost roots are counted, never replaced by one class.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
struct RepairScore { cost:usize, count:u64 }
impl RankedFibre {
    fn minimum(&self,at:usize,tight:u64,old:&[usize],
        memo:&mut BTreeMap<(usize,u64),Option<RepairScore>>,
        work:&mut usize,max:usize)->Result<Option<RepairScore>,&'static str>{
        charge(work,1,max)?;
        if at==self.factors.len(){return Ok(Some(RepairScore{cost:0,count:1}));}
        if let Some(&v)=memo.get(&(at,tight)){return Ok(v);}
        let mut best=None::<RepairScore>;
        for m in &self.factors[at]{
            charge(work,1,max)?;
            if tight&m.greater!=0{continue;}
            if let Some(mut v)=self.minimum(at+1,tight&m.equal,old,memo,work,max)?{
                v.cost+=((m.root!=old[at]) as usize);
                match &mut best{
                    None=>best=Some(v),
                    Some(b) if v.cost<b.cost=>*b=v,
                    Some(b) if v.cost==b.cost=>b.count=b.count.checked_add(v.count)
                        .ok_or("block repair count overflow")?,
                    _=>(),
                }
            }
        }
        if memo.len()>=self.state_cap{return Err("block repair state budget");}
        memo.insert((at,tight),best);Ok(best)
    }
    fn minimum_roots(&self,old:&[usize],memo:&mut BTreeMap<(usize,u64),Option<RepairScore>>,
        work:&mut usize,max:usize)->Result<Option<(RepairScore,Vec<usize>)>,&'static str>{
        let Some(score)=self.minimum(0,self.initial,old,memo,work,max)? else{return Ok(None);};
        let mut remaining=score.cost;let mut tight=self.initial;let mut roots=Vec::new();
        for at in 0..self.factors.len(){
            let mut chosen=None;
            for m in &self.factors[at]{
                charge(work,1,max)?;
                if tight&m.greater!=0{continue;}
                let cost=((m.root!=old[at]) as usize);
                if let Some(v)=self.minimum(at+1,tight&m.equal,old,memo,work,max)?{
                    if cost+v.cost==remaining{chosen=Some(*m);remaining-=cost;break;}
                }
            }
            let m=chosen.ok_or("block repair reconstruction")?;
            roots.push(m.root);tight&=m.equal;
        }
        Ok(Some((score,roots)))
    }
}
/// A two-coordinate affine observation row on the original root pair.
/// Raw radix coordinates are 0,1,2; arithmetic is modulo three.
#[derive(Clone,Copy,Debug)]
struct RootEquation { a:u32,b:u32,c:u32 }
impl RootEquation {
    fn value(self,r:usize)->u32{(self.a*(r%3) as u32+self.b*(r/3) as u32+self.c)%3}
    fn preimage(self,y:u32)->u32{
        (0..9).filter(|&r|self.value(r)==y).fold(0,|m,r|m|(1<<r))
    }
}
#[derive(Clone,Debug,PartialEq,Eq)]
pub struct RepairReceipt {
    pub section:Vec<u32>,pub changed_digits:Vec<usize>,pub minimum_changes:usize,
    pub minimizing_sections:u64,pub new_anchors:usize,pub charged_work:usize,
    pub continuation_states:usize,
}
/// Retain one actual inhabitant and its COMPLETE local affine preimages.
/// Only monotone new anchors are admitted. Empty/refused repairs leave
/// this object unchanged. Local masks alone never assert vocabulary glue.
pub struct RetainedBlock {
    chart:BlockSection,
    equations:Vec<Vec<RootEquation>>,
    factors:Vec<Vec<RootMove>>,
    masks:Vec<u32>,
    current:Vec<u32>,
}
impl RetainedBlock {
    pub fn new(chart:BlockSection,current:Vec<u32>,max_work:usize)->Result<Self,&'static str>{
        if chart.anchors.len()!=1||current.len()!=chart.length||
            current.iter().zip(&chart.anchors[0]).any(|(&x,a)|x>=chart.vocab||a.map_or(false,|v|v!=x)){
            return Err("retained block original witness");
        }
        let mut work=0;let d=chart.classes.len();
        charge(&mut work,d*chart.length*32,max_work)?;
        let mut equations=Vec::new();let mut masks=Vec::new();
        for i in 0..d{
            let scale=3u32.pow(i as u32);let q=chart.classes[i];
            let v=(q/3%3) as u32;let j=(q/9%3) as u32;let k=(q/27%3) as u32;
            // Convert balanced recurrence into raw radix digits. If
            // x=raw-1, then raw_next=j-1 + (k-1)(raw0-1)
            // +(v-1)(raw1-1)+1 modulo 3.
            let (vv,kk)=((v+2)%3,(k+2)%3);
            let offset=(j+6-vv-kk)%3;
            let mut rows=vec![RootEquation{a:1,b:0,c:0},RootEquation{a:0,b:1,c:0}];
            while rows.len()<chart.length{
                let n=rows.len();let x=rows[n-2];let y=rows[n-1];
                rows.push(RootEquation{a:(kk*x.a+vv*y.a)%3,b:(kk*x.b+vv*y.b)%3,
                    c:(offset+kk*x.c+vv*y.c)%3});
            }
            let root=(current[0]/scale%3+3*(current[1]/scale%3)) as usize;
            let mut mask=511u32;
            for (t,row) in rows.iter().enumerate(){
                if row.value(root)!=current[t]/scale%3{return Err("retained block law mismatch");}
                if let Some(a)=chart.anchors[0][t]{mask&=row.preimage(a/scale%3);}
            }
            masks.push(mask);equations.push(rows);
        }
        // Precompute vocabulary seam signatures ONCE. Later demands
        // restrict these original factors without rebuilding trajectories.
        let mut factors=Vec::new();
        for i in (0..d).rev(){
            let bound=(chart.vocab-1)/3u32.pow(i as u32)%3;
            let mut moves=Vec::new();
            for root in 0..9{
                let mut equal=0;let mut greater=0;
                for (t,row) in equations[i].iter().enumerate(){
                    let value=row.value(root);
                    if value==bound{equal|=1u64<<t;}else if value>bound{greater|=1u64<<t;}
                }
                moves.push(RootMove{root,equal,greater});
            }
            factors.push(moves);
        }
        Ok(Self{chart,equations,factors,masks,current})
    }
    pub fn current(&self)->&[u32]{&self.current}
    pub fn masks(&self)->&[u32]{&self.masks}
    /// Demand-conditioned collective transport, exact min-plus over
    /// original roots, with affine inverse images updated only for new
    /// anchors. A failed repair is NOT authority to release old anchors.
    pub fn refine(&mut self,new:&[Option<u32>],max_work:usize,max_states:usize)
        ->Result<Option<RepairReceipt>,&'static str>{
        let d=self.chart.classes.len();let l=self.chart.length;
        if new.len()!=l||max_states==0||new.iter().flatten().any(|&x|x>=self.chart.vocab){
            return Err("block refinement shape");
        }
        let mut work=0;charge(&mut work,l+d,max_work)?;
        let mut masks=self.masks.clone();let mut added=0;
        for (t,(&before,&after)) in self.chart.anchors[0].iter().zip(new).enumerate(){
            if before.is_some()&&before!=after{return Err("block refinement would release admitted anchor");}
            if before==after{continue;}
            let a=after.ok_or("block refinement missing anchor")?;
            added+=1;
            for i in 0..d{
                charge(&mut work,9,max_work)?;
                masks[i]&=self.equations[i][t].preimage(a/3u32.pow(i as u32)%3);
            }
        }
        if masks.iter().any(|&m|m==0){return Ok(None);}
        let old=(0..d).rev().map(|i|{
            let scale=3u32.pow(i as u32);
            (self.current[0]/scale%3+3*(self.current[1]/scale%3)) as usize
        }).collect::<Vec<_>>();
        // Zero-cost witness is unique by original root-pair identity.
        let mut states=0;
        let (score,roots)=if old.iter().enumerate().all(|(at,&r)|masks[d-1-at]&(1<<r)!=0){
            (RepairScore{cost:0,count:1},old.clone())
        }else{
            charge(&mut work,d*9,max_work)?;
            let factors=self.factors.iter().enumerate().map(|(at,ms)|
                ms.iter().filter(|m|masks[d-1-at]&(1<<m.root)!=0).copied().collect()
            ).collect();
            let fibre=RankedFibre{factors,memo:BTreeMap::new(),
                initial:if l==64{u64::MAX}else{(1u64<<l)-1},state_cap:max_states};
            let mut memo=BTreeMap::new();
            let Some(found)=fibre.minimum_roots(&old,&mut memo,&mut work,max_work)? else{return Ok(None);};
            states=memo.len();found
        };
        charge(&mut work,d*l,max_work)?;
        let mut out=vec![0;l];let mut changed=Vec::new();
        for (at,&r) in roots.iter().enumerate(){
            let i=d-1-at;let scale=3u32.pow(i as u32);
            if r!=old[at]{changed.push(i);}
            for (x,row) in out.iter_mut().zip(&self.equations[i]){*x+=scale*row.value(r);}
        }
        if changed.len()!=score.cost||out.iter().zip(new).any(|(&x,a)|x>=self.chart.vocab||a.map_or(false,|v|v!=x)){
            return Err("block repair original witness mismatch");
        }
        self.current=out.clone();self.masks=masks;self.chart.anchors[0]=new.to_vec();
        Ok(Some(RepairReceipt{section:out,changed_digits:changed,minimum_changes:score.cost,
            minimizing_sections:score.count,new_anchors:added,charged_work:work,continuation_states:states}))
    }
}
#[derive(Clone,Debug)]
pub struct RankedCompletion{
    pub sections:Vec<Option<Vec<u32>>>,
    pub counts:Vec<u64>,
    pub continuation_states:usize,
    pub charged_work:usize,
    pub distinct_fibres:usize,
}
#[derive(Clone,Debug)]
pub struct BlockSection{
    pub vocab:u32,pub classes:Vec<usize>,pub anchors:Vec<Vec<Option<u32>>>,
    length:usize,
}
impl BlockSection{
    pub fn new(vocab:u32,classes:Vec<usize>,anchors:Vec<Vec<Option<u32>>>)
        ->Result<Self,&'static str>{
        let d=classes.len();
        if !(2..=65536).contains(&vocab)||d==0||d>11||
            3u32.pow((d-1) as u32)>=vocab||3u32.pow(d as u32)<vocab||
            classes.iter().any(|&q|q>=81)||anchors.is_empty()||anchors.len()>4096{
            return Err("block section carrier");
        }
        let length=anchors[0].len();
        if !(3..=64).contains(&length)||anchors.iter().any(|a|a.len()!=length||
            a.iter().flatten().any(|&x|x>=vocab)){
            return Err("block section anchors");
        }
        Ok(Self{vocab,classes,anchors,length})
    }
    /// Root pair index: low radix digit is x_0; next is x_1.
    fn trace(&self,digit:usize,root:usize)->Vec<u32>{
        let q=self.classes[digit];
        let v=(q/3%3) as i32-1;let j=(q/9%3) as i32-1;let k=(q/27%3) as i32-1;
        let mut out=vec![(root%3) as u32,(root/3) as u32];
        while out.len()<self.length{
            let n=out.len();
            let z=bal(j+k*(out[n-2] as i32-1)+v*(out[n-1] as i32-1));
            out.push((z+1) as u32);
        }
        out
    }
    pub fn reference_mask(&self,block:usize,digit:usize)->u32{
        let scale=3u32.pow(digit as u32);
        (0..9).filter(|&root|self.trace(digit,root).iter().zip(&self.anchors[block])
            .all(|(&v,a)|a.map_or(true,|x|x/scale%3==v))).fold(0,|m,r|m|(1<<r))
    }
    pub fn reference(&self)->Vec<u32>{
        (0..self.anchors.len()).flat_map(|b|(0..self.classes.len()).map(move |d|self.reference_mask(b,d))).collect()
    }
    pub fn json(&self)->String{
        // Zero is missing in this metadata encoding; token zero is 1.
        let data=self.classes.iter().map(|&q|q as u32).chain(self.anchors.iter().flatten()
            .map(|v|v.map_or(0,|x|x+1))).collect::<Vec<_>>();
        format!("{{\"schema\":\"x369.block-section.v1\",\"vocab\":{},\"digits\":{},\"blocks\":{},\"length\":{},\"data\":{:?}}}",
            self.vocab,self.classes.len(),self.anchors.len(),self.length,data)
    }
    /// Precompute the exact source-owned trajectories once per digit.
    fn chart(&self)->Vec<Vec<Vec<u32>>>{
        (0..self.classes.len()).map(|d|(0..9).map(|r|self.trace(d,r)).collect()).collect()
    }
    fn fibre(&self,chart:&[Vec<Vec<u32>>],masks:&[u32],work:&mut usize,max:usize)
        ->Result<RankedFibre,&'static str>{
        let mut factors=Vec::new();
        for d in (0..self.classes.len()).rev(){
            let bound=(self.vocab-1)/3u32.pow(d as u32)%3;
            let mut moves=Vec::new();
            for r in 0..9{
                charge(work,1,max)?;
                if masks[d]&(1<<r)==0{continue;}
                charge(work,self.length,max)?;
                let mut equal=0u64;let mut greater=0u64;
                for (i,&x) in chart[d][r].iter().enumerate(){
                    if x==bound{equal|=1u64<<i;}else if x>bound{greater|=1u64<<i;}
                }
                moves.push(RootMove{root:r,equal,greater});
            }
            factors.push(moves);
        }
        let initial=if self.length==64{u64::MAX}else{(1u64<<self.length)-1};
        Ok(RankedFibre{factors,memo:BTreeMap::new(),initial,state_cap:max})
    }
    /// Exact ranked pullback through the vocabulary predicate. Counts
    /// include every original root identity, not only distinct signatures.
    /// A refusal does not establish emptiness. No ambient inventory built.
    pub fn complete_ranked(&self,masks:&[u32],max_work:usize)
        ->Result<RankedCompletion,&'static str>{
        self.complete_ranked_limited(masks,max_work,max_work)
    }
    /// Use the caller's existing cell ceiling to bound the continuation
    /// memo; it is a logical state bound, not a physical byte estimate.
    pub fn complete_ranked_limited(&self,masks:&[u32],max_work:usize,max_states:usize)
        ->Result<RankedCompletion,&'static str>{
        let d=self.classes.len();
        if masks.len()!=self.anchors.len()*d||max_work==0||max_states==0{
            return Err("block section mask extent");
        }
        let mut work=0usize;
        charge(&mut work,d*9*self.length,max_work)?;
        let chart=self.chart();
        // Shared inverse images, not repeated traversal of each root.
        charge(&mut work,d*12*self.length,max_work)?;
        let mut support=vec![vec![[0u32;3];self.length];d];
        for i in 0..d{for r in 0..9{for (t,&v) in chart[i][r].iter().enumerate(){
            support[i][t][v as usize]|=1<<r;
        }}}
        let mut sections=Vec::new();let mut counts=Vec::new();let mut states=0;
        // Identical original root masks are literally the same pulled
        // fibre. Cache only after full parity, and validate all anchors.
        let mut cache=BTreeMap::<Vec<u32>,(u64,Option<Vec<u32>>)>::new();
        for (b,anchors) in self.anchors.iter().enumerate(){
            let key=&masks[b*d..(b+1)*d];
            for i in 0..d{
                charge(&mut work,self.length,max_work)?;
                let scale=3u32.pow(i as u32);
                let mut expected=511u32;
                for (t,a) in anchors.iter().enumerate(){
                    if let Some(x)=a{expected&=support[i][t][(x/scale%3) as usize];}
                }
                if key[i]!=expected{return Err("device root-mask parity");}
            }
            charge(&mut work,d+self.length,max_work)?;
            if let Some((n,row))=cache.get(key){
                if let Some(row)=row{
                    if row.iter().zip(anchors).any(|(&x,a)|a.map_or(false,|v|v!=x)){
                        return Err("cached section lost anchor");
                    }
                }
                counts.push(*n);sections.push(row.clone());continue;
            }
            let mut fibre=self.fibre(&chart,key,&mut work,max_work)?;
            fibre.state_cap=max_states;
            let n=fibre.count(0,fibre.initial,&mut work,max_work)?;
            counts.push(n);
            if n==0{sections.push(None);}
            else{
                let roots=fibre.unrank(0,&mut work,max_work)?;
                if fibre.rank(&roots,&mut work,max_work)?!=0{return Err("block rank roundtrip");}
                charge(&mut work,d*self.length,max_work)?;
                let mut out=vec![0;self.length];
                for (at,&r) in roots.iter().enumerate(){
                    let i=d-1-at;let scale=3u32.pow(i as u32);
                    for (x,&v) in out.iter_mut().zip(&chart[i][r]){*x+=scale*v;}
                }
                if out.iter().zip(anchors).any(|(&x,a)|x>=self.vocab||a.map_or(false,|v|v!=x)){
                    return Err("block section lost anchor or vocabulary");
                }
                sections.push(Some(out));
            }
            states+=fibre.memo.len();
            charge(&mut work,d+self.length,max_work)?;
            cache.insert(key.to_vec(),(n,sections.last().unwrap().clone()));
        }
        Ok(RankedCompletion{sections,counts,continuation_states:states,charged_work:work,distinct_fibres:cache.len()})
    }
    pub fn complete(&self,masks:&[u32],max_work:usize)
        ->Result<Vec<Option<Vec<u32>>>,&'static str>{
        Ok(self.complete_ranked(masks,max_work)?.sections)
    }

}
/// The GPU ABI is deliberately limited to the actual seven-digit lexical
/// chart. Counts and original root addresses fit u32 (9^7 < 2^32).
/// A frontier cap is a REFUSAL, never an emptiness certificate.
const REPAIR_FRONTIER:usize=64;
#[derive(Clone,Copy)]
struct PrefixRepair{cost:u32,count:u32,code:u32}
fn merge_prefix(old:&mut PrefixRepair,new:PrefixRepair)->Result<(),&'static str>{
    if new.cost<old.cost{*old=new;}
    else if new.cost==old.cost{
        old.count=old.count.checked_add(new.count).ok_or("device repair count overflow")?;
        old.code=old.code.min(new.code);
    }
    Ok(())
}
impl RetainedBlock{
    fn root_code(&self)->u32{
        (0..self.chart.classes.len()).map(|i|{
            let s=3u32.pow(i as u32);
            (self.current[0]/s%3+3*(self.current[1]/s%3))*9u32.pow(i as u32)
        }).sum()
    }
    /// Independent host mirror of the bounded forward device frontier.
    /// The existing backward min-plus owner separately checks accepted
    /// results. Same complete separator, different contraction direction.
    fn forward_device(&self,masks:&[u32],work:&mut usize,max:usize)
        ->Result<(u32,PrefixRepair),&'static str>{
        let old=self.root_code();let d=self.chart.classes.len();
        let refused=PrefixRepair{cost:0,count:0,code:old};
        if masks.iter().any(|&m|m==0){return Ok((2,refused));}
        if (0..d).all(|i|masks[i]&(1<<(old/9u32.pow(i as u32)%9))!=0){
            return Ok((1,PrefixRepair{cost:0,count:1,code:old}));
        }
        let mut front=BTreeMap::from([(u64::MAX,PrefixRepair{cost:0,count:1,code:0})]);
        for (at,moves) in self.factors.iter().enumerate(){
            let i=d-1-at;let original=old/9u32.pow(i as u32)%9;
            let mut next=BTreeMap::new();
            for (&key,&s) in &front{for m in moves{
                charge(work,REPAIR_FRONTIER+1,max)?;
                if masks[i]&(1<<m.root)==0||key&m.greater!=0{continue;}
                let k=key&m.equal;
                let v=PrefixRepair{cost:s.cost+u32::from(m.root as u32!=original),
                    count:s.count,code:s.code*9+m.root as u32};
                if let Some(t)=next.get_mut(&k){merge_prefix(t,v)?;}
                else{
                    if next.len()==REPAIR_FRONTIER{return Ok((3,refused));}
                    next.insert(k,v);
                }
            }}
            if next.is_empty(){return Ok((2,refused));}
            front=next;
        }
        let mut best=PrefixRepair{cost:8,count:0,code:0};
        for v in front.into_values(){merge_prefix(&mut best,v)?;}
        Ok((1,best))
    }
}
pub struct DeviceRepairPlan{
    pub packet:String,
    pub output:Vec<Vec<u32>>,
    pub sections:Vec<Vec<Vec<u32>>>,
}
impl BlockSection{
    /// Build a bounded multi-block transaction from actual retained
    /// witnesses. One sparse new anchor per request. The full original
    /// masks and root address are supplied ONCE, never the old full block
    /// on subsequent requests. Every accepted result is checked against
    /// the independent native backward receiver before exporting oracle.
    pub fn device_repair_plan(&self,witnesses:&[Vec<u32>],requests:&[Vec<(usize,u32)>],
        max_work:usize,max_states:usize)->Result<DeviceRepairPlan,&'static str>{
        let n=self.anchors.len();let l=self.length;
        if self.vocab!=2048||self.classes.len()!=7||n>64||witnesses.len()!=n||
            requests.len()!=n||requests.is_empty()||max_states<REPAIR_FRONTIER{
            return Err("device repair chart/budget");
        }
        let rounds=requests[0].len();
        if !(1..=8).contains(&rounds)||requests.iter().any(|r|r.len()!=rounds){
            return Err("device repair round extent");
        }
        let mut work=0;
        let mut data=vec![self.vocab,rounds as u32];
        data.extend(self.classes.iter().map(|&q|q as u32));
        let mut output=Vec::new();let mut sections=Vec::new();
        for b in 0..n{
            charge(&mut work,32*7*l,max_work)?;
            let mut state=RetainedBlock::new(BlockSection::new(self.vocab,self.classes.clone(),
                vec![self.anchors[b].clone()])?,witnesses[b].clone(),max_work)?;
            data.push(state.root_code());data.extend_from_slice(state.masks());
            let mut used=self.anchors[b].clone();
            for &(pos,token) in &requests[b]{
                if pos>=l||token>=self.vocab||used[pos].is_some(){
                    return Err("device repair requires distinct new anchor positions");
                }
                used[pos]=Some(token);data.extend([pos as u32,token]);
            }
            let mut rows=Vec::new();let mut accepted=Vec::new();let mut stopped=false;
            let mut anchors=self.anchors[b].clone();
            for &(pos,token) in &requests[b]{
                let old=state.root_code();
                if stopped{rows.extend([0,0,0,old]);continue;}
                charge(&mut work,7*9,max_work)?;
                let masks=(0..7).map(|i|state.masks[i]&state.equations[i][pos]
                    .preimage(token/3u32.pow(i as u32)%3)).collect::<Vec<_>>();
                let (status,score)=state.forward_device(&masks,&mut work,max_work)?;
                if status!=3{
                    let mut next=anchors.clone();next[pos]=Some(token);
                    let result=state.refine(&next,max_work-work,max_states)?;
                    match (status,result){
                        (1,Some(z))=>{
                            charge(&mut work,z.charged_work,max_work)?;
                            if z.minimum_changes as u32!=score.cost||z.minimizing_sections!=u64::from(score.count)
                                ||state.root_code()!=score.code{return Err("device/native repair parity");}
                            anchors=next;accepted.push(z.section);
                        },
                        (2,None)=>(),
                        _=>return Err("device/native repair feasibility mismatch"),
                    }
                }
                if status!=1{stopped=true;}
                rows.extend([status,score.cost,score.count,score.code]);
            }
            output.push(rows);sections.push(accepted);
        }
        let packet=format!("{{\"schema\":\"x369.block-repair.v1\",\"vocab\":2048,\"digits\":7,\"blocks\":{},\"length\":{},\"rounds\":{},\"data\":{:?}}}",n,l,rounds,data);
        Ok(DeviceRepairPlan{packet,output,sections})
    }
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn x369_block_section_neutral_missing_noninjective_and_vocabulary(){
        // J=0, K=0, V=0: every subsequent trit is neutral. An
        // observed neutral is different from an absent anchor.
        let p=BlockSection::new(3,vec![40],vec![
            vec![None,None,Some(1),None],
            vec![None,None,Some(0),None],
            vec![Some(0),Some(2),None,None]]).unwrap();
        let m=p.reference();assert_eq!(m,vec![511,0,64]);
        let x=p.complete(&m,10000).unwrap();
        assert_eq!(x,vec![Some(vec![0,0,1,1]),None,Some(vec![0,2,1,1])]);
        assert!(p.complete(&[511,0,0],10000).is_err());
        // Two-digit 8-token vocabulary excludes 8. Each digit root
        // can match in isolation, but the resulting token is invalid.
        let q=BlockSection::new(8,vec![49,49],vec![vec![Some(0),Some(0),None]]).unwrap();
        assert_eq!(q.reference(),vec![1,1]);
        assert_eq!(q.complete(&q.reference(),10000).unwrap(),vec![None]);
    }
    #[test]fn x369_ranked_pullback_counts_and_original_root_roundtrip(){
        for vocab in [3,4,8,9,17,26,27]{
            let d=if vocab<=3{1}else if vocab<=9{2}else{3};
            let p=BlockSection::new(vocab,(0..d).map(|i|[40,49,65][i]).collect(),
                vec![vec![None;5]]).unwrap();
            let chart=p.chart();let masks=p.reference();let mut w=0;
            let mut f=p.fibre(&chart,&masks,&mut w,1_000_000).unwrap();
            let mut expected=Vec::new();
            for k in 0..9usize.pow(d as u32){
                let roots=(0..d).map(|i|k/9usize.pow((d-1-i) as u32)%9).collect::<Vec<_>>();
                let ok=(0..5).all(|t|roots.iter().enumerate().map(|(at,&r)|{
                    let i=d-1-at;chart[i][r][t]*3u32.pow(i as u32)
                }).sum::<u32>()<vocab);
                if ok{expected.push(roots);}
            }
            assert_eq!(f.count(0,f.initial,&mut w,1_000_000).unwrap(),expected.len() as u64);
            for (k,roots) in expected.iter().enumerate(){
                assert_eq!(f.unrank(k as u64,&mut w,1_000_000).unwrap(),*roots);
                assert_eq!(f.rank(roots,&mut w,1_000_000).unwrap(),k as u64);
            }
            let z=p.complete_ranked(&masks,1_000_000).unwrap();
            assert_eq!(z.counts,vec![expected.len() as u64]);
            assert!(p.complete_ranked(&masks,z.charged_work-1).is_err());
        }
        let p=BlockSection::new(2048,vec![40;7],vec![vec![None;64]]).unwrap();
        let z=p.complete_ranked(&p.reference(),1_000_000).unwrap();
        assert_eq!(z.counts,vec![2048u64*2048]);
        assert!(z.continuation_states<64);
        assert!(p.complete_ranked_limited(&p.reference(),1_000_000,1).is_err());
        let q=BlockSection::new(2048,vec![40;7],vec![vec![None;64];128]).unwrap();
        let y=q.complete_ranked(&q.reference(),1_000_000).unwrap();
        assert_eq!(y.distinct_fibres,1);
        assert_eq!(y.continuation_states,z.continuation_states);
        assert_eq!(y.counts,vec![2048u64*2048;128]);
    }

    #[test]fn x369_collective_retained_block_refinement(){
        let p=BlockSection::new(8,vec![40,40],vec![vec![None;5]]).unwrap();
        let mut state=RetainedBlock::new(p,vec![0,0,4,4,4],10000).unwrap();
        let a=vec![Some(7),None,None,None,None];
        let old=state.current().to_vec();
        assert!(state.refine(&a,1,1000).is_err());assert_eq!(state.current(),old);
        let r=state.refine(&a,10000,1000).unwrap().unwrap();
        assert_eq!(r.minimum_changes,2);assert_eq!(r.minimizing_sections,8);
        assert_eq!(r.section[0],7);assert_eq!(r.section[2..],old[2..]);
        let b=vec![Some(7),None,Some(4),None,None];
        let z=state.refine(&b,10000,1000).unwrap().unwrap();
        assert_eq!(z.minimum_changes,0);assert_eq!(z.minimizing_sections,1);
        let bad=vec![Some(7),None,Some(4),Some(0),None];
        let old=state.current().to_vec();let masks=state.masks().to_vec();
        assert!(state.refine(&bad,10000,1000).unwrap().is_none());
        assert_eq!(state.current(),old);assert_eq!(state.masks(),masks);
        assert!(state.refine(&vec![None;5],10000,1000).is_err());
    }

    #[test]fn x369_device_repair_original_transaction(){
        let p=BlockSection::new(2048,vec![40;7],vec![vec![None;5];2]).unwrap();
        let old=vec![vec![0,0,1093,1093,1093];2];
        let q=p.device_repair_plan(&old,&[vec![(0,2047),(2,1093),(3,0)],
            vec![(0,0),(1,0),(4,1093)]],20_000_000,1000).unwrap();
        assert_eq!(q.output[0][0],1);assert_eq!(q.output[0][4],1);
        assert_eq!(q.output[0][8],2);assert_eq!(q.output[0][11],q.output[0][7]);
        assert_eq!(q.output[1],vec![1,0,1,0,1,0,1,0,1,0,1,0]);
        assert_eq!(q.sections[0].len(),2);assert_eq!(q.sections[1].len(),3);
        assert!(p.device_repair_plan(&old,&[vec![(0,0),(0,1)],vec![(1,0),(2,1093)]],20_000_000,1000).is_err());
    }

}
