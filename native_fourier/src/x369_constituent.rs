//! Canonical constituent ownership over the original junction acquisition.
//! Donors: TypedHyperfabricPantsGluingBridgeExact, RecursiveFibreTower,
//! SelfIndexedDemandEvaluatorExact, RecursiveRadixHypervoxel.
//! Original Leech-LILA: Anatolii Kornienko. DASHI extension.
//! Contextual positions are references, NOT parameter or mutable-state owners.
//! This is a finite registered quotient and greedy discovery, not an
//! extensional equality decision for the tetrational carrier.
use crate::x369_junction_learning::{Atom,Block,Budget,Equation,Junction,Label,Score,Solution,Work};
use std::collections::{BTreeMap,BTreeSet};

#[derive(Clone,Debug,PartialEq,Eq)]
pub struct Transport{
    /// Canonical operand j is supplied by original contextual operand map[j].
    pub map:Vec<usize>,
}
impl Transport{
    pub fn identity(n:usize)->Self{Self{map:(0..n).collect()}}
    fn valid(&self,n:usize)->bool{
        self.map.len()==n&&self.map.iter().copied().collect::<BTreeSet<_>>().eq(0..n)
    }
    // Transport the ORIGINAL monomial family, not just equal arity.
    fn basis(&self,block:&Block)->Result<Vec<Vec<usize>>,&'static str>{
        if !self.valid(block.arity){return Err("constituent transport not bijective");}
        let mut inverse=vec![0;block.arity];
        for (j,&i) in self.map.iter().enumerate(){inverse[i]=j;}
        let mut out=block.basis.iter().map(|t|{
            let mut r=t.iter().map(|&i|inverse[i]).collect::<Vec<_>>();r.sort_unstable();r
        }).collect::<Vec<_>>();
        out.sort();Ok(out)
    }
}
#[derive(Clone,Debug)]
pub struct Attachment{pub owner:usize,pub transport:Transport}
#[derive(Clone,Debug)]
pub struct Fabric{
    /// Original contextual coefficient references in source order.
    pub attachments:Vec<Attachment>,
    /// Canonical owned coefficient blocks. Trace names still contextual.
    pub junction:Junction,
    /// Original monomial -> canonical monomial per attachment.
    coefficient_maps:Vec<Vec<usize>>,
    trace_map:Vec<usize>,
    pub eliminated_equations:usize,
}
fn root(p:&mut [usize],mut i:usize)->usize{
    while p[i]!=i{let j=p[i];p[i]=p[j];i=p[i];}i
}
fn rename(a:Atom,p:&mut [usize])->Atom{
    match a{Atom::Const(x)=>Atom::Const(x),Atom::Var(i)=>Atom::Var(root(p,i))}
}
impl Fabric{
    /// Admit proposed ownership/operand transports. A syntactic match is a
    /// hypothesis, not a semantic certificate; solve the ENTIRE joint
    /// training relation before adopting it. No state storage is aliased.
    pub fn attach(source:&Junction,attachments:Vec<Attachment>,max_work:usize)
        ->Result<(Self,usize),&'static str>{
        source.validate()?;
        if attachments.len()!=source.blocks.len()||max_work==0{return Err("constituent attachment scope");}
        let mut work=0usize;
        let mut pay=|n:usize|->Result<(),&'static str>{
            work=work.checked_add(n).ok_or("constituent discovery overflow")?;
            if work>max_work{Err("constituent discovery budget")}else{Ok(())}
        };
        let mut slots=BTreeMap::<usize,usize>::new();
        let mut blocks:Vec<Block>=Vec::new();let mut maps=Vec::new();let mut canonical=Vec::new();
        let mut equations=0usize;
        for (b,a) in source.blocks.iter().zip(&attachments){
            pay(1+b.basis.len()+b.equations.len())?;
            if a.owner>=source.blocks.len(){return Err("constituent owner address");}
            let basis=a.transport.basis(b)?;
            let id=if let Some(&id)=slots.get(&a.owner){id}else{
                let id=blocks.len();slots.insert(a.owner,id);
                blocks.push(Block{arity:b.arity,basis:basis.clone(),equations:vec![]});id
            };
            if blocks[id].arity!=b.arity||blocks[id].basis!=basis{return Err("incompatible constituent interface");}
            let mut map=Vec::new();
            for t in &b.basis{
                let mut r=t.iter().map(|i|a.transport.map.iter().position(|j|j==i).unwrap()).collect::<Vec<_>>();
                r.sort_unstable();map.push(basis.binary_search(&r).unwrap());
            }
            maps.push(map);canonical.push(Attachment{owner:id,transport:a.transport.clone()});
            equations+=b.equations.len();
            for e in &b.equations{
                blocks[id].equations.push(Equation{inputs:a.transport.map.iter().map(|&i|e.inputs[i]).collect(),output:e.output});
            }
        }
        // Share a computed value only if the full canonical constituent AND
        // all operand addresses agree. Never match merely on an observed trit.
        // Repeated closure detects non-prefix common subexpressions, including
        // cases exposed by earlier aliasing. These are immutable trace values,
        // not mutable context state allocations.
        let mut parent=(0..source.variables).collect::<Vec<_>>();
        loop{
            let mut changed=false;
            for b in &blocks{
                let mut seen=BTreeMap::<Vec<Atom>,usize>::new();
                for e in &b.equations{
                    pay(1+e.inputs.len())?;
                    let key=e.inputs.iter().map(|&a|rename(a,&mut parent)).collect::<Vec<_>>();
                    if let Atom::Var(i)=e.output{
                        let i=root(&mut parent,i);
                        if let Some(&j)=seen.get(&key){
                            let j=root(&mut parent,j);
                            if i!=j{parent[i.max(j)]=i.min(j);changed=true;}
                        }else{seen.insert(key,i);}
                    }
                }
            }
            if !changed{break;}
        }
        let mut ids=BTreeMap::new();let mut trace_map=Vec::new();
        for i in 0..source.variables{
            let r=root(&mut parent,i);let next=ids.len();
            trace_map.push(*ids.entry(r).or_insert(next));
        }
        let ren=|a:Atom|match a{Atom::Const(x)=>Atom::Const(x),Atom::Var(i)=>Atom::Var(trace_map[i])};
        for b in &mut blocks{
            let mut seen=BTreeSet::new();
            b.equations.retain_mut(|e|{
                e.inputs=e.inputs.iter().map(|&a|ren(a)).collect();e.output=ren(e.output);
                seen.insert((e.inputs.clone(),e.output))
            });
        }
        let labels=source.labels.iter().map(|l|Label{terms:l.terms.iter().map(|&(c,a)|(c,ren(a))).collect(),
            target:l.target,penalty:l.penalty}).collect();
        let eliminated_equations=equations-blocks.iter().map(|b|b.equations.len()).sum::<usize>();
        let junction=Junction{variables:ids.len(),blocks,labels};junction.validate()?;
        Ok((Self{attachments:canonical,junction,coefficient_maps:maps,trace_map,eliminated_equations},work))
    }
    pub fn independent(source:&Junction,max_work:usize)->Result<(Self,usize),&'static str>{
        Self::attach(source,source.blocks.iter().enumerate().map(|(i,b)|Attachment{
            owner:i,transport:Transport::identity(b.arity)}).collect(),max_work)
    }
    /// Explicit original-context view for the existing Network::lower.
    /// This is a compatibility projection, not canonical storage.
    pub fn expand(&self,s:&Solution)->Result<Solution,&'static str>{
        if s.trace.len()!=self.junction.variables||s.coefficients.len()!=self.junction.blocks.len(){
            return Err("constituent solution shape");
        }
        let mut coefficients=Vec::new();
        for (a,map) in self.attachments.iter().zip(&self.coefficient_maps){
            let c=&s.coefficients[a.owner];
            if c.len()!=self.junction.blocks[a.owner].basis.len(){return Err("constituent coefficient shape");}
            coefficients.push(map.iter().map(|&i|c[i]).collect());
        }
        Ok(Solution{optimum:s.optimum,trace:self.trace_map.iter().map(|&i|s.trace[i]).collect(),coefficients,work:s.work})
    }
    pub fn capacity(&self)->Capacity{
        Capacity{generators:self.junction.blocks.iter().map(|b|b.basis.len()).sum(),
            attachments:self.attachments.len(),
            transport:self.attachments.iter().map(|a|a.transport.map.iter().enumerate().filter(|(i,j)|*i!=**j).count()).sum(),
            equations:self.junction.blocks.iter().map(|b|b.equations.len()).sum(),
            trace:self.junction.variables}
    }
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct Capacity{pub generators:usize,pub attachments:usize,pub transport:usize,pub equations:usize,pub trace:usize}
impl Capacity{
    // Declared logical proxy, not bytes, MDL optimality or physical time.
    pub fn logical_cost(self)->usize{self.generators+self.attachments+self.transport+self.equations+self.trace}
}
#[derive(Debug)]
pub struct Discovery{pub fabric:Fabric,pub solution:Solution,pub trials:usize,pub accepted:usize,
    pub reserved_work:usize,pub reserved_cells:usize}
/// Discover identity-interface sharing, without supplied equivalence labels.
/// Test each proposed merge against ALL training consumers. Incompatible
/// merges are rejected; the contextual operation stays independent. Greedy
/// finite search, not a global sharing optimum. Reserve budget even for
/// infeasible solves; resource refusal is never evidence of contradiction.
pub fn discover(source:&Junction,per_trial:Budget,attach_work:usize,max_trials:usize)
    ->Result<Option<Discovery>,&'static str>{
    if max_trials>100000{return Err("constituent trial limit");}
    let (mut fabric,_)=Fabric::independent(source,attach_work)?;
    let Some(mut solution)=fabric.junction.solve(per_trial)? else{return Ok(None);};
    let (mut trials,mut accepted)=(0usize,0usize);
    let mut proposals=Vec::new();
    for i in 0..source.blocks.len(){
        for j in 0..i{
            if proposals.len()>=max_trials{break;}
            let (a,b)=(&source.blocks[i],&source.blocks[j]);
            if a.arity==b.arity&&a.basis==b.basis{proposals.push((i,j));}
        }
        if proposals.len()>=max_trials{break;}
    }
    for (i,j) in proposals{
        let a=fabric.attachments[i].owner;let b=fabric.attachments[j].owner;
        if a==b{continue;}
        let mut at=fabric.attachments.clone();
        for r in &mut at{if r.owner==a{r.owner=b;}}
        trials+=1;
        let (candidate,_)=Fabric::attach(source,at,attach_work)?;
        if candidate.capacity().logical_cost()>=fabric.capacity().logical_cost(){continue;}
        if let Some(s)=candidate.junction.solve(per_trial)?{
            if s.optimum.loss<=solution.optimum.loss{fabric=candidate;solution=s;accepted+=1;}
        }
    }
    let reserved_work=per_trial.work.checked_add(attach_work).and_then(|n|n.checked_mul(trials+1)).ok_or("discovery budget overflow")?;
    let reserved_cells=per_trial.cells.checked_mul(trials+1).ok_or("discovery budget overflow")?;
    Ok(Some(Discovery{fabric,solution,trials,accepted,reserved_work,reserved_cells}))
}

#[cfg(test)]
mod tests{
    use super::*;
    const B:Budget=Budget{cells:100000,work:10000000,scope:12};
    fn block(inputs:Vec<Atom>,out:usize)->Block{Block{arity:2,basis:vec![vec![0],vec![1]],
        equations:vec![Equation{inputs,output:Atom::Var(out)}]}}
    fn hard(v:usize,y:i8)->Label{Label{terms:vec![(1,Atom::Var(v))],target:y,penalty:None}}
    #[test]
    fn acquire_reuse_and_refuse_destructive_glue(){
        let (a,b)=(Atom::Const(1),Atom::Const(0));
        let j=Junction{variables:4,blocks:vec![block(vec![a,b],0),block(vec![b,a],1),
            block(vec![a,b],2),block(vec![b,a],3)],
            labels:vec![hard(0,1),hard(1,-1),hard(2,1),hard(3,1)]};
        let d=discover(&j,B,100000,12).unwrap().unwrap();
        assert_eq!(d.solution.optimum.loss,0);
        assert!(d.fabric.junction.blocks.len()<4);
        assert_ne!(d.fabric.attachments[1].owner,d.fabric.attachments[3].owner);
        let expanded=d.fabric.expand(&d.solution).unwrap();
        assert_eq!(expanded.trace,vec![1,-1,1,1]);
        // Original compatible contexts are not independently allocated.
        assert_eq!(d.fabric.attachments[0].owner,d.fabric.attachments[2].owner);
    }
    #[test]
    fn swapped_operands_and_nonprefix_reuse(){
        let j=Junction{variables:4,blocks:vec![
            block(vec![Atom::Const(1),Atom::Const(0)],0),
            block(vec![Atom::Const(0),Atom::Const(1)],1),
            block(vec![Atom::Var(0),Atom::Const(1)],2),
            block(vec![Atom::Var(1),Atom::Const(1)],3)],
            labels:vec![hard(0,1),hard(1,1),hard(2,0),hard(3,0)]};
        let at=vec![Attachment{owner:0,transport:Transport::identity(2)},
            Attachment{owner:0,transport:Transport{map:vec![1,0]}},
            Attachment{owner:2,transport:Transport::identity(2)},
            Attachment{owner:2,transport:Transport::identity(2)}];
        let (f,_)=Fabric::attach(&j,at,10000).unwrap();
        assert_eq!(f.junction.variables,2);assert_eq!(f.eliminated_equations,2);
        let s=f.junction.solve(B).unwrap().unwrap();let e=f.expand(&s).unwrap();
        assert_eq!(e.trace,vec![1,1,0,0]);
        assert_eq!(e.coefficients[0][0],e.coefficients[1][1]);
    }
}
