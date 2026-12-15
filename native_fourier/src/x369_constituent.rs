//! Canonical constituent ownership over the original junction acquisition.
//! Donors: TypedHyperfabricPantsGluingBridgeExact, RecursiveFibreTower,
//! SelfIndexedDemandEvaluatorExact, RecursiveRadixHypervoxel.
//! Original Leech-LILA: Anatolii Kornienko. DASHI extension.
//! Contextual positions are references, NOT parameter or mutable-state owners.
//! This is a finite registered quotient and greedy discovery, not an
//! extensional equality decision for the tetrational carrier.
use crate::x369_junction_learning::{Atom,Block,Budget,Equation,Junction,Label,Solution};
use std::collections::{BTreeMap,BTreeSet};

#[derive(Clone,Debug,PartialEq,Eq)]
pub struct Transport{
    /// Canonical operand j is supplied by original contextual operand map[j].
    pub map:Vec<usize>,
}
impl Transport{
    pub fn identity(n:usize)->Self{Self{map:(0..n).collect()}}
    fn valid(&self,n:usize)->bool{
        self.map.len()==n&&self.map.iter().copied().collect::<BTreeSet<_>>().into_iter().eq(0..n)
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
/// Check a proposed canonical Fabric against ALL retained coefficient
/// evidence, including previous windows whose trace has been eliminated.
/// Use the existing typed transport and basis maps, not a second
/// ownership-discovery rule. A candidate does not mutate the bank or
/// assert unseen-consumer sufficiency.
pub fn persistent_candidate(bank:&crate::x369_junction_learning::CreditBank,
    attachments:Vec<Attachment>,attach_work:usize,b:Budget)
    ->Result<Option<Solution>,&'static str>{
    let source=bank.shape_junction();
    let (fabric,_)=Fabric::attach(&source,attachments,attach_work)?;
    let mut seen=BTreeMap::<(usize,usize),(usize,usize)>::new();let mut equalities=Vec::new();
    for (i,a) in fabric.attachments.iter().enumerate(){
        for (j,&k) in fabric.coefficient_maps[i].iter().enumerate(){
            if let Some(&prior)=seen.get(&(a.owner,k)){
                equalities.push((prior,(i,j)));
            }else{seen.insert((a.owner,k),(i,j));}
        }
    }
    bank.candidate_equalities(&equalities,b)
}

/// Discover identity-interface sharing, without supplied equivalence labels.
/// Test each proposed merge against ALL training consumers. Incompatible
/// merges are rejected; the contextual operation stays independent. Greedy
/// finite search, not a global sharing optimum. Reserve budget even for
/// infeasible solves; resource refusal is never evidence of contradiction.
pub fn discover(source:&Junction,per_trial:Budget,attach_work:usize,max_trials:usize)
    ->Result<Option<Discovery>,&'static str>{
    discover_learned_prefix(source,source.blocks.len(),per_trial,attach_work,max_trials)
}
/// Keep fixed structural/anchor owners outside candidate equivalence.
/// Existing candidate-only greedy discovery is reused, not another
/// factorization engine. A lower training loss/cost is not unseen-domain
/// authority; the source Junction remains available for intervention.
pub fn discover_learned_prefix(source:&Junction,learned:usize,per_trial:Budget,
    attach_work:usize,max_trials:usize)->Result<Option<Discovery>,&'static str>{
    if learned>source.blocks.len()||max_trials>100000{return Err("constituent trial limit");}
    let (mut fabric,_)=Fabric::independent(source,attach_work)?;
    let Some(mut solution)=fabric.junction.solve(per_trial)? else{return Ok(None);};
    let (mut trials,mut accepted)=(0usize,0usize);
    // Group by the complete declared input/basis signature before proposing
    // matches. Bound candidate construction, including unsuccessful scans.
    let mut groups=BTreeMap::<(usize,Vec<Vec<usize>>),Vec<usize>>::new();
    for (i,b) in source.blocks.iter().take(learned).enumerate(){
        groups.entry((b.arity,b.basis.clone())).or_default().push(i);
    }
    let mut proposals=Vec::new();
    'groups: for members in groups.values(){
        for (n,&i) in members.iter().enumerate(){
            for &j in &members[..n]{
                if proposals.len()>=max_trials{break 'groups;}
                proposals.push((i,j));
            }
        }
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

/// Bounded role-binding discovery on a proposed pair of original contextual
/// blocks. Unlike identity-only discovery, do not require the caller to
/// nominate the transport. Retain ALL training-compatible permutations;
/// these are candidates, not semantic or intervention authority.
/// The per-trial allocation is divided across the baseline and permutations.
#[derive(Debug)]
pub struct TransportCandidate{
    pub transport:Transport,pub fabric:Fabric,pub solution:Solution,
}
pub fn discover_role_bindings(source:&Junction,left:usize,right:usize,
    budget:Budget,attach_work:usize)->Result<Vec<TransportCandidate>,&'static str>{
    source.validate()?;
    if left==right{return Err("distinct original contexts required");}
    let a=source.blocks.get(left).ok_or("left role binding")?;
    let z=source.blocks.get(right).ok_or("right role binding")?;
    let n=a.arity;
    if n!=z.arity||!(1..=3).contains(&n){return Err("bounded role carrier");}
    let mut maps=Vec::new();
    fn visit(n:usize,path:&mut Vec<usize>,maps:&mut Vec<Vec<usize>>){
        if path.len()==n{maps.push(path.clone());return;}
        for i in 0..n{if !path.contains(&i){path.push(i);visit(n,path,maps);path.pop();}}
    }
    visit(n,&mut Vec::new(),&mut maps);
    let trials=maps.len()+1;
    let part=Budget{cells:budget.cells/trials,work:budget.work/trials,scope:budget.scope};
    let attach=attach_work/trials;
    if attach==0||part.cells==0||part.work==0{return Err("role binding budget");}
    let (baseline,_)=Fabric::independent(source,attach)?;
    let Some(base)=baseline.junction.solve(part)? else{return Ok(Vec::new());};
    let target=Transport::identity(n).basis(a)?;
    let mut candidates=Vec::new();
    for map in maps{
        let transport=Transport{map};
        if transport.basis(z)?!=target{continue;}
        let mut attachments=source.blocks.iter().enumerate().map(|(i,b)|Attachment{
            owner:i,transport:Transport::identity(b.arity)}).collect::<Vec<_>>();
        attachments[right]=Attachment{owner:left,transport:transport.clone()};
        let (fabric,_)=Fabric::attach(source,attachments,attach)?;
        if let Some(solution)=fabric.junction.solve(part)?{
            if solution.optimum.loss<base.optimum.loss{return Err("role restriction improved original optimum");}
            if solution.optimum.loss==base.optimum.loss{
                candidates.push(TransportCandidate{transport,fabric,solution});
            }
        }
    }
    Ok(candidates)
}

/// Append an unlabelled deterministic application of an EXISTING owner.
/// Fresh output addresses and earlier operands guarantee a unique query
/// extension of every original trace/coefficient assignment. No new
/// coefficients, labels, owner merges or latent targets are introduced.
#[derive(Clone,Debug)]
pub struct QueryApplication{pub owner:usize,pub inputs:Vec<Atom>}
pub fn extend_queries(training:&Junction,queries:&[QueryApplication])
    ->Result<(Junction,Vec<Atom>),&'static str>{
    training.validate()?;
    if queries.len()>4096{return Err("intervention query budget");}
    let mut out=training.clone();let mut results=Vec::new();
    for q in queries{
        let variables=out.variables;
        let b=out.blocks.get_mut(q.owner).ok_or("unknown intervention constituent")?;
        if q.inputs.len()!=b.arity||q.inputs.iter().any(|a|match *a{
            Atom::Const(t)=>!(-1..=1).contains(&t),Atom::Var(i)=>i>=variables
        }){return Err("intervention operand binding");}
        if out.variables>=4096{return Err("intervention trace budget");}
        let y=Atom::Var(out.variables);out.variables+=1;
        b.equations.push(Equation{inputs:q.inputs.clone(),output:y});results.push(y);
    }
    out.validate()?;Ok((out,results))
}

/// Consumer-specific intervention gate. The supplied Junction includes
/// the unlabelled query/intervention equations on the SAME coefficient
/// owners and the original training labels. Query terms are never
/// training targets. For deterministic extensions, adding query equations
/// does not remove any training model. Caller must establish that premise;
/// generic cyclic Junctions need not satisfy it.
/// Returns an exact mask of the possible consumer trits among ALL
/// training-loss minimizers (bit0=-1, bit1=0, bit2=+1).
pub fn consumer_mask(j:&Junction,terms:&[(i8,Atom)],b:Budget)
    ->Result<Option<(u64,u8)>,&'static str>{
    let part=Budget{cells:b.cells/4,work:b.work/4,scope:b.scope};
    let Some(base)=j.solve(part)? else{return Ok(None);};
    let mut mask=0u8;
    for y in -1i8..=1{
        let mut q=j.clone();
        q.labels.push(Label{terms:terms.to_vec(),target:y,penalty:None});
        if let Some(s)=q.solve(part)?{
            if s.optimum.loss<base.optimum.loss{return Err("consumer restriction improved optimum");}
            if s.optimum.loss==base.optimum.loss{mask|=1u8<<((y+1) as u32);}
        }
    }
    if mask==0{return Err("non-total trit consumer partition");}
    Ok(Some((base.optimum.loss,mask)))
}

/// Distinguish refusal, unresolved credit and a forced wrong observation.
/// Do not amend the training family here: repair is an explicit acquisition.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum ConsumerCheck{Empty,Forced,Obstruction{possible:u8},Unresolved{possible:u8}}
pub fn check_consumer(j:&Junction,terms:&[(i8,Atom)],expected:i8,b:Budget)
    ->Result<ConsumerCheck,&'static str>{
    if !(-1..=1).contains(&expected){return Err("invalid expected consumer trit");}
    let Some((_,mask))=consumer_mask(j,terms,b)? else{return Ok(ConsumerCheck::Empty);};
    let bit=1u8<<((expected+1) as u32);
    Ok(if mask==bit{ConsumerCheck::Forced}
        else if mask&bit==0{ConsumerCheck::Obstruction{possible:mask}}
        else{ConsumerCheck::Unresolved{possible:mask}})
}

/// On this finite retained optimal family, test a requested internal seam.
/// A matching witness is not automatically a theorem: demand every
/// minimizer agree, not just one selected representative.
#[derive(Debug)]
pub enum SeamCheck{Forced{loss:u64},Separated{difference:i8,witness:Solution},Empty}
pub fn check_seam(j:&Junction,left:Atom,right:Atom,b:Budget)->Result<SeamCheck,&'static str>{
    let part=Budget{cells:b.cells/3,work:b.work/3,scope:b.scope};
    let Some(base)=j.solve(part)? else{return Ok(SeamCheck::Empty);};
    for difference in [-1,1]{
        let mut test=j.clone();
        test.labels.push(Label{terms:vec![(1,left),(-1,right)],target:difference,penalty:None});
        if let Some(witness)=test.solve(part)?{
            if witness.optimum.loss<base.optimum.loss{return Err("seam restriction improved optimum");}
            if witness.optimum.loss==base.optimum.loss{return Ok(SeamCheck::Separated{difference,witness});}
        }
    }
    Ok(SeamCheck::Forced{loss:base.optimum.loss})
}

/// Sparse typed constituent address registry. Matches are on admitted
/// identities only; no equality of arbitrary functions is assumed.
/// Rank/depth refinement is separate from the function universe level.
#[derive(Clone,Copy,Debug,PartialEq,Eq,PartialOrd,Ord)]
pub enum Tower{Triadic,Nonary}
#[derive(Clone,Debug,PartialEq,Eq,PartialOrd,Ord)]
pub struct Address{pub tower:Tower,pub level:u32,pub rank:usize,pub blocks:Vec<Vec<u8>>}
impl Address{
    pub fn refine(&self,child:Vec<u8>)->Result<Self,&'static str>{
        if self.rank==0||child.len()!=self.rank||child.iter().any(|&x|x>2)||self.blocks.len()>=4096{
            return Err("recursive address block");
        }
        let mut out=self.clone();out.blocks.push(child);Ok(out)
    }
    pub fn coarsen(&self)->Option<Self>{let mut out=self.clone();out.blocks.pop()?;Some(out)}
    fn valid(&self)->bool{self.rank>0&&self.rank<=64&&self.blocks.len()<=4096&&
        self.blocks.iter().all(|b|b.len()==self.rank&&b.iter().all(|&x|x<=2))}
}
#[derive(Clone,Debug,PartialEq,Eq)]
pub struct ConstituentId{pub address:Address,pub local:usize}
/// A demanded higher-level predicate section over already admitted
/// lower-level constituent identities. Missing entries refuse, rather
/// than materialize or silently zero-fill an entire function universe.
#[derive(Default)]
pub struct DemandSection{writes:BTreeMap<Address,BTreeMap<Address,u8>>}
impl DemandSection{
    pub fn write(&mut self,owner:Address,operand:Address,digit:u8)->Result<(),&'static str>{
        let radix=match owner.tower{Tower::Triadic=>3,Tower::Nonary=>9};
        if !owner.valid()||!operand.valid()||owner.tower!=operand.tower||
            operand.level.checked_add(1)!=Some(owner.level)||digit>=radix{
            return Err("demand section universe/operand mismatch");
        }
        let w=self.writes.entry(owner).or_default();
        if let Some(&v)=w.get(&operand){
            if v!=digit{return Err("conflicting constituent observation");}
        }else{w.insert(operand,digit);}
        Ok(())
    }
    pub fn resolve(&self,owner:&Address,operand:&Address)->Option<u8>{
        self.writes.get(owner)?.get(operand).copied()
    }
    pub fn entries(&self)->usize{self.writes.values().map(|w|w.len()).sum()}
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
    #[test]
    fn seam_witness_is_not_global_compatibility(){
        let blocks=(0..3).map(|i|Block{arity:0,basis:vec![vec![]],
            equations:vec![Equation{inputs:vec![],output:Atom::Var(i)}]}).collect();
        let eq=|a,b,y|Label{terms:vec![(1,Atom::Var(a)),(-1,Atom::Var(b))],target:y,penalty:None};
        let mut j=Junction{variables:3,blocks,labels:vec![eq(0,1,0)]};
        assert!(matches!(check_seam(&j,Atom::Var(0),Atom::Var(1),B).unwrap(),SeamCheck::Forced{..}));
        assert!(matches!(check_seam(&j,Atom::Var(1),Atom::Var(2),B).unwrap(),SeamCheck::Separated{..}));
        j.labels.push(eq(1,2,0));
        assert!(j.solve(B).unwrap().is_some());
        j.labels.push(eq(0,2,1));assert!(j.solve(B).unwrap().is_none());
        for i in 0..3{let mut p=j.clone();p.labels.remove(i);assert!(p.solve(B).unwrap().is_some());}
    }
    #[test]
    fn recursive_address_and_higher_universe_demand(){
        let root=Address{tower:Tower::Nonary,level:2,rank:2,blocks:vec![]};
        let operand=root.refine(vec![0,2]).unwrap();
        assert_eq!(operand.coarsen(),Some(root.clone()));
        let owner=Address{level:3,..root.clone()};
        let mut d=DemandSection::default();
        d.write(owner.clone(),operand.clone(),8).unwrap();
        assert_eq!(d.resolve(&owner,&operand),Some(8));assert_eq!(d.resolve(&owner,&root),None);
        assert!(d.write(owner.clone(),operand.clone(),7).is_err());
        assert!(d.write(owner,Address{level:1,..root},1).is_err());assert_eq!(d.entries(),1);
    }

    #[test]
    fn contextual_modular_difference_transfer_and_native_descriptor_sharing(){
        use crate::x369::{Variable,Field,Decision,DevicePorts,execute_selected};
        use crate::x369_junction_learning::{Network,Expert,Basis,Episode,Step,Readout};
        let f=Basis{variables:vec![Variable::Input(0),Variable::Gather{input:0,map:vec![1,0]}],
            terms:vec![vec![0],vec![1]]};
        let t=Basis{variables:vec![Variable::Input(2)],terms:vec![vec![0]]};
        let n=Network{width:2,experts:vec![Expert{f:f.clone(),t:t.clone()},Expert{f,t}]};
        let train=vec![
            Episode{steps:vec![Step{x:vec![1,0],selected:vec![0]}],
                labels:vec![Readout{terms:vec![(1,0,0)],target:1,penalty:None},
                    Readout{terms:vec![(1,0,1)],target:-1,penalty:None}]},
            Episode{steps:vec![Step{x:vec![0,1],selected:vec![1]}],
                labels:vec![Readout{terms:vec![(1,1,0)],target:-1,penalty:None},
                    Readout{terms:vec![(1,1,1)],target:1,penalty:None}]}
        ];
        let j=n.unroll(&train).unwrap();
        let d=discover(&j,B,100000,32).unwrap().unwrap();
        assert_eq!(d.fabric.junction.blocks.len(),2);
        assert_eq!(d.fabric.capacity().generators,3);
        let p=n.lower(&d.fabric.expand(&d.solution).unwrap()).unwrap();
        let bank=DevicePorts::lower(2,&p).unwrap();
        assert_eq!(bank.descriptors[0],bank.descriptors[2]);
        let history=[Field::constant(2,0).unwrap(),Field::constant(2,1).unwrap()];
        for a in -1i8..=1{for b in -1i8..=1{
            let x=Field::from_trits(&[a,b]).unwrap();
            let r=execute_selected(&x,&history,&p,&Decision{ids:vec![0,1],signs:vec![1,1]}).unwrap();
            let y=Field::from_trits(&[(a-b+1).rem_euclid(3)-1,(b-a+1).rem_euclid(3)-1]).unwrap();
            assert_eq!(r.unweighted,vec![y.clone(),y]);
        }}
    }

    #[test]
    fn consumer_intervention_distinguishes_ambiguity_and_wrong_geometry(){
        // Training only at a=+1,b=0 and a=0,b=+1. Query at a=-1,b=+1.
        // These two labels identify modular difference in the affine family,
        // but this is a false equivalence for ordered comparison.
        let j=Junction{variables:3,blocks:vec![Block{arity:2,basis:vec![vec![0],vec![1]],
            equations:vec![
                Equation{inputs:vec![Atom::Const(1),Atom::Const(0)],output:Atom::Var(0)},
                Equation{inputs:vec![Atom::Const(0),Atom::Const(1)],output:Atom::Var(1)},
                Equation{inputs:vec![Atom::Const(-1),Atom::Const(1)],output:Atom::Var(2)}
            ]}],labels:vec![hard(0,1),hard(1,-1)]};
        let b=Budget{cells:100000,work:10000000,scope:12};
        let query=[(1,Atom::Var(2))];
        assert_eq!(check_consumer(&j,&query,1,b).unwrap(),ConsumerCheck::Forced);
        assert_eq!(check_consumer(&j,&query,-1,b).unwrap(),ConsumerCheck::Obstruction{possible:4});
        let mut partial=j.clone();partial.labels.pop();
        assert_eq!(check_consumer(&partial,&query,-1,b).unwrap(),ConsumerCheck::Unresolved{possible:7});
        assert!(check_consumer(&j,&query,1,Budget{cells:1,..b}).is_err());
    }

    #[test]
    fn transfer_queries_preserve_the_original_training_family(){
        let training=Junction{variables:2,blocks:vec![
            block(vec![Atom::Const(1),Atom::Const(0)],0),
            block(vec![Atom::Const(0),Atom::Const(1)],1)
        ],labels:vec![hard(0,1),hard(1,-1)]};
        let b=Budget{cells:100000,work:10000000,scope:12};
        let (fabric,_)=Fabric::attach(&training,vec![
            Attachment{owner:0,transport:Transport::identity(2)},
            Attachment{owner:0,transport:Transport::identity(2)}
        ],10000).unwrap();
        let base=fabric.junction.solve(b).unwrap().unwrap().optimum;
        let (q,ys)=extend_queries(&fabric.junction,&[
            QueryApplication{owner:0,inputs:vec![Atom::Const(-1),Atom::Const(1)]},
            QueryApplication{owner:0,inputs:vec![Atom::Const(1),Atom::Const(-1)]},
        ]).unwrap();
        assert_eq!(q.solve(b).unwrap().unwrap().optimum,base);
        assert_eq!(check_consumer(&q,&[(1,ys[0]),(1,ys[1])],0,b).unwrap(),ConsumerCheck::Forced);
        assert_eq!(check_consumer(&q,&[(1,ys[0])],-1,b).unwrap(),ConsumerCheck::Obstruction{possible:4});
        assert!(extend_queries(&fabric.junction,&[QueryApplication{owner:0,
            inputs:vec![Atom::Var(4096),Atom::Const(0)]}]).is_err());
    }

    #[test]
    fn role_transport_discovery_without_supplied_permutation(){
        let training=Junction{variables:4,blocks:vec![
            Block{arity:2,basis:vec![vec![0],vec![1]],equations:vec![
                Equation{inputs:vec![Atom::Const(1),Atom::Const(0)],output:Atom::Var(0)},
                Equation{inputs:vec![Atom::Const(0),Atom::Const(1)],output:Atom::Var(1)}
            ]},
            Block{arity:2,basis:vec![vec![0],vec![1]],equations:vec![
                Equation{inputs:vec![Atom::Const(1),Atom::Const(0)],output:Atom::Var(2)},
                Equation{inputs:vec![Atom::Const(0),Atom::Const(1)],output:Atom::Var(3)}
            ]}
        ],labels:vec![hard(0,1),hard(1,-1),hard(2,-1),hard(3,1)]};
        let b=Budget{cells:100000,work:10000000,scope:12};
        let candidates=discover_role_bindings(&training,0,1,b,10000).unwrap();
        assert_eq!(candidates.len(),1);assert_eq!(candidates[0].transport.map,vec![1,0]);
        // Unknown role order stays ambiguous if neither training domain
        // contains a differentiating observation.
        let mut symmetric=training.clone();
        symmetric.labels=vec![hard(0,1),hard(1,1),hard(2,1),hard(3,1)];
        assert_eq!(discover_role_bindings(&symmetric,0,1,b,10000).unwrap().len(),2);
    }

    #[test]
    fn anchored_operators_excluded_from_learned_ownership_discovery(){
        let j=Junction{variables:2,blocks:vec![
            Block{arity:1,basis:vec![vec![0]],equations:vec![
                Equation{inputs:vec![Atom::Const(1)],output:Atom::Var(0)}]},
            Block{arity:1,basis:vec![vec![0]],equations:vec![
                Equation{inputs:vec![Atom::Const(1)],output:Atom::Var(1)}]},
            Block{arity:1,basis:vec![vec![0]],equations:vec![
                Equation{inputs:vec![Atom::Const(1)],output:Atom::Const(1)}]}
        ],labels:vec![hard(0,1),hard(1,1)]};
        let b=Budget{cells:100000,work:10000000,scope:12};
        let d=discover_learned_prefix(&j,2,b,10000,10).unwrap().unwrap();
        assert_eq!(d.fabric.attachments[0].owner,d.fabric.attachments[1].owner);
        assert_ne!(d.fabric.attachments[0].owner,d.fabric.attachments[2].owner);
        assert!(discover_learned_prefix(&j,4,b,10000,10).is_err());
    }

    #[test]
    fn persistent_sharing_candidate_reopens_after_new_credit(){
        use crate::x369_junction_learning::CreditBank;
        let window=|target|Junction{variables:2,blocks:vec![
            Block{arity:1,basis:vec![vec![0]],equations:vec![
                Equation{inputs:vec![Atom::Const(1)],output:Atom::Var(0)}]},
            Block{arity:1,basis:vec![vec![0]],equations:vec![
                Equation{inputs:vec![Atom::Const(1)],output:Atom::Var(1)}]},
        ],labels:vec![Label{terms:vec![(1,Atom::Var(0))],target:1,penalty:Some(1)},
                      Label{terms:vec![(1,Atom::Var(1))],target,penalty:Some(1)}]};
        let a=window(1);let mut bank=CreditBank::new(&a,2).unwrap();
        let b=Budget{cells:100000,work:10000000,scope:12};
        bank.observe(&a,2,b).unwrap().unwrap();
        let attachments=vec![Attachment{owner:0,transport:Transport::identity(1)};2];
        let before=bank.snapshot();
        assert!(persistent_candidate(&bank,attachments.clone(),10000,b).unwrap().is_some());
        assert_eq!(bank.snapshot(),before);
        for _ in 0..2{bank.observe(&window(-1),2,b).unwrap().unwrap();}
        assert!(persistent_candidate(&bank,attachments,10000,b).unwrap().is_none());
        assert_eq!(bank.optimum(b).unwrap().unwrap().coefficients,vec![vec![1],vec![-1]]);
    }

    #[test]
    fn transport_validates_exact_operand_permutation(){
        assert!(Transport::identity(0).valid(0));
        assert!(Transport{map:vec![2,0,1]}.valid(3));
        assert!(!Transport{map:vec![0,0,2]}.valid(3));
        assert!(!Transport{map:vec![0,1,3]}.valid(3));
        assert!(!Transport{map:vec![0,1]}.valid(3));
    }

}
