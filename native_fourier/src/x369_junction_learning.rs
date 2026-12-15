//! Exact finite-horizon network credit via local coefficient fibres and
//! separator contraction. Original Leech-LILA: Anatolii Kornienko.
//! No coefficient product enumeration. Sparse compatible rows on explicitly
//! charged local trace scopes and induced separators; no universal clock.
use crate::x369_conditional_learning::Affine;
use std::collections::{BTreeMap,BTreeSet};

fn bal(x:i8)->i8{(x+1).rem_euclid(3)-1}
fn trit(x:i8)->bool{(-1..=1).contains(&x)}
#[derive(Clone,Copy,Debug,PartialEq,Eq,PartialOrd,Ord)]
pub enum Atom{Const(i8),Var(usize)}
impl Atom{
    fn read(self,scope:&[usize],values:&[i8])->i8{
        match self{Self::Const(x)=>x,Self::Var(i)=>values[scope.binary_search(&i).expect("validated scope")]}
    }
    fn valid(self,n:usize)->bool{match self{Self::Const(x)=>trit(x),Self::Var(i)=>i<n}}
}
#[derive(Clone,Debug)]
pub struct Equation{pub inputs:Vec<Atom>,pub output:Atom}
#[derive(Clone,Debug)]
pub struct Block{pub arity:usize,pub basis:Vec<Vec<usize>>,pub equations:Vec<Equation>}
#[derive(Clone,Debug)]
pub struct Label{
    /// Fixed consumer: sum of signed trace coordinates over F3.
    pub terms:Vec<(i8,Atom)>,pub target:i8,
    /// None = hard; Some(weight) = weighted Hamming endpoint loss.
    pub penalty:Option<u64>,
}
#[derive(Clone,Copy,Debug)]
pub struct Budget{pub cells:usize,pub work:usize,pub scope:usize}
#[derive(Clone,Copy,Debug,Default,PartialEq,Eq)]
pub struct Work{pub cells:usize,pub operations:usize,pub peak_scope:usize}
impl Work{
    fn pay(&mut self,n:usize,b:Budget)->Result<(),&'static str>{
        self.operations=self.operations.checked_add(n).ok_or("network work overflow")?;
        if self.operations>b.work{return Err("network work budget");} Ok(())
    }
    fn check_scope(&mut self,n:usize,b:Budget)->Result<(),&'static str>{
        if n>b.scope{return Err("network separator scope budget");}
        self.peak_scope=self.peak_scope.max(n);Ok(())
    }
    fn store(&mut self,n:usize,b:Budget)->Result<(),&'static str>{
        self.cells=self.cells.checked_add(n).ok_or("network cell overflow")?;
        if self.cells>b.cells{return Err("network cell budget");}Ok(())
    }
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct Score{pub loss:u64,pub count:Option<u128>}
impl Score{
    fn one()->Self{Self{loss:0,count:Some(1)}}
    fn product(self,b:Self)->Result<Self,&'static str>{
        Ok(Self{loss:self.loss.checked_add(b.loss).ok_or("network loss overflow")?,
            count:self.count.zip(b.count).and_then(|(a,b)|a.checked_mul(b))})
    }
}
#[derive(Clone)]
struct Factor{scope:Vec<usize>,rows:BTreeMap<Vec<i8>,Score>}
struct Choice{variable:usize,scope:Vec<usize>,arg:BTreeMap<Vec<i8>,i8>}
fn union<'a>(it:impl Iterator<Item=&'a [usize]>)->Vec<usize>{
    it.flatten().copied().collect::<BTreeSet<_>>().into_iter().collect()
}
fn digits(mut i:usize,n:usize)->Vec<i8>{
    (0..n).map(|_|{let x=(i%3) as i8-1;i/=3;x}).collect()
}
fn project(scope:&[usize],outer:&[usize],values:&[i8])->Vec<i8>{
    scope.iter().map(|i|values[outer.binary_search(i).expect("subset scope")]).collect()
}
fn atoms_scope(atoms:impl Iterator<Item=Atom>)->Vec<usize>{
    atoms.filter_map(|a|match a{Atom::Var(i)=>Some(i),_=>None}).collect::<BTreeSet<_>>().into_iter().collect()
}
fn block_scope(block:&Block)->Vec<usize>{
    atoms_scope(block.equations.iter().flat_map(|e|e.inputs.iter().copied().chain(std::iter::once(e.output))))
}
fn restrict_block(block:&Block,scope:&[usize],values:&[i8],work:&mut Work,b:Budget)
    ->Result<Option<Affine>,&'static str>{
    let mut a=Affine::new(block.basis.len());
    for e in &block.equations{
        // Charge an upper bound on scalar row operations, not only calls.
        let k=block.basis.len();work.pay((k+1)*(2*k+1),b)?;
        let x=e.inputs.iter().map(|v|v.read(scope,values)).collect::<Vec<_>>();
        let q=block.basis.iter().map(|t|t.iter().fold(1,|p,&i|bal(p*x[i]))).collect::<Vec<_>>();
        let Some(next)=a.restrict(&q,e.output.read(scope,values)) else{return Ok(None);};a=next;
    }
    Ok(Some(a))
}
// Build only feasible local traces. After each equation, immediately
// restrict the shared coefficient fibre; no dense 3^scope table.
// A deterministic assignment to the prefix of equations has one RREF.
fn local_factor(block:&Block,work:&mut Work,b:Budget)->Result<Factor,&'static str>{
    let scope=block_scope(block);work.check_scope(scope.len(),b)?;
    let mut frontier=vec![(vec![None;scope.len()],Affine::new(block.basis.len()))];
    work.store(1,b)?;
    for eq in &block.equations{
        let positions=atoms_scope(eq.inputs.iter().copied().chain(std::iter::once(eq.output)))
            .iter().map(|i|scope.binary_search(i).unwrap()).collect::<Vec<_>>();
        let mut next=Vec::new();
        for (assignment,a) in frontier{
            let free=positions.iter().copied().filter(|&i|assignment[i].is_none()).collect::<Vec<_>>();
            let n=3usize.checked_pow(free.len() as u32).ok_or("local trace branch overflow")?;
            let k=block.basis.len();
            for i in 0..n{
                work.pay(1+(k+1)*(2*k+1),b)?;
                let mut values=assignment.clone();
                for (j,v) in free.iter().zip(digits(i,free.len())){values[*j]=Some(v);}
                let read=|atom:Atom|match atom{
                    Atom::Const(x)=>x,Atom::Var(i)=>values[scope.binary_search(&i).unwrap()].unwrap()
                };
                let x=eq.inputs.iter().map(|&v|read(v)).collect::<Vec<_>>();
                let q=block.basis.iter().map(|t|t.iter().fold(1,|p,&i|bal(p*x[i]))).collect::<Vec<_>>();
                if let Some(n)=a.restrict(&q,read(eq.output)){
                    work.store(1,b)?;next.push((values,n));
                }
            }
        }
        frontier=next;
        if frontier.is_empty(){break;}
    }
    let mut rows=BTreeMap::new();
    for (v,a) in frontier{
        let v=v.into_iter().collect::<Option<Vec<_>>>().ok_or("unpaid local trace")?;
        let s=Score{loss:0,count:Some(3u128.pow(a.dimension() as u32))};
        if rows.insert(v,s).is_some(){return Err("duplicate local trace");}
    }
    Ok(Factor{scope,rows})
}
// Bidi chart: retain the actual coefficient coordinates as separators
// when a block's complete trace scope is larger than the coefficient +
// single-application scope. Each equation is a local deterministic factor.
// No duplication of a coefficient owner across applications, and no
// 3^(all contextual trace coordinates) factor. The existing trace-side
// affine chart is still cheaper for many short or high-rank blocks.
fn coefficient_factor(block:&Block,eq:&Equation,coeff:&[usize],work:&mut Work,b:Budget)
    ->Result<Factor,&'static str>{
    let local=atoms_scope(eq.inputs.iter().copied().chain(std::iter::once(eq.output)));
    let scope=union([local.as_slice(),coeff].into_iter());
    work.check_scope(scope.len(),b)?;
    let mut rows=BTreeMap::new();
    // Enumerate only local inputs and coefficient separator, not the output.
    // If the output is already an input (cyclic equation), test it instead.
    let inputs=atoms_scope(eq.inputs.iter().copied());
    let free=union([inputs.as_slice(),coeff].into_iter());
    let n=3usize.checked_pow(free.len() as u32).ok_or("coefficient separator overflow")?;
    let terms_work=1+block.basis.iter().map(|t|1+t.len()).sum::<usize>();
    for i in 0..n{
        work.pay(terms_work+scope.len(),b)?;
        let v=digits(i,free.len());
        let xs=eq.inputs.iter().map(|a|a.read(&free,&v)).collect::<Vec<_>>();
        let y=block.basis.iter().zip(coeff).fold(0i8,|s,(t,&j)|{
            let q=t.iter().fold(1i8,|p,&k|bal(p*xs[k]));
            bal(s+q*v[free.binary_search(&j).unwrap()])
        });
        match eq.output{
            Atom::Const(t) if t!=y=>continue,
            Atom::Var(j) if free.binary_search(&j).is_ok() && Atom::Var(j).read(&free,&v)!=y=>continue,
            _=>(),
        }
        let key=scope.iter().map(|j|match free.binary_search(j){
            Ok(k)=>v[k],Err(_)=>y
        }).collect::<Vec<_>>();
        work.store(1,b)?;
        if rows.insert(key,Score::one()).is_some(){return Err("duplicate coefficient factor");}
    }
    Ok(Factor{scope,rows})
}
// Constant-anchor rows may uniquely determine an existing coefficient
// owner. Reuse its affine restriction instead of inserting new coefficient
// variables or enumerating the shared application history.
fn anchored_coefficients(block:&Block,work:&mut Work,b:Budget)
    ->Result<Option<Option<Vec<i8>>>,&'static str>{
    let anchors=block.equations.iter().filter(|e|matches!(e.output,Atom::Const(_))&&
        e.inputs.iter().all(|a|matches!(a,Atom::Const(_)))).cloned().collect::<Vec<_>>();
    if anchors.is_empty(){return Ok(Some(None));}
    let fixed=Block{arity:block.arity,basis:block.basis.clone(),equations:anchors};
    let Some(a)=restrict_block(&fixed,&[],&[],work,b)? else{return Ok(None);};
    if a.dimension()==0{Ok(Some(Some(a.member(&[])?)))}else{Ok(Some(None))}
}
fn anchored_factor(block:&Block,eq:&Equation,coeff:&[i8],work:&mut Work,b:Budget)
    ->Result<Factor,&'static str>{
    let scope=atoms_scope(eq.inputs.iter().copied().chain(std::iter::once(eq.output)));
    let free=atoms_scope(eq.inputs.iter().copied());
    work.check_scope(scope.len(),b)?;
    let n=3usize.checked_pow(free.len() as u32).ok_or("anchored separator overflow")?;
    let mut rows=BTreeMap::new();
    let cost=1+scope.len()+block.basis.iter().map(|t|1+t.len()).sum::<usize>();
    for i in 0..n{
        work.pay(cost,b)?;
        let v=digits(i,free.len());
        let xs=eq.inputs.iter().map(|a|a.read(&free,&v)).collect::<Vec<_>>();
        let y=block.basis.iter().zip(coeff).fold(0i8,|s,(t,&c)|{
            let q=t.iter().fold(1i8,|p,&k|bal(p*xs[k]));bal(s+c*q)
        });
        match eq.output{
            Atom::Const(t) if t!=y=>continue,
            Atom::Var(j) if free.binary_search(&j).is_ok() && Atom::Var(j).read(&free,&v)!=y=>continue,
            _=>(),
        }
        let key=scope.iter().map(|j|match free.binary_search(j){
            Ok(k)=>v[k],Err(_)=>y
        }).collect::<Vec<_>>();
        work.store(1,b)?;
        if rows.insert(key,Score::one()).is_some(){return Err("duplicate anchored factor");}
    }
    Ok(Factor{scope,rows})
}
// Exact reduced F3 polynomial in ORIGINAL coefficient addresses.
// x^3=x as a function on trits. No scalar magnitude, new learned
// owner or loss approximation. Intermediate monomials are budgeted.
type CreditPolynomial=BTreeMap<Vec<usize>,i8>;
fn polynomial_constant(t:i8)->CreditPolynomial{
    if t==0{BTreeMap::new()}else{BTreeMap::from([(Vec::new(),t)])}
}
fn polynomial_variable(i:usize)->CreditPolynomial{BTreeMap::from([(vec![i],1)])}
fn polynomial_add(out:&mut CreditPolynomial,key:Vec<usize>,v:i8,work:&mut Work,b:Budget)
    ->Result<(),&'static str>{
    work.pay(1+key.len(),b)?;
    if v==0{return Ok(());}
    let t=bal(out.get(&key).copied().unwrap_or(0)+v);
    if t==0{out.remove(&key);}
    else{
        if !out.contains_key(&key){work.store(1,b)?;}
        out.insert(key,t);
    }
    Ok(())
}
fn polynomial_mul(a:&CreditPolynomial,c:&CreditPolynomial,work:&mut Work,b:Budget)
    ->Result<CreditPolynomial,&'static str>{
    let mut out=CreditPolynomial::new();
    for (x,&p) in a{for (y,&q) in c{
        work.pay(1+x.len()+y.len(),b)?;
        let mut m=x.clone();m.extend(y);m.sort_unstable();
        let mut key=Vec::new();let mut i=0;
        while i<m.len(){
            let mut k=i+1;while k<m.len()&&m[k]==m[i]{k+=1;}
            key.push(m[i]);if (k-i)%2==0{key.push(m[i]);}i=k;
        }
        polynomial_add(&mut out,key,bal(p*q),work,b)?;
    }}
    Ok(out)
}
fn polynomial_label_factor(p:&CreditPolynomial,l:&Label,work:&mut Work,b:Budget)
    ->Result<Factor,&'static str>{
    let scope=p.keys().flatten().copied().collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>();
    work.check_scope(scope.len(),b)?;
    let n=3usize.checked_pow(scope.len() as u32).ok_or("polynomial label scope overflow")?;
    // Charge enumeration before allocating any table. A soft label has
    // one row per assignment; hard labels retain only compatible rows.
    let terms=p.iter().map(|(m,&c)|(m.iter().map(|i|scope.binary_search(i).unwrap()).collect::<Vec<_>>(),c))
        .collect::<Vec<_>>();
    let cost=1+scope.len()+terms.iter().map(|(m,_)|1+m.len()).sum::<usize>();
    if l.penalty.is_some()&&n>b.cells.saturating_sub(work.cells){return Err("network cell budget");}
    work.pay(n.checked_mul(cost).ok_or("polynomial label work overflow")?,b)?;
    let mut rows=BTreeMap::new();
    for i in 0..n{
        let key=digits(i,scope.len());
        let y=terms.iter().fold(0i8,|s,(m,c)|bal(s+m.iter().fold(*c,|v,&k|bal(v*key[k]))));
        let loss=if y==l.target{0}else if let Some(w)=l.penalty{w}else{continue;};
        work.store(1,b)?;rows.insert(key,Score{loss,count:Some(1)});
    }
    Ok(Factor{scope,rows})
}
enum CoefficientChart{Trace,Separator(Vec<usize>),Anchored(Vec<i8>)}
// Indexed natural join on common trace coordinates. Count once per
// compatible pair; assignment uniqueness prevents duplicate products.
fn join(a:Factor,c:Factor,work:&mut Work,b:Budget)->Result<Factor,&'static str>{
    let scope=union([a.scope.as_slice(),c.scope.as_slice()].into_iter());
    work.check_scope(scope.len(),b)?;
    let shared=a.scope.iter().copied().filter(|i|c.scope.binary_search(i).is_ok()).collect::<Vec<_>>();
    let mut index=BTreeMap::<Vec<i8>,Vec<(&Vec<i8>,Score)>>::new();
    for (v,&s) in &c.rows{
        work.pay(1,b)?;index.entry(project(&shared,&c.scope,v)).or_default().push((v,s));
    }
    let mut rows=BTreeMap::new();
    for (v,&s) in &a.rows{
        work.pay(1,b)?;
        if let Some(matches)=index.get(&project(&shared,&a.scope,v)){
            for &(z,t) in matches{
                work.pay(1,b)?;work.store(1,b)?;
                let key=scope.iter().map(|i|match a.scope.binary_search(i){
                    Ok(j)=>v[j],Err(_)=>z[c.scope.binary_search(i).unwrap()]
                }).collect::<Vec<_>>();
                if rows.insert(key,s.product(t)?).is_some(){return Err("duplicate separator join");}
            }
        }
    }
    Ok(Factor{scope,rows})
}
// Shared separator elimination. A strict subset of variables may be
// eliminated, retaining the remaining coefficient relation unchanged.
type Components=BTreeMap<usize,(BTreeSet<usize>,Vec<Factor>)>;
fn incidence_components(factors:Vec<Factor>,variables:usize,work:&mut Work,b:Budget)
    ->Result<(Components,Vec<Factor>,usize),&'static str>{
// Shared incidence partition for trace and retained-coefficient contraction.
        // Otherwise repeatedly scanning all width-W factors dominates
        // even when every physical neuron has a tiny local separator.
        fn root(p:&mut [usize],mut i:usize)->usize{
            while p[i]!=i{let j=p[i];p[i]=p[j];i=p[i];}i
        }
        let mut parent=(0..variables).collect::<Vec<_>>();
        let mut covered=vec![false;variables];
        for f in &factors{
            work.pay(1+f.scope.len(),b)?;
            if let Some(&a)=f.scope.first(){
                for &v in &f.scope{
                    if v>=variables{return Err("factor coordinate outside owner");}
                    covered[v]=true;
                    let x=root(&mut parent,a);let y=root(&mut parent,v);
                    if x!=y{parent[y]=x;}
                }
            }
        }
        let free=covered.iter().filter(|&&v|!v).count();
        let mut components=BTreeMap::<usize,(BTreeSet<usize>,Vec<Factor>)>::new();
        let mut constant=Vec::new();
        for f in factors{
            if let Some(&a)=f.scope.first(){
                let entry=components.entry(root(&mut parent,a)).or_default();
                entry.0.extend(f.scope.iter().copied());entry.1.push(f);
            }else{constant.push(f);}
        }

    Ok((components,constant,free))
}

fn eliminate(mut factors:Vec<Factor>,mut todo:BTreeSet<usize>,work:&mut Work,b:Budget,retain_choices:bool)
    ->Result<Option<(Vec<Factor>,Vec<Choice>)>,&'static str>{
    let mut choices=Vec::new();
    while !todo.is_empty(){
            let mut best=None;
            // Min induced scope; charge planning scans as well as joins.
            for &v in &todo{
                work.pay(factors.len().max(1),b)?;
                let s=union(factors.iter().filter(|f|f.scope.binary_search(&v).is_ok()).map(|f|f.scope.as_slice()));
                if s.is_empty(){return Err("unbound trace variable");}
                let key=(s.len(),v);
                if best.as_ref().map_or(true,|(k,_)|key<*k){best=Some((key,s));}
            }
            let ((_,v),full)=best.ok_or("no network separator")?;todo.remove(&v);
            let (mut bucket,rest):(Vec<_>,Vec<_>)=factors.into_iter().partition(|f|f.scope.binary_search(&v).is_ok());
            factors=rest;
            work.check_scope(full.len(),b)?;
            bucket.sort_by_key(|f|f.rows.len());
            let mut it=bucket.into_iter();
            let mut joint=it.next().ok_or("empty separator bucket")?;
            for other in it{joint=join(joint,other,work,b)?;if joint.rows.is_empty(){return Ok(None);}}
            let pos=joint.scope.binary_search(&v).unwrap();
            let scope=full.iter().copied().filter(|&i|i!=v).collect::<Vec<_>>();
            let mut rows=BTreeMap::<Vec<i8>,Score>::new();let mut arg=BTreeMap::new();
            for (mut key,q) in joint.rows{
                work.pay(1,b)?;
                let a=key.remove(pos);
                match rows.get_mut(&key){
                    Some(p) if p.loss==q.loss=>p.count=p.count.zip(q.count).and_then(|(a,b)|a.checked_add(b)),
                    Some(p) if p.loss<q.loss=>(),
                    Some(p)=>{*p=q;if retain_choices{arg.insert(key,a);}},
                    None=>{work.store(1,b)?;if retain_choices{arg.insert(key.clone(),a);}rows.insert(key,q);}
                }
            }
            if rows.is_empty(){return Ok(None);}
            factors.push(Factor{scope:scope.clone(),rows});
            if retain_choices{choices.push(Choice{variable:v,scope,arg});}
        }

    Ok(Some((factors,choices)))
}
fn label_factor(l:&Label,work:&mut Work,b:Budget)->Result<Factor,&'static str>{
    let scope=atoms_scope(l.terms.iter().map(|t|t.1));
    work.check_scope(scope.len(),b)?;
    let len=3usize.checked_pow(scope.len() as u32).ok_or("label scope overflow")?;
    let mut rows=BTreeMap::new();
    for i in 0..len{
        work.pay(1+l.terms.len(),b)?;
        let v=digits(i,scope.len());
        let y=l.terms.iter().fold(0,|s,(c,a)|bal(s+*c*a.read(&scope,&v)));
        if y==l.target{work.store(1,b)?;rows.insert(v,Score::one());}
        else if let Some(loss)=l.penalty{work.store(1,b)?;rows.insert(v,Score{loss,count:Some(1)});}
    }
    Ok(Factor{scope,rows})
}
#[derive(Debug)]
pub struct Solution{
    /// Count None means exact positive count exceeded u128; optimum loss
    /// and witnessed member remain exact (no count is fabricated).
    pub optimum:Score,
    /// One deterministic optimal trace and its explicit zero-free-coordinate
    /// section. The count, not this section, represents all optimal fits.
    pub trace:Vec<i8>,pub coefficients:Vec<Vec<i8>>,pub work:Work,
}
#[derive(Clone,Debug)]
pub struct Junction{pub variables:usize,pub blocks:Vec<Block>,pub labels:Vec<Label>}
impl Junction{
    pub(crate) fn validate(&self)->Result<(),&'static str>{
        if self.variables>4096||self.blocks.is_empty()||self.blocks.len()>4096||self.labels.len()>4096{
            return Err("network carrier budget");
        }
        for b in &self.blocks{
            let k=b.basis.len();
            if b.arity>64||k==0||k>64||b.equations.len()>4096{return Err("network block shape");}
            let mut seen=BTreeSet::new();
            for t in &b.basis{
                if t.len()>128||t.iter().any(|&i|i>=b.arity)||t.windows(2).any(|w|w[0]>w[1])||
                    t.windows(3).any(|w|w[0]==w[2])||!seen.insert(t){return Err("network basis");}
            }
            for e in &b.equations{
                if e.inputs.len()!=b.arity||!e.output.valid(self.variables)||
                    e.inputs.iter().any(|a|!a.valid(self.variables)){return Err("network equation");}
            }
        }
        for l in &self.labels{
            if !trit(l.target)||l.terms.len()>4096||l.terms.iter().any(|(c,a)|!trit(*c)||!a.valid(self.variables)){
                return Err("network label");
            }
        }
        Ok(())
    }
    /// Min-loss/count semiring: product joins independent coefficient
    /// blocks, minimization eliminates a shared trace variable, ties sum
    /// multiplicities. For a deterministic acyclic unroll each coefficient
    /// assignment has exactly one trace, hence counts are model counts.
    /// Generic Junctions not meeting that premise count trace/parameter pairs.
    pub fn solve(&self,b:Budget)->Result<Option<Solution>,&'static str>{
        self.solve_chart(b,true)
    }
    /// Original trace-only chart for differential acceptance. The hybrid
    /// path selects a chart from scope dimensions, never from held-out labels.
    pub fn solve_trace_reference(&self,b:Budget)->Result<Option<Solution>,&'static str>{
        self.solve_chart(b,false)
    }
    fn solve_chart(&self,b:Budget,hybrid:bool)->Result<Option<Solution>,&'static str>{
        self.validate()?;
        let mut work=Work::default();let mut factors=Vec::new();
        let mut total_variables=self.variables;
        let mut coefficient_slots=Vec::with_capacity(self.blocks.len());
        for block in &self.blocks{
            let trace=block_scope(block).len();
            let local=block.equations.iter().map(|e|atoms_scope(e.inputs.iter().copied()
                .chain(std::iter::once(e.output))).len()).max().unwrap_or(0);
            let k=block.basis.len();
            work.pay(1+block.equations.iter().map(|e|1+e.inputs.len()).sum::<usize>(),b)?;
            // Do not change the reference path's multiplicity or its
            // scope refusal behavior. Only the hybrid chart uses anchors.
            let fixed=if hybrid{match anchored_coefficients(block,&mut work,b)?{
                None=>return Ok(None),Some(v)=>v
            }}else{None};
            if let Some(coeff)=fixed{
                for e in &block.equations{
                    let f=anchored_factor(block,e,&coeff,&mut work,b)?;
                    if f.rows.is_empty(){return Ok(None);}
                    factors.push(f);
                }
                coefficient_slots.push(CoefficientChart::Anchored(coeff));
            }else if hybrid && !block.equations.is_empty() && k+local<trace{
                let end=total_variables.checked_add(k).ok_or("coefficient address overflow")?;
                if end>65536{return Err("hybrid separator address budget");}
                let coeff=(total_variables..end).collect::<Vec<_>>();
                total_variables=end;
                for e in &block.equations{
                    let f=coefficient_factor(block,e,&coeff,&mut work,b)?;
                    if f.rows.is_empty(){return Ok(None);}
                    factors.push(f);
                }
                coefficient_slots.push(CoefficientChart::Separator(coeff));
            }else{
                let f=local_factor(block,&mut work,b)?;
                if f.rows.is_empty(){return Ok(None);}
                factors.push(f);
                coefficient_slots.push(CoefficientChart::Trace);
            }
        }
        for l in &self.labels{
            let f=label_factor(l,&mut work,b)?;
            if f.rows.is_empty(){return Ok(None);}
            factors.push(f);
        }
        let (components,mut constant,free)=incidence_components(factors,total_variables,&mut work,b)?;
        if free!=0{return Err("unbound trace variable");}
        let mut choices=Vec::new();
        for (_, (todo,factors)) in components{

        let Some((factors,local_choices))=eliminate(factors,todo,&mut work,b,true)? else{return Ok(None);};
        choices.extend(local_choices);
            constant.extend(factors);
        }
        let mut score=Score::one();
        for f in constant{
            if !f.scope.is_empty(){return Err("uneliminated trace");}
            let Some(&q)=f.rows.get(&Vec::new()) else{return Ok(None);};score=score.product(q)?;
        }
        let all=(0..total_variables).collect::<Vec<_>>();let mut trace=vec![0;total_variables];
        for c in choices.into_iter().rev(){
            trace[c.variable]=*c.arg.get(&project(&c.scope,&all,&trace)).ok_or("invalid separator traceback")?;
        }
        let mut coefficients=Vec::new();
        for (block,slots) in self.blocks.iter().zip(coefficient_slots){
            match slots{
                CoefficientChart::Separator(slots)=>coefficients.push(slots.iter().map(|&i|trace[i]).collect()),
                CoefficientChart::Anchored(coeff)=>coefficients.push(coeff),
                CoefficientChart::Trace=>{
                    let a=restrict_block(block,&all,&trace,&mut work,b)?.ok_or("invalid network traceback")?;
                    coefficients.push(a.member(&vec![0;a.dimension()])?);
                }
            }
        }
        trace.truncate(self.variables);
        Ok(Some(Solution{optimum:score,trace,coefficients,work}))
    }
}

/// Persistent exact credit for reset, deterministically unrolled windows.
/// Only coefficient coordinates survive a window. Unlike keeping the old
/// optimum, retain every feasible coefficient assignment and its loss,
/// including currently suboptimal assignments that future credit can favor.
/// Fixed structural anchors remain outside the learned carrier.
#[derive(Clone)]
pub struct CreditBank{
    shapes:Vec<(usize,Vec<Vec<usize>>)>,
    slots:Vec<Vec<usize>>,
    factors:BTreeMap<Vec<usize>,Factor>,
    windows:usize,
}
impl CreditBank{
    pub fn new(j:&Junction,learned:usize)->Result<Self,&'static str>{
        j.validate()?;
        if learned==0||learned>j.blocks.len(){return Err("credit owner count");}
        let shapes=j.blocks[..learned].iter().map(|b|(b.arity,b.basis.clone())).collect();
        Self::from_shapes(shapes)
    }
    fn from_shapes(shapes:Vec<(usize,Vec<Vec<usize>>)>) -> Result<Self,&'static str>{
        if shapes.is_empty()||shapes.len()>4096{return Err("credit owner count");}
        let mut slots=Vec::new();let mut n=0usize;
        for (arity,basis) in &shapes{
            if *arity>64||basis.is_empty()||basis.len()>64{return Err("credit basis shape");}
            let mut seen=BTreeSet::new();
            for t in basis{
                if t.len()>128||t.iter().any(|&i|i>=*arity)||t.windows(2).any(|w|w[0]>w[1])||
                    t.windows(3).any(|w|w[0]==w[2])||!seen.insert(t){return Err("credit basis");}
            }
            let end=n.checked_add(basis.len()).ok_or("credit coordinate overflow")?;
            if end>65536{return Err("credit coordinate budget");}
            slots.push((n..end).collect());n=end;
        }
        Ok(Self{shapes,slots,factors:BTreeMap::new(),windows:0})
    }
    /// Install an independently verified complete consumer-loss relation.
    /// Each supplied row has unit trace multiplicity; omitted coefficient
    /// addresses remain free. Caller owns the equality of supplied losses
    /// to the causal source (e.g. GPU table + exhaustive native parity).
    /// This is an ordinary CreditBank, not a second optimizer.
    pub fn from_verified_consumer_tables(j:&Junction,learned:usize,windows:usize,
        tables:Vec<(Vec<usize>,BTreeMap<Vec<i8>,u64>)>,b:Budget)
        ->Result<Self,&'static str>{
        if windows==0||tables.is_empty(){return Err("empty verified credit table");}
        let mut out=Self::new(j,learned)?;let mut work=Work::default();
        for (scope,table) in tables{
            if scope.iter().any(|&i|i>=out.coordinates())||
                scope.windows(2).any(|v|v[0]>=v[1])||table.is_empty(){
                return Err("verified credit scope");
            }
            work.check_scope(scope.len(),b)?;
            work.store(table.len(),b)?;
            work.pay(table.len(),b)?;
            if table.keys().any(|k|k.len()!=scope.len()||k.iter().any(|&v|!trit(v))){
                return Err("verified credit row");
            }
            let f=Factor{scope,rows:table.into_iter().map(|(k,loss)|(k,Score{loss,count:Some(1)})).collect()};
            if !out.accumulate(f,&mut work,b)?{return Err("empty verified coefficient family");}
        }
        out.windows=windows;Ok(out)
    }
    pub fn windows(&self)->usize{self.windows}
    pub fn rows(&self)->usize{self.factors.values().map(|f|f.rows.len()).sum()}
    pub fn factors(&self)->usize{self.factors.len()}
    fn coordinates(&self)->usize{self.slots.last().and_then(|v|v.last()).map_or(0,|x|x+1)}
    fn check_window(&self,j:&Junction,learned:usize)->Result<(),&'static str>{
        j.validate()?;
        if learned!=self.shapes.len()||learned>j.blocks.len(){return Err("credit owner identity");}
        for (b,(arity,basis)) in j.blocks[..learned].iter().zip(&self.shapes){
            if b.arity!=*arity||&b.basis!=basis{return Err("credit basis identity");}
        }
        // The projected multiplicity is a model count only because
        // every original assignment has exactly one causal extension.
        let mut defined=vec![false;j.variables];
        for (i,b) in j.blocks.iter().enumerate(){
            for e in &b.equations{
                match e.output{
                    Atom::Const(_) if i>=learned&&e.inputs.iter().all(|a|matches!(a,Atom::Const(_)))=>(),
                    Atom::Var(v) if !defined[v]&&e.inputs.iter().all(|a|match a{Atom::Const(_)=>true,Atom::Var(u)=>*u<v})=>defined[v]=true,
                    _=>return Err("credit window is not a deterministic causal extension"),
                }
            }
        }
        if defined.iter().any(|v|!*v){return Err("credit window missing producer");}
        Ok(())
    }
    fn project_window(&self,j:&Junction,learned:usize,work:&mut Work,b:Budget)
        ->Result<Option<Vec<Factor>>,&'static str>{
        self.check_window(j,learned)?;
        let n=self.coordinates();
        // An application of the single constant monomial is exactly its
        // coefficient. Make that original owner the separator directly.
        // Eliminating a copied route trace would otherwise join every
        // lexical site touching the route into one enormous factor.
        let mut aliases=vec![None;j.variables];
        for (i,block) in j.blocks[..learned].iter().enumerate(){
            if block.basis.len()==1&&block.basis[0].is_empty(){
                for eq in &block.equations{
                    if let Atom::Var(v)=eq.output{aliases[v]=Some(self.slots[i][0]);}
                }
            }
        }
        let shift=|a:Atom|match a{
            Atom::Const(_)=>a,Atom::Var(v)=>Atom::Var(aliases[v].unwrap_or(n+v))
        };
        let mut factors=Vec::new();
        for (i,block) in j.blocks.iter().enumerate(){
            let fixed=if i>=learned{
                match anchored_coefficients(block,work,b)?{
                    Some(Some(c))=>Some(c),None=>return Ok(None),
                    Some(None)=>return Err("unidentified structural coefficient"),
                }
            }else{None};
            for eq in &block.equations{
                if i<learned&&matches!(eq.output,Atom::Var(v) if aliases[v].is_some()){continue;}
                // Complete constant anchors were already checked during
                // coefficient recovery; no trace factor is needed.
                if fixed.is_some()&&matches!(eq.output,Atom::Const(_)){continue;}
                let e=Equation{inputs:eq.inputs.iter().copied().map(shift).collect(),output:shift(eq.output)};
                let f=if let Some(ref c)=fixed{anchored_factor(block,&e,c,work,b)?}
                    else{coefficient_factor(block,&e,&self.slots[i],work,b)?};
                if f.rows.is_empty(){return Ok(None);}
                factors.push(f);
            }
        }
        for l in &j.labels{
            let l=Label{terms:l.terms.iter().map(|(c,a)|(*c,shift(*a))).collect(),target:l.target,penalty:l.penalty};
            let f=label_factor(&l,work,b)?;
            if f.rows.is_empty(){return Ok(None);}factors.push(f);
        }
        let todo=(0..j.variables).filter(|&v|aliases[v].is_none()).map(|v|n+v).collect::<BTreeSet<_>>();
        let Some((factors,_))=eliminate(factors,todo,work,b,false)? else{return Ok(None);};
        if factors.iter().any(|f|f.scope.iter().any(|&i|i>=n)||
            f.rows.values().any(|s|s.count!=Some(1))){
            return Err("credit projection lacks unique local trace certificate");
        }
        Ok(Some(factors))
    }
    /// Consumer-wise exact projection: each total causal trace has a
    /// unique value for a fixed coefficient member, so substituting
    /// its reduced polynomial in each consumer separately preserves
    /// the complete retained loss relation. No cross-label trace join
    /// is necessary. Zero-valued input monomials disappear BEFORE
    /// enumerating coefficient rows. Resource refusals remain atomic.
    fn project_consumers(&self,j:&Junction,learned:usize,work:&mut Work,b:Budget)
        ->Result<Option<Vec<Factor>>,&'static str>{
        self.check_window(j,learned)?;
        let mut producers=vec![None;j.variables];
        let mut fixed=vec![None;j.blocks.len()];
        for (i,block) in j.blocks.iter().enumerate(){
            if i>=learned{
                fixed[i]=match anchored_coefficients(block,work,b)?{
                    None=>return Ok(None),Some(Some(c))=>Some(c),
                    Some(None)=>return Err("unidentified structural coefficient"),
                };
            }
            for (k,e) in block.equations.iter().enumerate(){
                if let Atom::Var(v)=e.output{producers[v]=Some((i,k));}
            }
        }
        let mut trace=Vec::<CreditPolynomial>::with_capacity(j.variables);
        for producer in producers{
            let (i,k)=producer.ok_or("missing polynomial producer")?;
            let block=&j.blocks[i];let eq=&block.equations[k];
            let mut out=CreditPolynomial::new();
            for (term,monomial) in block.basis.iter().enumerate(){
                let mut p=if let Some(ref c)=fixed[i]{polynomial_constant(c[term])}
                    else{polynomial_variable(self.slots[i][term])};
                work.store(p.len(),b)?;
                for &arg in monomial{
                    let constant;
                    let x=match eq.inputs[arg]{
                        Atom::Const(t)=>{constant=polynomial_constant(t);&constant},
                        Atom::Var(v)=>trace.get(v).ok_or("noncausal polynomial predecessor")?,
                    };
                    p=polynomial_mul(&p,x,work,b)?;
                    if p.is_empty(){break;}
                }
                for (m,v) in p{polynomial_add(&mut out,m,v,work,b)?;}
            }
            trace.push(out);
        }
        let mut factors=Vec::new();
        for l in &j.labels{
            let mut p=CreditPolynomial::new();
            for &(c,a) in &l.terms{
                if c==0{continue;}
                match a{
                    Atom::Const(t)=>polynomial_add(&mut p,Vec::new(),bal(c*t),work,b)?,
                    Atom::Var(v)=>for (m,&t) in &trace[v]{
                        polynomial_add(&mut p,m.clone(),bal(c*t),work,b)?;
                    }
                }
            }
            let f=polynomial_label_factor(&p,l,work,b)?;
            if f.rows.is_empty(){return Ok(None);}
            // Accumulation simplifies each factor once, against the old bank.
            factors.push(f);
        }
        Ok(Some(factors))
    }
    /// Remove an axis only when the complete three-point fibre has the
    /// same loss at every retained row. Do not sum a learned coordinate.
    fn simplify(mut f:Factor,work:&mut Work,b:Budget)->Result<Factor,&'static str>{
        let mut i=f.scope.len();
        while i>0{
            i-=1;
            let mut groups=BTreeMap::<Vec<i8>,(Score,usize,bool)>::new();
            for (key,&s) in &f.rows{
                work.pay(1,b)?;
                let mut k=key.clone();k.remove(i);
                let e=groups.entry(k).or_insert((s,0,true));
                e.1+=1;e.2 &= e.0==s;
            }
            if groups.values().all(|(_,n,e)|*n==3&&*e){
                work.store(groups.len(),b)?;
                f.scope.remove(i);
                f.rows=groups.into_iter().map(|(k,(s,_,_))|(k,s)).collect();
            }
        }
        Ok(f)
    }
    fn accumulate(&mut self,mut f:Factor,work:&mut Work,b:Budget)->Result<bool,&'static str>{
        loop{
            f=Self::simplify(f,work,b)?;
            if f.rows.is_empty(){return Ok(false);}
            if let Some(old)=self.factors.remove(&f.scope){
                f=join(old,f,work,b)?;
            }else{self.factors.insert(f.scope.clone(),f);return Ok(true);}
        }
    }
    fn optimum_inner(&self,work:&mut Work,b:Budget)->Result<Option<Solution>,&'static str>{
        let n=self.coordinates();let mut factors=Vec::new();
        for f in self.factors.values(){
            work.check_scope(f.scope.len(),b)?;work.store(f.rows.len(),b)?;work.pay(f.rows.len(),b)?;
            factors.push(f.clone());
        }
        // Exact virtual free fibres: do not materialize unary factors
        // or scan their separators. A free trit multiplies cardinality
        // by three but never alters evidence loss. Preserve the previous
        // deterministic -1 representative for unobserved coordinates.
        work.pay(n,b)?;
        let (components,mut constant,free)=incidence_components(factors,n,work,b)?;
        let mut choices=Vec::new();
        for (_, (todo,fs)) in components{
            let Some((fs,cs))=eliminate(fs,todo,work,b,true)? else{return Ok(None);};
            constant.extend(fs);choices.extend(cs);
        }
        let mut score=Score{loss:0,count:3u128.checked_pow(free as u32)};
        for f in constant{
            if !f.scope.is_empty(){return Err("credit uneliminated coefficient");}
            let Some(&s)=f.rows.get(&Vec::new()) else{return Ok(None);};
            score=score.product(s)?;
        }
        let all=(0..n).collect::<Vec<_>>();let mut values=vec![-1;n];
        for c in choices.into_iter().rev(){
            values[c.variable]=*c.arg.get(&project(&c.scope,&all,&values)).ok_or("credit traceback")?;
        }
        let coefficients=self.slots.iter().map(|v|v.iter().map(|&i|values[i]).collect()).collect();
        Ok(Some(Solution{optimum:score,trace:Vec::new(),coefficients,work:*work}))
    }
    pub fn optimum(&self,b:Budget)->Result<Option<Solution>,&'static str>{
        self.optimum_inner(&mut Work::default(),b)
    }
    /// Exact evidence score of an explicit original coefficient member.
    /// None means a hard obstruction, never an absent/unknown coefficient.
    pub fn score_member(&self,coefficients:&[Vec<i8>])->Result<Option<u64>,&'static str>{
        if coefficients.len()!=self.slots.len()||coefficients.iter().zip(&self.slots)
            .any(|(c,s)|c.len()!=s.len()||c.iter().any(|&t|!trit(t))){
            return Err("credit member shape");
        }
        let values=coefficients.iter().flatten().copied().collect::<Vec<_>>();
        let mut loss=0u64;
        for f in self.factors.values(){
            let key=f.scope.iter().map(|&i|values[i]).collect::<Vec<_>>();
            let Some(s)=f.rows.get(&key) else{return Ok(None);};
            loss=loss.checked_add(s.loss).ok_or("credit member loss overflow")?;
        }
        Ok(Some(loss))
    }
    pub fn compatible_window(&self,j:&Junction,learned:usize)->Result<(),&'static str>{
        self.check_window(j,learned)
    }

    pub fn shape_junction(&self)->Junction{
        Junction{variables:0,blocks:self.shapes.iter().map(|(arity,basis)|Block{
            arity:*arity,basis:basis.clone(),equations:Vec::new()
        }).collect(),labels:Vec::new()}
    }
    /// Candidate sharing is a restriction of retained evidence, never
    /// destructive replacement of the independent training relation.
    /// The original Fabric owner supplies the transported coefficient
    /// equalities. Reconsider this candidate after any new evidence.
    pub fn candidate_equalities(&self,equalities:&[((usize,usize),(usize,usize))],b:Budget)
        ->Result<Option<Solution>,&'static str>{
        let mut work=Work::default();
        let Some(base)=self.optimum_inner(&mut work,b)? else{return Ok(None);};
        work.store(self.rows(),b)?;work.pay(self.rows(),b)?;
        let mut next=self.clone();
        for &((a,i),(z,j)) in equalities{
            work.pay(1,b)?;
            let x=*self.slots.get(a).and_then(|v|v.get(i)).ok_or("credit equality source")?;
            let y=*self.slots.get(z).and_then(|v|v.get(j)).ok_or("credit equality target")?;
            if x==y{continue;}
            work.check_scope(2,b)?;work.store(3,b)?;
            let f=Factor{scope:vec![x.min(y),x.max(y)],
                rows:(-1i8..=1).map(|t|(vec![t,t],Score::one())).collect()};
            if !next.accumulate(f,&mut work,b)?{return Ok(None);}
        }
        let Some(s)=next.optimum_inner(&mut work,b)? else{return Ok(None);};
        if s.optimum.loss<base.optimum.loss{return Err("candidate improved unrestricted evidence optimum");}
        Ok(if s.optimum.loss==base.optimum.loss{Some(s)}else{None})
    }

    /// Atomic update. Projection, accumulated rows and the final exact
    /// optimum share one work/cell budget. A refusal leaves the previous
    /// credit bank (including all nonoptimal rows) unchanged.
    pub fn observe(&mut self,j:&Junction,learned:usize,b:Budget)->Result<Option<Solution>,&'static str>{
        self.observe_inner(j,learned,b,false,|_,_,_|Ok(())).map(|s|s.map(|(s,())|s))
    }
    pub fn observe_consumers(&mut self,j:&Junction,learned:usize,b:Budget)->Result<Option<Solution>,&'static str>{
        self.observe_consumers_checked(j,learned,b,|_,_,_|Ok(())).map(|s|s.map(|(s,())|s))
    }
    /// Validate the actual lowered consumer against both the old and
    /// staged bank before publishing. The callback cannot mutate either.
    /// Reuse the single original transaction; do not clone the whole bank
    /// again merely to perform independent forward replay. Callback work
    /// is additional to the existing symbolic projection/solve budget.
    pub fn observe_consumers_checked<T,F>(&mut self,j:&Junction,learned:usize,b:Budget,check:F)
        ->Result<Option<(Solution,T)>,&'static str>
    where F:FnOnce(&Self,&Self,&Solution)->Result<T,&'static str>{
        self.observe_inner(j,learned,b,true,check)
    }
    fn observe_inner<T,F>(&mut self,j:&Junction,learned:usize,b:Budget,consumers:bool,check:F)
        ->Result<Option<(Solution,T)>,&'static str>
    where F:FnOnce(&Self,&Self,&Solution)->Result<T,&'static str>{
        let mut work=Work::default();
        work.store(self.rows(),b)?;work.pay(self.rows(),b)?;
        let projected=if consumers{self.project_consumers(j,learned,&mut work,b)?}
            else{self.project_window(j,learned,&mut work,b)?};
        let Some(fs)=projected else{return Ok(None);};
        let mut next=self.clone();
        for f in fs{if !next.accumulate(f,&mut work,b)?{return Ok(None);}}
        let Some(s)=next.optimum_inner(&mut work,b)? else{return Ok(None);};
        next.windows=next.windows.checked_add(1).ok_or("credit window counter overflow")?;
        let verified=check(self,&next,&s)?;
        *self=next;Ok(Some((s,verified)))
    }
    /// Text interchange of exact coefficient factors, not latent traces
    /// or one chosen optimum. All learned coordinates remain trits.
    /// Outer caller binds source/corpus/architecture and hashes bytes.
    pub fn snapshot(&self)->String{
        use std::fmt::Write;
        let mut s=format!("X369CREDIT1 {} {} {}\n",self.windows,self.shapes.len(),self.factors.len());
        for (arity,basis) in &self.shapes{
            write!(s,"{} {}",arity,basis.len()).unwrap();
            for t in basis{write!(s," {}",t.len()).unwrap();for v in t{write!(s," {}",v).unwrap();}}
            s.push('\n');
        }
        for f in self.factors.values(){
            write!(s,"{} {}",f.scope.len(),f.rows.len()).unwrap();
            for i in &f.scope{write!(s," {}",i).unwrap();}s.push('\n');
            for (key,q) in &f.rows{
                write!(s,"{}",q.loss).unwrap();
                for t in key{write!(s," {}",t).unwrap();}s.push('\n');
            }
        }
        s
    }
    pub fn restore(raw:&str,max_rows:usize,max_scope:usize)->Result<Self,&'static str>{
        if raw.len()>128*1024*1024{return Err("credit snapshot byte budget");}
        let mut it=raw.split_whitespace();
        fn number<T:std::str::FromStr>(it:&mut std::str::SplitWhitespace<'_>)->Result<T,&'static str>{
            it.next().ok_or("truncated credit snapshot")?.parse().map_err(|_|"invalid credit snapshot number")
        }
        if it.next()!=Some("X369CREDIT1"){return Err("credit snapshot version");}
        let windows=number(&mut it)?;let owners:usize=number(&mut it)?;let nf:usize=number(&mut it)?;
        if owners==0||owners>4096||nf>max_rows{return Err("credit snapshot owner/factor budget");}
        let mut shapes=Vec::new();
        for _ in 0..owners{
            let arity:usize=number(&mut it)?;let k:usize=number(&mut it)?;
            if arity>64||k==0||k>64{return Err("credit snapshot shape");}
            let mut basis=Vec::new();
            for _ in 0..k{
                let m:usize=number(&mut it)?;if m>128{return Err("credit snapshot monomial");}
                basis.push((0..m).map(|_|number(&mut it)).collect::<Result<Vec<usize>,_>>()?);
            }
            shapes.push((arity,basis));
        }
        let mut out=Self::from_shapes(shapes)?;out.windows=windows;let mut rows_total=0usize;
        for _ in 0..nf{
            let k:usize=number(&mut it)?;let m:usize=number(&mut it)?;
            rows_total=rows_total.checked_add(m).ok_or("credit snapshot rows overflow")?;
            if k>max_scope||k>out.coordinates()||m==0||rows_total>max_rows{return Err("credit snapshot row budget");}
            let scope=(0..k).map(|_|number(&mut it)).collect::<Result<Vec<usize>,_>>()?;
            if scope.iter().any(|&i|i>=out.coordinates())||scope.windows(2).any(|w|w[0]>=w[1]){
                return Err("credit snapshot scope");
            }
            let mut rows=BTreeMap::new();
            for _ in 0..m{
                let loss=number(&mut it)?;
                let key=(0..k).map(|_|number(&mut it)).collect::<Result<Vec<i8>,_>>()?;
                if key.iter().any(|&t|!trit(t))||rows.insert(key,Score{loss,count:Some(1)}).is_some(){
                    return Err("credit snapshot row");
                }
            }
            if out.factors.insert(scope.clone(),Factor{scope,rows}).is_some(){return Err("credit snapshot duplicate scope");}
        }
        if it.next().is_some()||out.snapshot()!=raw{return Err("noncanonical credit snapshot");}
        Ok(out)
    }
}

// Source-shaped synchronous unroll. Each selected expert owns a width-W
// F/T program, with arbitrary within-field gathers, same canonical port
// order as execute_selected. Cross-expert credit is through the declared
// endpoint readout, NOT direct cross-expert history access or learned routing.
use crate::x369::{Chart,Field,Gate,Port,Program,Variable,DevicePorts};

#[derive(Clone,Debug)]
pub struct Basis{pub variables:Vec<Variable>,pub terms:Vec<Vec<usize>>}
#[derive(Clone,Debug)]
pub struct Expert{pub f:Basis,pub t:Basis}
#[derive(Clone,Debug)]
pub struct Network{pub width:usize,pub experts:Vec<Expert>}
#[derive(Clone,Debug)]
pub struct Step{pub x:Vec<i8>,pub selected:Vec<usize>}
#[derive(Clone,Debug)]
pub struct Readout{pub terms:Vec<(i8,usize,usize)>,pub target:i8,pub penalty:Option<u64>}
#[derive(Clone,Debug)]
pub struct Episode{pub steps:Vec<Step>,pub labels:Vec<Readout>}
impl Network{
    pub(crate) fn check(&self)->Result<(),&'static str>{
        if !(1..=2048).contains(&self.width)||self.experts.is_empty()||self.experts.len()>16||
            self.width*self.experts.len()*2>4096{return Err("network width/expert scope");}
        for e in &self.experts{
            for (b,arity) in [(&e.f,2),(&e.t,3)]{
                if b.variables.len()>64||b.terms.is_empty()||b.terms.len()>64{
                    return Err("network basis size");
                }
                for v in &b.variables{
                    match v{
                        Variable::Input(i) if *i<arity=>(),
                        Variable::Gather{input,map} if *input<arity&&map.len()==self.width&&
                            map.iter().all(|&i|i<self.width)=>(),
                        _=>return Err("network gather"),
                    }
                }
                if b.terms.iter().any(|t|t.iter().any(|&i|i>=b.variables.len())){
                    return Err("network monomial variable");
                }
            }
        }
        Ok(())
    }
    pub(crate) fn atoms(b:&Basis,inputs:&[&[Atom]],i:usize)->Vec<Atom>{
        b.variables.iter().map(|v|match v{
            Variable::Input(j)=>inputs[*j][i],
            Variable::Gather{input,map}=>inputs[*input][map[i]],
        }).collect()
    }
    fn block_id(&self,e:usize,history:bool,i:usize)->usize{
        (2*e+history as usize)*self.width+i
    }
    pub fn unroll(&self,episodes:&[Episode])->Result<Junction,&'static str>{
        self.check()?;
        if episodes.is_empty()||episodes.len()>4096{return Err("episode scope");}
        let w=self.width;let n=self.experts.len();
        let mut j=Junction{variables:0,blocks:Vec::new(),labels:Vec::new()};
        for e in &self.experts{
            for b in [&e.f,&e.t]{
                for _ in 0..w{j.blocks.push(Block{arity:b.variables.len(),basis:b.terms.clone(),equations:Vec::new()});}
            }
        }
        let fresh=|j:&mut Junction|->Result<Vec<Atom>,&'static str>{
            if j.variables+w>4096{return Err("network trace scope");}
            let v=(j.variables..j.variables+w).map(Atom::Var).collect();j.variables+=w;Ok(v)
        };
        // Intern complete causal prefixes, not merely equal current outputs.
        // An extended prefix acquires its transition only when a successor
        // really needs it; endpoint-only prefixes never allocate unused h'.
        struct Prefix{before:Vec<Vec<Atom>>,after:Option<Vec<Vec<Atom>>>,outputs:Vec<Option<Vec<Atom>>>}
        let mut nodes=vec![Prefix{before:vec![vec![Atom::Const(0);w];n],
            after:Some(vec![vec![Atom::Const(0);w];n]),outputs:vec![None;n]}];
        let mut paths=BTreeMap::<(usize,Vec<i8>,Vec<usize>),usize>::new();
        for ep in episodes{
            if ep.steps.is_empty()||ep.steps.len()>4096||ep.labels.is_empty(){return Err("episode word/label scope");}
            let mut parent=0;
            for (t,step) in ep.steps.iter().enumerate(){
                if step.x.len()!=w||step.x.iter().any(|&x|!trit(x))||step.selected.is_empty()||
                    step.selected.iter().any(|&e|e>=n)||
                    step.selected.iter().copied().collect::<BTreeSet<_>>().len()!=step.selected.len(){
                    return Err("episode input/selection");
                }
                let x=step.x.iter().copied().map(Atom::Const).collect::<Vec<_>>();
                let last=t+1==ep.steps.len();
                let key=(parent,step.x.clone(),step.selected.clone());
                let node=if let Some(&node)=paths.get(&key){node}else{
                    let h=nodes[parent].after.as_ref().ok_or("unpaid prefix transition")?.clone();
                    let mut outputs=vec![None;n];
                    for &e in &step.selected{
                        let ex=&self.experts[e];let y=fresh(&mut j)?;
                        for i in 0..w{
                            let k=self.block_id(e,false,i);
                            j.blocks[k].equations.push(Equation{inputs:Self::atoms(&ex.f,&[&x,&h[e]],i),output:y[i]});
                        }
                        outputs[e]=Some(y);
                    }
                    let node=nodes.len();
                    nodes.push(Prefix{before:h,after:None,outputs});
                    paths.insert(key,node);node
                };
                if !last&&nodes[node].after.is_none(){
                    let mut h=nodes[node].before.clone();
                    for &e in &step.selected{
                        let ex=&self.experts[e];
                        let y=nodes[node].outputs[e].as_ref().ok_or("missing selected prefix output")?;
                        let z=fresh(&mut j)?;
                        for i in 0..w{
                            let k=self.block_id(e,true,i);
                            j.blocks[k].equations.push(Equation{inputs:Self::atoms(&ex.t,&[&h[e],&x,y],i),output:z[i]});
                        }
                        h[e]=z;
                    }
                    nodes[node].after=Some(h);
                }
                parent=node;
            }
            for l in &ep.labels{
                let mut terms=Vec::new();
                for &(c,e,i) in &l.terms{
                    let y=nodes[parent].outputs.get(e).and_then(|x|x.as_ref()).and_then(|x|x.get(i))
                        .ok_or("readout outside last selected outputs")?;
                    terms.push((c,*y));
                }
                j.labels.push(Label{terms,target:l.target,penalty:l.penalty});
            }
        }
        j.validate()?;Ok(j)
    }
    pub(crate) fn program(w:usize,b:&Basis,arity:usize,coeff:&[Vec<i8>])->Result<Program,&'static str>{
        if coeff.len()!=w||coeff.iter().any(|c|c.len()!=b.terms.len()){return Err("network coefficient shape");}
        let mut gates=(0..arity).map(Gate::Input).collect::<Vec<_>>();
        let mut vars=vec![None;b.variables.len()];let mut out=None;
        for (j,term) in b.terms.iter().enumerate(){
            let c=coeff.iter().map(|v|v[j]).collect::<Vec<_>>();
            if c.iter().all(|&v|v==0){continue;}
            let mut p=None;
            for &i in term{
                let a=if let Some(v)=vars[i]{v}else{
                    let v=match &b.variables[i]{
                        Variable::Input(i)=>*i,
                        Variable::Gather{input,map}=>{
                            let v=gates.len();gates.push(Gate::Gather{source:*input,map:map.clone()});v
                        },
                    };vars[i]=Some(v);v
                };
                p=Some(match p{None=>a,Some(v)=>{let k=gates.len();gates.push(Gate::Mul(v,a));k}});
            }
            let a=match p{
                Some(a) if c.iter().all(|&v|v==1)=>a,
                Some(a) if c.iter().all(|&v|v== -1)=>{
                    let k=gates.len();gates.push(Gate::Neg(a));k
                },
                _=>{
                    let a=gates.len();gates.push(Gate::Literal(Field::from_trits(&c)?));
                    match p{None=>a,Some(v)=>{let k=gates.len();gates.push(Gate::Mul(a,v));k}}
                },
            };
            out=Some(match out{None=>a,Some(v)=>{let k=gates.len();gates.push(Gate::Add(v,a));k}});
        }
        let output=out.unwrap_or_else(||{let k=gates.len();gates.push(Gate::Constant(0));k});
        Ok(Program{width:w,arity,gates,output,chart:Chart::BalancedResidue})
    }
    /// Explicit optimal representative, not a claim of unique prediction.
    /// The model fits a fixed +1 orientation, source-owned selection schedule.
    pub fn lower(&self,solution:&Solution)->Result<Vec<Port>,&'static str>{
        self.check()?;
        if solution.coefficients.len()!=2*self.experts.len()*self.width{return Err("network solution shape");}
        let mut ports=Vec::new();
        for (e,b) in self.experts.iter().enumerate(){
            let a=self.block_id(e,false,0);let t=self.block_id(e,true,0);
            ports.push(Port{output:Self::program(self.width,&b.f,2,&solution.coefficients[a..a+self.width])?,
                history:Self::program(self.width,&b.t,3,&solution.coefficients[t..t+self.width])?});
        }
        DevicePorts::lower(self.width,&ports)?;
        Ok(ports)
    }
}
#[derive(Debug)]
pub struct Fit{pub level:usize,pub objective:u64,pub solution:Solution}
/// Predeclared candidate connectomes. Penalise declared coefficient
/// capacity (not an asserted optimal description length); all candidates
/// must complete within the cumulative budget or refuse model selection.
/// First registered candidate wins ties. No held-out examples are read.
pub fn select_network(registry:&[Network],training:&[Episode],per_coefficient:u64,b:Budget)
    ->Result<Option<Fit>,&'static str>{
    if registry.is_empty()||registry.len()>64{return Err("connectome registry scope");}
    let mut spent=Work::default();let mut best:Option<Fit>=None;
    for (level,network) in registry.iter().enumerate(){
        let j=network.unroll(training)?;
        let k=j.blocks.iter().map(|p|p.basis.len() as u64).sum::<u64>();
        // An infeasible registry level may still consume work. Use a
        // fixed per-level budget allocation rather than undercharging it.
        let n=registry.len();
        let allot=Budget{cells:b.cells/n,work:b.work/n,scope:b.scope};
        let Some(solution)=j.solve(allot)? else{continue;};
        spent.cells+=solution.work.cells;spent.operations+=solution.work.operations;
        spent.peak_scope=spent.peak_scope.max(solution.work.peak_scope);
        let objective=solution.optimum.loss.checked_add(k.checked_mul(per_coefficient).ok_or("network capacity penalty overflow")?)
            .ok_or("network objective overflow")?;
        if best.as_ref().map_or(true,|v|objective<v.objective){
            best=Some(Fit{level,objective,solution});
        }
    }
    // Report measured successful-level work on chosen solution only;
    // actual total including infeasible levels <= registry allocation.
    let _=spent;
    Ok(best)
}

#[cfg(test)]
mod tests{
    use super::*;
    use crate::x369::{Decision,execute_selected};
    const B:Budget=Budget{cells:1000000,work:100000000,scope:12};
    fn b(v:Vec<Variable>,terms:Vec<Vec<usize>>)->Basis{Basis{variables:v,terms}}
    #[test]
    fn multi_site_cross_expert_noisy_endpoint(){
        // Two width-two experts, cross-coordinate gathers in each F.
        // Four coefficients F; T has one unused coefficient at each site
        // (last history is not observed). A joint endpoint label couples
        // both experts. Only the endpoint is supplied.
        let f=b(vec![Variable::Gather{input:0,map:vec![1,0]}],vec![vec![0]]);
        let t=b(vec![Variable::Input(2)],vec![vec![0]]);
        let n=Network{width:2,experts:vec![Expert{f:f.clone(),t:t.clone()},Expert{f,t}]};
        let ep=|x:Vec<i8>,target,penalty|Episode{
            steps:vec![Step{x,selected:vec![0,1]}],
            labels:vec![Readout{terms:vec![(1,0,0),(1,1,1)],target,penalty}],
        };
        let train=vec![ep(vec![0,1],1,None),ep(vec![1,0],-1,None),
            ep(vec![1,1],0,Some(3)),ep(vec![1,1],1,Some(1))];
        let j=n.unroll(&train).unwrap();let s=j.solve(B).unwrap().unwrap();
        // Six unconstrained coefficients: two unused F and four T.
        assert_eq!(s.optimum,Score{loss:1,count:Some(729)});
        let ports=n.lower(&s).unwrap();let h=vec![Field::from_trits(&[0,0]).unwrap();2];
        for (x,y) in [(vec![0,1],1),(vec![1,0],-1),(vec![1,1],0)]{
            let r=execute_selected(&Field::from_trits(&x).unwrap(),&h,&ports,
                &Decision{ids:vec![0,1],signs:vec![1,1]}).unwrap();
            assert_eq!(bal(r.unweighted[0].trits()[0]+r.unweighted[1].trits()[1]),y);
        }
        assert!(j.solve(Budget{cells:1,..B}).is_err());
    }
    #[test]
    fn recurrent_gather_and_inactive_retention(){
        let f=b(vec![Variable::Input(0),Variable::Gather{input:1,map:vec![1,0]}],vec![vec![0],vec![1]]);
        let t=b(vec![Variable::Input(2)],vec![vec![0]]);
        let n=Network{width:2,experts:vec![Expert{f:f.clone(),t:t.clone()},Expert{f,t}]};
        let ep=Episode{steps:vec![Step{x:vec![1,0],selected:vec![0]},
            Step{x:vec![0,1],selected:vec![1]},Step{x:vec![0,0],selected:vec![0]}],
            labels:vec![Readout{terms:vec![(1,0,1)],target:1,penalty:None}]};
        let j=n.unroll(std::slice::from_ref(&ep)).unwrap();
        let s=j.solve(B).unwrap().unwrap();let ports=n.lower(&s).unwrap();
        let mut h=vec![Field::from_trits(&[0,0]).unwrap();2];let mut out=None;
        for step in &ep.steps{
            let r=execute_selected(&Field::from_trits(&step.x).unwrap(),&h,&ports,
                &Decision{ids:step.selected.clone(),signs:vec![1]}).unwrap();
            let inactive=1-step.selected[0];assert_eq!(r.next_history[inactive],h[inactive]);
            h=r.next_history;out=Some(r.unweighted[0].clone());
        }
        assert_eq!(out.unwrap().trits()[1],1);
    }
    #[test]
    fn shared_prefix_is_lazily_extended_and_reused(){
        let f=b(vec![Variable::Input(0),Variable::Input(1)],vec![vec![0],vec![1]]);
        let t=b(vec![Variable::Input(2)],vec![vec![0]]);
        let n=Network{width:1,experts:vec![Expert{f,t}]};
        let first=Step{x:vec![1],selected:vec![0]};
        let label=Readout{terms:vec![(1,0,0)],target:1,penalty:None};
        let short=Episode{steps:vec![first.clone()],labels:vec![label.clone()]};
        let long=Episode{steps:vec![first,Step{x:vec![0],selected:vec![0]}],labels:vec![label]};
        let j=n.unroll(&[short.clone(),long.clone(),short,long]).unwrap();
        assert_eq!(j.variables,3);assert_eq!(j.blocks[0].equations.len(),2);
        assert_eq!(j.blocks[1].equations.len(),1);assert_eq!(j.labels.len(),4);
        let s=j.solve(B).unwrap().unwrap();
        assert_eq!(s.optimum,Score{loss:0,count:Some(2)});
    }
    #[test]
    fn count_overflow_does_not_destroy_exact_loss_or_witness(){
        let mut j=Junction{variables:0,blocks:Vec::new(),labels:Vec::new()};
        for _ in 0..200{
            j.blocks.push(Block{arity:0,basis:vec![vec![]],equations:Vec::new()});
        }
        let s=j.solve(B).unwrap().unwrap();
        assert_eq!(s.optimum,Score{loss:0,count:None});
        assert_eq!(s.coefficients.len(),200);
    }

    #[test]
    fn registered_original_mod3_endpoint_split(){
        let f=b(vec![Variable::Input(0),Variable::Input(1)],vec![vec![0],vec![1]]);
        let t=b(vec![Variable::Input(2)],vec![vec![0]]);
        let n=Network{width:1,experts:vec![Expert{f,t}]};
        let episode=|a:i8,b:i8,y:i8|Episode{steps:vec![Step{x:vec![a],selected:vec![0]},
            Step{x:vec![b],selected:vec![0]}],labels:vec![Readout{terms:vec![(1,0,0)],target:y,penalty:None}]};
        let labels=[0,1,-1,1,-1,0,-1,0,1];
        let train=(0..8).map(|i|episode(bal((i/3) as i8),bal((i%3) as i8),labels[i])).collect::<Vec<_>>();
        let budget=Budget{scope:24,..B};
        let j=n.unroll(&train).unwrap();assert_eq!(j.variables,14);
        let s=j.solve(budget).unwrap().unwrap();assert_eq!(s.optimum,Score{loss:0,count:Some(2)});
        let p=n.lower(&s).unwrap();let mut h=vec![Field::from_trits(&[0]).unwrap()];
        for _ in 0..2{
            let r=execute_selected(&Field::from_trits(&[-1]).unwrap(),&h,&p,&Decision{ids:vec![0],signs:vec![1]}).unwrap();
            h=r.next_history;if h[0].width()!=1{panic!("history width");}
        }
        // Force the endpoint by partitioning the already registered
        // training family, not by using the withheld label to select it.
        for y in -1..=1{
            let mut q=train.clone();q.push(episode(-1,-1,y));
            let s=n.unroll(&q).unwrap().solve(budget).unwrap();
            assert_eq!(s.map(|s|s.optimum.count),if y==labels[8]{Some(Some(2))}else{None});
        }
    }
    #[test]
    fn connectome_selection_with_weighted_endpoint(){
        let w=2;
        let base=b(vec![Variable::Input(0),Variable::Input(1)],vec![vec![0],vec![1]]);
        let extended=b(vec![Variable::Input(0),Variable::Input(1),Variable::Gather{input:1,map:vec![1,0]}],
            vec![vec![0],vec![1],vec![2]]);
        let t=b(vec![Variable::Input(2)],vec![vec![0]]);
        let registry=[Network{width:w,experts:vec![Expert{f:base,t:t.clone()}]},
            Network{width:w,experts:vec![Expert{f:extended,t}]}];
        let train=[Episode{steps:vec![Step{x:vec![1,0],selected:vec![0]},
            Step{x:vec![0,0],selected:vec![0]}],
            labels:vec![Readout{terms:vec![(1,0,1)],target:1,penalty:Some(20)}]}];
        let fit=select_network(&registry,&train,1,B).unwrap().unwrap();
        assert_eq!(fit.level,1);assert_eq!(fit.solution.optimum.loss,0);
        assert_eq!(fit.objective,8);
        let p=registry[fit.level].lower(&fit.solution).unwrap();
        let mut h=vec![Field::from_trits(&[0,0]).unwrap()];
        let d=Decision{ids:vec![0],signs:vec![1]};
        let r=execute_selected(&Field::from_trits(&[-1,0]).unwrap(),&h,&p,&d).unwrap();h=r.next_history;
        let r=execute_selected(&Field::from_trits(&[0,0]).unwrap(),&h,&p,&d).unwrap();
        assert_eq!(r.unweighted[0].trits()[1],-1);
    }
    #[test]
    fn width384_independent_components_and_native_lower(){
        let w=384;
        let f=b(vec![Variable::Input(0)],vec![vec![0]]);
        let t=b(vec![Variable::Input(2)],vec![vec![0]]);
        let n=Network{width:w,experts:vec![Expert{f,t}]};
        let y=(0..w).map(|i|bal((i%3) as i8)).collect::<Vec<_>>();
        let ep=Episode{steps:vec![Step{x:vec![1;w],selected:vec![0]}],
            labels:(0..w).map(|i|Readout{terms:vec![(1,0,i)],target:y[i],penalty:None}).collect()};
        let s=n.unroll(&[ep]).unwrap().solve(B).unwrap().unwrap();
        assert_eq!(s.optimum,Score{loss:0,count:None});assert_eq!(s.work.peak_scope,1);
        let p=n.lower(&s).unwrap();
        let r=execute_selected(&Field::from_trits(&vec![1;w]).unwrap(),
            &[Field::from_trits(&vec![0;w]).unwrap()],&p,&Decision{ids:vec![0],signs:vec![1]}).unwrap();
        assert_eq!(r.unweighted[0].trits(),y);
    }

    #[test]
    fn coefficient_chart_shared_contexts_without_trace_product(){
        let n=96usize;
        let j=Junction{variables:n,blocks:vec![Block{arity:1,basis:vec![vec![],vec![0]],
            equations:(0..n).map(|i|Equation{inputs:vec![Atom::Const((i%3) as i8-1)],
                output:Atom::Var(i)}).collect()}],
            labels:(0..n).map(|i|Label{terms:vec![(1,Atom::Var(i))],
                target:bal(1-((i%3) as i8-1)),penalty:None}).collect()};
        let s=j.solve(B).unwrap().unwrap();
        assert_eq!(s.optimum,Score{loss:0,count:Some(1)});
        assert_eq!(s.coefficients,vec![vec![1,-1]]);
        assert_eq!(s.work.peak_scope,3);
        assert!(j.solve_trace_reference(B).is_err());
        let mut short=j.clone();
        short.variables=6;short.blocks[0].equations.truncate(6);short.labels.truncate(6);
        short.labels[5].target=1;short.labels[5].penalty=Some(2);
        assert_eq!(short.solve(B).unwrap().unwrap().optimum,
                   short.solve_trace_reference(B).unwrap().unwrap().optimum);
        // Constant output and cyclic application have no invented output
        // multiplicity. One coefficient and one trace variable are related.
        let cycle=Junction{variables:5,blocks:vec![Block{arity:1,basis:vec![vec![0]],
            equations:(0..5).map(|i|Equation{inputs:vec![Atom::Var(i)],output:Atom::Var(i)}).collect()}],
            labels:vec![]};
        assert_eq!(cycle.solve(B).unwrap().unwrap().optimum,Score{loss:0,count:Some(245)});
        assert_eq!(cycle.solve(B).unwrap().unwrap().optimum,
                   cycle.solve_trace_reference(B).unwrap().unwrap().optimum);
    }

    #[test]
    fn anchored_relation_uses_same_exact_factor_and_counts_once(){
        let j=Junction{variables:8,blocks:vec![Block{arity:2,basis:vec![vec![0,1]],
            equations:std::iter::once(Equation{inputs:vec![Atom::Const(1),Atom::Const(1)],
                output:Atom::Const(1)}).chain((0..8).map(|i|Equation{
                    inputs:vec![Atom::Var(i),Atom::Const(-1)],output:Atom::Var(i)})).collect()}],
            labels:vec![]};
        let a=j.solve(B).unwrap().unwrap();let z=j.solve_trace_reference(B).unwrap().unwrap();
        assert_eq!(a.optimum,z.optimum);assert_eq!(a.optimum.count,Some(1));
        assert_eq!(a.trace,vec![0;8]);assert_eq!(a.work.peak_scope,1);
        let mut bad=j.clone();bad.blocks[0].equations.push(Equation{
            inputs:vec![Atom::Const(1),Atom::Const(1)],output:Atom::Const(-1)});
        assert!(bad.solve(B).unwrap().is_none());
    }

    #[test]
    fn persistent_credit_retains_nonoptimal_models_and_resumes_without_traces(){
        let window=|target,weight|Junction{variables:1,blocks:vec![Block{
            arity:1,basis:vec![vec![0]],equations:vec![Equation{inputs:vec![Atom::Const(1)],output:Atom::Var(0)}]
        }],labels:vec![Label{terms:vec![(1,Atom::Var(0))],target,penalty:weight}]};
        let a=window(1,Some(1));let mut bank=CreditBank::new(&a,1).unwrap();
        let s=bank.observe(&a,1,B).unwrap().unwrap();
        assert_eq!(s.coefficients,vec![vec![1]]);assert_eq!(s.optimum.loss,0);
        let checkpoint=bank.snapshot();let mut loaded=CreditBank::restore(&checkpoint,100,12).unwrap();
        let z=window(-1,Some(3));
        let b=loaded.observe(&z,1,B).unwrap().unwrap();
        assert_eq!(b.coefficients,vec![vec![-1]]);assert_eq!(b.optimum,Score{loss:1,count:Some(1)});
        assert_eq!(bank.observe(&z,1,B).unwrap().unwrap().optimum,b.optimum);
        assert_eq!(bank.snapshot(),loaded.snapshot());
        let before=bank.snapshot();
        assert!(bank.observe(&a,1,Budget{work:1,..B}).is_err());
        assert_eq!(bank.snapshot(),before);
        // Hard constraints are not relaxed to accept a new window.
        assert!(bank.observe(&window(0,None),1,B).unwrap().is_some());
        let before=bank.snapshot();
        assert!(bank.observe(&window(1,None),1,B).unwrap().is_none());
        assert_eq!(bank.snapshot(),before);
        assert!(CreditBank::restore(&(before+"extra"),100,12).is_err());
    }

    #[test]
    fn constant_route_is_coefficient_boundary_not_shared_trace_product(){
        let sites=96usize;
        let mut j=Junction{variables:sites+1,blocks:vec![Block{arity:0,basis:vec![vec![]],
            equations:vec![Equation{inputs:vec![],output:Atom::Var(0)}]}],labels:vec![]};
        for i in 0..sites{
            j.blocks.push(Block{arity:1,basis:vec![vec![0]],
                equations:vec![Equation{inputs:vec![Atom::Var(0)],output:Atom::Var(i+1)}]});
            j.labels.push(Label{terms:vec![(1,Atom::Var(i+1))],target:1,penalty:None});
        }
        let mut bank=CreditBank::new(&j,j.blocks.len()).unwrap();
        let s=bank.observe(&j,j.blocks.len(),Budget{scope:3,..B}).unwrap().unwrap();
        assert_eq!(s.optimum,Score{loss:0,count:Some(2)});
        assert_eq!(s.work.peak_scope,3);
        assert_eq!(bank.rows(),2*sites);
    }

    #[test]
    fn free_wide_owner_fibres_do_not_allocate_separator_rows(){
        let j=Junction{variables:0,blocks:(0..384).map(|_|Block{
            arity:2,basis:vec![vec![],vec![0],vec![1],vec![0,0],vec![0,1],vec![1,1]],
            equations:Vec::new()}).collect(),labels:vec![]};
        let bank=CreditBank::new(&j,j.blocks.len()).unwrap();
        let s=bank.optimum(Budget{cells:10,work:10000,scope:1}).unwrap().unwrap();
        assert_eq!(s.optimum,Score{loss:0,count:None});
        assert_eq!(s.coefficients,vec![vec![-1;6];384]);
        assert_eq!(bank.score_member(&s.coefficients).unwrap(),Some(0));
        assert_eq!(s.work.cells,0);
        let one=CreditBank::new(&Junction{variables:0,blocks:j.blocks[..1].to_vec(),labels:vec![]},1).unwrap();
        assert_eq!(one.optimum(B).unwrap().unwrap().optimum.count,Some(729));
    }

    #[test]
    fn consumer_projection_preserves_every_member_including_free_zero_terms(){
        // Two contexts share the actual polynomial owner, with the
        // second support operand identically zero in the first window.
        let make=|support:i8,target:i8|Junction{
            variables:3,
            blocks:vec![
                Block{arity:2,basis:vec![vec![],vec![0],vec![1],vec![0,1]],
                    equations:vec![Equation{inputs:vec![Atom::Const(-1),Atom::Const(support)],output:Atom::Var(0)},
                        Equation{inputs:vec![Atom::Const(1),Atom::Const(support)],output:Atom::Var(1)}]},
                Block{arity:1,basis:vec![vec![0]],equations:vec![Equation{inputs:vec![Atom::Var(1)],output:Atom::Var(2)}]},
            ],
            labels:vec![Label{terms:vec![(1,Atom::Var(0))],target:1,penalty:Some(2)},
                Label{terms:vec![(1,Atom::Var(2)),(-1,Atom::Var(0))],target,penalty:None}]};
        let q=make(0,0);let mut old=CreditBank::new(&q,2).unwrap();let mut new=old.clone();
        for q in [q,make(1,0),make(-1,0)]{
            let s=old.observe(&q,2,B).unwrap().unwrap();
            let t=new.observe_consumers(&q,2,B).unwrap().unwrap();
            assert_eq!(s.optimum,t.optimum);
            for k in 0..243{
                let v=digits(k,5);let member=vec![v[..4].to_vec(),v[4..].to_vec()];
                assert_eq!(old.score_member(&member).unwrap(),new.score_member(&member).unwrap());
            }
        }
        let before=new.snapshot();
        assert!(new.observe_consumers(&make(0,0),2,Budget{cells:1,..B}).is_err());
        assert_eq!(new.snapshot(),before);
    }

}
