//! Conditional endpoint credit acquisition: disjoint product affine fibres.
//! Reuses the endpoint basis and packed Port lowering. No coefficient-product
//! enumeration in acquisition. Original Leech-LILA: Anatolii Kornienko.
//! Branching is on the actual causal trits, not the latent coefficient words.
//! Worst-case fibre count remains exponential; budget refusal is explicit.
use crate::x369::Port;
use crate::x369_endpoint_learning::{compile,field,valid_basis};

fn bal(x:i8)->i8{(x+1).rem_euclid(3)-1}
fn trit(x:i8)->bool{(-1..=1).contains(&x)}
fn features(basis:&[Vec<usize>],input:&[i8])->Vec<i8>{
    basis.iter().map(|t|t.iter().fold(1,|a,&i|bal(a*input[i]))).collect()
}

#[derive(Clone,Debug,PartialEq,Eq)]
pub(crate) struct Affine{
    k:usize,
    // Canonical RREF with RHS as final entry; pivots normalized to +1.
    rows:Vec<(usize,Vec<i8>)>,
}
impl Affine{
    pub(crate) fn new(k:usize)->Self{Self{k,rows:Vec::new()}}
    pub(crate) fn dimension(&self)->usize{self.k-self.rows.len()}
    pub(crate) fn restrict(&self,q:&[i8],target:i8)->Option<Self>{
        let mut a=q.to_vec();a.push(target);
        for (j,r) in &self.rows{
            let c=a[*j];if c!=0{
                for (x,&y) in a.iter_mut().zip(r){*x=bal(*x-c*y);}
            }
        }
        let Some(j)=a[..self.k].iter().position(|&x|x!=0) else{
            return if a[self.k]==0{Some(self.clone())}else{None};
        };
        let c=a[j];for x in &mut a{*x=bal(*x*c);}
        let mut rows=self.rows.clone();
        for (_,r) in &mut rows{
            let c=r[j];if c!=0{
                for (x,&y) in r.iter_mut().zip(&a){*x=bal(*x-c*y);}
            }
        }
        let i=rows.partition_point(|(p,_)|*p<j);rows.insert(i,(j,a));
        Some(Self{k:self.k,rows})
    }
    // Explicit free coordinates, not silent default completion.
    pub(crate) fn member(&self,free:&[i8])->Result<Vec<i8>,&'static str>{
        if free.len()!=self.dimension()||free.iter().any(|&x|!trit(x)){
            return Err("invalid affine free coordinates");
        }
        let mut c=vec![0;self.k];let mut j=0;
        for i in 0..self.k{
            if !self.rows.iter().any(|(p,_)|*p==i){c[i]=free[j];j+=1;}
        }
        for (p,r) in &self.rows{
            c[*p]=r[..self.k].iter().zip(&c).fold(r[self.k],|a,(&x,&y)|bal(a-x*y));
        }
        Ok(c)
    }
}
#[derive(Clone,Debug,PartialEq,Eq)]
struct Fibre{f:Affine,t:Affine}
impl Fibre{
    fn size(&self)->u128{3u128.pow((self.f.dimension()+self.t.dimension()) as u32)}
}
#[derive(Clone,Copy,Debug)]
pub struct Budget{pub fibres:usize,pub tests:usize}
#[derive(Clone,Copy,Debug,Default,PartialEq,Eq)]
pub struct Work{pub tests:usize,pub peak_fibres:usize}
impl Work{
    fn test(&mut self,b:Budget)->Result<(),&'static str>{
        if self.tests>=b.tests{return Err("conditional consistency-test budget");}
        self.tests+=1;Ok(())
    }
    fn push<T>(&mut self,out:&mut Vec<T>,v:T,b:Budget)->Result<(),&'static str>{
        if out.len()>=b.fibres{return Err("conditional fibre budget");}
        out.push(v);self.peak_fibres=self.peak_fibres.max(out.len());Ok(())
    }
}
pub struct ConditionalBank{
    f:Vec<Vec<usize>>,t:Vec<Vec<usize>>,seed:i8,bank:Vec<Fibre>,training_rows:usize,
}
impl ConditionalBank{
    pub fn new(f:Vec<Vec<usize>>,t:Vec<Vec<usize>>,seed:i8)->Result<Self,&'static str>{
        if !trit(seed)||!valid_basis(&f,2)||!valid_basis(&t,3)||f.len()+t.len()>64{
            return Err("conditional endpoint carrier");
        }
        let bank=vec![Fibre{f:Affine::new(f.len()),t:Affine::new(t.len())}];
        Ok(Self{f,t,seed,bank,training_rows:0})
    }
    pub fn training_rows(&self)->usize{self.training_rows}
    pub fn fibre_count(&self)->usize{self.bank.len()}
    pub fn survivors(&self)->u128{self.bank.iter().map(Fibre::size).sum()}
    pub fn dimensions(&self)->Vec<(usize,usize)>{
        self.bank.iter().map(|v|(v.f.dimension(),v.t.dimension())).collect()
    }
    // Each distinct complete intermediate trace is a disjoint subset
    // of deterministic coefficient pairs. Given x,h,y,z, the two
    // constraints are separately linear in F and T. No approximation.
    // The last transition is not observed by this endpoint contract, so
    // leave it unconstrained instead of branching on an unused history.
    fn partition(&self,word:&[i8],target:Option<i8>,b:Budget)
        ->Result<(Vec<(Fibre,i8)>,Work),&'static str>{
        if word.is_empty()||word.len()>4096||word.iter().any(|&x|!trit(x))||
            target.map_or(false,|x|!trit(x))||b.tests==0||self.bank.len()>b.fibres{
            return Err("conditional word or budget scope");
        }
        let mut cur:Vec<_>=self.bank.iter().cloned().map(|v|(v,self.seed)).collect();
        let mut work=Work{tests:0,peak_fibres:cur.len()};
        for (i,&x) in word.iter().enumerate(){
            let last=i+1==word.len();let mut next=Vec::new();
            for (v,h) in cur{
                let q=features(&self.f,&[x,h]);
                for y in [-1,0,1]{
                    if last&&target.map_or(false,|z|z!=y){continue;}
                    work.test(b)?;
                    let Some(f)=v.f.restrict(&q,y) else{continue;};
                    if last{
                        work.push(&mut next,(Fibre{f,t:v.t.clone()},y),b)?;
                        continue;
                    }
                    let p=features(&self.t,&[h,x,y]);
                    for z in [-1,0,1]{
                        work.test(b)?;
                        if let Some(t)=v.t.restrict(&p,z){
                            work.push(&mut next,(Fibre{f:f.clone(),t},z),b)?;
                        }
                    }
                }
            }
            cur=next;
        }
        Ok((cur,work))
    }
    /// Atomic on contradiction or budget exhaustion. No latent supervision.
    pub fn observe(&mut self,word:&[i8],target:i8,b:Budget)->Result<Work,&'static str>{
        let n=self.training_rows.checked_add(1).ok_or("training count overflow")?;
        let (next,work)=self.partition(word,Some(target),b)?;
        if next.is_empty(){return Err("inconsistent endpoint training observation");}
        self.bank=next.into_iter().map(|(v,_)|v).collect();self.training_rows=n;
        Ok(work)
    }
    /// Cardinality of each possible endpoint, indexed by -1,0,+1.
    /// Does not expand the parameter words or mutate the trained model.
    pub fn predict(&self,word:&[i8],b:Budget)->Result<([u128;3],Work),&'static str>{
        let (parts,work)=self.partition(word,None,b)?;let mut counts=[0;3];
        for (v,y) in parts{counts[(y+1) as usize]+=v.size();}
        if counts.iter().sum::<u128>()!=self.survivors(){return Err("conditional partition invariant");}
        Ok((counts,work))
    }
    pub fn compile_member(&self,index:usize,free_f:&[i8],free_t:&[i8],width:usize)
        ->Result<Port,&'static str>{
        if !(1..=2048).contains(&width){return Err("conditional member width");}
        let v=self.bank.get(index).ok_or("unknown conditional fibre")?;
        let f=v.f.member(free_f)?.iter().map(|&x|field(width,x)).collect::<Result<Vec<_>,_>>()?;
        let t=v.t.member(free_t)?.iter().map(|&x|field(width,x)).collect::<Result<Vec<_>,_>>()?;
        Ok(Port{output:compile(width,2,&self.f,&f)?,history:compile(width,3,&self.t,&t)?})
    }
}


/// Predeclared nested basis lift. No held-out endpoint may drive the
/// architecture choice. A proven empty intersection (not a resource
/// refusal) triggers replay on a larger family containing the old one
/// via zero extension of coefficients. No claim of global MDL optimality.
pub struct AdaptiveBank{
    levels:Vec<(Vec<Vec<usize>>,Vec<Vec<usize>>)>,
    level:usize,current:ConditionalBank,history:Vec<(Vec<i8>,i8)>,max_rows:usize,
}
impl AdaptiveBank{
    pub fn new(levels:Vec<(Vec<Vec<usize>>,Vec<Vec<usize>>)>,seed:i8,max_rows:usize)
        ->Result<Self,&'static str>{
        if levels.is_empty()||levels.len()>36||max_rows==0{return Err("basis lift registry");}
        for (f,t) in &levels{ConditionalBank::new(f.clone(),t.clone(),seed)?;}
        for pair in levels.windows(2){
            let (f,t)=&pair[0];let (g,u)=&pair[1];
            if f.len()+t.len()>=g.len()+u.len()||!f.iter().all(|v|g.contains(v))||
                !t.iter().all(|v|u.contains(v)){return Err("basis lift not a strict extension");}
        }
        let current=ConditionalBank::new(levels[0].0.clone(),levels[0].1.clone(),seed)?;
        Ok(Self{levels,level:0,current,history:Vec::new(),max_rows})
    }
    pub fn level(&self)->usize{self.level}
    pub fn bank(&self)->&ConditionalBank{&self.current}
    /// Cumulative test budget includes unsuccessful lower-basis attempts
    /// and all replay work. Refusal leaves the entire old model unchanged.
    pub fn observe(&mut self,word:&[i8],target:i8,b:Budget)->Result<Work,&'static str>{
        if self.history.len()>=self.max_rows{return Err("basis lift history budget");}
        let (next,mut work)=self.current.partition(word,Some(target),b)?;
        if !next.is_empty(){
            self.current.bank=next.into_iter().map(|(v,_)|v).collect();
            self.current.training_rows+=1;
            self.history.push((word.to_vec(),target));return Ok(work);
        }
        for level in self.level+1..self.levels.len(){
            let (f,t)=&self.levels[level];
            let mut candidate=ConditionalBank::new(f.clone(),t.clone(),self.current.seed)?;
            let mut valid=true;
            for (w,y) in self.history.iter().map(|(w,y)|(w.as_slice(),*y))
                .chain(std::iter::once((word,target))){
                let remaining=Budget{tests:b.tests-work.tests,fibres:b.fibres};
                let (next,spent)=candidate.partition(w,Some(y),remaining)?;
                work.tests+=spent.tests;work.peak_fibres=work.peak_fibres.max(spent.peak_fibres);
                if next.is_empty(){valid=false;break;}
                candidate.bank=next.into_iter().map(|(v,_)|v).collect();
                candidate.training_rows+=1;
            }
            if valid{
                self.current=candidate;self.level=level;
                self.history.push((word.to_vec(),target));return Ok(work);
            }
        }
        Err("registered basis family inconsistent")
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    use crate::x369::{Decision,DevicePorts,execute_selected};
    use crate::x369_endpoint_learning::EndpointBank;
    fn basis()->(Vec<Vec<usize>>,Vec<Vec<usize>>){
        (vec![vec![],vec![0],vec![1],vec![0,1]],vec![vec![],vec![0],vec![1],vec![2],vec![0,1]])
    }
    const B:Budget=Budget{fibres:20000,tests:1000000};
    #[test]
    fn same_endpoint_bank_without_coefficient_product(){
        let (f,t)=basis();let mut c=ConditionalBank::new(f.clone(),t.clone(),0).unwrap();
        let mut e=EndpointBank::new(f,t,0,2048,19683).unwrap();
        let labels=[0,1,-1,1,-1,0,-1,0,1];let mut tests=0;let mut peak=0;
        let mut check=|c:&mut ConditionalBank,e:&mut EndpointBank,w:&[i8],y:i8|{
            let a=c.observe(w,y,B).unwrap();tests+=a.tests;peak=peak.max(a.peak_fibres);
            e.observe(w,y).unwrap();assert_eq!(c.survivors(),e.survivors() as u128);
        };
        assert_eq!(c.fibre_count(),1);
        for i in 0..8{check(&mut c,&mut e,&[bal((i/3) as i8),bal((i%3) as i8)],labels[i]);}
        assert_eq!(c.survivors(),162);assert_eq!(c.fibre_count(),6);
        let (p,_)=c.predict(&[-1,-1],B).unwrap();assert_eq!(p,[0,0,162]);
        let (p,_)=c.predict(&[1,0,0],B).unwrap();assert!(p.iter().all(|&x|x>0));
        for (w,y) in [(&[0][..],0),(&[1][..],1),(&[-1][..],-1),
            (&[1,0,0][..],1),(&[0,1,0][..],1),(&[1,1,0][..],-1),
            (&[-1,0,1][..],0)]{check(&mut c,&mut e,w,y);}
        assert_eq!((tests,peak),(600,57));
        assert_eq!(c.dimensions(),vec![(0,1);2]);assert_eq!(c.survivors(),6);
        for a in -1..=1{for b in -1..=1{for d in -1..=1{
            let w=[a,b,d];let (p,_)=c.predict(&w,B).unwrap();
            let m=p.iter().enumerate().fold(0u8,|m,(i,&v)|m|((v!=0) as u8)<<i);
            assert_eq!(m,e.prediction_mask(&w).unwrap());
        }}}
        for i in 0..2{for z in -1..=1{
            let p=c.compile_member(i,&[],&[z],384).unwrap();
            assert!(DevicePorts::lower(384,std::slice::from_ref(&p)).is_ok());
            let decision=Decision{ids:vec![0],signs:vec![1]};let mut h=vec![field(384,0).unwrap()];let mut s=0;
            for x in [1,-1,1,1,0,-1]{s=bal(s+x);
                let r=execute_selected(&field(384,x).unwrap(),&h,std::slice::from_ref(&p),&decision).unwrap();
                assert_eq!(r.unweighted[0],field(384,s).unwrap());h=r.next_history;
            }
        }}
        let before=c.bank.clone();
        assert!(c.observe(&[1,0,0],0,B).is_err());assert_eq!(c.bank,before);
        assert!(c.observe(&[1,0,0],1,Budget{tests:1,fibres:100}).is_err());assert_eq!(c.bank,before);
        assert_eq!(c.training_rows(),15);
    }
    #[test]
    fn large_declared_basis_starts_as_one_fibre(){
        let f=(0..3).flat_map(|i|(0..3).map(move |j|[vec![0;i],vec![1;j]].concat())).collect();
        let t=(0..3).flat_map(|i|(0..3).flat_map(move |j|(0..3).map(move |k|
            [vec![0;i],vec![1;j],vec![2;k]].concat()))).collect();
        let mut c=ConditionalBank::new(f,t,0).unwrap();
        assert_eq!(c.survivors(),3u128.pow(36));assert_eq!(c.fibre_count(),1);
        let work=c.observe(&[0],1,B).unwrap();assert_eq!(work.tests,1);
        assert_eq!(c.survivors(),3u128.pow(35));assert_eq!(c.fibre_count(),1);
        assert_eq!(c.predict(&[0],B).unwrap().0,[0,0,3u128.pow(35)]);
    }
    #[test]
    fn obstruction_only_lift_replays_train_labels(){
        let f=vec![vec![],vec![0],vec![1]];
        let t=vec![vec![],vec![0],vec![1],vec![2]];
        let (ff,tt)=basis();
        let levels=vec![(f,t.clone()),(ff.clone(),t),(ff,tt)];
        let mut add=AdaptiveBank::new(levels.clone(),0,8).unwrap();
        let mut mul=AdaptiveBank::new(levels,0,8).unwrap();
        let mut aw=0;let mut mw=0;
        for i in 0..8{
            let a=bal((i/3) as i8);let b=bal((i%3) as i8);
            aw+=add.observe(&[a,b],bal(a+b),B).unwrap().tests;
            if i==4{
                let before=mul.bank().bank.clone();
                assert!(mul.observe(&[a,b],bal(a*b),Budget{tests:1,fibres:100}).is_err());
                assert_eq!(mul.level(),0);assert_eq!(mul.bank().bank,before);
                assert_eq!(mul.bank().training_rows(),4);
            }
            mw+=mul.observe(&[a,b],bal(a*b),B).unwrap().tests;
            assert_eq!(add.level(),0);assert_eq!(mul.level(),(i>=4) as usize);
        }
        assert_eq!((aw,mw),(350,884));
        for bank in [&add,&mul]{
            assert_eq!(bank.bank().survivors(),54);
            assert_eq!(bank.bank().predict(&[-1,-1],B).unwrap().0,[0,0,54]);
            assert_eq!(bank.bank().training_rows(),8);
        }
    }

}
