//! Direct native supervised operator acquisition over F3.
//! Original Leech-LILA: Anatolii Kornienko; DASHI extension.
//! No float teacher, dense global truth table, or historical checkpoint.
//! The declared sparse monomial basis is an inductive bias, not a theorem
//! that every task or noisy training stream is realizable.
use crate::x369::{Chart, Field, Gate, Program, Variable};
use std::collections::BTreeSet;

fn bal(x:i8)->i8{(x+1).rem_euclid(3)-1}

/// Per-site echelon constraints on the same declared local feature basis.
/// Each row has its RHS appended. Zero pivots are represented by None.
pub struct Learner {
    width:usize, arity:usize, variables:Vec<Variable>, terms:Vec<Vec<usize>>,
    rows:Vec<Vec<Option<Vec<i8>>>>,
}
impl Learner {
    pub fn new(width:usize,arity:usize,variables:Vec<Variable>,terms:Vec<Vec<usize>>)
        ->Result<Self,&'static str>{
        let k=terms.len();
        if width==0||width>1<<20||arity==0||arity>3||variables.len()>64||
            k==0||k>64||width.checked_mul(k*(k+1)).map_or(true,|n|n>1<<24){
            return Err("native learner basis budget");
        }
        for v in &variables {
            match v {
                Variable::Input(i) if *i<arity=>(),
                Variable::Gather{input,map} if *input<arity&&map.len()==width&&map.iter().all(|&i|i<width)=>(),
                _=>return Err("invalid learner variable"),
            }
        }
        let mut seen=BTreeSet::new();
        for t in &terms{
            if t.len()>128||t.iter().any(|&i|i>=variables.len())||
                t.windows(2).any(|w|w[0]>w[1])||!seen.insert(t.clone()) {
                return Err("invalid or duplicate monomial");
            }
            // F3 has x^3=x. Reject redundant powers rather than silently
            // changing the declared hypothesis class.
            if t.windows(3).any(|w|w[0]==w[2]){return Err("nonreduced monomial");}
        }
        Ok(Self{width,arity,variables,terms,rows:vec![vec![None;k];width]})
    }
    fn features(&self,inputs:&[&Field])->Result<Vec<Vec<i8>>,&'static str>{
        if inputs.len()!=self.arity||inputs.iter().any(|x|x.width()!=self.width){
            return Err("learner input shape");
        }
        let inputs:Vec<_>=inputs.iter().map(|x|x.trits()).collect();
        let vars:Vec<Vec<i8>>=self.variables.iter().map(|v|match v{
            Variable::Input(i)=>inputs[*i].clone(),
            Variable::Gather{input,map}=>map.iter().map(|&j|inputs[*input][j]).collect()
        }).collect();
        Ok((0..self.width).map(|i|self.terms.iter().map(|t|
            t.iter().fold(1,|a,&v|bal(a*vars[v][i]))).collect()).collect())
    }
    fn subtract(a:&mut [i8],b:&[i8],j:usize){
        let v=a[j];
        for i in j..a.len(){a[i]=bal(a[i]-v*b[i]);}
    }
    /// Atomic acquisition: a conflicting target leaves all sites unchanged.
    /// An exact consistent row increases the rank by at most one per site.
    pub fn observe(&mut self,inputs:&[&Field],target:&Field)->Result<usize,&'static str>{
        if target.width()!=self.width{return Err("learner target width");}
        let features=self.features(inputs)?;
        let k=self.terms.len();
        let mut pending=Vec::new();
        for (site,(mut a,y)) in features.into_iter().zip(target.trits()).enumerate(){
            a.push(y);
            let mut pivot=None;
            for j in 0..k{
                if a[j]==0{continue;}
                if let Some(b)=&self.rows[site][j]{Self::subtract(&mut a,b,j);}
                else{
                    let v=a[j];for x in &mut a[j..]{*x=bal(*x*v);}
                    pivot=Some(j);break;
                }
            }
            if let Some(j)=pivot{pending.push((site,j,a));}
            else if a[k]!=0{return Err("inconsistent native training target");}
        }
        let n=pending.len();
        for (i,j,a) in pending{self.rows[i][j]=Some(a);}
        Ok(n)
    }
    pub fn ranks(&self)->Vec<usize>{self.rows.iter().map(|r|r.iter().filter(|v|v.is_some()).count()).collect()}
    fn forced(&self,site:usize,mut q:Vec<i8>)->Option<i8>{
        let k=self.terms.len();q.push(0);
        for j in 0..k{
            if q[j]!=0{Self::subtract(&mut q,self.rows[site][j].as_ref()?,j);}
        }
        Some(bal(-q[k]))
    }
    /// Predict only when the observation is identical for EVERY coefficient
    /// completion consistent with training. Not a guess or zero fill.
    pub fn predict(&self,inputs:&[&Field])->Result<Field,&'static str>{
        let values=self.features(inputs)?.into_iter().enumerate().map(|(i,q)|
            self.forced(i,q).ok_or("unidentified native prediction")).collect::<Result<Vec<_>,_>>()?;
        Field::from_trits(&values)
    }
    /// Freeze a fully identified model as the existing native Program ABI.
    /// Zero coefficient fields are removed; unit fields need no multiply.
    /// Program::run and DevicePorts::lower are the existing execution owners.
    pub fn compile(&self,max_gates:usize)->Result<Program,&'static str>{
        if self.ranks().iter().any(|&n|n!=self.terms.len()){
            return Err("unidentified native coefficient bank");
        }
        fn push(g:&mut Vec<Gate>,v:Gate,cap:usize)->Result<usize,&'static str>{
            if g.len()>=cap{return Err("native learned gate budget");}
            let i=g.len();g.push(v);Ok(i)
        }
        let mut gates=Vec::new();
        // Allocate only the variables used by nonzero monomials.
        let mut vars=vec![None;self.variables.len()];
        let mut output=None;
        for (j,t) in self.terms.iter().enumerate(){
            let mut q=vec![0;self.terms.len()];q[j]=1;
            let c=(0..self.width).map(|i|self.forced(i,q.clone()).ok_or("unidentified coefficient"))
                .collect::<Result<Vec<_>,_>>()?;
            if c.iter().all(|&v|v==0){continue;}
            let mut product=None;
            for &v in t {
                let a=if let Some(a)=vars[v]{a}else{
                    let a=match &self.variables[v]{
                        Variable::Input(i)=>push(&mut gates,Gate::Input(*i),max_gates)?,
                        Variable::Gather{input,map}=>{
                            let src=push(&mut gates,Gate::Input(*input),max_gates)?;
                            push(&mut gates,Gate::Gather{source:src,map:map.clone()},max_gates)?
                        }
                    };
                    vars[v]=Some(a);a
                };
                product=Some(match product{None=>a,Some(b)=>push(&mut gates,Gate::Mul(b,a),max_gates)?});
            }
            let term=match product{
                Some(a) if c.iter().all(|&v|v==1)=>a,
                Some(a) if c.iter().all(|&v|v== -1)=>push(&mut gates,Gate::Neg(a),max_gates)?,
                _=>{
                    let a=push(&mut gates,Gate::Literal(Field::from_trits(&c)?),max_gates)?;
                    match product{None=>a,Some(b)=>push(&mut gates,Gate::Mul(b,a),max_gates)?}
                }
            };
            output=Some(match output{None=>term,Some(a)=>push(&mut gates,Gate::Add(a,term),max_gates)?});
        }
        let output=match output{Some(i)=>i,None=>push(&mut gates,Gate::Constant(0),max_gates)?};
        Ok(Program{width:self.width,arity:self.arity,gates,output,chart:Chart::BalancedResidue})
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    use crate::x369::{Decision,Port,DevicePorts,execute_selected};
    fn f(w:usize,n:i8)->Field{Field::from_trits(&vec![bal(n);w]).unwrap()}
    // Independent labels and split from LeechTransformer
    // audit_x369_typed_mod3_prediction_consumer.py.
    const LABELS:[i8;9]=[0,1,2,1,2,0,2,0,1];
    #[test]
    fn original_split_and_unidentified_full_basis(){
        for w in [1,33,384]{
            let mut a=Learner::new(w,2,vec![Variable::Input(0),Variable::Input(1)],
                vec![vec![],vec![0],vec![1],vec![0,0],vec![0,1],vec![1,1]]).unwrap();
            let mut b=Learner::new(w,2,vec![Variable::Input(0),Variable::Input(1)],
                (0..3).flat_map(|i|(0..3).map(move |j|[vec![0;i],vec![1;j]].concat())).collect()).unwrap();
            for i in 0..8{
                let x=f(w,(i/3) as i8);let h=f(w,(i%3) as i8);let y=f(w,LABELS[i]);
                a.observe(&[&x,&h],&y).unwrap();b.observe(&[&x,&h],&y).unwrap();
            }
            assert_eq!(a.ranks(),vec![6;w]);assert_eq!(b.ranks(),vec![8;w]);
            let x=f(w,2);let h=f(w,2);let y=f(w,LABELS[8]);
            assert_eq!(a.predict(&[&x,&h]).unwrap(),y);
            assert!(b.predict(&[&x,&h]).is_err());assert!(b.compile(64).is_err());
            let p=a.compile(64).unwrap();assert_eq!(p.gates.len(),3);
            for i in 0..9{assert_eq!(p.run(&[&f(w,(i/3) as i8),&f(w,(i%3) as i8)]).unwrap(),f(w,LABELS[i]));}
            let before=a.ranks();
            assert!(a.observe(&[&x,&h],&f(w,0)).is_err());assert_eq!(a.ranks(),before);
        }
    }
    #[test]
    fn partial_predictions_and_atomic_multisite_conflict(){
        let mut l=Learner::new(2,1,vec![Variable::Input(0)],vec![vec![],vec![0]]).unwrap();
        let z=f(2,0);l.observe(&[&z],&z).unwrap();
        assert_eq!(l.predict(&[&z]).unwrap(),z);assert!(l.predict(&[&f(2,1)]).is_err());
        let x=Field::from_trits(&[1,0]).unwrap();
        let y=f(2,1);assert!(l.observe(&[&x],&y).is_err());
        assert_eq!(l.ranks(),vec![1,1]);assert!(l.predict(&[&x]).is_err());
    }
    #[test]
    fn learned_ports_compile_and_recur(){
        let w=33;
        let mut f_model=Learner::new(w,2,vec![Variable::Input(0),Variable::Input(1)],
            vec![vec![],vec![0],vec![1]]).unwrap();
        let mut t_model=Learner::new(w,3,vec![Variable::Input(2)],vec![vec![],vec![0]]).unwrap();
        for i in 0..8{
            let x=f(w,(i/3) as i8);let h=f(w,(i%3) as i8);let y=f(w,LABELS[i]);
            f_model.observe(&[&x,&h],&y).unwrap();t_model.observe(&[&h,&x,&y],&y).unwrap();
        }
        let ports=[Port{output:f_model.compile(64).unwrap(),history:t_model.compile(64).unwrap()}];
        assert!(DevicePorts::lower(w,&ports).is_ok());
        let mut h=vec![f(w,0)];
        let decision=Decision{ids:vec![0],signs:vec![1]};
        let mut target=0;
        for v in [2,2,1,0,2,1]{
            target=bal(target+v);
            let r=execute_selected(&f(w,v),&h,&ports,&decision).unwrap();
            assert_eq!(r.unweighted[0],f(w,target));h=r.next_history;
            assert_eq!(h[0],f(w,target));
        }
    }
    #[test]
    fn site_specific_cross_word_nonlinearity(){
        let w=384;
        let map:Vec<usize>=(0..w).map(|i|(i+1)%w).collect();
        let mut l=Learner::new(w,2,vec![Variable::Input(0),Variable::Gather{input:1,map:map.clone()}],
            vec![vec![],vec![0],vec![1],vec![0,0],vec![0,1],vec![1,1]]).unwrap();
        let target=|x:&Field,h:&Field|{
            let a=x.trits();let b=h.trits();
            Field::from_trits(&(0..w).map(|i|{
                let u=a[i];let v=b[map[i]];
                bal((i%3) as i8-1+u*v+(if i%2==0{u*u}else{-v*v}))
            }).collect::<Vec<_>>()).unwrap()
        };
        for a in -1..=1{for b in -1..=1{
            let x=f(w,a);let h=f(w,b);let y=target(&x,&h);
            l.observe(&[&x,&h],&y).unwrap();
        }}
        let p=l.compile(128).unwrap();
        for seed in 0..30{
            let x=Field::from_trits(&(0..w).map(|i|((i+seed+i/7)%3) as i8-1).collect::<Vec<_>>()).unwrap();
            let h=Field::from_trits(&(0..w).map(|i|((2*i+seed+i/5)%3) as i8-1).collect::<Vec<_>>()).unwrap();
            let y=target(&x,&h);
            assert_eq!(l.predict(&[&x,&h]).unwrap(),y);
            assert_eq!(p.run(&[&x,&h]).unwrap(),y);
        }
        let history=Program{width:w,arity:3,gates:vec![Gate::Input(2)],output:0,chart:Chart::BalancedResidue};
        assert!(DevicePorts::lower(w,&[Port{output:p,history}]).is_ok());
    }

}
