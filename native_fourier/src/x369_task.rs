//! Native task interface over the original packed Program and F/T owners.
//! No float/int magnitude-valued learned scores or logits. Host indices
//! and token IDs are addresses, not learned scalar activations.
//! CPU evaluation only; GPU resident dynamic route/readout still unpaid.
//! Original Leech-LILA: Anatolii Kornienko; DASHI extension.
use crate::x369::{Decision,Field,Port,Program,execute_selected};
use std::collections::BTreeSet;

/// Each feature coordinate binds an original carrier coordinate; there
/// is no implicit zero fill, integer token embedding, or hidden score.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum Binding{
    Constant(i8),Input(usize),History{expert:usize,site:usize},
    SelectedOutput{expert:usize,site:usize},
}
pub type FeatureMap=Vec<Vec<Binding>>;

fn coordinate(f:&Field,i:usize)->Result<i8,&'static str>{
    if i>=f.width(){return Err("task coordinate");}
    let p=f.as_words()[i/32];let b=1u32<<(i%32);
    Ok(if p[0]&b==0{0}else if p[1]&b!=0{1}else{-1})
}
fn features(m:&FeatureMap,p:&Program,x:&Field,h:&[Field],selected:&[usize],ys:&[Field])
    ->Result<Vec<Field>,&'static str>{
    if m.len()!=p.arity||m.iter().any(|v|v.len()!=p.width){
        return Err("task feature interface");
    }
    m.iter().map(|row|{
        let trits=row.iter().map(|b|match *b{
            Binding::Constant(t)=>if (-1..=1).contains(&t){Ok(t)}else{Err("nontrit task constant")},
            Binding::Input(i)=>coordinate(x,i),
            Binding::History{expert,site}=>coordinate(h.get(expert).ok_or("task history expert")?,site),
            Binding::SelectedOutput{expert,site}=>{
                let i=selected.iter().position(|&e|e==expert).ok_or("unselected output binding")?;
                coordinate(ys.get(i).ok_or("missing selected output")?,site)
            }
        }).collect::<Result<Vec<_>,_>>()?;
        Field::from_trits(&trits)
    }).collect()
}
/// The route itself is an E-coordinate field: -1/+1 selects an oriented
/// expert; 0 suppresses that expert. Conversion to IDs is dispatch metadata.
/// No integer score ranking, invented tie break or mandatory top-k.
pub fn route_decision(route:&Field,experts:usize)->Result<Decision,&'static str>{
    if route.width()!=experts{return Err("task route width");}
    let mut ids=Vec::new();let mut signs=Vec::new();
    for (i,s) in route.trits().into_iter().enumerate(){
        if s!=0{ids.push(i);signs.push(i32::from(s));}
    }
    if ids.is_empty(){return Err("empty native task route");}
    Ok(Decision{ids,signs})
}
/// Exact external vocabulary address binding. Codewords are arbitrary
/// admitted ternary patterns, not numerical logits. Learned readout
/// produces a Field; unknown codewords refuse rather than nearest-neighbor
/// selection. The vocabulary IDs exist only at the external boundary.
#[derive(Clone,Debug)]
pub struct TokenCodebook{width:usize,entries:Vec<(u32,Field)>}
impl TokenCodebook{
    pub fn new(entries:Vec<(u32,Field)>)->Result<Self,&'static str>{
        if entries.is_empty()||entries.len()>1<<20{return Err("token codebook size");}
        let width=entries[0].1.width();let mut ids=BTreeSet::new();let mut code=BTreeSet::new();
        for (id,f) in &entries{
            if f.width()!=width||!ids.insert(*id)||!code.insert(f.as_words().to_vec()){
                return Err("ambiguous token codebook");
            }
        }
        Ok(Self{width,entries})
    }
    pub fn encode(&self,id:u32)->Result<Field,&'static str>{
        self.entries.iter().find(|(i,_)|*i==id).map(|(_,f)|f.clone()).ok_or("unknown input token")
    }
    pub fn decode(&self,f:&Field)->Result<u32,&'static str>{
        if f.width()!=self.width{return Err("token readout width");}
        self.entries.iter().find(|(_,v)|v==f).map(|(id,_)|*id).ok_or("unadmitted token codeword")
    }
}
pub struct TaskModel{
    pub ports:Vec<Port>,
    /// Learned native programs can be lowered by existing Learner,
    /// ConditionalBank, or canonical Junction owners.
    pub router:Program,pub route_features:FeatureMap,
    pub readout:Program,pub readout_features:FeatureMap,
    pub input_codes:TokenCodebook,pub output_codes:TokenCodebook,
}
pub struct TaskStep{
    pub route:Field,pub decision:Decision,pub readout:Field,
    pub token:u32,pub next_history:Vec<Field>,pub selected:Vec<Field>,
}
impl TaskModel{
    /// No CPU reference oracle is constructed. This is the actual native
    /// CPU forward path. A failed route/readout never mutates caller state.
    pub fn step(&self,token:u32,h:&[Field])->Result<TaskStep,&'static str>{
        let x=self.input_codes.encode(token)?;
        if h.len()!=self.ports.len()||h.iter().any(|f|f.width()!=x.width()){
            return Err("task contextual history interface");
        }
        let r=features(&self.route_features,&self.router,&x,h,&[],&[])?;
        let route=self.router.run(&r.iter().collect::<Vec<_>>())?;
        let decision=route_decision(&route,self.ports.len())?;
        let out=execute_selected(&x,h,&self.ports,&decision)?;
        let r=features(&self.readout_features,&self.readout,&x,&out.next_history,
            &decision.ids,&out.unweighted)?;
        let readout=self.readout.run(&r.iter().collect::<Vec<_>>())?;
        let token=self.output_codes.decode(&readout)?;
        Ok(TaskStep{route,decision,readout,token,next_history:out.next_history,selected:out.unweighted})
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    use crate::x369::{Chart,Gate,Variable};
    use crate::x369_learning::Learner;
    fn f(x:&[i8])->Field{Field::from_trits(x).unwrap()}
    fn codes()->TokenCodebook{
        TokenCodebook::new(vec![(10,f(&[-1,0])),(11,f(&[1,0])),(12,f(&[0,1]))]).unwrap()
    }
    #[test]
    fn learned_programs_route_recur_and_readout_on_trit_carrier(){
        // Interface regression only: local route/readout labels are supplied
        // to the existing learner; this is not end-to-end language training.
        let mut router=Learner::new(2,1,vec![Variable::Input(0)],vec![vec![],vec![0],vec![0,0]]).unwrap();
        let mut readout=Learner::new(2,1,vec![Variable::Input(0)],vec![vec![],vec![0]]).unwrap();
        for t in -1i8..=1{
            let x=f(&[t,t]);let y=f(&[if t==-1{1}else{0},if t==1{1}else{0}]);
            router.observe(&[&x],&y).unwrap();
            readout.observe(&[&x],&x).unwrap();
        }
        let output=Program{width:2,arity:2,gates:vec![Gate::Input(0)],output:0,chart:Chart::BalancedResidue};
        let history=Program{width:2,arity:3,gates:vec![Gate::Input(2)],output:0,chart:Chart::BalancedResidue};
        let m=TaskModel{ports:vec![Port{output:output.clone(),history:history.clone()},Port{output,history}],
            router:router.compile(64).unwrap(),route_features:vec![vec![Binding::Input(0);2]],
            readout:readout.compile(64).unwrap(),readout_features:vec![vec![Binding::Input(0),Binding::Input(1)]],
            input_codes:codes(),output_codes:codes()};
        let h=vec![f(&[0,0]),f(&[0,1])];
        let a=m.step(10,&h).unwrap();
        assert_eq!(a.decision.ids,vec![0]);assert_eq!(a.token,10);
        assert_eq!(a.next_history[1],h[1]);assert_eq!(a.next_history[0],f(&[-1,0]));
        let b=m.step(11,&a.next_history).unwrap();
        assert_eq!(b.decision.ids,vec![1]);assert_eq!(b.token,11);
        assert_eq!(b.next_history[0],a.next_history[0]);
        assert!(m.step(12,&b.next_history).is_err());
        assert!(m.step(99,&h).is_err());
        assert!(TokenCodebook::new(vec![(1,f(&[1])),(2,f(&[1]))]).is_err());
    }
}
