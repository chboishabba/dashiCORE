//! Native task interface over the original packed Program and F/T owners.
//! No float/int magnitude-valued learned scores or logits. Host indices
//! and token IDs are addresses, not learned scalar activations.
//! Packed trace lowering is available through geometry::PackedTask.
//! Original Leech-LILA: Anatolii Kornienko; DASHI extension.
#[path = "x369_task_geometry.rs"]
pub mod geometry;

use crate::x369::{Decision,Field,Port,Program,execute_selected};
use std::collections::BTreeMap;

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
pub struct TokenCodebook{
    width:usize,
    entries:BTreeMap<u32,Field>,
    reverse:BTreeMap<Vec<crate::x369::Pair>,u32>,
}
impl TokenCodebook{
    pub fn new(entries:Vec<(u32,Field)>)->Result<Self,&'static str>{
        if entries.is_empty()||entries.len()>1<<20{return Err("token codebook size");}
        let width=entries[0].1.width();
        let mut by_id=BTreeMap::new();let mut reverse=BTreeMap::new();
        for (id,f) in entries{
            if f.width()!=width||by_id.contains_key(&id)||
                reverse.insert(f.as_words().to_vec(),id).is_some(){
                return Err("ambiguous token codebook");
            }
            by_id.insert(id,f);
        }
        Ok(Self{width,entries:by_id,reverse})
    }
    pub fn encode(&self,id:u32)->Result<Field,&'static str>{
        self.entries.get(&id).cloned().ok_or("unknown input token")
    }
    pub fn decode(&self,f:&Field)->Result<u32,&'static str>{
        if f.width()!=self.width{return Err("token readout width");}
        self.reverse.get(f.as_words()).copied().ok_or("unadmitted token codeword")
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
pub struct TaskPrediction{
    pub route:Field,pub decision:Decision,pub readout:Field,
    pub token:Option<u32>,pub next_history:Vec<Field>,pub selected:Vec<Field>,
}
pub struct TaskStep{
    pub route:Field,pub decision:Decision,pub readout:Field,
    pub token:u32,pub next_history:Vec<Field>,pub selected:Vec<Field>,
}
impl TaskModel{
    /// No CPU reference oracle is constructed. This is the actual native
    /// CPU forward path. A failed route/readout never mutates caller state.
    pub fn predict(&self,token:u32,h:&[Field])->Result<TaskPrediction,&'static str>{
        let x=self.input_codes.encode(token)?;
        self.predict_field(&x,h)
    }
    /// Explicit input boundary for independently supplied, checked
    /// lexical/relational frames. The source adapter owns their provenance.
    /// This shares the actual forward path; no label enters prediction.
    pub fn predict_field(&self,x:&Field,h:&[Field])->Result<TaskPrediction,&'static str>{
        if x.width()!=self.input_codes.width||h.len()!=self.ports.len()||h.iter().any(|f|f.width()!=x.width()){
            return Err("task contextual history interface");
        }
        let r=features(&self.route_features,&self.router,x,h,&[],&[])?;
        let route=self.router.run(&r.iter().collect::<Vec<_>>())?;
        let decision=route_decision(&route,self.ports.len())?;
        let out=execute_selected(x,h,&self.ports,&decision)?;
        let r=features(&self.readout_features,&self.readout,x,&out.next_history,
            &decision.ids,&out.unweighted)?;
        let readout=self.readout.run(&r.iter().collect::<Vec<_>>())?;
        let token=match self.output_codes.decode(&readout){
            Ok(t)=>Some(t),Err("unadmitted token codeword")=>None,Err(e)=>return Err(e)
        };
        Ok(TaskPrediction{route,decision,readout,token,next_history:out.next_history,selected:out.unweighted})
    }
    /// Free generation refuses unadmitted codewords. Teacher-forced
    /// evaluation may count them as misses and continue on supplied inputs.
    pub fn step(&self,token:u32,h:&[Field])->Result<TaskStep,&'static str>{
        let p=self.predict(token,h)?;
        Ok(TaskStep{route:p.route,decision:p.decision,readout:p.readout,
            token:p.token.ok_or("unadmitted token codeword")?,next_history:p.next_history,selected:p.selected})
    }
}

// Joint task credit uses the same Junction owner as the selected-port
// learner. Route, F, T and readout coefficients are unknown together.
// The only supplied labels are external token codewords. Fixed gates
// below are anchored relations, NOT learned labels or new numeric values.
use crate::x369_junction_learning::{Atom,Basis,Block,Budget,CreditBank,Equation,Junction,Label,Network,Solution};

#[derive(Clone)]
pub struct TokenEpisode{
    pub initial:Vec<Field>,
    /// Teacher-forced input addresses and observed output addresses.
    /// No route, orientation, hidden-state or intermediate port target.
    pub tokens:Vec<(u32,u32)>,
}
/// A source-owned causal input frame plus an external output label.
/// A frame is a packed trit field, never a score or a token embedding
/// magnitude. Provenance/temporal admission is outside this algebra.
#[derive(Clone)]
pub struct FieldEpisode{
    pub initial:Vec<Field>,
    pub steps:Vec<(Field,u32)>,
}
/// Predict a fixed, source-owned later input coordinate from a signed
/// linear consumer of the actual post-step history. The later frame is
/// a training target only, never an input to the earlier transition.
#[derive(Clone,Debug)]
pub struct FutureInputDemand{
    pub after_step:usize,pub target_step:usize,pub input_site:usize,
    pub history_terms:Vec<(i8,usize,usize)>,pub penalty:Option<u64>,
}
fn validate_future(ep:&FieldEpisode,demands:&[FutureInputDemand],width:usize,experts:usize)
    ->Result<(),&'static str>{
    if demands.len()>4096{return Err("future demand budget");}
    for d in demands{
        if d.after_step>=d.target_step||d.target_step>=ep.steps.len()||
            d.input_site>=width||ep.steps[d.target_step].0.width()!=width||
            d.history_terms.is_empty()||d.history_terms.len()>64||d.penalty==Some(0){
            return Err("future demand time/chart/weight");
        }
        let mut seen=std::collections::BTreeSet::new();
        for &(c,e,i) in &d.history_terms{
            if (c!=1&&c!= -1)||e>=experts||i>=width||!seen.insert((e,i)){
                return Err("future demand signed history coordinate");
            }
        }
    }
    Ok(())
}
#[derive(Clone,Copy,Debug,Default,PartialEq,Eq)]
pub struct FutureMetrics{
    pub token:TokenMetrics,pub future_targets:u64,pub future_misses:u64,
    pub future_loss:u64,pub objective:u64,
}
pub struct TaskArchitecture{
    pub network:Network,
    pub router:Basis,pub route_features:FeatureMap,
    pub readout:Basis,pub readout_features:FeatureMap,
    pub input_codes:TokenCodebook,pub output_codes:TokenCodebook,
}
pub struct TaskAcquisition{
    pub junction:Junction,
    /// Original learned block prefix. Fixed anchors must not be reassigned
    /// as learned owners by external geometric candidate discovery.
    pub learned_blocks:usize,
}
fn check_basis(b:&Basis,m:&FeatureMap,w:usize)->Result<(),&'static str>{
    if m.is_empty()||m.len()>3||m.iter().any(|v|v.len()!=w)||b.variables.len()>64||
        b.terms.is_empty()||b.terms.len()>64{return Err("task acquisition basis shape");}
    for v in &b.variables{
        match v{
            crate::x369::Variable::Input(i) if *i<m.len()=>(),
            crate::x369::Variable::Gather{input,map} if *input<m.len()&&map.len()==w&&map.iter().all(|&i|i<w)=>(),
            _=>return Err("task acquisition variable"),
        }
    }
    Ok(())
}
fn block(b:&Basis)->Block{
    Block{arity:b.variables.len(),basis:b.terms.clone(),equations:Vec::new()}
}
fn fresh(j:&mut Junction)->Result<Atom,&'static str>{
    if j.variables>=65536{return Err("task construction trace budget");}
    let a=Atom::Var(j.variables);j.variables+=1;Ok(a)
}
fn application(j:&mut Junction,owner:usize,inputs:Vec<Atom>)->Result<Atom,&'static str>{
    let y=fresh(j)?;
    let b=j.blocks.get_mut(owner).ok_or("task acquisition owner")?;
    if b.equations.len()>=4096||inputs.len()!=b.arity{return Err("task application budget");}
    b.equations.push(Equation{inputs,output:y});Ok(y)
}
fn label(j:&mut Junction,a:Atom,y:i8)->Result<(),&'static str>{
    if j.labels.len()>=4096{return Err("task token label budget");}
    j.labels.push(Label{terms:vec![(1,a)],target:y,penalty:None});Ok(())
}
fn apply_basis(j:&mut Junction,start:usize,b:&Basis,inputs:&[Vec<Atom>],w:usize)
    ->Result<Vec<Atom>,&'static str>{
    let refs=inputs.iter().map(Vec::as_slice).collect::<Vec<_>>();
    (0..w).map(|i|application(j,start+i,Network::atoms(b,&refs,i))).collect()
}
fn fixed(j:&mut Junction,arity:usize,basis:Vec<Vec<usize>>,coeff:&[i8])->usize{
    // Complete constant anchors uniquely pin this reduced monomial basis.
    // The hybrid solver detects this and does not retain a coefficient
    // separator for the known gate. At most 27 constant anchor rows.
    let mut equations=Vec::new();
    for mut k in 0..3usize.pow(arity as u32){
        let x=(0..arity).map(|_|{let d=(k%3) as i8-1;k/=3;d}).collect::<Vec<_>>();
        let y=basis.iter().zip(coeff).fold(0i8,|s,(t,&c)|{
            let p=t.iter().fold(1i8,|a,&i|(a*x[i]+1).rem_euclid(3)-1);
            (s+c*p+1).rem_euclid(3)-1
        });
        equations.push(Equation{inputs:x.into_iter().map(Atom::Const).collect(),output:Atom::Const(y)});
    }
    let id=j.blocks.len();j.blocks.push(Block{arity,basis,equations});id
}
fn sym_features(m:&FeatureMap,x:&[Atom],h:&[Vec<Atom>],ys:Option<&[Vec<Atom>]>,
    routes:&[Atom],j:&mut Junction,support:usize)->Result<Vec<Vec<Atom>>,&'static str>{
    m.iter().map(|row|row.iter().map(|b|match *b{
        Binding::Constant(t) if (-1..=1).contains(&t)=>Ok(Atom::Const(t)),
        Binding::Constant(_)=>Err("nontrit task constant"),
        Binding::Input(i)=>x.get(i).copied().ok_or("task input binding"),
        Binding::History{expert,site}=>h.get(expert).and_then(|v|v.get(site)).copied().ok_or("task history binding"),
        Binding::SelectedOutput{expert,site}=>{
            let y=ys.and_then(|v|v.get(expert)).and_then(|v|v.get(site)).copied().ok_or("task selected binding")?;
            let r=*routes.get(expert).ok_or("task selected route")?;
            let active=application(j,support,vec![r])?;
            label(j,active,1)?; // identical refusal boundary to TaskModel::step
            Ok(y)
        }
    }).collect()).collect()
}
/// Retain precisely the causal predecessors of all task labels, including
/// operational refusal guards. Every omitted output has a single total
/// producer at a later position than its operands. Given the original
/// coefficient assignment it can be uniquely reconstructed. Keep ALL
/// original learned owner shapes and structural constant anchors, so free
/// coefficients and model multiplicity are never discarded.
fn retain_consumer_cone(mut j:Junction,learned:usize)->Result<Junction,&'static str>{
    let mut parents=vec![None;j.variables];
    for (owner,b) in j.blocks.iter().enumerate(){
        for (index,e) in b.equations.iter().enumerate(){
            match e.output{
                Atom::Const(_) if owner>=learned&&e.inputs.iter().all(|a|matches!(a,Atom::Const(_)))=>(),
                Atom::Var(i) if i<j.variables&&parents[i].is_none()&&
                    e.inputs.iter().all(|a|match a{Atom::Const(_)=>true,Atom::Var(k)=>*k<i})=>{
                    parents[i]=Some((owner,index));
                },
                _=>return Err("task cone requires unique total causal producers"),
            }
        }
    }
    if parents.iter().any(Option::is_none){return Err("task cone missing producer");}
    let mut required=vec![false;j.variables];
    for l in &j.labels{for &(_,a) in &l.terms{
        if let Atom::Var(i)=a{*required.get_mut(i).ok_or("task cone label")?=true;}
    }}
    for i in (0..j.variables).rev(){
        if required[i]{
            let (owner,index)=parents[i].unwrap();
            for &a in &j.blocks[owner].equations[index].inputs{
                if let Atom::Var(k)=a{required[k]=true;}
            }
        }
    }
    let mut count=0;let mut map=vec![None;j.variables];
    for (i,&live) in required.iter().enumerate(){
        if live{map[i]=Some(count);count+=1;}
    }
    if count>4096{return Err("task demanded trace budget");}
    let remap=|a:Atom|->Result<Atom,&'static str>{match a{
        Atom::Const(_)=>Ok(a),Atom::Var(i)=>Ok(Atom::Var(map[i].ok_or("unretained task predecessor")?))
    }};
    for b in &mut j.blocks{
        b.equations.retain(|e|match e.output{Atom::Const(_)=>true,Atom::Var(i)=>required[i]});
        for e in &mut b.equations{
            e.output=remap(e.output)?;
            for a in &mut e.inputs{*a=remap(*a)?;}
        }
    }
    for l in &mut j.labels{for (_,a) in &mut l.terms{*a=remap(*a)?;}}
    j.variables=count;Ok(j)
}

impl TaskArchitecture{
    /// Shape-only original learned owners, with no episode or label.
    /// Used on restore/generation before any coefficient is interpreted.
    pub fn credit_shape(&self)->Result<Junction,&'static str>{
        self.network.check()?;
        let w=self.network.width;let n=self.network.experts.len();let o=self.output_codes.width;
        if self.input_codes.width!=w||o>2048||2*w*n+n+o+4>4096{
            return Err("task acquisition scope");
        }
        check_basis(&self.router,&self.route_features,n)?;
        check_basis(&self.readout,&self.readout_features,o)?;
        let mut j=Junction{variables:0,blocks:Vec::new(),labels:Vec::new()};
        for e in &self.network.experts{
            for b in [&e.f,&e.t]{for _ in 0..w{j.blocks.push(block(b));}}
        }
        for _ in 0..n{j.blocks.push(block(&self.router));}
        for _ in 0..o{j.blocks.push(block(&self.readout));}
        j.validate()?;Ok(j)
    }
    pub fn unroll_tokens(&self,episodes:&[TokenEpisode])->Result<TaskAcquisition,&'static str>{
        self.unroll_tokens_with_penalty(episodes,None)
    }
    /// Only observed token coordinates are soft; nonempty-route and
    /// selected-output guards remain hard. Loss is metadata, never an
    /// activation or coefficient. A wrong codeword is not a token label.
    pub fn unroll_tokens_with_penalty(&self,episodes:&[TokenEpisode],penalty:Option<u64>)->Result<TaskAcquisition,&'static str>{
        if episodes.is_empty()||episodes.len()>4096{return Err("task acquisition scope");}
        if episodes.iter().any(|ep|ep.tokens.is_empty()||ep.tokens.len()>4096){
            return Err("task episode scope");
        }
        let framed=episodes.iter().map(|ep|Ok(FieldEpisode{
            initial:ep.initial.clone(),
            steps:ep.tokens.iter().map(|&(input,target)|Ok((self.input_codes.encode(input)?,target)))
                .collect::<Result<Vec<_>,&'static str>>()?
        })).collect::<Result<Vec<_>,&'static str>>()?;
        self.unroll_fields_inner(&framed,penalty,false)
    }
    /// Same unknown router, F/T and readout owners as the token path.
    /// Only the input boundary differs. Input and output widths may differ.
    pub fn unroll_fields_with_penalty(&self,episodes:&[FieldEpisode],penalty:Option<u64>)->Result<TaskAcquisition,&'static str>{
        self.unroll_fields_inner(episodes,penalty,true)
    }
    /// Hybrid fixed-target predictive geometry and original token loss.
    /// Keep original router/refusal guards and coefficient owner identities.
    pub fn unroll_future_fields(&self,episodes:&[FieldEpisode],demands:&[Vec<FutureInputDemand>],
        token_penalty:Option<u64>)->Result<TaskAcquisition,&'static str>{
        if demands.len()!=episodes.len()||token_penalty==Some(0){
            return Err("future supervision inventory");
        }
        self.unroll_fields_future_inner(episodes,token_penalty,true,Some(demands),false)
    }
    /// One atomic credit update on the original bank. Independently replay
    /// the lowered actual programs and compare ALL new loss to the retained
    /// member score. Neither a refusal nor a replay defect publishes credit.
    pub fn observe_future_fields(&self,bank:&mut CreditBank,episodes:&[FieldEpisode],
        demands:&[Vec<FutureInputDemand>],token_penalty:Option<u64>,b:Budget)
        ->Result<Option<(Solution,TaskModel,FutureMetrics)>,&'static str>{
        let q=self.unroll_future_fields(episodes,demands,token_penalty)?;
        bank.observe_consumers_checked(&q.junction,q.learned_blocks,b,|prior,next,s|{
            let m=self.lower_member(&s.coefficients,s.optimum,s.work)?;
            let actual=m.evaluate_future_fields(episodes,demands,token_penalty)?;
            let old=prior.score_member(&s.coefficients)?.ok_or("old hard evidence lost")?;
            if next.score_member(&s.coefficients)?!=Some(s.optimum.loss)||
                old.checked_add(actual.objective)!=Some(s.optimum.loss){
                return Err("future transition replay disagrees with persistent credit");
            }
            Ok((m,actual))
        }).map(|v|v.map(|(s,(m,actual))|(s,m,actual)))
    }
    fn unroll_fields_inner(&self,episodes:&[FieldEpisode],penalty:Option<u64>,demand:bool)->Result<TaskAcquisition,&'static str>{
        self.unroll_fields_future_inner(episodes,penalty,demand,None,false)
    }
    fn unroll_fields_future_inner(&self,episodes:&[FieldEpisode],penalty:Option<u64>,demand:bool,
        future:Option<&[Vec<FutureInputDemand>]>,whole:bool)->Result<TaskAcquisition,&'static str>{
        let w=self.network.width;let n=self.network.experts.len();let o=self.output_codes.width;
        if episodes.is_empty()||episodes.len()>4096{return Err("task acquisition scope");}
        let mut j=self.credit_shape()?;
        let route_start=2*w*n;let readout_start=route_start+n;
        let learned_blocks=j.blocks.len();
        let mul=fixed(&mut j,2,vec![vec![0,1]],&[1]);
        // r*t+(1-r^2)*h, exact inactive preservation and oriented update.
        let blend=fixed(&mut j,3,vec![vec![0,1],vec![2],vec![0,0,2]],&[1,1,-1]);
        // a OR (r != 0) on Boolean a; no privileged numerical score.
        let any=fixed(&mut j,2,vec![vec![0],vec![1,1],vec![0,1,1]],&[1,1,-1]);
        let support=fixed(&mut j,1,vec![vec![0,0]],&[1]);
        // Over F3, 1-(a-b)^2 is equality. Conjoin before attaching ONE
        // penalty to the complete word. The fixed gates carry no free weights.
        let equal = whole.then(|| fixed(&mut j,2,
            vec![vec![],vec![0,0],vec![0,1],vec![1,1]], &[1,-1,-1,-1]));
        for (ep_index,ep) in episodes.iter().enumerate(){
            let demands=match future{Some(f)=>f.get(ep_index).ok_or("future episode inventory")?.as_slice(),None=>&[]};
            validate_future(ep,demands,w,n)?;
            if ep.initial.len()!=n||ep.initial.iter().any(|f|f.width()!=w)||
                ep.steps.is_empty()||ep.steps.len()>4096{return Err("task episode scope");}
            let mut h=ep.initial.iter().map(|f|f.trits().into_iter().map(Atom::Const).collect::<Vec<_>>()).collect::<Vec<_>>();
            for (step_index,(input,target)) in ep.steps.iter().enumerate(){
                if input.width()!=w{return Err("task explicit frame width");}
                let x=input.trits().into_iter().map(Atom::Const).collect::<Vec<_>>();
                let features=sym_features(&self.route_features,&x,&h,None,&[],&mut j,support)?;
                let r=apply_basis(&mut j,route_start,&self.router,&features,n)?;
                let mut active=Atom::Const(0);
                for &s in &r{active=application(&mut j,any,vec![active,s])?;}
                label(&mut j,active,1)?;
                let mut next=Vec::new();let mut outputs=Vec::new();
                for (e,ex) in self.network.experts.iter().enumerate(){
                    let s=r[e];
                    let cx=x.iter().map(|&a|application(&mut j,mul,vec![s,a])).collect::<Result<Vec<_>,_>>()?;
                    let ch=h[e].iter().map(|&a|application(&mut j,mul,vec![s,a])).collect::<Result<Vec<_>,_>>()?;
                    let y=apply_basis(&mut j,2*e*w,&ex.f,&[cx.clone(),ch.clone()],w)?;
                    let t=apply_basis(&mut j,(2*e+1)*w,&ex.t,&[ch,cx,y.clone()],w)?;
                    let oy=y.iter().map(|&a|application(&mut j,mul,vec![s,a])).collect::<Result<Vec<_>,_>>()?;
                    let nh=t.iter().zip(&h[e]).map(|(&a,&old)|application(&mut j,blend,vec![s,a,old])).collect::<Result<Vec<_>,_>>()?;
                    outputs.push(oy);next.push(nh);
                }
                let feats=sym_features(&self.readout_features,&x,&next,Some(&outputs),&r,&mut j,support)?;
                let out=apply_basis(&mut j,readout_start,&self.readout,&feats,o)?;
                let target=self.output_codes.encode(*target)?.trits();
                if let Some(eq) = equal {
                    let mut hit = Atom::Const(1);
                    for (a,y) in out.into_iter().zip(target) {
                        let digit = application(&mut j,eq,vec![a,Atom::Const(y)])?;
                        hit = application(&mut j,mul,vec![hit,digit])?;
                    }
                    label(&mut j,hit,1)?;
                    j.labels.last_mut().unwrap().penalty=penalty;
                } else {
                for (a,y) in out.into_iter().zip(target){
                    label(&mut j,a,y)?;j.labels.last_mut().unwrap().penalty=penalty;
                }
                }
                // Add the future consumer to the same causal producer graph.
                // Backward cone acquisition below now includes its original
                // transition, route and earlier history requirements.
                for d in demands.iter().filter(|d|d.after_step==step_index){
                    if j.labels.len()>=4096{return Err("task future label budget");}
                    let terms=d.history_terms.iter().map(|&(c,e,i)|(c,next[e][i])).collect();
                    let target=coordinate(&ep.steps[d.target_step].0,d.input_site)?;
                    j.labels.push(Label{terms,target,penalty:d.penalty});
                }
                h=next;
            }
        }
        if demand{j=retain_consumer_cone(j,learned_blocks)?;}
        j.validate()?;Ok(TaskAcquisition{junction:j,learned_blocks})
    }
    /// Lower the original optimal member into the actual task forward path.
    /// A caller must retain the Junction for future consumer/credit checks;
    /// a chosen member alone does not certify unseen-domain behaviour.
    pub fn lower_tokens(&self,a:&TaskAcquisition,s:&Solution)->Result<TaskModel,&'static str>{
        let w=self.network.width;let n=self.network.experts.len();let o=self.output_codes.width;
        let ports=2*w*n;
        if a.learned_blocks!=ports+n+o||s.coefficients.len()!=a.junction.blocks.len()||
            s.coefficients.len()<a.learned_blocks{return Err("task acquisition solution shape");}
        self.lower_member(&s.coefficients[..a.learned_blocks],s.optimum,s.work)
    }
    /// Lower a persistent coefficient member without rebuilding any
    /// historical traces or assigning values to unresolved structural IDs.
    pub fn lower_member(&self,coefficients:&[Vec<i8>],optimum:crate::x369_junction_learning::Score,
        work:crate::x369_junction_learning::Work)->Result<TaskModel,&'static str>{
        let w=self.network.width;let n=self.network.experts.len();let o=self.output_codes.width;
        let ports=2*w*n;
        if coefficients.len()!=ports+n+o||coefficients.iter().flatten().any(|&t|!(-1..=1).contains(&t)){
            return Err("task persistent coefficient shape");
        }
        let subset=Solution{optimum,trace:Vec::new(),coefficients:coefficients[..ports].to_vec(),work};
        Ok(TaskModel{ports:self.network.lower(&subset)?,
            router:Network::program(n,&self.router,self.route_features.len(),&coefficients[ports..ports+n])?,
            readout:Network::program(o,&self.readout,self.readout_features.len(),&coefficients[ports+n..ports+n+o])?,
            route_features:self.route_features.clone(),readout_features:self.readout_features.clone(),
            input_codes:self.input_codes.clone(),output_codes:self.output_codes.clone()})
    }
    /// Retain both the original task family and its proposed canonical
    /// sharing. Explicit structural anchors are never merge candidates.
    /// Returning a candidate does not promote unseen-domain equivalence.
    pub fn discover_shared_tokens(&self,episodes:&[TokenEpisode],per_trial:Budget,
        attach_work:usize,max_trials:usize)->Result<Option<(TaskAcquisition,
        crate::x369_constituent::Discovery,TaskModel)>,&'static str>{
        let a=self.unroll_tokens(episodes)?;
        let Some(d)=crate::x369_constituent::discover_learned_prefix(
            &a.junction,a.learned_blocks,per_trial,attach_work,max_trials)? else{return Ok(None);};
        let expanded=d.fabric.expand(&d.solution)?;
        let m=self.lower_tokens(&a,&expanded)?;
        for ep in episodes{
            let mut h=ep.initial.clone();
            for &(input,target) in &ep.tokens{
                let step=m.step(input,&h)?;
                if step.token!=target{return Err("canonical task lowering mismatch");}
                h=step.next_history;
            }
        }
        Ok(Some((a,d,m)))
    }
    pub fn fit_tokens(&self,episodes:&[TokenEpisode],b:Budget)->Result<Option<(TaskAcquisition,Solution,TaskModel)>,&'static str>{
        let a=self.unroll_tokens(episodes)?;
        let Some(s)=a.junction.solve(b)? else{return Ok(None);};
        let model=self.lower_tokens(&a,&s)?;
        // Independently execute actual TaskModel semantics on the input
        // addresses, with no predeclared decisions or local labels.
        for ep in episodes{
            let mut h=ep.initial.clone();
            for &(input,target) in &ep.tokens{
                let step=model.step(input,&h)?;
                if step.token!=target{return Err("joint task lowering mismatch");}
                h=step.next_history;
            }
        }
        Ok(Some((a,s,model)))
    }
}

/// First bounded corpus architecture. All lexical IDs are external
/// addresses encoded injectively in a declared ternary radix chart.
/// This is a control for the actual task path, not a claim that radix
/// proximity captures meaning. No pretrained float parameters.
pub fn corpus_architecture(vocab:u32)->Result<TaskArchitecture,&'static str>{
    use crate::x369::Variable;
    use crate::x369_junction_learning::Expert;
    if !(2..=65536).contains(&vocab){return Err("corpus vocabulary size");}
    let mut width=1usize;let mut capacity=3u32;
    while capacity<vocab{width+=1;capacity*=3;}
    let mut entries=Vec::new();
    for id in 0..vocab{
        let mut k=id;
        let trits=(0..width).map(|_|{let t=(k%3) as i8-1;k/=3;t}).collect::<Vec<_>>();
        entries.push((id,Field::from_trits(&trits)?));
    }
    let codes=TokenCodebook::new(entries)?;
    let f=Basis{variables:vec![Variable::Input(0)],terms:vec![vec![],vec![0]]};
    let t=Basis{variables:vec![Variable::Input(0),Variable::Input(2)],terms:vec![vec![0],vec![1]]};
    let router=Basis{variables:vec![],terms:vec![vec![]]};
    let readout=Basis{variables:vec![Variable::Input(0)],terms:vec![vec![],vec![0]]};
    Ok(TaskArchitecture{network:Network{width,experts:vec![Expert{f,t}]},
        router,route_features:vec![vec![Binding::Constant(1)]],
        readout,readout_features:vec![(0..width).map(|site|Binding::History{expert:0,site}).collect()],
        input_codes:codes.clone(),output_codes:codes})
}
/// Source-independent support carrier. The projected sign alone is
/// insufficient: both, neither and missing must remain distinguishable.
/// The fourth flag is source authentication, not truth or learned weight.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct SupportAxis{
    pub present:bool,pub positive:bool,pub negative:bool,pub authenticated:bool,
}
impl SupportAxis{
    pub fn trits(self)->Result<[i8;5],&'static str>{
        if !self.present&&(self.positive||self.negative||self.authenticated){
            return Err("missing support cannot have evidence or authentication");
        }
        Ok([self.positive as i8-self.negative as i8,self.present as i8,
            self.positive as i8,self.negative as i8,self.authenticated as i8])
    }
    pub fn from_trits(v:[i8;5])->Result<Self,&'static str>{
        if v[1..].iter().any(|&t|t!=0&&t!=1){return Err("support flag carrier");}
        let s=Self{present:v[1]==1,positive:v[2]==1,negative:v[3]==1,authenticated:v[4]==1};
        if s.trits()?!=v{return Err("support projection/residual mismatch");}
        Ok(s)
    }
}
pub const SUPPORT_AXES:usize=13;
pub const SUPPORT_TRITS:usize=5*SUPPORT_AXES;
/// An explicit chart (a bounded candidate, not recovered semantic
/// wiring). Addresses identify original lexical and support coordinates.
/// Each computational site has a declared pair of operand indices.
/// Output readout touches declared history sites, not lexical digits alone.
#[derive(Clone,Debug)]
pub struct ParallelChart{
    pub lexical_width:usize,pub width:usize,
    pub lexical_map:Vec<usize>,pub support_map:Vec<usize>,
    pub readout_sites:Vec<usize>,
}
impl ParallelChart{
    pub fn new(vocab:u32,width:usize)->Result<Self,&'static str>{
        if !(2..=65536).contains(&vocab){return Err("parallel vocabulary");}
        let mut d=1usize;let mut n=3u32;while n<vocab{d+=1;n*=3;}
        if width<d+SUPPORT_TRITS||width>2048{return Err("parallel chart width");}
        // Deterministic, declared initial candidate. Every support
        // coordinate is addressable by a local synthesis. Not all sites
        // are consumed by this initial readout; discovery may refine it.
        Ok(Self{lexical_width:d,width,lexical_map:(0..width).map(|i|i%d).collect(),
            support_map:(0..width).map(|i|d+5*(i%SUPPORT_AXES)+(i/SUPPORT_AXES)%5).collect(),
            readout_sites:(0..d).collect()})
    }
    fn check(&self)->Result<(),&'static str>{
        if self.lexical_width==0||self.lexical_width>11||self.width>2048||
            self.width<self.lexical_width+SUPPORT_TRITS||
            self.lexical_map.len()!=self.width||self.support_map.len()!=self.width||
            self.readout_sites.len()!=self.lexical_width||
            self.lexical_map.iter().any(|&i|i>=self.lexical_width)||
            self.support_map.iter().any(|&i|i<self.lexical_width||i>=self.lexical_width+SUPPORT_TRITS)||
            self.readout_sites.iter().any(|&i|i>=self.width){
            return Err("parallel chart address");
        }
        Ok(())
    }
    pub fn frame(&self,a:&TaskArchitecture,token:u32,axes:&[SupportAxis;SUPPORT_AXES])
        ->Result<Field,&'static str>{
        self.check()?;
        if a.network.width!=self.width||a.output_codes.width!=self.lexical_width{
            return Err("parallel architecture/frame identity");
        }
        let mut x=a.input_codes.encode(token)?.trits();
        if x.len()!=self.width{return Err("parallel input width");}
        for (i,axis) in axes.iter().enumerate(){
            let offset=self.lexical_width+5*i;
            x[offset..offset+5].copy_from_slice(&axis.trits()?);
        }
        Field::from_trits(&x)
    }
    pub fn architecture(&self,vocab:u32)->Result<TaskArchitecture,&'static str>{
        use crate::x369::Variable;
        use crate::x369_junction_learning::Expert;
        self.check()?;
        let mut a=corpus_architecture(vocab)?;
        if a.output_codes.width!=self.lexical_width{return Err("parallel lexical width");}
        let entries=(0..vocab).map(|id|{
            let mut x=a.input_codes.encode(id)?.trits();x.resize(self.width,0);
            Ok((id,Field::from_trits(&x)?))
        }).collect::<Result<Vec<_>,&'static str>>()?;
        a.input_codes=TokenCodebook::new(entries)?;
        // Cross-term support is not a pretrained coefficient.
        // All four local coefficients are acquired by the same Junction.
        let f=Basis{variables:vec![
            Variable::Gather{input:0,map:self.lexical_map.clone()},
            Variable::Gather{input:0,map:self.support_map.clone()}],
            terms:vec![vec![],vec![0],vec![1],vec![0,1]]};
        let t=Basis{variables:vec![Variable::Input(0),Variable::Input(2)],
            terms:vec![vec![0],vec![1]]};
        a.network=Network{width:self.width,experts:vec![Expert{f,t}]};
        a.readout_features=vec![self.readout_sites.iter().map(|&site|Binding::History{expert:0,site}).collect()];
        a.credit_shape()?;Ok(a)
    }
    /// Version 2: use a sparse transported history operand in the same
    /// two-coefficient T basis. This is a declared comparison chart,
    /// not autonomous discovery. Each step reaches another lexical-width
    /// band of support sites, without a dense all-site recurrence.
    pub fn transported_architecture(&self,vocab:u32)->Result<TaskArchitecture,&'static str>{
        let mut a=self.architecture(vocab)?;
        let map=(0..self.width).map(|i|(i+self.lexical_width)%self.width).collect();
        a.network.experts[0].t.variables[0]=crate::x369::Variable::Gather{input:0,map};
        a.credit_shape()?;Ok(a)
    }
}

impl TaskArchitecture{
    pub fn reset_history(&self)->Result<Vec<Field>,&'static str>{
        (0..self.network.experts.len()).map(|_|Field::constant(self.network.width,0)).collect()
    }
    pub fn corpus_episode(&self,ids:&[u32])->Result<TokenEpisode,&'static str>{
        if ids.len()<2||ids.len()>4097{return Err("corpus window length");}
        for &id in ids{self.input_codes.encode(id)?;self.output_codes.encode(id)?;}
        Ok(TokenEpisode{initial:self.reset_history()?,tokens:ids.windows(2).map(|x|(x[0],x[1])).collect()})
    }
}
/// Replay a witnessed member on actual teacher-forced observations.
/// Invalid readout codes are explicitly counted as wrong, not repaired.
/// The loss is the trit-coordinate objective used by acquisition.
#[derive(Clone,Copy,Debug,Default,PartialEq,Eq)]
pub struct TokenMetrics{
    pub tokens:u64,pub exact:u64,pub invalid:u64,pub trit_loss:u64,
}
impl TaskModel{
    pub fn evaluate_tokens(&self,episodes:&[TokenEpisode])->Result<TokenMetrics,&'static str>{
        let mut m=TokenMetrics::default();
        for ep in episodes{
            let mut h=ep.initial.clone();
            for &(input,target) in &ep.tokens{
                let p=self.predict(input,&h)?;
                let y=self.output_codes.encode(target)?;
                m.tokens+=1;m.exact+=if p.token==Some(target){1}else{0};
                m.invalid+=if p.token.is_none(){1}else{0};
                m.trit_loss+=p.readout.trits().iter().zip(y.trits()).filter(|(a,b)|**a!=*b).count() as u64;
                h=p.next_history;
            }
        }
        Ok(m)
    }
    pub fn evaluate_fields(&self,episodes:&[FieldEpisode])->Result<TokenMetrics,&'static str>{
        let mut m=TokenMetrics::default();
        for ep in episodes{
            let mut h=ep.initial.clone();
            for (input,target) in &ep.steps{
                let p=self.predict_field(input,&h)?;
                let y=self.output_codes.encode(*target)?;
                m.tokens+=1;m.exact+=(p.token==Some(*target)) as u64;
                m.invalid+=p.token.is_none() as u64;
                m.trit_loss+=p.readout.trits().iter().zip(y.trits()).filter(|(a,b)|**a!=*b).count() as u64;
                h=p.next_history;
            }
        }
        Ok(m)
    }
    /// Independent actual forward replay, not the symbolic unroll. Later
    /// observations are consulted only after the causal prediction exists.
    pub fn evaluate_future_fields(&self,episodes:&[FieldEpisode],demands:&[Vec<FutureInputDemand>],
        token_penalty:Option<u64>)->Result<FutureMetrics,&'static str>{
        if episodes.len()!=demands.len()||episodes.is_empty()||token_penalty==Some(0){
            return Err("future replay inventory");
        }
        let mut m=FutureMetrics::default();
        for (ep,ds) in episodes.iter().zip(demands){
            validate_future(ep,ds,self.input_codes.width,self.ports.len())?;
            if ep.steps.is_empty(){return Err("empty future replay");}
            let mut h=ep.initial.clone();
            for (t,(input,target)) in ep.steps.iter().enumerate(){
                let p=self.predict_field(input,&h)?;
                let y=self.output_codes.encode(*target)?;
                let misses=p.readout.trits().iter().zip(y.trits()).filter(|(a,b)|**a!=*b).count() as u64;
                m.token.tokens+=1;m.token.exact+=(p.token==Some(*target)) as u64;
                m.token.invalid+=p.token.is_none() as u64;m.token.trit_loss+=misses;
                if misses!=0&&token_penalty.is_none(){return Err("hard token replay mismatch");}
                for d in ds.iter().filter(|d|d.after_step==t){
                    let mut value=0i8;
                    for &(c,e,i) in &d.history_terms{
                        value=(value+c*coordinate(&p.next_history[e],i)?+1).rem_euclid(3)-1;
                    }
                    let target=coordinate(&ep.steps[d.target_step].0,d.input_site)?;
                    m.future_targets+=1;
                    if value!=target{
                        m.future_misses+=1;
                        let weight=d.penalty.ok_or("hard future replay mismatch")?;
                        m.future_loss=m.future_loss.checked_add(weight).ok_or("future loss overflow")?;
                    }
                }
                h=p.next_history;
            }
        }
        m.objective=m.token.trit_loss.checked_mul(token_penalty.unwrap_or(0))
            .and_then(|v|v.checked_add(m.future_loss)).ok_or("future objective overflow")?;
        Ok(m)
    }
    pub fn generate(&self,prompt:&[u32],steps:usize,initial:&[Field])->Result<Vec<u32>,&'static str>{
        if prompt.is_empty()||steps>4096{return Err("generation scope");}
        let mut h=initial.to_vec();
        // Only the prompt is supplied. Thereafter, feed the model's own
        // decoded output into its next step. Never use an evaluation label.
        for &token in &prompt[..prompt.len()-1]{h=self.predict(token,&h)?.next_history;}
        let mut token=*prompt.last().unwrap();let mut generated=Vec::new();
        for _ in 0..steps{
            let p=self.step(token,&h)?;token=p.token;h=p.next_history;generated.push(token);
        }
        Ok(generated)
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
    #[test]
    fn joint_endpoint_credit_acquires_route_ports_and_readout_without_latent_labels(){
        use crate::x369_junction_learning::{Basis,Expert,Budget,Network};
        let basis=|input|Basis{variables:vec![Variable::Input(input)],terms:vec![vec![0]]};
        let cb=||TokenCodebook::new(vec![(10,f(&[-1])),(11,f(&[1]))]).unwrap();
        let a=TaskArchitecture{network:Network{width:1,experts:vec![
            Expert{f:basis(0),t:basis(2)},Expert{f:basis(0),t:basis(2)}]},
            router:basis(0),route_features:vec![vec![Binding::Input(0),Binding::Input(0)]],
            readout:basis(0),readout_features:vec![vec![Binding::History{expert:0,site:0}]],
            input_codes:cb(),output_codes:cb()};
        let initial=vec![f(&[0]),f(&[1])];
        let train=[TokenEpisode{initial:initial.clone(),tokens:vec![(10,10)]},
                   TokenEpisode{initial:initial.clone(),tokens:vec![(11,11)]}];
        let (_,s,m)=a.fit_tokens(&train,Budget{cells:1000000,work:100000000,scope:16}).unwrap().unwrap();
        assert_eq!(s.optimum.loss,0);
        assert_eq!(s.optimum.count,Some(216));
        for (x,y) in [(10,10),(11,11)]{
            let out=m.step(x,&initial).unwrap();assert_eq!(out.token,y);
            // Nonzero endpoint from zero h0 forces expert 0 to participate.
            assert!(out.decision.ids.contains(&0));
            if !out.decision.ids.contains(&1){assert_eq!(out.next_history[1],initial[1]);}
        }
    }

    #[test]
    fn persistent_corpus_credit_matches_batch_loss_and_generation(){
        use crate::x369_junction_learning::{Budget,CreditBank};
        let a=corpus_architecture(3).unwrap();let b=Budget{cells:2000000,work:100000000,scope:16};
        let episodes=[a.corpus_episode(&[0,1]).unwrap(),a.corpus_episode(&[0,2]).unwrap(),
            a.corpus_episode(&[1,2]).unwrap()];
        let one=a.unroll_tokens_with_penalty(&episodes[..1],Some(1)).unwrap();
        let mut bank=CreditBank::new(&one.junction,one.learned_blocks).unwrap();
        for ep in &episodes{
            let q=a.unroll_tokens_with_penalty(std::slice::from_ref(ep),Some(1)).unwrap();
            bank.observe(&q.junction,q.learned_blocks,b).unwrap().unwrap();
            bank=CreditBank::restore(&bank.snapshot(),2000000,16).unwrap();
        }
        let s=bank.optimum(b).unwrap().unwrap();
        let full=a.unroll_tokens_with_penalty(&episodes,Some(1)).unwrap();
        assert_eq!(s.optimum,full.junction.solve(b).unwrap().unwrap().optimum);
        let m=a.lower_member(&s.coefficients,s.optimum,s.work).unwrap();
        assert_eq!(m.evaluate_tokens(&episodes).unwrap().trit_loss,s.optimum.loss);
        let generated=m.generate(&[0],4,&a.reset_history().unwrap()).unwrap();
        assert_eq!(generated.len(),4);assert!(generated.iter().all(|&x|x<3));
    }

    #[test]
    fn actual_2048_token_address_width_has_local_credit_separators(){
        use crate::x369_junction_learning::{Budget,CreditBank};
        let a=corpus_architecture(2048).unwrap();
        assert_eq!(a.network.width,7);
        let ep=a.corpus_episode(&[41,1937,104]).unwrap();
        let q=a.unroll_tokens_with_penalty(std::slice::from_ref(&ep),Some(1)).unwrap();
        let mut bank=CreditBank::new(&q.junction,q.learned_blocks).unwrap();
        let s=bank.observe(&q.junction,q.learned_blocks,Budget{
            cells:4000000,work:200000000,scope:12}).unwrap().unwrap();
        assert!(s.work.peak_scope<=12);
        let m=a.lower_member(&s.coefficients,s.optimum,s.work).unwrap();
        assert_eq!(m.evaluate_tokens(&[ep]).unwrap().trit_loss,s.optimum.loss);
    }

    #[test]
    fn indexed_codebook_roundtrips_original_2048_addresses(){
        let a=corpus_architecture(2048).unwrap();
        for id in 0..2048{
            let x=a.input_codes.encode(id).unwrap();
            assert_eq!(a.output_codes.decode(&x).unwrap(),id);
        }
        assert!(a.input_codes.encode(2048).is_err());
        assert!(a.output_codes.decode(&Field::from_trits(&[1;7]).unwrap()).is_err());
    }

    #[test]
    fn parallel_frame_keeps_missing_neutral_conflicting_and_authentication_distinct(){
        let states=[
            SupportAxis{present:false,positive:false,negative:false,authenticated:false},
            SupportAxis{present:true,positive:false,negative:false,authenticated:true},
            SupportAxis{present:true,positive:true,negative:false,authenticated:true},
            SupportAxis{present:true,positive:false,negative:true,authenticated:true},
            SupportAxis{present:true,positive:true,negative:true,authenticated:true}];
        let chart=ParallelChart::new(2048,384).unwrap();
        let a=chart.architecture(2048).unwrap();
        assert_eq!(a.network.width,384);
        assert_eq!(a.output_codes.width,7);
        let mut seen=std::collections::BTreeSet::new();
        for state in states{
            let t=state.trits().unwrap();assert_eq!(SupportAxis::from_trits(t).unwrap(),state);
            assert!(seen.insert(t));
            let x=chart.frame(&a,41,&[state;SUPPORT_AXES]).unwrap().trits();
            assert_eq!(&x[..7],a.output_codes.encode(41).unwrap().trits().as_slice());
            assert_eq!(&x[7..12],&t);
        }
        assert!(SupportAxis::from_trits([0,0,1,1,0]).is_err());
        assert!(SupportAxis::from_trits([1,1,0,0,1]).is_err());
        // Actual forward widths are independent; a shape is not a
        // certificate that multi-step acquisition fits the budget.
        let q=a.credit_shape().unwrap();
        let coeff=q.blocks.iter().map(|b|vec![1;b.basis.len()]).collect::<Vec<_>>();
        let m=a.lower_member(&coeff,crate::x369_junction_learning::Score{loss:0,count:None},
            crate::x369_junction_learning::Work::default()).unwrap();
        let x=chart.frame(&a,41,&[states[2];SUPPORT_AXES]).unwrap();
        assert_eq!(m.predict_field(&x,&a.reset_history().unwrap()).unwrap().readout.width(),7);
    }

    #[test]
    fn actual_joint_field_learning_distinguishes_same_lexical_input(){
        use crate::x369_junction_learning::{Expert,CreditBank};
        let basis=|i|Basis{variables:vec![Variable::Input(i)],terms:vec![vec![0]]};
        let input=TokenCodebook::new(vec![(10,f(&[0,0])),(11,f(&[1,0]))]).unwrap();
        let output=TokenCodebook::new(vec![(10,f(&[-1])),(11,f(&[1]))]).unwrap();
        let a=TaskArchitecture{network:Network{width:2,experts:vec![Expert{f:basis(0),t:basis(2)}]},
            router:Basis{variables:vec![],terms:vec![vec![]]},
            route_features:vec![vec![Binding::Constant(1)]],
            readout:basis(0),readout_features:vec![vec![Binding::History{expert:0,site:1}]],
            input_codes:input,output_codes:output};
        let eps=[FieldEpisode{initial:a.reset_history().unwrap(),steps:vec![(f(&[0,-1]),10)]},
                 FieldEpisode{initial:a.reset_history().unwrap(),steps:vec![(f(&[0,1]),11)]}];
        let b=Budget{cells:1000000,work:100000000,scope:16};
        let first=a.unroll_fields_with_penalty(&eps[..1],None).unwrap();
        let mut bank=CreditBank::new(&first.junction,first.learned_blocks).unwrap();
        bank.observe(&first.junction,first.learned_blocks,b).unwrap().unwrap();
        let second=a.unroll_fields_with_penalty(&eps[1..],None).unwrap();
        let s=bank.observe(&second.junction,second.learned_blocks,b).unwrap().unwrap();
        let m=a.lower_member(&s.coefficients,s.optimum,s.work).unwrap();
        assert_eq!(m.evaluate_fields(&eps).unwrap().exact,2);
        assert_eq!(m.predict_field(&f(&[0,-1]),&a.reset_history().unwrap()).unwrap().token,Some(10));
        assert_eq!(m.predict_field(&f(&[0,1]),&a.reset_history().unwrap()).unwrap().token,Some(11));
    }

    #[test]
    fn consumer_cone_keeps_original_coefficient_multiplicity(){
        let a=corpus_architecture(3).unwrap();
        let ep=FieldEpisode{initial:a.reset_history().unwrap(),steps:vec![
            (a.input_codes.encode(0).unwrap(),1),(a.input_codes.encode(1).unwrap(),2)]};
        let full=a.unroll_fields_inner(std::slice::from_ref(&ep),Some(1),false).unwrap();
        let small=a.unroll_fields_with_penalty(&[ep],Some(1)).unwrap();
        assert!(small.junction.variables<full.junction.variables);
        assert_eq!(small.learned_blocks,full.learned_blocks);
        let b=Budget{cells:2000000,work:100000000,scope:16};
        assert_eq!(small.junction.solve(b).unwrap().unwrap().optimum,
                   full.junction.solve(b).unwrap().unwrap().optimum);
    }

    #[test]
    fn wide_parallel_panel_acquires_only_demanded_credit(){
        use crate::x369_junction_learning::CreditBank;
        let chart=ParallelChart::new(2048,384).unwrap();
        let a=chart.architecture(2048).unwrap();
        let mut axes=[SupportAxis{present:true,positive:true,negative:false,
            authenticated:true};SUPPORT_AXES];
        let first=chart.frame(&a,41,&axes).unwrap();
        axes[0].negative=true;
        let second=chart.frame(&a,322,&axes).unwrap();
        let ep=FieldEpisode{initial:a.reset_history().unwrap(),steps:vec![(first.clone(),322),(second,41)]};
        let q=a.unroll_fields_with_penalty(&[ep],Some(1)).unwrap();
        assert_eq!(q.junction.variables,102);
        let one=FieldEpisode{initial:a.reset_history().unwrap(),steps:vec![(first,322)]};
        let q=a.unroll_fields_with_penalty(std::slice::from_ref(&one),Some(1)).unwrap();
        assert_eq!(q.junction.variables,51);
        let mut bank=CreditBank::new(&q.junction,q.learned_blocks).unwrap();
        let s=bank.observe(&q.junction,q.learned_blocks,Budget{
            cells:4000000,work:200000000,scope:16}).unwrap().unwrap();
        let model=a.lower_member(&s.coefficients,s.optimum,s.work).unwrap();
        assert_eq!(s.optimum.loss,0);
        assert_eq!(model.evaluate_fields(&[one]).unwrap().exact,1);
    }

    #[test]
    fn transported_history_has_longer_actual_native_orbit_than_diagonal_control(){
        let chart=ParallelChart::new(3,66).unwrap();
        let a=chart.transported_architecture(3).unwrap();
        let q=a.credit_shape().unwrap();
        let mut coeff=q.blocks.iter().map(|b|vec![0;b.basis.len()]).collect::<Vec<_>>();
        for b in &mut coeff[66..132]{b[0]=1;}
        coeff[132][0]=1; // nonzero route
        coeff[133][1]=1; // readout = h[0]
        let m=a.lower_member(&coeff,crate::x369_junction_learning::Score{loss:0,count:None},
            crate::x369_junction_learning::Work::default()).unwrap();
        let mut initial=vec![0;66];initial[0]=1;
        let initial=f(&initial);let mut history=vec![initial.clone()];
        let mut token=2;let mut outputs=Vec::new();
        for _ in 0..66{
            let p=m.step(token,&history).unwrap();token=p.token;history=p.next_history;
            outputs.push(token);
        }
        assert_eq!(history[0],initial);
        assert_eq!(outputs.iter().filter(|&&t|t==2).count(),1);
        assert_eq!(outputs[65],2);
        assert!(outputs[..65].iter().all(|&t|t==1));
        let axes=[SupportAxis{present:false,positive:false,negative:false,authenticated:false};SUPPORT_AXES];
        let ep=FieldEpisode{initial:a.reset_history().unwrap(),steps:vec![
            (chart.frame(&a,0,&axes).unwrap(),0),(chart.frame(&a,0,&axes).unwrap(),0)]};
        let expanded=a.unroll_fields_with_penalty(&[ep],Some(1)).unwrap();
        // The second output demands the first-step neighboring history.
        // More sites become observable without allocating a dense matrix.
        assert!(expanded.junction.blocks[1].equations.len()>0);
        assert!(expanded.junction.variables>18);
    }

    #[test]
    fn future_credit_uses_actual_nonlinear_route_and_retains_nonoptimal_members(){
        use crate::x369_junction_learning::Expert;
        let basis=|i|Basis{variables:vec![Variable::Input(i)],terms:vec![vec![0]]};
        let constant=||Basis{variables:vec![],terms:vec![vec![]]};
        let codes=TokenCodebook::new(vec![(0,f(&[0])),(1,f(&[1])),(2,f(&[-1]))]).unwrap();
        let a=TaskArchitecture{network:Network{width:1,experts:vec![Expert{f:basis(0),t:basis(2)}]},
            router:constant(),route_features:vec![vec![Binding::Constant(1)]],
            readout:constant(),readout_features:vec![vec![Binding::Constant(0)]],
            input_codes:codes.clone(),output_codes:codes};
        let episode=|x|FieldEpisode{initial:vec![f(&[0])],steps:vec![(f(&[1]),0),(f(&[x]),0)]};
        let demand=|weight|vec![FutureInputDemand{after_step:0,target_step:1,input_site:0,
            history_terms:vec![(1,0,0)],penalty:weight}];
        let eps=[episode(1),episode(-1)];
        let ds=[demand(Some(2)),demand(Some(5))];
        let b=Budget{cells:2000000,work:100000000,scope:16};
        let shape=a.credit_shape().unwrap();
        let mut bank=CreditBank::new(&shape,shape.blocks.len()).unwrap();
        let (first,_,m)=a.observe_future_fields(&mut bank,&eps[..1],&ds[..1],None,b).unwrap().unwrap();
        assert_eq!((first.optimum.loss,m.future_misses),(0,0));
        bank=CreditBank::restore(&bank.snapshot(),2000000,16).unwrap();
        let old=bank.snapshot();
        let (s,model,m)=a.observe_future_fields(&mut bank,&eps[1..],&ds[1..],None,b).unwrap().unwrap();
        assert_eq!((s.optimum.loss,m.future_misses,bank.windows()),(2,0,2));
        assert_eq!(model.evaluate_future_fields(&eps,&ds,None).unwrap().objective,2);
        let full=a.unroll_future_fields(&eps,&ds,None).unwrap();
        assert_eq!(s.optimum,full.junction.solve(b).unwrap().unwrap().optimum);
        assert_ne!(old,bank.snapshot());
        let before=bank.snapshot();
        assert!(a.observe_future_fields(&mut bank,&eps[..1],&ds[..1],None,
            Budget{cells:1,work:1,scope:1}).is_err());
        assert_eq!(bank.snapshot(),before);
        let hard=[demand(None),demand(None)];
        let mut empty=CreditBank::new(&shape,shape.blocks.len()).unwrap();
        a.observe_future_fields(&mut empty,&eps[..1],&hard[..1],None,b).unwrap().unwrap();
        let before=empty.snapshot();
        assert!(a.observe_future_fields(&mut empty,&eps[1..],&hard[1..],None,b).unwrap().is_none());
        assert_eq!(empty.snapshot(),before);
        let mut invalid=demand(Some(1));invalid[0].target_step=0;
        assert!(a.unroll_future_fields(&eps[..1],&[invalid],None).is_err());
        // Fixed trained model sees exactly the same causal prefix for both
        // future targets, so it cannot leak the later observation.
        let p=model.predict_field(&eps[0].steps[0].0,&eps[0].initial).unwrap();
        let q=model.predict_field(&eps[1].steps[0].0,&eps[1].initial).unwrap();
        assert_eq!(p.next_history,q.next_history);
    }

}
