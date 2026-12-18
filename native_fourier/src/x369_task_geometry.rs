//! Bounded source attachment for the original TaskArchitecture.
//! Source coordinates follow LeechTransformer/models/punctured_nine_wave_prior.py.
//! Agda owners: Leech369TrialecticWaveLearningArchitectureBidiExact,
//! X369RecursiveHypervoxelPantsSameObjectExact and SelfIndexingHyperfabricTetrationExact.
use super::*;
use crate::x369::{Chart, Gate, Variable};
use crate::x369_resident_plan::DispatchPlan;

type R<T> = Result<T, &'static str>;
pub const SITES: [(i8,i8);8] = [
    (-1,0),(1,0),(0,-1),(0,1),(-1,-1),(1,1),(-1,1),(1,-1)
];
const WIDTH: usize = 16*3*8;

/// A sparse element of S_n with zero outside the finite supplied support.
/// Unit is S_0. A map key must itself be an element of S_(n-1).
/// Omitted entries mean known zero, never missing observations.
#[derive(Clone,Debug,Eq,PartialEq,Ord,PartialOrd)]
pub struct Tower(u16, BTreeMap<Tower,u8>);
impl Tower {
    pub fn zero(level:u16)->Self { Self(level,BTreeMap::new()) }
    pub fn put(&mut self, key:Self, value:u8)->R<()> {
        if key.0.checked_add(1)!=Some(self.0) || value>=9 {return Err("tower domain");}
        if value==0 {self.1.remove(&key);} else {self.1.insert(key,value);}
        Ok(())
    }
    pub fn read(&self,key:&Self)->R<u8>{
        if key.0.checked_add(1)!=Some(self.0){return Err("tower domain");}
        Ok(*self.1.get(key).unwrap_or(&0))
    }
}

/// Each of 16 blocks has eight signed triples in source order.
/// Triples at one site across the three roles are read down the lanes.
/// Keep the independent centre, source completion, face, index and residual.
/// The supplier must certify the meaning of these values.
#[derive(Clone,Debug,PartialEq,Eq)]
pub struct SourceFrame<I,Remainder> {
    pub spatial: Field,
    pub centres: [[i8;3];16],
    pub face: Field,
    pub central: [i8;13],
    pub native: [[i8;3];3],
    pub index: I,
    pub residual: Remainder,
    pub refinement: Tower,
}
impl<I,T> SourceFrame<I,T> {
    pub fn check(&self)->R<()>{
        if self.spatial.width()!=WIDTH || self.face.width()!=WIDTH ||
            self.centres.iter().flatten().chain(self.central.iter()).chain(self.native.iter().flatten())
                .any(|&v|!(-1..=1).contains(&v)){return Err("source packet");}
        Ok(())
    }
    // Pullback by a lane permutation, site antipode and amplitude sign.
    // These are separate actions. The independent source record stays intact.
    pub fn view(&self,perm:[usize;3],antipode:bool,sign:i8)->R<Field>{
        self.check()?;
        let mut p=perm;p.sort();
        if p!=[0,1,2] || !matches!(sign,-1|1){return Err("invalid geometric action");}
        let x=self.spatial.trits();
        Field::from_trits(&(0..WIDTH).map(|i|{
            let site=(i%8)^(antipode as usize);
            sign*x[i/24*24+8*perm[(i/8)%3]+site]
        }).collect::<Vec<_>>())
    }
    /// For each point return self, cyclic, anti-cyclic ordered x/history products.
    pub fn directed(&self,h:&Field)->R<[Field;3]>{
        self.check()?;
        let product=|p|self.view(p,false,1)?.mul(h);
        Ok([product([0,1,2])?,product([1,2,0])?,product([2,0,1])?])
    }
}

/// Build a source-declared task, preserving real codewords and explicit bindings.
/// F receives all three ordered x lanes and local history. T gathers the
/// spatial antipode. Each site has its own original Junction coefficients.
pub fn structured_task(input:TokenCodebook,output:TokenCodebook,
    route:FeatureMap,readout:FeatureMap)->R<TaskArchitecture>{
    use crate::x369_junction_learning::Expert;
    let n=route.first().ok_or("missing route")?.len();
    if input.width!=WIDTH || !(1..=4).contains(&n){return Err("structured task shape");}
    let gather=|shift:usize|Variable::Gather{input:0,map:(0..WIDTH)
        .map(|i|i/24*24+8*((i/8+shift)%3)+i%8).collect()};
    let f=Basis{variables:vec![Variable::Input(0),gather(1),gather(2),Variable::Input(1)],
        terms:vec![vec![0],vec![1],vec![2],vec![0,3],vec![1,3],vec![2,3]]};
    let t=Basis{variables:vec![Variable::Gather{input:0,map:(0..WIDTH).map(|i|i^1).collect()},
        Variable::Input(2),
        Variable::Gather{input:0,map:(0..WIDTH).map(|i|if i>=24{i-24}else{i}).collect()}],
        terms:vec![vec![0],vec![1],vec![2]]};
    let head=|arity:usize|Basis{variables:(0..arity).map(Variable::Input).collect(),
        terms:(0..arity).map(|i|vec![i]).collect()};
    let a=TaskArchitecture{network:Network{width:WIDTH,experts:vec![Expert{f,t};n]},
        router:head(route.len()),route_features:route,readout:head(readout.len()),
        readout_features:readout,input_codes:input,output_codes:output};
    a.credit_shape()?;
    Ok(a)
}

/// Header pins the objective and the caller's authenticated immutable
/// architecture, codebook, projection and source manifest digest. The
/// supervisor separately authenticates the snapshot before restore.
pub struct WordStream<'a> {
    task:&'a TaskArchitecture,
    binding:[u8;32],
    bank:CreditBank,
}
impl<'a> WordStream<'a> {
    pub fn new(task:&'a TaskArchitecture,binding:[u8;32])->R<Self>{
        let j=task.credit_shape()?;
        Ok(Self{task,binding,bank:CreditBank::new(&j,j.blocks.len())?})
    }
    pub fn cursor(&self)->usize{self.bank.windows()}
    fn header(&self)->String{format!("X369WORDS1 {:02x?}\n",self.binding)}
    pub fn snapshot(&self)->String{self.header()+&self.bank.snapshot()}
    pub fn restore(task:&'a TaskArchitecture,binding:[u8;32],expected:usize,raw:&str,b:Budget)->R<Self>{
        let mut s=Self::new(task,binding)?;
        let header=s.header();
        let bank=CreditBank::restore(raw.strip_prefix(header.as_str()).ok_or("word stream binding")?,
            b.cells,b.scope)?;
        if bank.windows()!=expected{return Err("word stream cursor");}
        s.bank=bank;
        Ok(s)
    }
    /// One append per externally admitted, consecutive source episode.
    /// Future labels refer to later input frames, never earlier state inputs.
    pub fn append(&mut self,index:usize,ep:&FieldEpisode,demands:Vec<FutureInputDemand>,b:Budget)
        ->R<Option<(Solution,TaskModel,FutureMetrics)>>{
        if index!=self.cursor(){return Err("noncontiguous word stream");}
        self.task.observe_whole_words(&mut self.bank,std::slice::from_ref(ep),&[demands],b, |_| Ok(()))
    }
    /// Supervised transaction: register the two independent byte strings,
    /// submit ONLY the first, and return both raw little-endian device traces.
    /// The old bank survives a transport error, refusal or any changed bit.
    pub fn append_verified<F>(&mut self,index:usize,ep:&FieldEpisode,
        demands:Vec<FutureInputDemand>,b:Budget,submit:F)
        ->R<Option<(Solution,TaskModel,FutureMetrics)>>
    where F:FnOnce(&[u8],&[u8])->R<(Vec<u8>,Vec<u8>)> {
        if index!=self.cursor(){return Err("noncontiguous word stream");}
        self.task.observe_whole_words(&mut self.bank,std::slice::from_ref(ep),&[demands],b,|m|{
            let packed=PackedTask::compile(m)?;
            let xs=ep.steps.iter().map(|(x,_)|x.clone()).collect::<Vec<_>>();
            let request=packed.encode_dispatch(&ep.initial,&xs)?;
            let reference=packed.reference(m,&ep.initial,&xs)?;
            let (outputs,histories)=submit(&request,&reference)?;
            if outputs!=reference || histories!=reference{return Err("device trajectory differs");}
            Ok(())
        })
    }
    pub fn append_source<I,T>(&mut self,index:usize,frames:&[(SourceFrame<I,T>,u32)],
        mapping:&[Demand],initial:Vec<Field>,demands:Vec<FutureInputDemand>,b:Budget)
        ->R<Option<(Solution,TaskModel,FutureMetrics)>>{
        let steps=frames.iter().map(|(f,t)|Ok((f.project(mapping)?,*t))).collect::<R<Vec<_>>>()?;
        self.append(index,&FieldEpisode{initial,steps},demands,b)
    }
}

impl TaskArchitecture {
    /// Separate objective. Use a fresh bank; never import per-trit credit.
    fn observe_whole_words<F:FnOnce(&TaskModel)->R<()>>(&self,bank:&mut CreditBank,episodes:&[FieldEpisode],
        demands:&[Vec<FutureInputDemand>],b:Budget,check:F)->R<Option<(Solution,TaskModel,FutureMetrics)>>{
        if demands.len()!=episodes.len(){return Err("whole word demand inventory");}
        let q=self.unroll_fields_future_inner(episodes,Some(1),true,Some(demands),true)?;
        bank.observe_consumers_checked(&q.junction,q.learned_blocks,b,|prior,next,s|{
            let m=self.lower_member(&s.coefficients,s.optimum,s.work)?;
            let mut actual=m.evaluate_future_fields(episodes,demands,Some(1))?;
            actual.objective=(actual.token.tokens-actual.token.exact)
                .checked_add(actual.future_loss).ok_or("word loss overflow")?;
            let old=prior.score_member(&s.coefficients)?.ok_or("prior refusal")?;
            if old.checked_add(actual.objective)!=Some(s.optimum.loss) ||
                next.score_member(&s.coefficients)?!=Some(s.optimum.loss){
                return Err("whole word credit replay");
            }
            check(&m)?;
            Ok((m,actual))
        }).map(|x|x.map(|(s,(m,a))|(s,m,a)))
    }
}

// One outer positive port. The actual signed router and all expert state
// transitions run INSIDE the packed program. History layout is
// [expert histories | signed route | readout | sticky refusal].
struct Build { n:usize, gates:Vec<Gate> }
impl Build {
    fn emit(&mut self,g:Gate)->usize {
        let i=self.gates.len();self.gates.push(g);i
    }
    fn literal(&mut self,mut x:Vec<i8>)->R<usize>{
        if x.len()>self.n{return Err("literal too wide");}
        x.resize(self.n,0);
        Ok(self.emit(Gate::Literal(Field::from_trits(&x)?)))
    }
    fn gather(&mut self,source:usize,mut map:Vec<usize>)->R<usize>{
        if map.len()>self.n || map.iter().any(|&i|i>=self.n){return Err("gather extent");}
        map.resize(self.n,0);
        Ok(self.emit(Gate::Gather{source,map}))
    }
    // Assemble a field from arbitrary source registers without averaging.
    fn assemble(&mut self,items:&[(usize,usize)])->R<usize>{
        let mut parts=BTreeMap::new();
        for (i,&(src,site)) in items.iter().enumerate(){
            let (map,mask)=parts.entry(src).or_insert_with(||(vec![0;items.len()],vec![0;items.len()]));
            map[i]=site;mask[i]=1;
        }
        let mut acc=self.emit(Gate::Constant(0));
        for (src,(map,mask)) in parts{
            let v=self.gather(src,map)?;
            let m=self.literal(mask)?;
            let term=self.emit(Gate::Mul(v,m));
            acc=self.emit(Gate::Add(acc,term));
        }
        Ok(acc)
    }
    fn inline(&mut self,p:&Program,args:&[usize])->R<usize>{
        use Gate::*;
        if p.arity!=args.len() || p.width==0 || p.width>self.n || p.gates.len()>4096 {
            return Err("inlined program extent");
        }
        let shifted=p.chart==Chart::OriginalTriTruth;
        let mut r:Vec<usize>=Vec::new();
        for g in &p.gates {
            let get=|i:&usize|r.get(*i).copied().ok_or("noncausal instruction");
            let v=match g {
                Input(i)=>{
                    let v=*args.get(*i).ok_or("program argument")?;
                    if shifted {let one=self.emit(Constant(1));self.emit(Add(v,one))} else {v}
                }
                Literal(f) if f.width()==p.width=>self.literal(f.trits())?,
                Constant(t) if (-1..=1).contains(t)=>self.emit(Constant(*t)),
                Add(a,b)=>self.emit(Add(get(a)?,get(b)?)),
                Mul(a,b)=>self.emit(Mul(get(a)?,get(b)?)),
                Neg(a)=>self.emit(Neg(get(a)?)),
                Choose{selector,negative,zero,positive}=>self.emit(Choose{selector:get(selector)?,
                    negative:get(negative)?,zero:get(zero)?,positive:get(positive)?}),
                Gather{source,map} if map.len()==p.width && map.iter().all(|&i|i<p.width)=>
                    self.gather(get(source)?,map.clone())?,
                _=>return Err("invalid source instruction"),
            };
            r.push(v);
        }
        let v=*r.get(p.output).ok_or("program result")?;
        if shifted {let minus=self.emit(Constant(-1));Ok(self.emit(Add(v,minus)))} else {Ok(v)}
    }
    fn bindings(&mut self,m:&FeatureMap,width:usize,w:usize,x:usize,h:&[usize],
                selected:&[usize],required:&mut Vec<usize>)->R<Vec<usize>>{
        let mut args=Vec::new();
        for row in m{
            if row.len()!=width{return Err("feature row width");}
            let mut items=Vec::new();
            for binding in row{
                items.push(match *binding{
                    Binding::Constant(t) if (-1..=1).contains(&t)=>(self.emit(Gate::Constant(t)),0),
                    Binding::Input(i) if i<w=>(x,i),
                    Binding::History{expert,site} if site<w=>(*h.get(expert).ok_or("history owner")?,site),
                    Binding::SelectedOutput{expert,site} if site<w=>{
                        required.push(expert);
                        (*selected.get(expert).ok_or("output owner")?,site)
                    }
                    _=>return Err("source binding"),
                });
            }
            args.push(self.assemble(&items)?);
        }
        Ok(args)
    }
}

pub struct PackedTask {
    port:Port, width:usize, experts:usize, extent:usize, outputs:usize
}
impl PackedTask {
    pub fn compile(m:&TaskModel)->R<Self>{
        let w=m.input_codes.width;
        let e=m.ports.len();
        let o=m.output_codes.width;
        if e==0 || e>16 || w==0 || w>2048 || o>2048 || m.router.width!=e || m.readout.width!=o {
            return Err("task device shape");
        }
        let n=e*w+e+o+1;
        if n>2048{return Err("packed task exceeds device lanes");}
        let mut b=Build{n,gates:Vec::new()};
        let x=b.emit(Gate::Input(0));
        let state=b.emit(Gate::Input(1));
        let mut old=Vec::new();
        for i in 0..e{old.push(b.gather(state,(i*w..(i+1)*w).collect())?);}
        let mut required=Vec::new();
        let args=b.bindings(&m.route_features,e,w,x,&old,&[],&mut required)?;
        let route=b.inline(&m.router,&args)?;
        let mut inactive=b.emit(Gate::Constant(1));
        let mut selected=Vec::new();
        let mut next=Vec::new();
        let mut signs=Vec::new();
        for (i,p) in m.ports.iter().enumerate(){
            if p.output.width!=w || p.history.width!=w{return Err("expert width");}
            let s=b.gather(route,vec![i;n])?;
            signs.push(s);
            let zero=b.emit(Gate::Constant(0));
            inactive=b.emit(Gate::Choose{selector:s,negative:zero,zero:inactive,positive:zero});
            let cx=b.emit(Gate::Mul(s,x));
            let ch=b.emit(Gate::Mul(s,old[i]));
            let y=b.inline(&p.output,&[cx,ch])?;
            let t=b.inline(&p.history,&[ch,cx,y])?;
            selected.push(b.emit(Gate::Mul(y,s)));
            let oriented=b.emit(Gate::Mul(t,s));
            next.push(b.emit(Gate::Choose{selector:s,negative:oriented,zero:old[i],positive:oriented}));
        }
        let args=b.bindings(&m.readout_features,o,w,x,&next,&selected,&mut required)?;
        let read=b.inline(&m.readout,&args)?;
        let one=b.emit(Gate::Constant(1));
        for i in required{
            inactive=b.emit(Gate::Choose{selector:signs[i],negative:inactive,zero:one,positive:inactive});
        }
        let failed=b.gather(state,vec![n-1;n])?;
        let reject=b.emit(Gate::Choose{selector:failed,negative:one,zero:inactive,positive:one});
        let mut fields=Vec::new();
        for v in next{fields.extend((0..w).map(|j|(v,j)));}
        fields.extend((0..e).map(|j|(route,j)));
        fields.extend((0..o).map(|j|(read,j)));
        fields.push((reject,0));
        let proposal=b.assemble(&fields)?;
        // Once refused, never advance a partially admitted history.
        let latch=b.literal({let mut v=vec![0;n];v[n-1]=1;v})?;
        let frozen=b.emit(Gate::Choose{selector:latch,negative:one,zero:state,positive:one});
        let output=b.emit(Gate::Choose{selector:reject,negative:frozen,zero:proposal,positive:frozen});
        let port=Port{output:Program{width:n,arity:2,gates:b.gates,output,chart:Chart::BalancedResidue},
            history:Program{width:n,arity:3,gates:vec![Gate::Input(2)],output:0,chart:Chart::BalancedResidue}};
        crate::x369::DevicePorts::lower(n,std::slice::from_ref(&port))?;
        Ok(Self{port,width:w,experts:e,extent:n,outputs:o})
    }
    fn pad(&self,mut trits:Vec<i8>)->R<Field>{
        trits.resize(self.extent,0);Field::from_trits(&trits)
    }
    fn initial(&self,h:&[Field])->R<Field>{
        if h.len()!=self.experts || h.iter().any(|f|f.width()!=self.width){return Err("initial history");}
        self.pad(h.iter().flat_map(Field::trits).collect())
    }
    pub fn dispatch(&self,h:&[Field],inputs:&[Field])->R<DispatchPlan>{
        if inputs.is_empty()||inputs.len()>64||inputs.iter().any(|f|f.width()!=self.width){
            return Err("dispatch input");
        }
        let frames=inputs.iter().map(|x|self.pad(x.trits())).collect::<R<Vec<_>>>()?;
        let schedule=(0..inputs.len()).map(|_|Decision{ids:vec![0],signs:vec![1]}).collect::<Vec<_>>();
        DispatchPlan::prepare(&[self.initial(h)?],std::slice::from_ref(&self.port),&frames,&schedule)
    }
    /// Independent actual device trace, including inactive experts.
    pub fn verify(&self,m:&TaskModel,h:&[Field],inputs:&[Field],outputs:&[Field],histories:&[Field])->R<()>{
        if inputs.is_empty()||inputs.len()!=outputs.len()||outputs!=histories||m.output_codes.width!=self.outputs{
            return Err("trace coverage");
        }
        let mut old=h.to_vec();
        for (x,actual) in inputs.iter().zip(outputs){
            let p=m.predict_field(x,&old)?;
            let mut expected=p.next_history.iter().flat_map(Field::trits).collect::<Vec<_>>();
            expected.extend(p.route.trits());expected.extend(p.readout.trits());expected.push(0);
            if actual.width()!=self.extent || actual.trits()!=expected{return Err("packed task divergence");}
            old=p.next_history;
        }
        Ok(())
    }
}

/// Explicitly supplied causal bindings. An independent face may never be
/// reconstructed from the three edges. Keep the original packet for reopening.
#[derive(Clone,Debug)]
pub enum Demand {
    Spatial(usize), Face(usize), Centre(usize,usize), Native(usize,usize),
    Central(usize), TowerDigit(Tower,usize),
}
impl<I,T> SourceFrame<I,T> {
    pub fn project(&self, demands:&[Demand])->R<Field>{
        self.check()?;
        if demands.len()!=WIDTH{return Err("source demand width");}
        let values=demands.iter().map(|d|match d{
            Demand::Spatial(i)=>coordinate(&self.spatial,*i),
            Demand::Face(i)=>coordinate(&self.face,*i),
            Demand::Centre(b,l)=>self.centres.get(*b).and_then(|v|v.get(*l)).copied().ok_or("centre"),
            Demand::Native(r,i)=>self.native.get(*r).and_then(|v|v.get(*i)).copied().ok_or("native"),
            Demand::Central(i)=>self.central.get(*i).copied().ok_or("central"),
            Demand::TowerDigit(key,k) if *k<2=>{
                let v=self.refinement.read(key)?;
                Ok((if *k==0 {v%3} else {v/3}) as i8-1)
            }
            _=>Err("tower digit")
        }).collect::<R<Vec<_>>>()?;
        Field::from_trits(&values)
    }
}

/// Finite obstruction test for a proposed projection. Compare complete
/// caller-supplied consumer signatures, including refusal and successor.
/// Multiple signatures on the same complete packet require a richer source.
pub fn refine<I,T,S:Eq>(samples:&[(SourceFrame<I,T>,S)],mut demands:Vec<Demand>,
    alternatives:&[(usize,Demand)])->R<Vec<Demand>>{
    if samples.is_empty(){return Err("no source observations");}
    let mut used=[false;WIDTH];
    for (slot,d) in alternatives{
        if *slot>=WIDTH || used[*slot]{return Err("invalid refinement order");}
        used[*slot]=true;
        let mut seen=BTreeMap::new();
        let mut conflict=false;
        for (frame,signature) in samples{
            let key=frame.project(&demands)?.as_words().to_vec();
            if let Some(old)=seen.insert(key,signature){if old!=signature{conflict=true;}}
        }
        if !conflict{return Ok(demands);}
        // Replacement is provisional. Recheck every old observation.
        demands[*slot]=d.clone();
    }
    let mut seen=BTreeMap::new();
    for (frame,signature) in samples{
        let key=frame.project(&demands)?.as_words().to_vec();
        if let Some(old)=seen.insert(key,signature){
            if old!=signature{return Err("source projection collision");}
        }
    }
    Ok(demands)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn source_refinement_keeps_independent_face(){
        let x=Field::from_trits(&(0..WIDTH).map(|i|(i%3) as i8-1).collect::<Vec<_>>()).unwrap();
        let mut a=SourceFrame{spatial:x.clone(),centres:[[0;3];16],face:Field::constant(WIDTH,0).unwrap(),
            central:[0;13],native:[[0;3];3],index:1,residual:(),refinement:Tower::zero(2)};
        let key=Tower::zero(1);
        a.refinement.put(key.clone(),8).unwrap();
        assert_eq!(a.refinement.read(&key),Ok(8));
        assert!(a.refinement.read(&Tower::zero(0)).is_err());
        for _ in 0..3{a.spatial=a.view([1,2,0],true,-1).unwrap();}
        a.spatial=a.view([0,1,2],true,-1).unwrap();
        assert_eq!(a.spatial,x);
        let mut b=a.clone();b.face=Field::constant(WIDTH,1).unwrap();
        let samples=[(a,false),(b,true)];
        let d=(0..WIDTH).map(Demand::Spatial).collect::<Vec<_>>();
        assert!(refine(&samples,d.clone(),&[]).is_err());
        assert!(refine(&samples,d,&[(0,Demand::Face(7))]).is_ok());
    }

    #[test]
    fn mixed_signed_routes_and_empty_refusal(){
        let id=|width,arity,i|Program{width,arity,chart:Chart::BalancedResidue,
            gates:vec![Gate::Input(i)],output:0};
        let port=||Port{output:id(WIDTH,2,0),history:id(WIDTH,3,2)};
        let cb=||TokenCodebook::new(vec![(0,Field::constant(WIDTH,1).unwrap())]).unwrap();
        let m=TaskModel{ports:vec![port(),port(),port(),port()],
            router:id(4,1,0),route_features:vec![(0..4).map(Binding::Input).collect()],
            readout:id(WIDTH,1,0),readout_features:vec![(0..WIDTH)
                .map(|site|Binding::History{expert:1,site}).collect()],
            input_codes:cb(),output_codes:cb()};
        let p=PackedTask::compile(&m).unwrap();
        let h=vec![Field::constant(WIDTH,1).unwrap();4];
        let mut xs=Vec::new();
        for mask in 1..81 {
            let mut k=mask;
            let mut row=vec![0;WIDTH];
            for v in &mut row[..4]{*v=[0,1,-1][k%3];k/=3;}
            xs.push(Field::from_trits(&row).unwrap());
        }
        let _device=p.dispatch(&h,&xs[..64]).unwrap();
        let mut state=p.initial(&h).unwrap();
        let mut actual=Vec::new();
        for x in &xs{
            let input=p.pad(x.trits()).unwrap();
            state=p.port.output.run(&[&input,&state]).unwrap();
            actual.push(state.clone());
        }
        p.verify(&m,&h,&xs,&actual,&actual).unwrap();
        let zero=Field::constant(p.extent,0).unwrap();
        let refused=p.port.output.run(&[&zero,&state]).unwrap();
        assert_eq!(refused.trits()[p.extent-1],1);
        assert_eq!(p.port.output.run(&[&p.pad(xs[0].trits()).unwrap(),&refused]).unwrap(),refused);
    }

    #[test]
    fn whole_word_reopen(){
        let mut a=corpus_architecture(5).unwrap();
        // Two readout constants, two distinct coordinates wrong on a miss.
        a.readout=Basis{variables:vec![],terms:vec![vec![]]};
        a.readout_features=vec![vec![Binding::Constant(1);2]];
        let mut stream=WordStream::new(&a,[1;32]).unwrap();
        let b=Budget{cells:2_000_000,work:100_000_000,scope:16};
        for target in [0,4] {
            let ep=FieldEpisode{initial:a.reset_history().unwrap(),steps:vec![(a.input_codes.encode(0).unwrap(),target)]};
            let i=stream.cursor();
            let before=stream.snapshot();
            let bad=stream.append_verified(i,&ep,vec![],b,|packet,expected|{
                assert!(packet.starts_with(b"X369GEO1"));
                let mut changed=expected.to_vec();
                changed[0]^=1;
                Ok((expected.to_vec(),changed))
            });
            assert_eq!(bad.err(),Some("device trajectory differs"));
            assert_eq!(stream.snapshot(),before);
            let (s,_,_)=stream.append(i,&ep,vec![],b).unwrap().unwrap();
            assert!(stream.append(i,&ep,vec![],b).is_err());
            assert_eq!(s.optimum.loss,if target==0 {0} else {1});
            let snapshot=stream.snapshot();
            assert!(WordStream::restore(&a,[2;32],i+1,&snapshot,b).is_err());
            stream=WordStream::restore(&a,[1;32],i+1,&snapshot,b).unwrap();
        }
    }
}

impl PackedTask {
    /// Diagnostic packet for the existing selected-ports supervisor. Expected
    /// values are constructed separately and NEVER included in GPU inputs.
    pub fn encode_dispatch(&self,h:&[Field],xs:&[Field])->R<Vec<u8>>{
        let p=self.dispatch(h,xs)?;
        let d=&p.device;
        let mut bytes=b"X369GEO1".to_vec();
        let mut emit=|v:u32|bytes.extend_from_slice(&v.to_le_bytes());
        for n in [self.width,self.experts,self.outputs,p.steps.len(),d.gates.len(),
                  d.gather.len(),d.literals.len()] {emit(n as u32);}
        for desc in &d.descriptors{for &v in desc{emit(v);}}
        for g in &d.gates{for v in [g.op,g.a,g.b,g.c,g.d,g.dst]{emit(v);}}
        for &i in &d.gather{emit(i);}
        for pair in d.literals.iter().chain(&p.initial_history).chain(p.steps.iter().flat_map(|s|&s.input)){
            emit(pair[0]);emit(pair[1]);
        }
        Ok(bytes)
    }
    pub fn reference(&self,m:&TaskModel,h:&[Field],xs:&[Field])->R<Vec<u8>>{
        if xs.is_empty()||xs.len()>64{return Err("reference length");}
        let mut old=h.to_vec();
        let mut bytes=Vec::new();
        for x in xs{
            let p=m.predict_field(x,&old)?;
            let mut trits=p.next_history.iter().flat_map(Field::trits).collect::<Vec<_>>();
            trits.extend(p.route.trits());trits.extend(p.readout.trits());trits.push(0);
            if trits.len()!=self.extent{return Err("reference task layout");}
            for pair in Field::from_trits(&trits)?.as_words(){
                bytes.extend_from_slice(&pair[0].to_le_bytes());
                bytes.extend_from_slice(&pair[1].to_le_bytes());
            }
            old=p.next_history;
        }
        Ok(bytes)
    }
}
