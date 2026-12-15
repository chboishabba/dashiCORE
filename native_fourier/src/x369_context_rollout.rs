//! Rollout-relative residual receiver for categorical LILA.
//! Original Leech-LILA: Anatolii Kornienko, DOI 10.5281/zenodo.18784424.
//! DASHI extension: retained original successor evidence and bounded
//! forward trajectory viability. This is not continuous GELU equivalence.
use super::*;
use super::context_architecture::Recurrent;

const POLICIES:usize=4;
const HORIZONS:[usize;POLICIES]=[0,1,4,8];
const WIDTH:usize=8;
const PROMPTS:usize=64;
const STEPS:usize=128;
const PREFIX:usize=16;


/// Frozen, fit-only prior from source-aligned SLR candidate occurrences.
/// This orders existing supported alternatives; missing rows are unresolved,
/// not refutations. It cannot introduce a token or claim semantic authority.
#[derive(Clone,Debug,PartialEq,Eq)]
pub struct PnfRank {
    vocab:u32,
    counts:BTreeMap<(u32,u32,u32),u64>,
}
impl PnfRank {
    pub fn restore(raw:&str,id:&str)->Result<Self,&'static str>{
        let mut lines=raw.lines();
        let mut h=lines.next().ok_or("PNF rank header")?.split_whitespace();
        if !snapshot_identity(id)||h.next()!=Some("X369PNFRANK1")||h.next()!=Some(id){
            return Err("PNF rank identity");
        }
        let vocab:u32=number(&mut h)?;let n:usize=number(&mut h)?;
        if h.next().is_some()||!(2..=65536).contains(&vocab)||n>2_000_000{return Err("PNF rank extent");}
        let mut counts=BTreeMap::new();let mut total=0u64;
        for l in lines{
            let mut it=l.split_whitespace();
            let a:u32=number(&mut it)?;let b:u32=number(&mut it)?;let y:u32=number(&mut it)?;let w:u64=number(&mut it)?;
            total=total.checked_add(w).filter(|&t|t<=2_000_000).ok_or("PNF rank mass")?;
            if it.next().is_some()||[a,b,y].iter().any(|&t|t>=vocab)||w==0||
                counts.insert((a,b,y),w).is_some()||counts.len()>n{return Err("PNF rank row");}
        }
        if counts.len()!=n{return Err("PNF rank coverage");}
        Ok(Self{vocab,counts})
    }
    fn score(&self,s:State,y:u32)->u64{
        if s.depth()<2{return 0;}
        self.counts.get(&(s.long[1],s.long[0],y)).copied().unwrap_or(0)
    }
}

struct View<'a>{
    semantic:Option<&'a PnfRank>,
    counts:&'a Tables,
    model:&'a Model,
    routes:&'a BTreeMap<Route,u8>,
    weld:Option<&'a EventModel>,
    architecture:Option<(&'a ArchitectureResidual,&'a ContextResidual)>,
    structural:bool,
    fit_architecture:Option<(&'a ArchitectureResidual,&'a ArchitectureCredit)>,
}
impl View<'_>{
    fn raw(&self,r:Recurrent,work:&mut usize,b:Budget)->Result<u32,&'static str>{
        if let Some((a,c))=self.architecture{
            return Ok(a.read(self.weld.ok_or("joint rollout weld")?,c,r,work,b)?.1);
        }
        let prior=self.context_raw(r.state,work,b)?;
        if let Some((a,credit))=self.fit_architecture{
            return a.fit_read(credit,self.counts,self.model,r,prior,work,b);
        }
        Ok(prior)
    }
    fn context_raw(&self,s:State,work:&mut usize,b:Budget)->Result<u32,&'static str>{
        let (suffix,d,n)=self.model.suffix_evidence(s.event.h);
        let base=self.weld.map_or(suffix,|m|m.reference(s.event));
        if base!=suffix||self.routes.is_empty(){return Ok(base);}
        let (key,deep)=route_probe(self.counts,self.model,s,d,n);
        let Some(&i)=self.routes.get(&key)else{return Ok(base);};
        if i==0{return Ok(deep.unwrap_or(base));}
        let c=candidates(self.counts,Some(self.model),s,suffix,d,n,work,b.work)?;
        if c.key!=key{return Err("rollout route probe mismatch");}
        Ok(c.ids[i as usize])
    }
    // Evidence-bearing alternative tokens only. Each candidate is
    // an actual target of an original context of length at least two.
    // Prefer deeper support, then normalized target count, then count
    // and stable lexical address. Do not expand the vocabulary.
    fn alternatives(&self,s:State,raw:u32,work:&mut usize,b:Budget)->Result<Vec<u32>,&'static str>{
        let mut rank=BTreeMap::<u32,(usize,u64,u64)>::new();
        let available=s.depth();
        for d in DEPTHS.into_iter().rev().filter(|&d|d>=2&&d<=available){
            let Some(c)=self.counts.get(&s.key(d))else{continue;};
            charge(work,c.len()+1,b)?;
            let mass=c.values().sum::<u64>();
            // Deep exact singleton evidence is usable; very shallow
            // one-off successors are not used as arbitrary escape noise.
            for (&y,&n) in c{
                if y==raw||(d<=3&&n<2){continue;}
                let value=(d,n*(1<<20)/(mass+2),n);
                rank.entry(y).and_modify(|z|*z=(*z).max(value)).or_insert(value);
            }
            // Once the deepest nonempty support supplies enough
            // alternatives, lower depths cannot outrank them.
            if rank.len()>=WIDTH{break;}
        }
        let mut v=rank.into_iter().collect::<Vec<_>>();
        v.sort_unstable_by_key(|&(y,k)|(std::cmp::Reverse(k),y));
        Ok(v.into_iter().take(WIDTH).map(|(y,_)|y).collect())
    }
    fn pair_supported(&self,s:State,y:u32)->bool{
        s.depth()>=2&&self.counts.get(&s.key(2)).is_some_and(|c|c.contains_key(&y))
    }
}
fn charge(work:&mut usize,n:usize,b:Budget)->Result<(),&'static str>{
    *work=work.checked_add(n).filter(|&v|v<=b.work).ok_or("rollout work budget")?;
    Ok(())
}
fn gram<const N:usize>(s:State,y:u32)->[u32;N]{
    std::array::from_fn(|i|if i==N-1{y}else{s.long[N-2-i]})
}
#[derive(Default)]
struct Trace{
    seen:BTreeSet<[u32;8]>,
    short:BTreeMap<[u32;4],u32>,
    produced:usize,
    repeats:u64,
}
impl Trace{
    fn repeats_next(&self,s:State,y:u32)->bool{
        self.produced>=7&&self.seen.contains(&gram::<8>(s,y))
    }
    fn recurrent(&self,s:State)->bool{
        if self.produced<4{return false;}
        let key:[u32;4]=std::array::from_fn(|i|s.long[3-i]);
        self.short.get(&key).copied().unwrap_or(0)>=2
    }
    fn append(&mut self,s:State,y:u32){
        if self.produced>=7&&!self.seen.insert(gram::<8>(s,y)){self.repeats+=1;}
        if self.produced>=3{*self.short.entry(gram::<4>(s,y)).or_default()+=1;}
        self.produced+=1;
    }
}
// Exact bounded forward edge, reusing the original prediction
// receiver. Local virtual windows and retained windows share the
// same representation. A path is viable until its first recurrence.
fn viable(view:&View<'_>,trace:&Trace,mut r:Recurrent,mut y:u32,horizon:usize,
    work:&mut usize,b:Budget)->Result<usize,&'static str>{
    let mut local=BTreeSet::new();
    for k in 0..horizon{
        charge(work,1,b)?;
        if trace.produced+k>=7{
            let g=gram::<8>(r.state,y);
            if trace.seen.contains(&g)||!local.insert(g){return Ok(k);}
        }
        r.advance(y);
        if k+1<horizon{y=view.raw(r,work,b)?;}
    }
    Ok(horizon)
}
type RankReads=BTreeMap<(u32,u32,u32),u64>;
fn choose(view:&View<'_>,trace:&Trace,r:Recurrent,raw:u32,policy:usize,
    work:&mut usize,b:Budget,reads:&mut Option<&mut RankReads>)->Result<(u32,bool),&'static str>{
    if policy==0{return Ok((raw,false));}
    // Avoid speculative work on fresh trajectories. Immediate
    // recurrence is checked unconditionally; anticipatory work is
    // admitted only after a previously produced 4-gram returns.
    let horizon=if trace.recurrent(r.state){HORIZONS[policy]}else{1};
    if horizon==1&&!trace.repeats_next(r.state,raw){return Ok((raw,false));}
    let old=viable(view,trace,r,raw,horizon,work,b)?;
    if old==horizon{return Ok((raw,false));}
    let mut best=raw;let mut length=old;
    let mut alternatives=view.alternatives(r.state,raw,work,b)?;
    // Experimental PNF structural projection: only reorder original supported
    // alternatives by coverage of existing address families. No new token,
    // absence-as-refutation, semantic role, or independent witness claim.
    if view.structural{
        let mut ranked=Vec::with_capacity(alternatives.len());
        for (i,&y) in alternatives.iter().enumerate(){
            let evidence=if let Some((a,_))=view.architecture{a.structural_support(r,y,work,b)?}
                else if let Some((a,credit))=view.fit_architecture{a.fit_support(credit,r,y,work,b)?}
                else{return Err("structural rollout architecture");};
            let coverage=evidence.iter().filter(|v|v.is_some()).count();
            charge(work,1,b)?; // same logical rank probe in the zero-rank control
            let semantic=view.semantic.map_or(0,|p|p.score(r.state,y));
            if r.state.depth()>=2{if let Some(trace)=reads.as_deref_mut(){
                trace.insert((r.state.long[1],r.state.long[0],y),semantic);
            }}
            ranked.push((std::cmp::Reverse(semantic),std::cmp::Reverse(coverage),i,y));
        }
        ranked.sort_unstable();alternatives=ranked.into_iter().map(|(_,_,_,y)|y).collect();
    }
    for y in alternatives{
        let n=viable(view,trace,r,y,horizon,work,b)?;
        // Strict improvement; stable evidence rank resolves ties.
        if n>length{best=y;length=n;if n==horizon{break;}}
    }
    Ok((best,best!=raw))
}
#[derive(Clone,Copy,Default,Debug,PartialEq,Eq)]
struct Metrics{
    prompts:u64,tokens:u64,repeated_prompts:u64,repeated_grams:u64,unique:u64,
    supported_pairs:u64,prefix_tokens:u64,prefix_hits:u64,repairs:u64,
}
impl Metrics{
    fn add(&mut self,z:Self){
        self.prompts+=z.prompts;self.tokens+=z.tokens;self.repeated_prompts+=z.repeated_prompts;
        self.repeated_grams+=z.repeated_grams;self.unique+=z.unique;self.supported_pairs+=z.supported_pairs;
        self.prefix_tokens+=z.prefix_tokens;self.prefix_hits+=z.prefix_hits;self.repairs+=z.repairs;
    }
    fn json(self)->String{
        format!("{{\"prompts\":{},\"tokens\":{},\"repeated_prompts\":{},\"repeated_8grams\":{},\"unique_token_sum\":{},\"supported_pairs\":{},\"prefix_tokens\":{},\"prefix_hits\":{},\"repairs\":{}}}",
            self.prompts,self.tokens,self.repeated_prompts,self.repeated_grams,self.unique,self.supported_pairs,self.prefix_tokens,self.prefix_hits,self.repairs)
    }
}
fn run(view:&View<'_>,prompt:&[u32],target:&[u32],steps:usize,policy:usize,
    work:&mut usize,b:Budget)->Result<(Vec<u32>,Metrics),&'static str>{
    run_traced(view,prompt,target,steps,policy,work,b,None)
}
fn run_traced(view:&View<'_>,prompt:&[u32],target:&[u32],steps:usize,policy:usize,
    work:&mut usize,b:Budget,mut reads:Option<&mut RankReads>)->Result<(Vec<u32>,Metrics),&'static str>{
    let mut r=Recurrent::empty();for &x in prompt{r.advance(x);}
    let mut trace=Trace::default();let mut out=Vec::with_capacity(steps);
    let mut m=Metrics{prompts:1,tokens:steps as u64,prefix_tokens:target.len().min(PREFIX).min(steps) as u64,..Metrics::default()};
    for i in 0..steps{
        charge(work,1,b)?;
        let raw=view.raw(r,work,b)?;
        let (y,repaired)=choose(view,&trace,r,raw,policy,work,b,&mut reads)?;
        m.repairs+=repaired as u64;
        m.supported_pairs+=view.pair_supported(r.state,y) as u64;
        if i<PREFIX&&target.get(i)==Some(&y){m.prefix_hits+=1;}
        trace.append(r.state,y);r.advance(y);out.push(y);
    }
    m.repeated_grams=trace.repeats;m.repeated_prompts=(trace.repeats>0) as u64;
    m.unique=out.iter().copied().collect::<BTreeSet<_>>().len() as u64;
    Ok((out,m))
}
type GroupMetrics=BTreeMap<u32,[Metrics;POLICIES]>;
fn sum_groups(g:&GroupMetrics)->[Metrics;POLICIES]{
    let mut out=[Metrics::default();POLICIES];
    for row in g.values(){for i in 0..POLICIES{out[i].add(row[i]);}}
    out
}
fn metrics_json(m:&[Metrics;POLICIES])->String{
    format!("[{}]",m.iter().map(|x|x.json()).collect::<Vec<_>>().join(","))
}
// Predeclared policy acceptance: reduce actual repeated output
// windows in at least two groups, more positive than negative groups;
// do not sacrifice more than one percentage point of empirical
// pair support or the first sixteen reference-token matches.
fn admissible(g:&GroupMetrics,i:usize)->bool{
    let m=sum_groups(g);let a=m[0];let z=m[i];
    let positive=g.values().filter(|r|r[i].repeated_grams<r[0].repeated_grams).count();
    let negative=g.values().filter(|r|r[i].repeated_grams>r[0].repeated_grams).count();
    positive>=2&&positive>negative&&z.repeated_grams<a.repeated_grams&&z.repeated_prompts<=a.repeated_prompts&&
        z.supported_pairs+a.tokens/100>=a.supported_pairs&&z.prefix_hits+a.prefix_tokens/100>=a.prefix_hits
}
fn balanced_indexed<'a>(source:&'a Source,which:usize,cap:usize)->Vec<(u32,usize,&'a [u32])>{
    let mut groups=BTreeMap::<u32,Vec<(usize,&[u32])>>::new();
    let mut ordinals=BTreeMap::<u32,usize>::new();
    if cap==0{return Vec::new();}
    for (g,row) in &source.rows{
        let ordinal=ordinals.entry(*g).or_default();
        if role(*g)==which&&row.len()>4{groups.entry(*g).or_default().push((*ordinal,row));}
        *ordinal+=1;
    }
    let mut out=Vec::new();
    // First cover distinct original groups, then additional prompts.
    for j in 0..cap{
        let mut added=false;
        for (&g,rows) in &groups{
            if let Some(&(ordinal,r))=rows.get(j){out.push((g,ordinal,r));added=true;}
            if out.len()==cap{return out;}
        }
        if !added{break;}
    }
    out
}
fn balanced<'a>(source:&'a Source,which:usize)->Vec<(u32,&'a [u32])>{
    balanced_indexed(source,which,PROMPTS).into_iter().map(|(g,_,r)|(g,r)).collect()
}
fn assay_groups(view:&View<'_>,train:&Source,which:usize,b:Budget)->Result<GroupMetrics,&'static str>{
    let mut groups=GroupMetrics::new();let mut work=0;
    for (g,row) in balanced(train,which){
        let entry=groups.entry(g).or_default();
        for i in 0..POLICIES{
            let (_,m)=run(view,&row[..4],&row[4..],STEPS,i,&mut work,b)?;
            entry[i].add(m);
        }
    }
    Ok(groups)
}
// Seven joint candidates: greedy, three original horizons and three
// structural-evidence orderings. Selection uses fit-only observations,
// and confirms only the discovery winner. Frozen prior routes were already
// selected on the same two held roles: this is CONDITIONAL confirmation.
const JOINT_MODES:usize=7;
type JointGroups=BTreeMap<u32,[Metrics;JOINT_MODES]>;
fn joint_mode(i:usize)->(usize,bool){if i<=3{(i,false)}else{(i-3,true)}}
fn joint_totals(g:&JointGroups)->[Metrics;JOINT_MODES]{
    let mut m=[Metrics::default();JOINT_MODES];
    for row in g.values(){for i in 0..JOINT_MODES{m[i].add(row[i]);}}m
}
fn joint_admissible(g:&JointGroups,i:usize)->bool{
    let m=joint_totals(g);let a=m[0];let z=m[i];
    let positive=g.values().filter(|r|r[i].repeated_grams<r[0].repeated_grams).count();
    let negative=g.values().filter(|r|r[i].repeated_grams>r[0].repeated_grams).count();
    positive>=2&&positive>negative&&z.repeated_grams<a.repeated_grams&&z.repeated_prompts<=a.repeated_prompts&&
        z.unique>=a.unique&&z.supported_pairs+a.tokens/100>=a.supported_pairs&&
        z.prefix_hits+a.prefix_tokens/100>=a.prefix_hits
}
// A semantic candidate must improve the SAME structural horizon on
// independent discovery/confirmation groups, not merely beat greedy.
fn no_quality_loss(a:Metrics,z:Metrics)->bool{
    a.prompts==z.prompts&&a.tokens==z.tokens&&a.prefix_tokens==z.prefix_tokens&&
    z.repeated_prompts<=a.repeated_prompts&&z.repeated_grams<=a.repeated_grams&&
    z.unique>=a.unique&&z.supported_pairs>=a.supported_pairs&&z.prefix_hits>=a.prefix_hits
}
fn strict_quality_gain(a:Metrics,z:Metrics)->bool{
    no_quality_loss(a,z)&&(z.repeated_prompts<a.repeated_prompts||z.repeated_grams<a.repeated_grams||
        z.unique>a.unique||z.supported_pairs>a.supported_pairs||z.prefix_hits>a.prefix_hits)
}
fn semantic_improves(control:&JointGroups,semantic:&JointGroups,i:usize)->bool{
    if i<4||i>=JOINT_MODES||!control.keys().eq(semantic.keys()){return false;}
    let (a,z)=(joint_totals(control)[i],joint_totals(semantic)[i]);
    let mut positive=0;let mut negative=0;
    for (g,rows) in control{
        let before=rows[i];let after=semantic[g][i];
        positive+=strict_quality_gain(before,after) as usize;
        negative+=(!no_quality_loss(before,after)) as usize;
    }
    strict_quality_gain(a,z)&&positive>=2&&positive>negative
}
fn joint_group_json(g:&JointGroups)->String{
    let rows=g.iter().map(|(k,ms)|format!("{{\"group\":{k},\"metrics\":[{}]}}",
        ms.iter().map(|m|m.json()).collect::<Vec<_>>().join(","))).collect::<Vec<_>>();
    format!("[{}]",rows.join(","))
}
#[derive(Clone)]
struct TrialOutcome{metrics:Metrics,reads:RankReads,work:usize,reused:bool}
#[derive(Clone)]
struct PromptTrial{source_tokens:Vec<u32>,outcomes:Vec<TrialOutcome>}
struct JointRun{
    groups:JointGroups,work:usize,logical_work:usize,reused:usize,
    trials:BTreeMap<(u32,usize),PromptTrial>,
}
impl JointRun{
    fn prompt_json(&self)->String{
        let mut rows=Vec::new();
        for ((group,ordinal),trial) in &self.trials{
            let modes=trial.outcomes.iter().map(|o|{
                let reads=o.reads.iter().map(|(&(a,b,y),&v)|format!("[{a},{b},{y},{v}]")).collect::<Vec<_>>().join(",");
                format!("{{\"metrics\":{},\"rank_reads\":[{reads}],\"logical_work\":{},\"reused\":{}}}",o.metrics.json(),o.work,o.reused)
            }).collect::<Vec<_>>().join(",");
            rows.push(format!("{{\"group\":{group},\"group_row\":{ordinal},\"modes\":[{modes}]}}"));
        }
        format!("[{}]",rows.join(","))
    }
    fn receipt_json(&self)->String{
        format!("{{\"work\":{},\"logical_work\":{},\"reused_trials\":{},\"groups\":{},\"prompts\":{}}}",
            self.work,self.logical_work,self.reused,joint_group_json(&self.groups),self.prompt_json())
    }
}
// The durable receipt contains exact source rows and every observed rank
// value, including misses. A caller MUST authenticate the receipt bytes
// and bind scope to the executable, complete non-rank fit view and budget.
// This is continuation across rank generations, not arbitrary model reuse.
fn append_trial_credit(out:&mut String,run:&JointRun,which:usize,control:bool){
    use std::fmt::Write as _;
    writeln!(out,"RUN {which} {} {}",control as u8,run.trials.len()).unwrap();
    for (&(g,o),trial) in &run.trials{
        write!(out,"P {g} {o} {}",trial.source_tokens.len()).unwrap();
        for x in &trial.source_tokens{write!(out," {x}").unwrap();}
        out.push('\n');
        for t in &trial.outcomes{
            let m=t.metrics;
            writeln!(out,"T {} {} {} {} {} {} {} {} {} {} {}",t.work,
                m.prompts,m.tokens,m.repeated_prompts,m.repeated_grams,m.unique,
                m.supported_pairs,m.prefix_tokens,m.prefix_hits,m.repairs,t.reads.len()).unwrap();
            for (&(a,b,y),&v) in &t.reads{writeln!(out,"R {a} {b} {y} {v}").unwrap();}
        }
    }
}
fn restore_trial_credit(lines:&mut std::str::Lines<'_>,train:&Source,which:usize,control:bool,b:Budget)
    ->Result<JointRun,&'static str>{
    let mut h=lines.next().ok_or("trial credit run")?.split_whitespace();
    if h.next()!=Some("RUN")||number::<usize>(&mut h)?!=which||
        number::<u8>(&mut h)?!=control as u8{return Err("trial credit role");}
    let n:usize=number(&mut h)?;
    let expected=balanced_indexed(train,which,PROMPTS).into_iter()
        .map(|(g,o,row)|((g,o),row)).collect::<BTreeMap<_,_>>();
    if h.next().is_some()||n!=expected.len(){return Err("trial credit coverage");}
    let mut run=JointRun{groups:JointGroups::new(),work:0,logical_work:0,reused:0,trials:BTreeMap::new()};
    for ((g,o),row) in expected{
        let mut p=lines.next().ok_or("trial credit prompt")?.split_whitespace();
        if p.next()!=Some("P")||number::<u32>(&mut p)?!=g||number::<usize>(&mut p)?!=o||
            number::<usize>(&mut p)?!=row.len(){return Err("trial credit prompt identity");}
        charge(&mut run.work,row.len()+1,b)?;
        for &x in row{if number::<u32>(&mut p)?!=x{return Err("trial credit source tokens");}}
        if p.next().is_some(){return Err("trial credit prompt extent");}
        let mut outcomes=Vec::with_capacity(JOINT_MODES);
        for i in 0..JOINT_MODES{
            charge(&mut run.work,1,b)?;
            let mut t=lines.next().ok_or("trial credit outcome")?.split_whitespace();
            if t.next()!=Some("T"){return Err("trial credit outcome tag");}
            let work:usize=number(&mut t)?;
            let m=Metrics{prompts:number(&mut t)?,tokens:number(&mut t)?,
                repeated_prompts:number(&mut t)?,repeated_grams:number(&mut t)?,
                unique:number(&mut t)?,supported_pairs:number(&mut t)?,
                prefix_tokens:number(&mut t)?,prefix_hits:number(&mut t)?,repairs:number(&mut t)?};
            let nr:usize=number(&mut t)?;
            if t.next().is_some()||work<STEPS||work>b.work||m.prompts!=1||m.tokens!=STEPS as u64||
                m.repeated_grams>STEPS.saturating_sub(7) as u64||
                m.repeated_prompts!=(m.repeated_grams>0) as u64||
                m.unique==0||m.unique>m.tokens||m.unique>train.vocab as u64||
                m.supported_pairs>m.tokens||m.prefix_tokens!=(row.len()-4).min(PREFIX).min(STEPS) as u64||
                m.prefix_hits>m.prefix_tokens||m.repairs>m.tokens||nr>STEPS*WIDTH||
                (i<4&&nr!=0){return Err("trial credit outcome extent");}
            let mut reads=RankReads::new();
            for _ in 0..nr{
                charge(&mut run.work,1,b)?;
                let mut q=lines.next().ok_or("trial credit read")?.split_whitespace();
                if q.next()!=Some("R"){return Err("trial credit read tag");}
                let a:u32=number(&mut q)?;let c:u32=number(&mut q)?;let y:u32=number(&mut q)?;let v:u64=number(&mut q)?;
                if q.next().is_some()||[a,c,y].iter().any(|&x|x>=train.vocab)||v>2_000_000||
                    (control&&v!=0)||reads.insert((a,c,y),v).is_some(){return Err("trial credit read extent");}
            }
            run.logical_work=run.logical_work.checked_add(work).ok_or("trial credit logical work")?;
            run.groups.entry(g).or_default()[i].add(m);
            outcomes.push(TrialOutcome{metrics:m,reads,work,reused:false});
        }
        run.trials.insert((g,o),PromptTrial{source_tokens:row.to_vec(),outcomes});
    }
    Ok(run)
}
fn restore_rank_generation(raw:&str,scope:&str,id:&str,train:&Source,b:Budget)
    ->Result<(JointRun,JointRun,JointRun,JointRun),&'static str>{
    let mut lines=raw.lines();
    let mut h=lines.next().ok_or("trial credit header")?.split_whitespace();
    if !snapshot_identity(scope)||!snapshot_identity(id)||h.next()!=Some("X369TRIALCREDIT1")||
        h.next()!=Some(scope)||h.next()!=Some(id)||h.next().is_some(){return Err("trial credit scope");}
    let cd=restore_trial_credit(&mut lines,train,0,true,b)?;
    let cc=restore_trial_credit(&mut lines,train,1,true,b)?;
    let d=restore_trial_credit(&mut lines,train,0,false,b)?;
    let c=restore_trial_credit(&mut lines,train,1,false,b)?;
    if lines.next().is_some(){return Err("trial credit trailing data");}
    Ok((cd,cc,d,c))
}
fn rank_generation_snapshot(scope:&str,id:&str,cd:&JointRun,cc:&JointRun,d:&JointRun,c:&JointRun)->String{
    let mut out=format!("X369TRIALCREDIT1 {scope} {id}\n");
    append_trial_credit(&mut out,cd,0,true);append_trial_credit(&mut out,cc,1,true);
    append_trial_credit(&mut out,d,0,false);append_trial_credit(&mut out,c,1,false);
    out
}
fn reads_unchanged(rank:Option<&PnfRank>,reads:&RankReads)->bool{
    reads.iter().all(|(k,&v)|rank.and_then(|p|p.counts.get(k)).copied().unwrap_or(0)==v)
}
// The prior may be supplied ONLY by the same acquisition on the exact same
// base/fit/architecture view, with semantic rank as the sole changed input.
// Missing rank reads are retained with value zero. Determinism of the existing
// run implies identical control flow until the first differing read.
// Reconcile selected prompt membership, never add stale group aggregates.
fn joint_groups(mut view:View<'_>,train:&Source,which:usize,b:Budget,prior:Option<&JointRun>,fallback:Option<&JointRun>)
    ->Result<JointRun,&'static str>{
    let mut out=JointRun{groups:JointGroups::new(),work:0,logical_work:0,reused:0,trials:BTreeMap::new()};
    for (g,ordinal,row) in balanced_indexed(train,which,PROMPTS){
        let old=prior.and_then(|p|p.trials.get(&(g,ordinal))).filter(|p|p.source_tokens.as_slice()==row);
        let backup=fallback.and_then(|p|p.trials.get(&(g,ordinal))).filter(|p|p.source_tokens.as_slice()==row);
        let mut outcomes=Vec::with_capacity(JOINT_MODES);
        let entry=out.groups.entry(g).or_default();
        for i in 0..JOINT_MODES{
            let (mode,structural)=joint_mode(i);view.structural=structural;
            let candidate=old.and_then(|p|p.outcomes.get(i));
            if let Some(p)=candidate{charge(&mut out.work,p.reads.len(),b)?;}
            let mut previous=candidate.filter(|p|reads_unchanged(view.semantic,&p.reads));
            if previous.is_none(){
                if let Some(p)=backup.and_then(|p|p.outcomes.get(i)){
                    charge(&mut out.work,p.reads.len(),b)?;
                    if reads_unchanged(view.semantic,&p.reads){previous=Some(p);}
                }
            }
            let outcome=if let Some(p)=previous{
                out.reused+=1;let mut p=p.clone();p.reused=true;p
            }else{
                let mut reads=RankReads::new();let before=out.work;
                let (_,metrics)=run_traced(&view,&row[..4],&row[4..],STEPS,mode,&mut out.work,b,Some(&mut reads))?;
                TrialOutcome{metrics,reads,work:out.work-before,reused:false}
            };
            out.logical_work=out.logical_work.checked_add(outcome.work).ok_or("joint logical work")?;
            entry[i].add(outcome.metrics);outcomes.push(outcome);
        }
        out.trials.insert((g,ordinal),PromptTrial{source_tokens:row.to_vec(),outcomes});
    }
    Ok(out)
}
/// Separate generation-only policy. The original context classifier
/// and its exact teacher-forced result remain frozen.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct RolloutPolicy{selected:usize}
impl RolloutPolicy{
    pub fn acquire(base:&EventModel,model:&ContextResidual,credit:&ContextCredit,train:&Source,b:Budget)
        ->Result<(Self,String),&'static str>{
        let shadow=base.event_shadow.as_ref().ok_or("rollout fit shadow")?;
        if train.vocab!=model.vocab||credit.vocab!=model.vocab||credit.mass!=model.mass||
            train.rows.iter().map(|(g,_)|*g).collect::<BTreeSet<_>>()!=credit.groups{
            return Err("rollout training identity");
        }
        // Count and geometry inputs are fit-role only. The context
        // route identities were previously acquired using the same
        // two held training roles; this is policy confirmation
        // conditional on those frozen routes, not a new test split.
        let view=View{semantic:None,counts:&credit.fit,model:shadow,routes:&model.routes,weld:None,architecture:None,structural:false,fit_architecture:None};
        let discovery=assay_groups(&view,train,0,b)?;
        let d=sum_groups(&discovery);
        let proposed=(1..POLICIES).filter(|&i|admissible(&discovery,i))
            .min_by_key(|&i|(d[i].repeated_prompts,d[i].repeated_grams,std::cmp::Reverse(d[i].supported_pairs),i));
        // Only the proposed policy is eligible for acceptance. No
        // fallback search or retuning on confirmation outcomes.
        let confirmation=assay_groups(&view,train,1,b)?;
        let selected=proposed.filter(|&i|admissible(&confirmation,i)).unwrap_or(0);
        Ok((Self{selected},format!("{{\"schema\":\"x369.context-rollout-acquisition.v1\",\"horizons\":{:?},\"proposed\":{},\"selected\":{},\"discovery_groups\":{},\"confirmation_groups\":{},\"discovery\":{},\"confirmation\":{}}}",
            HORIZONS,proposed.unwrap_or(0),selected,discovery.len(),confirmation.len(),metrics_json(&d),metrics_json(&sum_groups(&confirmation)))))
    }
    pub fn snapshot(&self,id:&str)->Result<String,&'static str>{
        if !snapshot_identity(id){return Err("rollout identity");}
        Ok(format!("X369ROLLOUT1 {id} {}\n",self.selected))
    }
    pub fn restore(raw:&str,id:&str)->Result<Self,&'static str>{
        let mut it=raw.split_whitespace();
        if !snapshot_identity(id)||it.next()!=Some("X369ROLLOUT1")||it.next()!=Some(id){return Err("rollout identity");}
        let selected:usize=number(&mut it)?;
        if selected>=POLICIES||it.next().is_some(){return Err("rollout policy");}
        Ok(Self{selected})
    }
    pub fn generate(&self,base:&EventModel,model:&ContextResidual,prompt:&[u32],steps:usize,b:Budget)
        ->Result<Vec<u32>,&'static str>{
        if prompt.is_empty()||prompt.len()>4096||steps==0||steps>4096||prompt.iter().any(|&x|x>=model.vocab)||
            base.model.pack.len()!=model.vocab as usize{return Err("rollout generation scope");}
        let view=View{semantic:None,counts:&model.counts,model:&base.model,routes:&model.routes,weld:Some(base),architecture:None,structural:false,fit_architecture:None};
        Ok(run(&view,prompt,&[],steps,self.selected,&mut 0,b)?.0)
    }
    pub fn acquire_joint(base:&EventModel,model:&ContextResidual,credit:&ContextCredit,
        a:&ArchitectureResidual,ac:&ArchitectureCredit,train:&Source,id:&str,b:Budget)
        ->Result<(String,String),&'static str>{
        Self::acquire_joint_inner(base,model,credit,a,ac,train,id,b,None)
    }
    pub fn acquire_semantic(base:&EventModel,model:&ContextResidual,credit:&ContextCredit,
        a:&ArchitectureResidual,ac:&ArchitectureCredit,train:&Source,id:&str,b:Budget,rank:&PnfRank)
        ->Result<(String,String),&'static str>{
        if rank.vocab!=train.vocab{return Err("PNF rank vocabulary");}
        Self::acquire_joint_inner(base,model,credit,a,ac,train,id,b,Some(rank))
    }
    fn acquire_joint_inner(base:&EventModel,model:&ContextResidual,credit:&ContextCredit,
        a:&ArchitectureResidual,ac:&ArchitectureCredit,train:&Source,id:&str,b:Budget,rank:Option<&PnfRank>)
        ->Result<(String,String),&'static str>{
        Self::validate_joint_view(base,model,credit,a,ac,train,id)?;
        let shadow=base.event_shadow.as_ref().ok_or("joint rollout fit shadow")?;
        let view=|semantic|View{semantic,counts:&credit.fit,model:shadow,routes:&model.routes,weld:None,
            architecture:None,structural:false,fit_architecture:Some((a,ac))};
        let control_d=if rank.is_some(){Some(joint_groups(view(None),train,0,b,None,None)?)}else{None};
        let d=joint_groups(view(rank),train,0,b,control_d.as_ref(),None)?;
        let control_c=if rank.is_some(){Some(joint_groups(view(None),train,1,b,None,None)?)}else{None};
        let c=joint_groups(view(rank),train,1,b,control_c.as_ref(),None)?;
        Ok(Self::finish_joint(id,rank.is_some(),&d,&c,control_d.as_ref(),control_c.as_ref(),false))
    }
    fn validate_joint_view(base:&EventModel,model:&ContextResidual,credit:&ContextCredit,
        a:&ArchitectureResidual,ac:&ArchitectureCredit,train:&Source,id:&str)->Result<(),&'static str>{
        if !snapshot_identity(id)||train.vocab!=model.vocab||credit.vocab!=model.vocab||credit.mass!=model.mass||
            train.rows.iter().map(|(g,_)|*g).collect::<BTreeSet<_>>()!=credit.groups{return Err("joint rollout lineage");}
        a.validate_fit(ac,credit)?;
        if base.event_shadow.is_none(){return Err("joint rollout fit shadow");}
        Ok(())
    }
    /// Rank-only continuation. The calling executable must authenticate
    /// prior bytes and bind scope to the complete unchanged non-rank view.
    /// No credit from a changed model/source/policy implementation is admitted.
    pub fn acquire_semantic_continue(base:&EventModel,model:&ContextResidual,credit:&ContextCredit,
        a:&ArchitectureResidual,ac:&ArchitectureCredit,train:&Source,id:&str,b:Budget,rank:&PnfRank,
        scope:&str,prior:Option<&str>)->Result<(String,String,String),&'static str>{
        if rank.vocab!=train.vocab||!snapshot_identity(scope){return Err("trial credit scope");}
        Self::validate_joint_view(base,model,credit,a,ac,train,id)?;
        let shadow=base.event_shadow.as_ref().ok_or("joint rollout fit shadow")?;
        let view=|semantic|View{semantic,counts:&credit.fit,model:shadow,routes:&model.routes,weld:None,
            architecture:None,structural:false,fit_architecture:Some((a,ac))};
        let (cd,cc,old_d,old_c)=if let Some(raw)=prior{
            let (cd,cc,d,c)=restore_rank_generation(raw,scope,id,train,b)?;
            (cd,cc,Some(d),Some(c))
        }else{
            (joint_groups(view(None),train,0,b,None,None)?,
             joint_groups(view(None),train,1,b,None,None)?,None,None)
        };
        let d=joint_groups(view(Some(rank)),train,0,b,old_d.as_ref().or(Some(&cd)),
            if old_d.is_some(){Some(&cd)}else{None})?;
        let c=joint_groups(view(Some(rank)),train,1,b,old_c.as_ref().or(Some(&cc)),
            if old_c.is_some(){Some(&cc)}else{None})?;
        let (policy,report)=Self::finish_joint(id,true,&d,&c,Some(&cd),Some(&cc),prior.is_some());
        let snapshot=rank_generation_snapshot(scope,id,&cd,&cc,&d,&c);
        Ok((policy,report,snapshot))
    }
    fn finish_joint(id:&str,has_rank:bool,d:&JointRun,c:&JointRun,
        control_d:Option<&JointRun>,control_c:Option<&JointRun>,reopened:bool)->(String,String){
        let totals=joint_totals(&d.groups);
        let proposed=(1..JOINT_MODES).filter(|&i|joint_admissible(&d.groups,i)&&
            control_d.map_or(true,|g|i>=4&&semantic_improves(&g.groups,&d.groups,i)))
            .min_by_key(|&i|(totals[i].repeated_prompts,totals[i].repeated_grams,
                std::cmp::Reverse(totals[i].supported_pairs),std::cmp::Reverse(totals[i].unique),i));
        let selected=proposed.filter(|&i|joint_admissible(&c.groups,i)&&
            control_c.map_or(true,|g|semantic_improves(&g.groups,&c.groups,i))).unwrap_or(0);
        let (mode,structural)=joint_mode(selected);
        let tag=if has_rank{"X369PNFSEMANTIC1"}else{"X369PNFROLLOUT1"};
        let policy=format!("{tag} {id} {selected}\n");
        let controls=match (control_d,control_c){
            (Some(d),Some(c))=>format!("{{\"discovery\":{},\"confirmation\":{}}}",d.receipt_json(),c.receipt_json()),
            _=>"null".to_owned(),
        };
        let report=format!("{{\"schema\":\"x369.pnf-joint-acquisition.v1\",\"proposed\":{},\"selected\":{selected},\"horizon\":{},\"structural\":{structural},\"semantic_candidate\":{},\"semantic_admitted\":{},\"rank_generation_reopened\":{reopened},\"same_horizon_controls\":{controls},\"discovery_work\":{},\"confirmation_work\":{},\"discovery\":{},\"confirmation\":{},\"discovery_trial_receipt\":{},\"confirmation_trial_receipt\":{}}}",
            proposed.unwrap_or(0),HORIZONS[mode],has_rank,has_rank&&selected>=4,d.work,c.work,
            joint_group_json(&d.groups),joint_group_json(&c.groups),d.receipt_json(),c.receipt_json());
        (policy,report)
    }
    pub fn report_acquired_joint(base:&EventModel,model:&ContextResidual,a:&ArchitectureResidual,dev:&Source,
        raw:&str,id:&str,b:Budget)->Result<String,&'static str>{
        Self::report_joint_inner(base,model,a,dev,raw,id,b,None)
    }
    pub fn report_acquired_semantic(base:&EventModel,model:&ContextResidual,a:&ArchitectureResidual,dev:&Source,
        raw:&str,id:&str,b:Budget,rank:&PnfRank)->Result<String,&'static str>{
        if rank.vocab!=dev.vocab{return Err("PNF rank vocabulary");}
        Self::report_joint_inner(base,model,a,dev,raw,id,b,Some(rank))
    }
    fn report_joint_inner(base:&EventModel,model:&ContextResidual,a:&ArchitectureResidual,dev:&Source,
        raw:&str,id:&str,b:Budget,rank:Option<&PnfRank>)->Result<String,&'static str>{
        let mut it=raw.split_whitespace();
        let tag=if rank.is_some(){"X369PNFSEMANTIC1"}else{"X369PNFROLLOUT1"};
        if !snapshot_identity(id)||it.next()!=Some(tag)||it.next()!=Some(id){return Err("joint rollout identity");}
        let selected:usize=number(&mut it)?;
        if selected>=JOINT_MODES||it.next().is_some()||dev.vocab!=model.vocab{return Err("joint rollout policy");}
        let (mode,structural)=joint_mode(selected);
        let view=View{semantic:rank,counts:&model.counts,model:&base.model,routes:&model.routes,weld:Some(base),
            architecture:Some((a,model)),structural,fit_architecture:None};
        let mut work=0;let mut total=Metrics::default();let mut samples=Vec::new();
        for (_,row) in dev.rows.iter().take(PROMPTS){
            let n=row.len().saturating_sub(1).min(4);if n==0{return Err("joint learned prompt");}
            let (y,m)=run(&view,&row[..n],&row[n..],STEPS,mode,&mut work,b)?;total.add(m);
            if samples.len()<8{samples.push(format!("{{\"prompt_ids\":{:?},\"tokens\":{:?}}}",&row[..n],y));}
        }
        Ok(format!("{{\"schema\":\"x369.pnf-joint-learned.v1\",\"selected\":{selected},\"horizon\":{},\"structural\":{structural},\"work\":{work},\"metrics\":{},\"samples\":[{}]}}",
            HORIZONS[mode],total.json(),samples.join(",")))
    }
    // Frozen factorial evaluation. Policy was acquired against context, NOT
    // reselected on development. Structural ordering is a separate control.
    pub fn joint_report(&self,base:&EventModel,model:&ContextResidual,a:&ArchitectureResidual,dev:&Source,b:Budget)
        ->Result<String,&'static str>{
        let mut work=0;let (tokens,prior,exact)=a.teacher_exact(base,model,dev,&mut work,b)?;
        let teacher_work=work;
        let mut totals=[Metrics::default();5];let mut costs=[0usize;5];let mut samples=Vec::new();
        for (_,row) in dev.rows.iter().take(PROMPTS){
            let n=row.len().saturating_sub(1).min(4);if n==0{return Err("joint rollout prompt");}
            let mut outputs=Vec::new();
            for i in 0..5{
                let view=View{semantic:None,counts:&model.counts,model:&base.model,routes:&model.routes,weld:Some(base),
                    architecture:if i>=2{Some((a,model))}else{None},structural:i==4,fit_architecture:None};
                let policy=if i==0||i==2{0}else{self.selected};let before=work;
                let (y,m)=run(&view,&row[..n],&row[n..],STEPS,policy,&mut work,b)?;
                costs[i]+=work-before;totals[i].add(m);outputs.push(y);
            }
            if samples.len()<8{samples.push(format!("{{\"prompt_ids\":{:?},\"context\":{:?},\"context_rollout\":{:?},\"architecture\":{:?},\"architecture_rollout\":{:?},\"structural_rollout\":{:?}}}", &row[..n],outputs[0],outputs[1],outputs[2],outputs[3],outputs[4]));}
        }
        Ok(format!("{{\"schema\":\"x369.pnf-joint-rollout.v1\",\"horizon\":{},\"teacher_tokens\":{tokens},\"context_exact\":{prior},\"architecture_exact\":{exact},\"teacher_work\":{teacher_work},\"work\":{:?},\"total_work\":{work},\"context\":{},\"context_rollout\":{},\"architecture\":{},\"architecture_rollout\":{},\"structural_rollout\":{},\"samples\":[{}]}}",HORIZONS[self.selected],costs,totals[0].json(),totals[1].json(),totals[2].json(),totals[3].json(),totals[4].json(),samples.join(",")))
    }
    pub fn report(&self,base:&EventModel,model:&ContextResidual,dev:&Source,b:Budget)->Result<String,&'static str>{
        if dev.vocab!=model.vocab{return Err("rollout development vocabulary");}
        let empty=BTreeMap::new();
        let baseline=View{semantic:None,counts:&model.counts,model:&base.model,routes:&empty,weld:Some(base),architecture:None,structural:false,fit_architecture:None};
        let view=View{semantic:None,counts:&model.counts,model:&base.model,routes:&model.routes,weld:Some(base),architecture:None,structural:false,fit_architecture:None};
        let mut work=0;let mut totals=[Metrics::default();3];let mut samples=Vec::new();
        for (_,row) in dev.rows.iter().take(PROMPTS){
            let n=row.len().saturating_sub(1).min(4);
            if n==0{return Err("rollout development prompt");}
            let prompt=&row[..n];let target=&row[n..];
            let (a,m)=run(&baseline,prompt,target,STEPS,0,&mut work,b)?;totals[0].add(m);
            let (z,m)=run(&view,prompt,target,STEPS,0,&mut work,b)?;totals[1].add(m);
            let (y,m)=run(&view,prompt,target,STEPS,self.selected,&mut work,b)?;totals[2].add(m);
            if samples.len()<8{samples.push(format!("{{\"prompt_ids\":{:?},\"baseline\":{:?},\"context\":{:?},\"tokens\":{:?}}}",prompt,a,z,y));}
        }
        // Same frozen teacher-forced classifier; report separately
        // rather than implying the repaired policy has +94 exact hits.
        let mut exact=0u64;let mut tokens=0u64;let mut signed=Signed::default();
        visit(dev,None,|_,state,y|{
            let (a,z,_)=model.read(base,state,&mut work,b)?;
            exact+=(z==y) as u64;tokens+=1;signed.add(a,z,y);Ok(())
        })?;
        Ok(format!("{{\"schema\":\"x369.context-rollout-quality.v1\",\"selected\":{},\"horizon\":{},\"teacher_forced_exact\":{exact},\"teacher_forced_tokens\":{tokens},\"teacher_forced_gain\":{},\"teacher_forced_loss\":{},\"baseline\":{},\"context\":{},\"rollout\":{},\"samples\":[{}]}}",
            self.selected,HORIZONS[self.selected],signed.gain,signed.loss,totals[0].json(),totals[1].json(),totals[2].json(),samples.join(",")))
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn x369_rollout_repeat_trace_exact(){
        let mut t=Trace::default();let mut s=State::empty();
        let row=(0..24).map(|i|i%3).collect::<Vec<u32>>();
        let mut seen=BTreeSet::new();let mut count=0;
        for (i,&x) in row.iter().enumerate(){
            if i>=7{
                let repeated=!seen.insert(row[i-7..=i].to_vec());
                assert_eq!(t.repeats_next(s,x),repeated);
                count+=repeated as u64;
            }
            t.append(s,x);s.advance(x);
        }
        assert_eq!(t.repeats,count);assert!(t.recurrent(s));
        assert!(!t.repeats_next(s,4));
    }
    #[test]
    fn x369_rollout_admission_is_group_relative(){
        let raw=Metrics{prompts:1,tokens:128,repeated_prompts:1,repeated_grams:8,supported_pairs:100,prefix_tokens:16,prefix_hits:3,..Metrics::default()};
        let repaired=Metrics{repeated_prompts:0,repeated_grams:0,..raw};
        let mut groups=BTreeMap::from([(0,[raw,repaired,raw,raw]),(5,[raw,repaired,raw,raw])]);
        assert!(admissible(&groups,1));assert!(!admissible(&groups,2));
        groups.get_mut(&5).unwrap()[1].supported_pairs=0;
        assert!(!admissible(&groups,1));
        groups.remove(&5);assert!(!admissible(&groups,1));
    }
    #[test]
    fn x369_rollout_joint_credit_requires_confirmation_and_diversity(){
        let raw=Metrics{prompts:1,tokens:128,repeated_prompts:1,repeated_grams:8,unique:20,supported_pairs:100,prefix_tokens:16,prefix_hits:3,..Metrics::default()};
        let repaired=Metrics{repeated_prompts:0,repeated_grams:0,unique:21,..raw};
        let mut g=JointGroups::new();
        for k in [1,4]{let mut ms=[raw;JOINT_MODES];ms[5]=repaired;g.insert(k,ms);}
        assert!(joint_admissible(&g,5));assert_eq!(joint_mode(5),(2,true));
        g.get_mut(&4).unwrap()[5].unique=0;assert!(!joint_admissible(&g,5));
        g.remove(&4);assert!(!joint_admissible(&g,5));
    }
    #[test]
    fn x369_rollout_rank_cache_and_prompt_eviction(){
        let rank=PnfRank{vocab:8,counts:BTreeMap::from([((1,2,3),4)])};
        assert!(reads_unchanged(Some(&rank),&BTreeMap::from([((1,2,3),4),((2,3,4),0)])));
        assert!(!reads_unchanged(Some(&rank),&BTreeMap::from([((1,2,3),0)])));
        let row=vec![0,1,2,3,4,5];
        let mut s=Source{vocab:8,rows:vec![(0,row.clone()),(0,row.clone()),(5,row.clone())]};
        let before=balanced_indexed(&s,0,3).iter().map(|(g,o,_)|(*g,*o)).collect::<Vec<_>>();
        s.rows.push((10,row));
        let after=balanced_indexed(&s,0,3).iter().map(|(g,o,_)|(*g,*o)).collect::<Vec<_>>();
        assert_eq!(before,vec![(0,0),(5,0),(0,1)]);
        assert_eq!(after,vec![(0,0),(5,0),(10,0)]);
    }
    #[test]
    fn x369_rollout_rank_generation_credit_roundtrip_and_refusal(){
        let b=Budget{cells:10000,work:100000,scope:16};
        let train=Source{vocab:8,rows:vec![(0,vec![0,1,2,3,4,5]),(1,vec![1,2,3,4,5,6])]};
        let mk=|which,control|{
            let mut run=JointRun{groups:JointGroups::new(),work:0,logical_work:0,reused:0,trials:BTreeMap::new()};
            for (g,o,row) in balanced_indexed(&train,which,PROMPTS){
                let metrics=Metrics{prompts:1,tokens:STEPS as u64,unique:4,prefix_tokens:2,..Metrics::default()};
                let outcomes=(0..JOINT_MODES).map(|i|TrialOutcome{metrics,reads:if i>=4{
                    BTreeMap::from([((1,2,3),if control{0}else{4}),((2,3,4),0)])
                }else{BTreeMap::new()},work:STEPS,reused:false}).collect();
                run.groups.insert(g,[metrics;JOINT_MODES]);
                run.trials.insert((g,o),PromptTrial{source_tokens:row.to_vec(),outcomes});
            }
            run
        };
        let (cd,cc,d,c)=(mk(0,true),mk(1,true),mk(0,false),mk(1,false));
        let scope="a".repeat(64);let id="b".repeat(64);
        let raw=rank_generation_snapshot(&scope,&id,&cd,&cc,&d,&c);
        let (cd2,cc2,d2,c2)=restore_rank_generation(&raw,&scope,&id,&train,b).unwrap();
        assert_eq!(rank_generation_snapshot(&scope,&id,&cd2,&cc2,&d2,&c2),raw);
        assert_eq!(d.groups,d2.groups);
        assert!(restore_rank_generation(&raw,&id,&id,&train,b).is_err());
        assert!(restore_rank_generation(&format!("{raw}extra\n"),&scope,&id,&train,b).is_err());
        let mut changed=train.clone();changed.rows[0].1[0]=7;
        assert!(restore_rank_generation(&raw,&scope,&id,&changed,b).is_err());
        assert!(restore_rank_generation(&raw.replacen("R 1 2 3 0","R 1 2 3 1",1),&scope,&id,&train,b).is_err());
        let new=PnfRank{vocab:8,counts:BTreeMap::from([((1,2,3),4),((6,6,6),1)])};
        assert!(reads_unchanged(Some(&new),&d2.trials[&(0,0)].outcomes[4].reads));
        let mut new=new;new.counts.insert((2,3,4),1);
        assert!(!reads_unchanged(Some(&new),&d2.trials[&(0,0)].outcomes[4].reads));
    }
    #[test]
    fn x369_rollout_rank_generation_warm_cold_parity(){
        let b=Budget{cells:100000,work:100000000,scope:16};
        // Six source groups for each held role, plus fit-only rows.
        let train=Source{vocab:8,rows:(0..30).map(|g|{
            let row=(0..32).map(|i|((i%4)+(g%2)*((i/8)%2))%8).collect();
            (g,row)
        }).collect()};
        let base=EventModel::learn_weld(&train,b).unwrap();
        let cc=ContextCredit::from_source(&train,b).unwrap();
        let context=cc.learn(&base,b).unwrap();
        let ac=ArchitectureCredit::from_source(&train,b).unwrap();
        let arch=ac.learn(&base,&context,&cc,b).unwrap();
        let id="a".repeat(64);let scope="b".repeat(64);
        let a=PnfRank{vocab:8,counts:BTreeMap::from([((0,1,2),3),((1,2,3),5)])};
        let z=PnfRank{vocab:8,counts:BTreeMap::from([((0,1,2),3),((1,2,4),7)])};
        let (_,_,old)=RolloutPolicy::acquire_semantic_continue(&base,&context,&cc,&arch,&ac,&train,&id,b,&a,&scope,None).unwrap();
        let (wp,wr,warm)=RolloutPolicy::acquire_semantic_continue(&base,&context,&cc,&arch,&ac,&train,&id,b,&z,&scope,Some(&old)).unwrap();
        let (cp,_,cold)=RolloutPolicy::acquire_semantic_continue(&base,&context,&cc,&arch,&ac,&train,&id,b,&z,&scope,None).unwrap();
        assert_eq!(wp,cp);assert_eq!(warm,cold);
        assert!(wr.contains("\"rank_generation_reopened\":true"));
        let (_,_,same)=RolloutPolicy::acquire_semantic_continue(&base,&context,&cc,&arch,&ac,&train,&id,b,&z,&scope,Some(&warm)).unwrap();
        assert_eq!(same,warm);
    }
    #[test]
    fn x369_rollout_semantic_requires_paired_gain(){
        let raw=Metrics{prompts:1,tokens:128,repeated_prompts:1,repeated_grams:8,unique:20,supported_pairs:100,prefix_tokens:16,prefix_hits:3,..Metrics::default()};
        let improved=Metrics{repeated_prompts:0,repeated_grams:0,..raw};
        let a=BTreeMap::from([(0,[raw;JOINT_MODES]),(5,[raw;JOINT_MODES])]);
        let mut z=a.clone();z.get_mut(&0).unwrap()[4]=improved;z.get_mut(&5).unwrap()[4]=improved;
        assert!(semantic_improves(&a,&z,4));
        assert!(!semantic_improves(&a,&a,4));assert!(!semantic_improves(&a,&z,1));
        z.get_mut(&5).unwrap()[4].unique=0;assert!(!semantic_improves(&a,&z,4));
    }
    #[test]
    fn x369_rollout_pnf_rank_scope_and_missing(){
        let id="a".repeat(64);
        let raw=format!("X369PNFRANK1 {id} 8 1\n2 3 4 5\n");
        let rank=PnfRank::restore(&raw,&id).unwrap();
        let mut s=State::empty();s.advance(2);s.advance(3);
        assert_eq!(rank.score(s,4),5);assert_eq!(rank.score(s,5),0);
        assert!(PnfRank::restore(&raw,&"b".repeat(64)).is_err());
        assert!(PnfRank::restore(&format!("{raw}2 3 4 5\n"),&id).is_err());
    }
    #[test]
    fn x369_rollout_policy_persistence(){
        let id="a".repeat(64);let p=RolloutPolicy{selected:2};
        assert_eq!(RolloutPolicy::restore(&p.snapshot(&id).unwrap(),&id).unwrap(),p);
        assert!(RolloutPolicy::restore(&format!("X369ROLLOUT1 {id} 4"),&id).is_err());
    }
}
