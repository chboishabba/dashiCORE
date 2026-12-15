//! Multi-horizon residual context acquisition for the categorical LILA weld.
//! Original Leech-LILA: Anatolii Kornienko, DOI 10.5281/zenodo.18784424.
//! DASHI extension: original target distributions, disjoint signed
//! acquisition, and suffix-idle intervention. No continuous GELU equivalence.
use super::*;

#[path="x369_context_rollout.rs"]
mod context_rollout;
pub use context_rollout::{RolloutPolicy,PnfRank};
#[path="x369_context_architecture.rs"]
mod context_architecture;
pub use context_architecture::{ArchitectureResidual,ArchitectureCredit};

const L:usize=16;
const DEPTHS:[usize;10]=[1,2,3,4,5,6,7,8,12,16];
type Context=[u32;L];
type Route=[u8;5];
type Tables=BTreeMap<Context,Counts>;
const METHODS:usize=4;

#[derive(Clone,Copy)]
struct State{long:Context,event:EventState}
impl State{
    fn empty()->Self{Self{long:[MISSING;L],event:EventState::empty()}}
    fn advance(&mut self,x:u32){self.long.rotate_right(1);self.long[0]=x;self.event.advance(x);}
    fn key(&self,d:usize)->Context{let mut k=self.long;k[d..].fill(MISSING);k}
    fn depth(&self)->usize{self.long.iter().take_while(|&&x|x!=MISSING).count()}
    // Held route acquisition only consumes suffix/geometry in the fit
    // shadow. The evicted banks are not consulted in this receiver.
    fn held(long:Context)->Self{
        Self{long,event:EventState{h:History(std::array::from_fn(|i|long[i])),bank:[MISSING;BANKS]}}
    }
}
fn visit(s:&Source,role_filter:Option<usize>,mut f:impl FnMut(u32,State,u32)->Result<(),&'static str>)->Result<(),&'static str>{
    if !(2..=65536).contains(&s.vocab)||s.rows.is_empty(){return Err("context source");}
    for (g,row) in &s.rows{
        if row.len()<2||row.iter().any(|&x|x>=s.vocab){return Err("context original source row");}
        if role_filter.is_some_and(|k|role(*g)!=k){continue;}
        let mut state=State::empty();
        for p in row.windows(2){state.advance(p[0]);f(*g,state,p[1])?;}
    }
    Ok(())
}
fn insert(t:&mut Tables,state:State,y:u32,n:u64,cells:&mut usize,b:Budget)->Result<(),&'static str>{
    let depth_available=state.depth();
    for d in DEPTHS.into_iter().filter(|&d|d<=depth_available){
        let c=t.entry(state.key(d)).or_default();
        if !c.contains_key(&y){*cells=cells.checked_add(1).ok_or("context cells overflow")?;}
        if *cells>b.cells{return Err("context distinct target cells budget");}
        add_weight(c,y,n);
    }
    Ok(())
}

#[derive(Clone,Copy)]
struct Candidates{key:Route,ids:[u32;METHODS]}
fn candidates(t:&Tables,geometry:Option<&Model>,state:State,base:u32,depth:usize,support:u64,work:&mut usize,cap:usize)
    ->Result<Candidates,&'static str>{
    let mut deep=(base,0usize,0u64);
    // Highest regularized empirical margin, compared exactly as ratios.
    let mut confident=(base,0u64,1u64,0usize);
    // The whole target distribution is pooled across the declared
    // context horizons, with exact integer normalization. No vocabulary
    // expansion, no sampled alternative, and no future token is read.
    let mut pooled=BTreeMap::<u32,u128>::new();
    let depth_available=state.depth();
    for d in DEPTHS.into_iter().filter(|&d|d<=depth_available){
        let Some(c)=t.get(&state.key(d)) else{continue;};
        *work=work.checked_add(c.len()+1).ok_or("context work overflow")?;
        if *work>cap{return Err("context candidate work budget");}
        let mass=c.values().sum::<u64>();
        if mass<2{continue;}
        let (winner,top)=mode(c).ok_or("context empty bin")?;
        let second=c.iter().filter(|(&y,_)|y!=winner).map(|(_,n)|*n).max().unwrap_or(0);
        deep=(winner,d,mass);
        let gap=top-second;let denom=mass+2;
        let left=gap as u128*confident.2 as u128;
        let right=confident.1 as u128*denom as u128;
        if left>right||(left==right&&d>confident.3){confident=(winner,gap,denom,d);}
        for (&y,&n) in c{
            let q=(n as u128)*(d as u128)*(1u128<<20)/(denom as u128);
            *pooled.entry(y).or_default()+=q;
        }
    }
    let mix=pooled.iter().map(|(&y,&n)|(y,n)).max_by_key(|&(y,n)|(n,std::cmp::Reverse(y))).map_or(base,|x|x.0);
    // Actual learned geometry leaf of the corresponding fit-only or
    // full weld model. Lift its complete target distribution rather
    // than averaging its already collapsed modal output.
    let mut geom_support=0u64;
    if let Some(m)=geometry{
        if let Some(r)=m.refined.get(&state.event.h.key()){
            if let Some(c)=r.bins.get(&r.feature.value(state.event.h,&m.pack)){
                let mass=c.values().sum::<u64>();
                if mass>=2{
                    geom_support=mass;
                    *work=work.checked_add(c.len()+1).ok_or("context geometry work overflow")?;
                    if *work>cap{return Err("context geometry work budget");}
                    // Actual receptive horizon of the selected feature;
                    // the pair family reads two cross-site trits at lags 2,3.
                    let horizon=match r.feature{Feature::Token(l)|Feature::Digit(l,_)=>l+1,Feature::Pair(..)=>4};
                    for (&y,&n) in c{
                        let q=(n as u128)*(horizon as u128)*(1u128<<20)/((mass+2) as u128);
                        *pooled.entry(y).or_default()+=q;
                    }
                }
            }
        }
    }
    let fused=pooled.into_iter().max_by_key(|&(y,n)|(n,std::cmp::Reverse(y))).map_or(base,|x|x.0);
    Ok(Candidates{key:[depth as u8,support_bucket(support),deep.1 as u8,support_bucket(deep.2),support_bucket(geom_support)],
        ids:[deep.0,confident.0,mix,fused]})
}
// Cheap rejection before constructing any pooled target distribution.
// This is also the exact key used during independent acquisition.
fn route_probe(t:&Tables,model:&Model,state:State,depth:usize,support:u64)
    ->(Route,Option<u32>){
    let available=state.depth();
    let mut deepest=(0usize,0u64,None);
    for d in DEPTHS.into_iter().rev().filter(|&d|d<=available){
        if let Some(c)=t.get(&state.key(d)){
            let n=c.values().sum::<u64>();
            if n>=2{deepest=(d,n,mode(c).map(|x|x.0));break;}
        }
    }
    let geom=model.refined.get(&state.event.h.key())
        .and_then(|r|r.bins.get(&r.feature.value(state.event.h,&model.pack)))
        .map_or(0,|c|c.values().sum::<u64>());
    ([depth as u8,support_bucket(support),deepest.0 as u8,support_bucket(deepest.1),
        support_bucket(if geom>=2{geom}else{0})],deepest.2)
}
fn choose_route(scores:&[Signed;METHODS])->Option<usize>{
    scores.iter().enumerate().filter(|(_,s)|s.admits())
        .max_by_key(|(i,s)|(s.gain-s.loss,std::cmp::Reverse(*i))).map(|(i,_)|i)
}

/// Complete deployable native sidecar for a single admitted base weld.
/// Counts store all observed competing targets; acquired routes are
/// frozen after independent training-group confirmation.
pub struct ContextResidual{
    vocab:u32,counts:Tables,routes:BTreeMap<Route,u8>,mass:usize,cells:usize,
    proposed:usize,confirm_gain:u64,confirm_loss:u64,
}
/// Retained original learning evidence: additive fit-role target counts
/// and weighted discovery/confirmation contexts. No old fit rows need
/// be replayed after a disjoint-source extension. Route reacquisition
/// intentionally re-evaluates retained held contexts against the new shadow.
pub struct ContextCredit{
    vocab:u32,fit:Tables,fit_cells:usize,fit_mass:usize,mass:usize,
    groups:BTreeSet<u32>,held:BTreeMap<(u32,Context,u32),u64>,
}
impl ContextCredit{
    pub fn from_source(s:&Source,b:Budget)->Result<Self,&'static str>{
        if b.scope<L{return Err("context credit scope");}
        let mut z=Self{vocab:s.vocab,fit:Tables::new(),fit_cells:0,fit_mass:0,mass:0,
            groups:BTreeSet::new(),held:BTreeMap::new()};
        visit(s,None,|g,state,y|{
            z.mass=z.mass.checked_add(1).filter(|&n|n<=2_000_000).ok_or("context credit mass")?;
            z.groups.insert(g);
            if role(g)==2{
                z.fit_mass+=1;insert(&mut z.fit,state,y,1,&mut z.fit_cells,b)?;
            }else{*z.held.entry((g,state.long,y)).or_default()+=1;}
            if z.fit_cells+z.held.len()>b.cells{return Err("context retained credit cells");}
            Ok(())
        })?;
        Ok(z)
    }
    pub fn merged(mut self,delta:Self,b:Budget)->Result<Self,&'static str>{
        if self.vocab!=delta.vocab||delta.groups.iter().any(|g|self.groups.contains(g)){
            return Err("context credit source overlap");
        }
        self.mass=self.mass.checked_add(delta.mass).filter(|&n|n<=2_000_000).ok_or("context credit extension mass")?;
        self.fit_mass+=delta.fit_mass;
        for (key,c) in delta.fit{
            let out=self.fit.entry(key).or_default();
            for (y,n) in c{
                if !out.contains_key(&y){self.fit_cells+=1;}
                add_weight(out,y,n);
            }
        }
        self.held.extend(delta.held);self.groups.extend(delta.groups);
        if self.fit_cells+self.held.len()>b.cells{return Err("context extension cells");}
        Ok(self)
    }
    pub fn learn(&self,base:&EventModel,b:Budget)->Result<ContextResidual,&'static str>{
        let shadow=base.event_shadow.as_ref().ok_or("context needs confirmed weld shadow")?;
        if base.fusion.is_none()||self.vocab as usize!=base.model.pack.len()||b.scope<L{
            return Err("context base weld identity");
        }
        let roles:[usize;3]=std::array::from_fn(|k|self.groups.iter().filter(|&&g|role(g)==k).count());
        if roles.iter().any(|&n|n<2)||base.confirmed.as_ref().map(|a|a.asset_counts)!=Some(roles){
            return Err("context needs matching original training roles");
        }
        let mut discovery=BTreeMap::<Route,[Signed;METHODS]>::new();
        let mut work=self.mass.checked_mul(DEPTHS.len()).ok_or("context acquisition work")?;
        if work>b.work{return Err("context acquisition work budget");}
        for (&(g,long,y),&weight) in &self.held{
            if role(g)!=0{continue;}
            let state=State::held(long);let (a,d,n)=shadow.suffix_evidence(state.event.h);
            let c=candidates(&self.fit,Some(shadow),state,a,d,n,&mut work,b.work)?;
            let scores=discovery.entry(c.key).or_default();
            for i in 0..METHODS{scores[i].add_weight(a,c.ids[i],y,weight);}
        }
        let proposals=discovery.iter().filter_map(|(&k,s)|choose_route(s).map(|i|(k,i))).collect::<BTreeMap<_,_>>();
        let mut confirmation=BTreeMap::<Route,BTreeMap<u32,Signed>>::new();
        for (&(g,long,y),&weight) in &self.held{
            if role(g)!=1{continue;}
            let state=State::held(long);let (a,d,n)=shadow.suffix_evidence(state.event.h);
            let c=candidates(&self.fit,Some(shadow),state,a,d,n,&mut work,b.work)?;
            if let Some(&i)=proposals.get(&c.key){
                confirmation.entry(c.key).or_default().entry(g).or_default().add_weight(a,c.ids[i],y,weight);
            }
        }
        let mut routes=BTreeMap::new();let mut confirm_gain=0;let mut confirm_loss=0;
        for (key,groups) in confirmation{
            let (ok,credit)=confirm_leaf(&groups);
            if ok{
                routes.insert(key,proposals[&key] as u8);
                confirm_gain+=credit.gain;confirm_loss+=credit.loss;
            }
        }
        // No fit-row replay: add the counted held observations only,
        // after the route has been frozen.
        let mut counts=self.fit.clone();let mut cells=self.fit_cells;
        for (&(_,long,y),&weight) in &self.held{
            insert(&mut counts,State::held(long),y,weight,&mut cells,b)?;
        }
        Ok(ContextResidual{vocab:self.vocab,counts,routes,mass:self.mass,cells,
            proposed:proposals.len(),confirm_gain,confirm_loss})
    }
    pub fn snapshot(&self,id:&str)->Result<Vec<u8>,&'static str>{
        let fit=encode_model(id,self.vocab,&self.fit,&BTreeMap::new(),self.fit_mass,self.fit_cells,0,0,0)?;
        let mut out=format!("X369CONTEXTCREDIT1 {id} {} {} {} {} {}\n",self.vocab,self.mass,self.groups.len(),self.held.len(),fit.len()).into_bytes();
        out.extend(fit);
        for &g in &self.groups{out.extend(g.to_le_bytes());}
        for (&(g,long,y),&n) in &self.held{
            let d=long.iter().take_while(|&&x|x!=MISSING).count();
            out.extend(g.to_le_bytes());out.push(d as u8);
            for &x in &long[..d]{out.extend((x as u16).to_le_bytes());}
            out.extend((y as u16).to_le_bytes());out.extend((n as u32).to_le_bytes());
        }
        Ok(out)
    }
    pub fn restore(raw:&[u8],id:&str,b:Budget)->Result<Self,&'static str>{
        let nl=raw.iter().position(|&x|x==b'\n').filter(|&n|n<256).ok_or("context credit header")?;
        let mut it=std::str::from_utf8(&raw[..nl]).map_err(|_|"context credit header")?.split_whitespace();
        if !snapshot_identity(id)||it.next()!=Some("X369CONTEXTCREDIT1")||it.next()!=Some(id){
            return Err("context credit identity");
        }
        let vocab:u32=number(&mut it)?;let mass:usize=number(&mut it)?;let ng:usize=number(&mut it)?;
        let nh:usize=number(&mut it)?;let bytes:usize=number(&mut it)?;
        let mut body=&raw[nl+1..];
        if it.next().is_some()||mass==0||mass>2_000_000||ng==0||ng>mass||nh>mass||bytes>body.len(){
            return Err("context credit extent");
        }
        let fit=ContextResidual::restore(&body[..bytes],id,b)?;body=&body[bytes..];
        if fit.vocab!=vocab||!fit.routes.is_empty()||fit.proposed!=0||fit.confirm_gain!=0||fit.confirm_loss!=0||
            fit.cells+nh>b.cells||fit.mass>mass{return Err("context credit fit carrier");}
        let mut groups=BTreeSet::new();
        for _ in 0..ng{
            let g=u32::from_le_bytes(take(&mut body)?);
            if !groups.insert(g){return Err("context duplicate group");}
        }
        let mut held=BTreeMap::new();let mut total=fit.mass;
        for _ in 0..nh{
            let g=u32::from_le_bytes(take(&mut body)?);let d=take::<1>(&mut body)?[0] as usize;
            if !groups.contains(&g)||role(g)==2||d==0||d>L{return Err("context credit held domain");}
            let mut long=[MISSING;L];
            for x in &mut long[..d]{*x=u16::from_le_bytes(take(&mut body)?) as u32;if *x>=vocab{return Err("context credit held token");}}
            let y=u16::from_le_bytes(take(&mut body)?) as u32;let n=u32::from_le_bytes(take(&mut body)?) as usize;
            if y>=vocab||n==0||held.insert((g,long,y),n as u64).is_some(){return Err("context credit held cell");}
            total=total.checked_add(n).filter(|&x|x<=mass).ok_or("context credit held mass")?;
        }
        if total!=mass||!body.is_empty(){return Err("context credit coverage");}
        Ok(Self{vocab,fit:fit.counts,fit_cells:fit.cells,fit_mass:fit.mass,mass,groups,held})
    }
}
fn take<const N:usize>(body:&mut &[u8])->Result<[u8;N],&'static str>{
    if body.len()<N{return Err("context checkpoint truncated");}
    let (a,z)=body.split_at(N);*body=z;Ok(a.try_into().unwrap())
}
fn encode_model(id:&str,vocab:u32,counts:&Tables,routes:&BTreeMap<Route,u8>,mass:usize,cells:usize,
    proposed:usize,confirm_gain:u64,confirm_loss:u64)->Result<Vec<u8>,&'static str>{
    if !snapshot_identity(id){return Err("context checkpoint identity");}
    let mut out=format!("X369CONTEXT1 {id} {} {} {} {} {} {} {}\n",vocab,counts.len(),routes.len(),mass,cells,proposed,confirm_gain).into_bytes();
    out.extend(confirm_loss.to_le_bytes());
    for (key,c) in counts{
        let depth=key.iter().take_while(|&&x|x!=MISSING).count();
        out.push(depth as u8);
        for &x in &key[..depth]{out.extend((x as u16).to_le_bytes());}
        out.extend((c.len() as u32).to_le_bytes());
        for (&y,&n) in c{out.extend((y as u16).to_le_bytes());out.extend((n as u32).to_le_bytes());}
    }
    for (key,&method) in routes{out.extend(key);out.push(method);}
    Ok(out)
}
impl ContextResidual{
    pub fn learn(base:&EventModel,s:&Source,b:Budget)->Result<Self,&'static str>{
        ContextCredit::from_source(s,b)?.learn(base,b)
    }
    fn read(&self,base:&EventModel,state:State,work:&mut usize,b:Budget)->Result<(u32,u32,Option<usize>),&'static str>{
        let original=base.reference(state.event);
        let (suffix,d,n)=base.model.suffix_evidence(state.event.h);
        // Every non-suffix intervention remains owned by the existing
        // event/fusion/recursive weld; this is its residual consumer.
        if original!=suffix||self.routes.is_empty(){return Ok((original,original,None));}
        let (key,deep)=route_probe(&self.counts,&base.model,state,d,n);
        let Some(&i)=self.routes.get(&key)else{return Ok((original,original,None));};
        let y=if i==0{deep.unwrap_or(original)}else{
            let c=candidates(&self.counts,Some(&base.model),state,suffix,d,n,work,b.work)?;
            if c.key!=key{return Err("context route probe mismatch");}
            c.ids[i as usize]
        };
        Ok((original,y,if y!=original{Some(i as usize)}else{None}))
    }
    pub fn generate(&self,base:&EventModel,prompt:&[u32],steps:usize,b:Budget)->Result<Vec<u32>,&'static str>{
        if prompt.is_empty()||prompt.len()>4096||steps==0||steps>4096||prompt.iter().any(|&x|x>=self.vocab)||
            base.model.pack.len()!=self.vocab as usize{return Err("context generation scope");}
        let mut state=State::empty();for &x in prompt{state.advance(x);}
        let mut work=0;let mut out=Vec::with_capacity(steps);
        for _ in 0..steps{let (_,y,_)=self.read(base,state,&mut work,b)?;out.push(y);state.advance(y);}
        Ok(out)
    }
    pub fn report(&self,base:&EventModel,dev:&Source,b:Budget)->Result<String,&'static str>{
        if dev.vocab!=self.vocab||base.model.pack.len()!=self.vocab as usize{return Err("context evaluation vocabulary");}
        let mut work=0;let mut tokens=0u64;let mut exact=0u64;let mut baseline=0u64;
        let mut signed=Signed::default();let mut methods=[0u64;METHODS];
        visit(dev,None,|_,state,y|{
            let (a,z,m)=self.read(base,state,&mut work,b)?;
            tokens+=1;baseline+=(a==y) as u64;exact+=(z==y) as u64;
            signed.add(a,z,y);if let Some(i)=m{methods[i]+=1;}
            Ok(())
        })?;
        if exact+signed.loss!=baseline+signed.gain{return Err("context signed identity");}
        let mut repeat=[0usize;2];let mut unique=[0usize;2];let mut samples=Vec::new();
        for (_,row) in dev.rows.iter().take(64){
            let prompt=&row[..row.len().saturating_sub(1).min(4)];
            let generated=self.generate(base,prompt,128,b)?;
            let mut state=EventState::empty();for &x in prompt{state.advance(x);}
            let mut original=Vec::new();
            for _ in 0..128{let y=base.reference(state);original.push(y);state.advance(y);}
            for (i,out) in [&original,&generated].into_iter().enumerate(){
                let mut seen=BTreeSet::new();
                repeat[i]+=out.windows(8).any(|w|!seen.insert(w.to_vec())) as usize;
                unique[i]+=out.iter().copied().collect::<BTreeSet<_>>().len();
            }
            if samples.len()<8{samples.push(format!("{{\"prompt_ids\":{:?},\"baseline\":{:?},\"tokens\":{:?}}}",prompt,original,generated));}
        }
        Ok(format!("{{\"schema\":\"x369.history-context-residual-quality.v1\",\"tokens\":{tokens},\"baseline_exact\":{baseline},\"exact\":{exact},\"gain\":{},\"loss\":{},\"disagreements\":{},\"method_order\":[\"deepest\",\"margin\",\"context_pool\",\"geometry_pool\"],\"interventions_by_method\":{:?},\"training_mass\":{},\"target_cells\":{},\"contexts\":{},\"proposed_routes\":{},\"confirmed_routes\":{},\"confirmation_gain\":{},\"confirmation_loss\":{},\"prompt_count\":{},\"baseline_repeated_8gram_prompts\":{},\"repeated_8gram_prompts\":{},\"baseline_unique_token_sum\":{},\"unique_token_sum\":{},\"samples\":[{}]}}",
            signed.gain,signed.loss,signed.disagreements,methods,self.mass,self.cells,self.counts.len(),self.proposed,self.routes.len(),self.confirm_gain,self.confirm_loss,dev.rows.len().min(64),repeat[0],repeat[1],unique[0],unique[1],samples.join(",")))
    }
    // Compact deterministic binary checkpoint. All target counts and
    // route identities survive reopen; original base checkpoint remains
    // a separate required source-bound owner.
    pub fn snapshot(&self,id:&str)->Result<Vec<u8>,&'static str>{
        encode_model(id,self.vocab,&self.counts,&self.routes,self.mass,self.cells,self.proposed,self.confirm_gain,self.confirm_loss)
    }
    pub fn restore(raw:&[u8],id:&str,b:Budget)->Result<Self,&'static str>{
        let nl=raw.iter().position(|&x|x==b'\n').filter(|&n|n<256).ok_or("context header")?;
        let mut it=std::str::from_utf8(&raw[..nl]).map_err(|_|"context header")?.split_whitespace();
        if !snapshot_identity(id)||it.next()!=Some("X369CONTEXT1")||it.next()!=Some(id){return Err("context checkpoint identity");}
        let vocab:u32=number(&mut it)?;let contexts:usize=number(&mut it)?;let nr:usize=number(&mut it)?;
        let mass:usize=number(&mut it)?;let cells:usize=number(&mut it)?;let proposed:usize=number(&mut it)?;
        let confirm_gain:u64=number(&mut it)?;
        if it.next().is_some()||!(2..=65536).contains(&vocab)||mass==0||mass>2_000_000||
            contexts==0||contexts>cells||cells>b.cells||nr>proposed||proposed>9*5*17*5*5||b.scope<L{return Err("context checkpoint extent");}
        let mut body=&raw[nl+1..];let confirm_loss=u64::from_le_bytes(take(&mut body)?);
        let mut counts=Tables::new();let mut actual=0usize;let mut totals=[0u64;L+1];
        for _ in 0..contexts{
            let d=take::<1>(&mut body)?[0] as usize;
            if !DEPTHS.contains(&d){return Err("context checkpoint depth");}
            let mut key=[MISSING;L];
            for v in &mut key[..d]{*v=u16::from_le_bytes(take(&mut body)?) as u32;if *v>=vocab{return Err("context checkpoint token");}}
            let n=u32::from_le_bytes(take(&mut body)?) as usize;
            actual=actual.checked_add(n).filter(|&v|v<=cells).ok_or("context checkpoint target extent")?;
            if n==0||n>vocab as usize{return Err("context checkpoint empty/count");}
            let mut c=Counts::new();let mut bin=0u64;
            for _ in 0..n{
                let y=u16::from_le_bytes(take(&mut body)?) as u32;let w=u32::from_le_bytes(take(&mut body)?) as u64;
                if y>=vocab||w==0||w>mass as u64||c.insert(y,w).is_some(){return Err("context checkpoint target");}
                bin=bin.checked_add(w).ok_or("context mass overflow")?;
            }
            totals[d]=totals[d].checked_add(bin).filter(|&v|v<=mass as u64).ok_or("context checkpoint depth mass")?;
            if counts.insert(key,c).is_some(){return Err("context checkpoint duplicate key");}
        }
        let mut routes=BTreeMap::new();
        for _ in 0..nr{
            let k=take::<5>(&mut body)?;let i=take::<1>(&mut body)?[0];
            if k[0]>8||k[1]>4||k[2]>16||k[3]>4||k[4]>4||i as usize>=METHODS||routes.insert(k,i).is_some(){
                return Err("context checkpoint route");
            }
        }
        if actual!=cells||totals[1]!=mass as u64||!body.is_empty(){return Err("context checkpoint coverage");}
        Ok(Self{vocab,counts,routes,mass,cells,proposed,confirm_gain,confirm_loss})
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn x369_context_counted_horizons_and_checkpoint(){
        let b=Budget{cells:10000,work:100000,scope:16};
        let mut t=Tables::new();let mut cells=0;let mut s=State::empty();
        for x in 0..16{s.advance(x%3);}
        for _ in 0..5{insert(&mut t,s,2,1,&mut cells,b).unwrap();}
        insert(&mut t,s,1,1,&mut cells,b).unwrap();
        let mut w=0;let c=candidates(&t,None,s,0,0,0,&mut w,b.work).unwrap();
        assert_eq!(c.ids,[2,2,2,2]);assert_eq!(c.key[2],16);assert_eq!(cells,20);
        let model=ContextResidual{vocab:3,counts:t,routes:BTreeMap::from([(c.key,2)]),mass:6,cells,proposed:1,confirm_gain:8,confirm_loss:0};
        let id="a".repeat(64);let raw=model.snapshot(&id).unwrap();
        let z=ContextResidual::restore(&raw,&id,b).unwrap();
        assert_eq!(z.snapshot(&id).unwrap(),raw);
        assert!(ContextResidual::restore(&raw[..raw.len()-1],&id,b).is_err());
    }
    #[test]
    fn x369_context_credit_disjoint_merge_is_one_shot(){
        let b=Budget{cells:10000,work:100000,scope:16};
        let make=|range:std::ops::Range<u32>|Source{vocab:3,rows:range.map(|g|(g,(0..24).map(|i|(i+g)%3).collect())).collect()};
        let a=make(0..10);let z=make(10..20);let all=make(0..20);
        let id="b".repeat(64);
        let old=ContextCredit::from_source(&a,b).unwrap();
        let raw=old.snapshot(&id).unwrap();
        let old=ContextCredit::restore(&raw,&id,b).unwrap();
        let merged=old.merged(ContextCredit::from_source(&z,b).unwrap(),b).unwrap();
        assert_eq!(merged.snapshot(&id).unwrap(),ContextCredit::from_source(&all,b).unwrap().snapshot(&id).unwrap());
        assert!(merged.merged(ContextCredit::from_source(&a,b).unwrap(),b).is_err());
    }
    #[test]
    fn x369_context_discovery_ties_and_independent_refusal(){
        let a=Signed{gain:8,loss:0,disagreements:8};
        assert_eq!(choose_route(&[a,a,Signed::default(),Signed::default()]),Some(0));
        assert!(!confirm_leaf(&BTreeMap::from([(1,a)])).0);
        assert!(confirm_leaf(&BTreeMap::from([(1,a),(6,a)])).0);
    }
}
