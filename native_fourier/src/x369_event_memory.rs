//! Bounded learned event-memory extension of the qualified history F/T.
//! Original Leech-LILA: Anatolii Kornienko, DOI 10.5281/zenodo.18784424.
//! The trigger family is explicit, not a learned semantic embedding.
//! Backward selection acquires register/digit dependencies on train only.
use super::*;
use std::collections::BTreeMap;
#[path="x369_credit_index.rs"]
mod credit_index;
use credit_index::{CreditIndex,IndexBuilder,affected_rows};
const BANKS:usize=3;

#[derive(Clone,Copy,Debug,PartialEq,Eq,PartialOrd,Ord)]
struct EventState{h:History,bank:[u32;BANKS]}
impl EventState{
    fn empty()->Self{Self{h:History::empty(),bank:[MISSING;BANKS]}}
    fn advance(&mut self,x:u32){
        let old=self.h.0[H-1];
        if old!=MISSING{self.bank[(old%3) as usize]=old;}
        self.h.advance(x);
    }
    fn digit(&self,bank:usize,digit:usize)->u32{
        let x=self.bank[bank];
        if x==MISSING{3}else{x/3u32.pow(digit as u32)%3}
    }
}
#[derive(Clone,Copy,Debug,PartialEq,Eq,PartialOrd,Ord)]
struct EventObs{state:EventState,y:u32,g:u32,n:u64}
fn visit_events(s:&Source,mut visit:impl FnMut(EventObs)->Result<(),&'static str>)->Result<(),&'static str>{
    if !(2..=65536).contains(&s.vocab)||s.rows.is_empty(){return Err("event source domain");}
    let mut mass=0usize;
    for (g,r) in &s.rows{
        if r.len()<2||r.iter().any(|&x|x>=s.vocab){return Err("event source row");}
        mass=mass.checked_add(r.len()-1).filter(|&v|v<=2_000_000).ok_or("event source mass")?;
        let mut state=EventState::empty();
        for p in r.windows(2){state.advance(p[0]);visit(EventObs{state,y:p[1],g:*g,n:1})?;}
    }
    Ok(())
}
fn event_observations(s:&Source)->Result<Vec<EventObs>,&'static str>{
    let mut rows=Vec::new();
    visit_events(s,|r|{rows.push(r);Ok(())})?;Ok(rows)
}
/// Exact additive sufficient evidence for the CURRENT bounded history,
/// event and gate families. It does not retain arbitrary new historical
/// features; keep the original chronological ledger for such extensions.
/// Counts merge associatively, with original asset groups immutable.
pub struct EventCredit{
    vocab:u32,counts:BTreeMap<EventObs,u32>,mass:usize,
    groups:BTreeSet<u32>,fibres:BTreeSet<Key>,
    // Full, event-fit and fusion-shadow additive backoff marginals.
    marginals:[HistoryMarginal;3],
}
fn marginal_add(stats:&mut [HistoryMarginal;3],r:EventObs){
    let obs=Obs{h:r.state.h,y:r.y,g:r.g,n:r.n};
    stats[0].add(obs);
    if role(r.g)==2{stats[1].add(obs);}
    if !gate_held(r.g){stats[2].add(obs);}
}
fn fibre_bounds((p,x):Key)->(EventObs,EventObs){
    let bound=|v:u32|{
        let mut h=[v;H];h[0]=x;h[1]=p;
        EventObs{state:EventState{h:History(h),bank:[v;BANKS]},y:v,g:v,n:v as u64}
    };
    (bound(0),EventObs{n:u64::MAX,..bound(u32::MAX)})
}
impl EventCredit{
    pub fn from_source(s:&Source)->Result<Self,&'static str>{
        let mut mass=0usize;
        let mut counts=BTreeMap::<EventObs,u32>::new();
        let mut groups=BTreeSet::new();let mut fibres=BTreeSet::new();
        visit_events(s,|r|{mass+=1;groups.insert(r.g);fibres.insert(r.state.h.key());*counts.entry(r).or_default()+=1;Ok(())})?;
        if mass==0{return Err("event credit mass");}
        let mut marginals=std::array::from_fn(|_|HistoryMarginal::default());
        for (&r,&n) in &counts{marginal_add(&mut marginals,EventObs{n:n as u64,..r});}
        Ok(Self{vocab:s.vocab,counts,mass,groups,fibres,marginals})
    }
    fn extension_mass(&self,delta:&Self)->Result<usize,&'static str>{
        if self.vocab!=delta.vocab{return Err("event credit vocabulary");}
        if delta.groups.iter().any(|g|self.groups.contains(g)){return Err("event credit repeated group");}
        self.mass.checked_add(delta.mass).filter(|&n|n<=2_000_000).ok_or("event credit extent")
    }
    pub fn extend(&mut self,delta:Self)->Result<(),&'static str>{
        let mass=self.extension_mass(&delta)?;
        for (a,z) in self.marginals.iter_mut().zip(&delta.marginals){a.merge(z);}
        self.counts.extend(delta.counts);self.groups.extend(delta.groups);
        self.fibres.extend(delta.fibres);self.mass=mass;Ok(())
    }
    pub fn learn(&self,b:Budget)->Result<EventModel,&'static str>{
        if self.mass.saturating_mul(12)>b.cells{return Err("event credit cell budget");}
        // Count keys retain n=1; each working row carries its exact
        // multiplicity. Every fitted count and signed gate is weighted.
        // Keep logical mass charging for canonical checkpoint equality
        // with the expanded reference; no resource limit is relaxed.
        self.learn_with(b,&mut DiscoveryCredit::native())
    }
    fn learn_with(&self,b:Budget,device:&mut DiscoveryCredit<'_>)->Result<EventModel,&'static str>{
        if self.mass.saturating_mul(12)>b.cells{return Err("event credit cell budget");}
        let rows=self.counts.iter().map(|(&r,&n)|EventObs{n:n as u64,..r}).collect::<Vec<_>>();
        if rows.iter().map(|r|r.n).sum::<u64>()!=self.mass as u64{return Err("event credit mass mismatch");}
        let model=EventModel::learn_weld_with(self.vocab,&rows,b,device,None)?;
        device.finish()?;Ok(model)
    }
    /// Exact incremental full-model feature selection, conditional on
    /// the prior checkpoint being admitted against this exact credit.
    /// Only affected original pair ranges and additive marginals reopen.
    /// Do not mutate retained evidence until all native/device checks pass.
    pub fn extend_local(&mut self,delta:Self,prior:&EventModel,b:Budget)
        ->Result<(EventModel,usize,usize),&'static str>{
        let out=self.extend_local_with(&delta,prior,b,&mut DiscoveryCredit::native())?;
        self.extend(delta)?;Ok(out)
    }
    fn extend_local_with(&self,delta:&Self,prior:&EventModel,b:Budget,device:&mut DiscoveryCredit<'_>)
        ->Result<(EventModel,usize,usize),&'static str>{
        if prior.fusion.is_none()||prior.confirmed.is_none()||prior.event_shadow.is_none()||
            prior.fusion_shadow.is_none()||prior.model.pack.len()!=self.vocab as usize{
            return Err("local continuation prior model");
        }
        if self.fibres.len()!=prior.model.two.len()||self.fibres.iter().any(|k|!prior.model.two.contains_key(k)){
            return Err("local continuation prior fibre domain");
        }
        let affected=&delta.fibres;
        let reused=self.fibres.len()-affected.iter().filter(|k|self.fibres.contains(*k)).count();
        let mass=self.extension_mass(delta)?;
        if mass.saturating_mul(12)>b.cells{return Err("local continuation cell budget");}
        // EventObs order begins with (latest,previous). Each original
        // pair is a contiguous BTreeMap range, including missing.
        let mut old_rows=Vec::new();let mut new_rows=Vec::new();
        for &key in affected{
            let (lo,hi)=fibre_bounds(key);
            for (&r,&n) in self.counts.range(lo..=hi){
                let row=EventObs{n:n as u64,..r};old_rows.push(row);new_rows.push(row);
            }
            for (&r,&n) in delta.counts.range(lo..=hi){new_rows.push(EventObs{n:n as u64,..r});}
        }
        let mut stats=self.marginals.clone();
        for (a,z) in stats.iter_mut().zip(&delta.marginals){a.merge(z);}
        if stats[0].mass!=mass{return Err("incremental marginal mass");}
        let mut asset_counts=[0usize;3];
        for &g in self.groups.iter().chain(delta.groups.iter()){asset_counts[role(g)]+=1;}
        let model=EventModel::extend_weld_fibres(prior,&old_rows,&new_rows,affected,&stats,asset_counts,b,device,false,None)?;
        device.finish()?;
        Ok((model,affected.len(),reused))
    }
    pub fn discovery_plan_local(&mut self,delta:Self,prior:&EventModel,b:Budget)->Result<String,&'static str>{
        let mut device=DiscoveryCredit::record();
        self.extend_local_with(&delta,prior,b,&mut device)?;
        let packet=device.json(self.vocab)?;
        self.extend(delta)?;Ok(packet)
    }
    pub fn learn_device_local(&mut self,delta:Self,prior:&EventModel,b:Budget,raw:&[u8])
        ->Result<EventModel,&'static str>{
        if raw.is_empty()||raw.len()%12!=0||raw.len()/12>MAX_DISCOVERY_SCORE_ROWS+1{return Err("local device discovery table extent");}
        let rows=raw.chunks_exact(12).map(|r|std::array::from_fn(|i|
            u32::from_le_bytes(r[4*i..4*i+4].try_into().unwrap()))).collect::<Vec<[u32;3]>>();
        let out=self.extend_local_with(&delta,prior,b,&mut DiscoveryCredit::replay_program(&rows)?)?.0;
        self.extend(delta)?;Ok(out)
    }
    pub fn discovery_plan(&self,b:Budget)->Result<String,&'static str>{
        let mut device=DiscoveryCredit::record();
        self.learn_with(b,&mut device)?;
        device.json(self.vocab)
    }
    pub fn learn_device_discovery(&self,b:Budget,raw:&[u8])->Result<EventModel,&'static str>{
        if raw.is_empty()||raw.len()%12!=0||raw.len()/12>MAX_DISCOVERY_SCORE_ROWS+1{return Err("device discovery table extent");}
        let rows=raw.chunks_exact(12).map(|r|std::array::from_fn(|i|
            u32::from_le_bytes(r[4*i..4*i+4].try_into().unwrap()))).collect::<Vec<[u32;3]>>();
        self.learn_with(b,&mut DiscoveryCredit::replay_program(&rows)?)
    }
    pub fn snapshot(&self,id:&str)->Result<Vec<u8>,&'static str>{
        if !snapshot_identity(id){return Err("event credit identity");}
        let mut out=format!("X369ECREDIT1 {id} {} {} {}\n",self.vocab,self.counts.len(),self.mass).into_bytes();
        for (r,n) in &self.counts{
            for x in r.state.h.0.into_iter().chain(r.state.bank).chain([r.y,r.g,*n]){
                out.extend(x.to_le_bytes());
            }
        }
        if out.len()>128<<20{return Err("event credit bytes");}Ok(out)
    }
    pub fn restore(raw:&[u8],id:&str)->Result<Self,&'static str>{
        if raw.len()>128<<20||!snapshot_identity(id){return Err("event credit extent");}
        let nl=raw.iter().position(|&x|x==b'\n').filter(|&n|n<=160).ok_or("event credit header")?;
        let mut it=std::str::from_utf8(&raw[..nl]).map_err(|_|"event credit encoding")?.split_whitespace();
        if it.next()!=Some("X369ECREDIT1")||it.next()!=Some(id){return Err("event credit version/identity");}
        let vocab:u32=number(&mut it)?;let n:usize=number(&mut it)?;let mass:usize=number(&mut it)?;
        const STRIDE:usize=4*(H+BANKS+3);
        if it.next().is_some()||!(2..=65536).contains(&vocab)||n==0||n>mass||mass>2_000_000||
            n.checked_mul(STRIDE)!=Some(raw.len()-nl-1){return Err("event credit shape");}
        let mut counts=BTreeMap::new();let mut total=0usize;
        for r in raw[nl+1..].chunks_exact(STRIDE){
            let mut x=r.chunks_exact(4).map(|b|u32::from_le_bytes(b.try_into().unwrap()));
            let mut state=EventState::empty();
            for k in &mut state.h.0{*k=x.next().unwrap();}
            for k in &mut state.bank{*k=x.next().unwrap();}
            let y=x.next().unwrap();let g=x.next().unwrap();let count=x.next().unwrap();
            let depth=state.h.0.iter().take_while(|&&x|x!=MISSING).count();
            if depth==0||state.h.0[..depth].iter().any(|&x|x>=vocab)||
                state.h.0[depth..].iter().any(|&x|x!=MISSING)||
                state.bank.iter().enumerate().any(|(i,&x)|x!=MISSING&&(x>=vocab||x%3!=i as u32))||
                (depth<H&&state.bank.iter().any(|&x|x!=MISSING))||y>=vocab||count==0||
                counts.insert(EventObs{state,y,g,n:1},count).is_some(){return Err("event credit row");}
            total=total.checked_add(count as usize).ok_or("event credit overflow")?;
        }
        if total!=mass{return Err("event credit total");}
        let groups=counts.keys().map(|r|r.g).collect();
        let fibres=counts.keys().map(|r|r.state.h.key()).collect();
        let mut marginals=std::array::from_fn(|_|HistoryMarginal::default());
        for (&r,&n) in &counts{marginal_add(&mut marginals,EventObs{n:n as u64,..r});}
        let out=Self{vocab,counts,mass,groups,fibres,marginals};
        if out.snapshot(id)?!=raw{return Err("noncanonical event credit");}Ok(out)
    }
}
// Stream the existing canonical counted credit, retaining only the
// affected old fibres plus additive marginals. No new model semantics,
// no discarded history and no increase to existing arithmetic limits.
// The outer admission owner binds the immutable file digest.
use std::io::{Read,Write,BufReader,BufWriter};
use std::path::Path;

const CREDIT_STRIDE:usize=4*(H+BANKS+3);
// A disk archive quota, not an allocation budget. Each original row
// multiplicity and each shader request remain in the old physical domain.
const CREDIT_BYTES:usize=STREAM_MASS*CREDIT_STRIDE+161;
struct CreditReader<R:Read>{
    input:R,vocab:u32,distinct:usize,mass:usize,left:usize,total:usize,
    previous:Option<EventObs>,finished:bool,
}
impl<R:Read> CreditReader<R>{
    fn open(mut input:R,id:&str)->Result<Self,&'static str>{
        if !snapshot_identity(id){return Err("stream credit identity");}
        let mut header=Vec::new();
        loop{
            let mut byte=[0u8;1];input.read_exact(&mut byte).map_err(|_|"stream credit header")?;
            if byte[0]==b'\n'{break;}
            if header.len()>=160{return Err("stream credit header extent");}
            header.push(byte[0]);
        }
        let raw=std::str::from_utf8(&header).map_err(|_|"stream credit encoding")?;
        let mut it=raw.split_whitespace();
        if it.next()!=Some("X369ECREDIT1")||it.next()!=Some(id){return Err("stream credit version/identity");}
        let vocab:u32=number(&mut it)?;let distinct:usize=number(&mut it)?;let mass:usize=number(&mut it)?;
        if it.next().is_some()||!(2..=65536).contains(&vocab)||distinct==0||distinct>mass||mass>STREAM_MASS||
            distinct.checked_mul(CREDIT_STRIDE).and_then(|v|v.checked_add(header.len()+1)).filter(|&v|v<=CREDIT_BYTES).is_none()||
            raw!=format!("X369ECREDIT1 {id} {vocab} {distinct} {mass}"){
            return Err("stream credit shape/noncanonical header");
        }
        Ok(Self{input,vocab,distinct,mass,left:distinct,total:0,previous:None,finished:false})
    }
    fn next(&mut self)->Result<Option<(EventObs,u32)>,&'static str>{
        if self.left==0{
            if !self.finished{
                let mut extra=[0u8;1];
                if self.total!=self.mass||self.input.read(&mut extra).map_err(|_|"stream credit trailing read")?!=0{
                    return Err("stream credit total/trailing bytes");
                }
                self.finished=true;
            }
            return Ok(None);
        }
        let mut raw=[0u8;CREDIT_STRIDE];
        self.input.read_exact(&mut raw).map_err(|_|"stream credit row bytes")?;
        let mut x=raw.chunks_exact(4).map(|b|u32::from_le_bytes(b.try_into().unwrap()));
        let mut state=EventState::empty();
        for k in &mut state.h.0{*k=x.next().unwrap();}
        for k in &mut state.bank{*k=x.next().unwrap();}
        let y=x.next().unwrap();let g=x.next().unwrap();let count=x.next().unwrap();
        let depth=state.h.0.iter().take_while(|&&v|v!=MISSING).count();
        let row=EventObs{state,y,g,n:1};
        if depth==0||state.h.0[..depth].iter().any(|&v|v>=self.vocab)||
            state.h.0[depth..].iter().any(|&v|v!=MISSING)||
            state.bank.iter().enumerate().any(|(i,&v)|v!=MISSING&&(v>=self.vocab||v%3!=i as u32))||
            (depth<H&&state.bank.iter().any(|&v|v!=MISSING))||y>=self.vocab||count==0||count>2_000_000||
            self.previous.is_some_and(|p|p>=row){
            return Err("stream credit row/order");
        }
        self.total=self.total.checked_add(count as usize).filter(|&v|v<=self.mass).ok_or("stream credit mass")?;
        self.previous=Some(row);self.left-=1;
        Ok(Some((row,count)))
    }
}
fn credit_row(mut out:impl Write,row:EventObs,count:u32)->Result<(),&'static str>{
    let mut raw=[0u8;CREDIT_STRIDE];
    for (i,x) in row.state.h.0.into_iter().chain(row.state.bank).chain([row.y,row.g,count]).enumerate(){
        raw[4*i..4*i+4].copy_from_slice(&x.to_le_bytes());
    }
    out.write_all(&raw).map_err(|_|"stream credit output row")
}
fn open_credit(path:&Path,id:&str)->Result<CreditReader<BufReader<std::fs::File>>,&'static str>{
    let file=std::fs::File::open(path).map_err(|_|"open retained credit")?;
    CreditReader::open(BufReader::new(file),id)
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct StreamCreditAudit{
    pub retained_mass:usize,pub retained_distinct:usize,pub delta_mass:usize,
    pub affected_old_distinct:usize,pub affected_new_distinct:usize,
    pub unaffected_fibres:usize,pub affected_fibres:usize,
    pub active_cells:usize,pub active_work:usize,pub cumulative_mass:usize,
}
struct StreamLocal{
    stats:[HistoryMarginal;3],asset_counts:[usize;3],
    old:Vec<EventObs>,new:Vec<EventObs>,audit:StreamCreditAudit,
}
// Charge the same canonical logical work units as the existing three
// history, recursive event and fusion owners, for the actual chart.
// The old 4096 multiplier was a uniform envelope for all vocabularies;
// it was never a physical operation count. Keep the 1B cap, all cell,
// per-fibre, packet and dispatch bounds, and the cumulative audit intact.
fn stream_chart_work(vocab:u32)->u64{
    let mut d=1u64;while 3u32.pow(d as u32)<vocab{d+=1;}
    let features=(H as u64-2)*(1+d)+d*d;
    3*(features*4+12)+BANKS as u64*d*8+24+16
}
fn scan_local<R:Read>(mut reader:CreditReader<R>,delta:&EventCredit,prior:&EventModel,b:Budget)
    ->Result<StreamLocal,&'static str>{
    if reader.vocab!=delta.vocab||prior.model.pack.len()!=reader.vocab as usize||
        prior.fusion.is_none()||prior.confirmed.is_none()||prior.event_shadow.is_none()||prior.fusion_shadow.is_none(){
        return Err("stream local prior model/vocabulary");
    }
    let mass=reader.mass.checked_add(delta.mass).filter(|&v|v<=STREAM_MASS).ok_or("stream credit cumulative extent")?;
    // Separate immutable archive mass from the active relation budget.
    // Per-source and per-fibre physical limits have not been enlarged.
    let mut scan_cells=0usize;
    let retained=prior.retained_cells();
    let delta_cells=delta.counts.len().saturating_mul(12).saturating_add(delta.marginals.iter().map(|s|s.cells()).sum::<usize>());
    let base_cells=retained.saturating_mul(2).saturating_add(delta_cells);
    if base_cells>b.cells{return Err("stream retained/delta working set");}
    let mut stats=std::array::from_fn(|_|HistoryMarginal::default());
    let mut fibres=BTreeSet::new();let mut groups=BTreeSet::new();
    let mut touched=BTreeMap::<Key,Vec<EventObs>>::new();
    let mut active=0usize;
    while let Some((r,n))=reader.next()?{
        if delta.groups.contains(&r.g){return Err("stream credit repeated group");}
        let key=r.state.h.key();
        if !prior.model.two.contains_key(&key){return Err("stream credit prior fibre domain");}
        let obs=Obs{h:r.state.h,y:r.y,g:r.g,n:n as u64};
        let growth=(!fibres.contains(&key)) as usize+(!groups.contains(&r.g)) as usize+
            stats[0].added_cells(obs)+(if role(r.g)==2{stats[1].added_cells(obs)}else{0})+
            (if !gate_held(r.g){stats[2].added_cells(obs)}else{0});
        scan_cells=scan_cells.checked_add(growth).ok_or("stream marginal working set")?;
        if base_cells.saturating_add(scan_cells).saturating_add(active.saturating_mul(24))>b.cells{
            return Err("stream marginal working set");
        }
        fibres.insert(key);groups.insert(r.g);
        let row=EventObs{n:n as u64,..r};
        marginal_add(&mut stats,row);
        if delta.fibres.contains(&key){
            active=active.checked_add(1).ok_or("stream active rows overflow")?;
            if base_cells.saturating_add(scan_cells).saturating_add(active.saturating_mul(24)).saturating_add(delta.counts.len().saturating_mul(12))>b.cells{
                return Err("stream affected rows budget");
            }
            touched.entry(key).or_default().push(row);
        }
    }
    if fibres.len()!=prior.model.two.len(){return Err("stream credit incomplete prior fibres");}
    let mut old=Vec::with_capacity(active);let mut new=Vec::with_capacity(active+delta.counts.len());
    for &key in &delta.fibres{
        if let Some(rows)=touched.remove(&key){old.extend_from_slice(&rows);new.extend(rows);}
        let (lo,hi)=fibre_bounds(key);
        for (&r,&n) in delta.counts.range(lo..=hi){new.push(EventObs{n:n as u64,..r});}
    }
    if !touched.is_empty()||old.len()!=active||new.len()!=active+delta.counts.len(){return Err("stream affected row coverage");}
    for (a,z) in stats.iter_mut().zip(&delta.marginals){a.merge(z);}
    if stats[0].mass!=mass{return Err("stream marginal mass");}
    let mut asset_counts=[0usize;3];
    for &g in groups.iter().chain(delta.groups.iter()){asset_counts[role(g)]+=1;}
    let mass_of=|rows:&[EventObs]|rows.iter().map(|r|r.n).sum::<u64>();
    let old_mass=mass_of(&old);let new_mass=mass_of(&new);
    if old_mass>2_000_000||new_mass>2_000_000{return Err("stream active affected mass");}
    // Active cells/work are deliberately conservative accounting units,
    // not a claim of allocator bytes or elapsed time. Charge the complete
    // retained receiver and all touched weighted rows, plus both scans.
    let marginal=stats.iter().map(|s|s.cells()).sum::<usize>();
    let active_cells=retained.saturating_mul(2).saturating_add(marginal).saturating_add(delta_cells)
        .saturating_add(fibres.len()+groups.len()).saturating_add((old.len()+new.len()).saturating_mul(12));
    let active_work=(old_mass+new_mass).saturating_mul(stream_chart_work(reader.vocab))
        .saturating_add((retained as u64).saturating_mul(32))
        .saturating_add((reader.distinct as u64+delta.counts.len() as u64).saturating_mul(32));
    if active_cells>b.cells||active_work>b.work as u64{return Err("stream active receiver budget");}
    let audit=StreamCreditAudit{retained_mass:reader.mass,retained_distinct:reader.distinct,delta_mass:delta.mass,
        affected_old_distinct:old.len(),affected_new_distinct:new.len(),
        unaffected_fibres:fibres.difference(&delta.fibres).count(),affected_fibres:delta.fibres.len(),
        active_cells,active_work:active_work as usize,cumulative_mass:mass};
    Ok(StreamLocal{stats,asset_counts,old,new,audit})
}
fn scan_local_indexed(path:&Path,id:&str,index:&CreditIndex,delta:&EventCredit,prior:&EventModel,b:Budget)
    ->Result<StreamLocal,&'static str>{
    if index.vocab!=delta.vocab||prior.model.pack.len()!=index.vocab as usize||
        prior.fusion.is_none()||prior.confirmed.is_none()||prior.event_shadow.is_none()||prior.fusion_shadow.is_none(){
        return Err("indexed stream prior model/vocabulary");
    }
    if index.fibres.len()!=prior.model.two.len()||index.fibres.keys().any(|k|!prior.model.two.contains_key(k)){
        return Err("indexed stream prior fibre domain");
    }
    if delta.groups.iter().any(|g|index.stats[0].groups.contains(g)){return Err("indexed stream repeated group");}
    let mass=index.mass.checked_add(delta.mass).filter(|&v|v<=STREAM_MASS).ok_or("indexed stream cumulative extent")?;
    let retained=prior.retained_cells();
    let delta_cells=delta.counts.len().saturating_mul(12).saturating_add(delta.marginals.iter().map(|s|s.cells()).sum::<usize>());
    let mut stats=index.stats.clone();
    let old=affected_rows(path,id,index,&delta.fibres)?;
    let mut new=old.clone();
    for &key in &delta.fibres{
        let (lo,hi)=fibre_bounds(key);
        for (&r,&n) in delta.counts.range(lo..=hi){new.push(EventObs{n:n as u64,..r});}
    }
    for (a,z) in stats.iter_mut().zip(&delta.marginals){a.merge(z);}
    if stats[0].mass!=mass{return Err("indexed stream marginal mass");}
    let mut asset_counts=[0usize;3];
    for &g in index.stats[0].groups.iter().chain(delta.groups.iter()){asset_counts[role(g)]+=1;}
    let mass_of=|rows:&[EventObs]|rows.iter().map(|r|r.n).sum::<u64>();
    let old_mass=mass_of(&old);let new_mass=mass_of(&new);
    if old_mass>2_000_000||new_mass>2_000_000{return Err("indexed stream active affected mass");}
    let marginal=stats.iter().map(|s|s.cells()).sum::<usize>();
    let active_cells=retained.saturating_mul(2).saturating_add(marginal).saturating_add(delta_cells)
        .saturating_add(index.fibres.len()+index.stats[0].groups.len()).saturating_add((old.len()+new.len()).saturating_mul(12));
    let active_work=(old_mass+new_mass).saturating_mul(stream_chart_work(index.vocab))
        .saturating_add((retained as u64).saturating_mul(32))
        .saturating_add((old.len() as u64+delta.counts.len() as u64).saturating_mul(32));
    if active_cells>b.cells||active_work>b.work as u64{return Err("indexed stream active receiver budget");}
    let audit=StreamCreditAudit{retained_mass:index.mass,retained_distinct:index.distinct,delta_mass:delta.mass,
        affected_old_distinct:old.len(),affected_new_distinct:new.len(),
        unaffected_fibres:index.fibres.len().saturating_sub(delta.fibres.iter().filter(|k|index.fibres.contains_key(k)).count()),
        affected_fibres:delta.fibres.len(),active_cells,active_work:active_work as usize,cumulative_mass:mass};
    Ok(StreamLocal{stats,asset_counts,old,new,audit})
}
fn indexed_or_scan(old:&Path,id:&str,delta:&EventCredit,prior:&EventModel,b:Budget)
    ->Result<(StreamLocal,bool),&'static str>{
    let index=old.with_extension("index");
    if index.exists(){
        let i=CreditIndex::open(&index,id)?;
        Ok((scan_local_indexed(old,id,&i,delta,prior,b)?,true))
    }else{Ok((scan_local(open_credit(old,id)?,delta,prior,b)?,false))}
}

fn stream_local_model(local:&StreamLocal,delta:&EventCredit,prior:&EventModel,b:Budget,device:&mut DiscoveryCredit<'_>)
    ->Result<EventModel,&'static str>{
    stream_local_model_cached(local,delta,prior,b,device,None)
}
fn stream_local_model_cached(local:&StreamLocal,delta:&EventCredit,prior:&EventModel,b:Budget,device:&mut DiscoveryCredit<'_>,
    cache:Option<&mut FeatureCache>)->Result<EventModel,&'static str>{
    let out=EventModel::extend_weld_fibres(prior,&local.old,&local.new,&delta.fibres,&local.stats,local.asset_counts,b,device,true,
        cache.map(|c|(c,&delta.groups)))?;
    if out.retained_cells()>b.cells||out.work as u64>STREAM_AUDIT_WORK{return Err("stream retained receiver extent");}
    device.finish()?;Ok(out)
}
fn merge_credit<R:Read>(mut reader:CreditReader<R>,delta:&EventCredit,id:&str,mut out:impl Write,
    mut builder:Option<&mut IndexBuilder>)->Result<(),&'static str>{
    if !snapshot_identity(id)||reader.vocab!=delta.vocab{return Err("stream merge identity");}
    let distinct=reader.distinct.checked_add(delta.counts.len()).ok_or("stream merge distinct")?;
    let mass=reader.mass.checked_add(delta.mass).filter(|&v|v<=STREAM_MASS).ok_or("stream merge mass")?;
    let header=format!("X369ECREDIT1 {id} {} {distinct} {mass}\n",reader.vocab);
    if distinct.checked_mul(CREDIT_STRIDE).and_then(|v|v.checked_add(header.len())).filter(|&v|v<=CREDIT_BYTES).is_none(){
        return Err("stream merge output extent");
    }
    out.write_all(header.as_bytes()).map_err(|_|"stream credit output header")?;
    let mut d=delta.counts.iter().peekable();
    let mut written=0usize;
    while let Some((r,n))=reader.next()?{
        if delta.groups.contains(&r.g){return Err("stream merge repeated group");}
        while let Some((&key,&count))=d.peek().copied(){
            if key==r{return Err("stream merge duplicate row");}
            if key>r{break;}
            credit_row(&mut out,key,count)?;if let Some(b)=builder.as_mut(){b.push(key,count)?;}d.next();written+=1;
        }
        credit_row(&mut out,r,n)?;if let Some(b)=builder.as_mut(){b.push(r,n)?;}written+=1;
    }
    for (&r,&n) in d{credit_row(&mut out,r,n)?;if let Some(b)=builder.as_mut(){b.push(r,n)?;}written+=1;}
    if written!=distinct{return Err("stream merge row coverage");}
    out.flush().map_err(|_|"stream merge flush")
}
impl EventCredit{
    pub fn discovery_plan_streamed(old:&Path,id:&str,delta:Self,prior:&EventModel,b:Budget)
        ->Result<(String,StreamCreditAudit),&'static str>{
        let (local,indexed)=indexed_or_scan(old,id,&delta,prior,b)?;
        eprintln!("{{\"schema\":\"x369.credit-index-use.v1\",\"indexed\":{},\"retained_distinct\":{},\"affected_old_distinct\":{}}}",indexed,local.audit.retained_distinct,local.audit.affected_old_distinct);
        let mut device=DiscoveryCredit::record();
        stream_local_model(&local,&delta,prior,b,&mut device)?;
        Ok((device.json(delta.vocab)?,local.audit))
    }
    // Host-only preview seals the packet and predicted next native state.
    // It is not device evidence. The actual receiver still replays every
    // GPU row and must produce byte-identical model/credit before advancing.
    pub fn preview_streamed(old:&Path,old_id:&str,delta:Self,prior:&EventModel,b:Budget,new:&Path,new_id:&str,seal:bool)
        ->Result<(String,EventModel,StreamCreditAudit,Option<Vec<u8>>),&'static str>{
        Self::preview_streamed_with_cache(old,old_id,delta,prior,b,new,new_id,seal,None)
    }
    pub fn preview_streamed_with_cache(old:&Path,old_id:&str,delta:Self,prior:&EventModel,b:Budget,new:&Path,new_id:&str,seal:bool,
        cache_paths:Option<(Option<&Path>,&Path)>)
        ->Result<(String,EventModel,StreamCreditAudit,Option<Vec<u8>>),&'static str>{
        // Cache consumes part of the existing working-set budget; never
        // raise the physical or logical caps to make room for it.
        let (mut local,indexed)=indexed_or_scan(old,old_id,&delta,prior,b)?;
        eprintln!("{{\"schema\":\"x369.credit-index-use.v1\",\"indexed\":{},\"retained_distinct\":{},\"affected_old_distinct\":{}}}",indexed,local.audit.retained_distinct,local.audit.affected_old_distinct);
        let cap=if cache_paths.is_some(){
            FeatureCache::capacity(b).min(b.cells.saturating_sub(local.audit.active_cells)/8)
        }else{0};
        let reserved=cap.saturating_mul(8);
        let local_budget=Budget{cells:b.cells.checked_sub(reserved).ok_or("feature cache reserve")?,..b};
        let mut cache=match cache_paths{
            Some((Some(path),_))=>Some(FeatureCache::open(path,old_id,delta.vocab,cap)?),
            Some((None,_))=>Some(FeatureCache::empty(delta.vocab,cap)),
            None=>None,
        };
        let mut device=if seal{DiscoveryCredit::record_sealed()}else{DiscoveryCredit::record()};
        let model=stream_local_model_cached(&local,&delta,prior,local_budget,&mut device,cache.as_mut())?;
        if let (Some(store),Some((_,path)))=(cache.as_mut(),cache_paths){
            store.finish(&delta.fibres);
            store.write(path,new_id)?;
            let a=store.audit;
            local.audit.active_cells=local.audit.active_cells.checked_add(reserved).ok_or("feature cache active cells")?;
            eprintln!("{{\"schema\":\"x369.feature-cache-audit.v1\",\"hits\":{},\"misses\":{},\"reused_rows\":{},\"delta_rows\":{},\"rebuilt_rows\":{},\"retained_cells\":{},\"dropped\":{},\"capacity\":{}}}",a.hits,a.misses,a.reused_rows,a.delta_rows,a.rebuilt_rows,a.retained_cells,a.dropped,cap);
            eprintln!("{{\"schema\":\"x369.event-cache-audit.v1\",\"fit_hits\":{},\"discovery_hits\":{},\"confirmation_hits\":{},\"fit_misses\":{},\"discovery_misses\":{},\"confirmation_misses\":{},\"suffix_rebases\":{},\"reused_rows\":{}}}",a.event_hits[0],a.event_hits[1],a.event_hits[2],a.event_misses[0],a.event_misses[1],a.event_misses[2],a.event_rebases,a.event_reused_rows);
        }
        let packet=device.json(delta.vocab)?;
        let transcript=if seal{Some(device.sealed_table()?)}else{None};
        let input=open_credit(old,old_id)?;
        let output=std::fs::OpenOptions::new().write(true).create_new(true).open(new).map_err(|_|"new preview credit")?;
        let mut writer=BufWriter::new(output);let mut builder=IndexBuilder::new(delta.vocab);
        merge_credit(input,&delta,new_id,&mut writer,Some(&mut builder))?;
        writer.flush().map_err(|_|"preview credit flush")?;
        writer.get_ref().sync_all().map_err(|_|"preview credit sync")?;
        builder.finish(local.audit.retained_distinct+delta.counts.len(),local.audit.cumulative_mass)?
            .write(&new.with_extension("index"),new_id)?;
        Ok((packet,model,local.audit,transcript))
    }
    pub fn learn_device_streamed(old:&Path,old_id:&str,delta:Self,prior:&EventModel,b:Budget,raw:&[u8],new:&Path,new_id:&str)
        ->Result<(EventModel,StreamCreditAudit),&'static str>{
        if raw.is_empty()||raw.len()%12!=0||raw.len()/12>MAX_DISCOVERY_SCORE_ROWS+1{return Err("stream device table extent");}
        let (local,_indexed)=indexed_or_scan(old,old_id,&delta,prior,b)?;
        let rows=raw.chunks_exact(12).map(|r|std::array::from_fn(|i|
            u32::from_le_bytes(r[4*i..4*i+4].try_into().unwrap()))).collect::<Vec<[u32;3]>>();
        let model=stream_local_model(&local,&delta,prior,b,&mut DiscoveryCredit::replay_program(&rows)?)?;
        // Verify the complete device table before creating new evidence.
        // No old checkpoint is modified; a failed partial output is
        // never an accepted receipt and must not be reused.
        let input=open_credit(old,old_id)?;
        let output=std::fs::OpenOptions::new().write(true).create_new(true).open(new).map_err(|_|"new streamed credit")?;
        let mut writer=BufWriter::new(output);let mut builder=IndexBuilder::new(delta.vocab);
        merge_credit(input,&delta,new_id,&mut writer,Some(&mut builder))?;
        writer.flush().map_err(|_|"stream credit flush")?;
        writer.get_ref().sync_all().map_err(|_|"stream credit sync")?;
        builder.finish(local.audit.retained_distinct+delta.counts.len(),local.audit.cumulative_mass)?
            .write(&new.with_extension("index"),new_id)?;
        Ok((model,local.audit))
    }
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
struct ReadFeature{bank:usize,digit:usize}
impl ReadFeature{
    fn ordinal(self)->u32{(self.bank*11+self.digit) as u32}
    fn branch(self,leaf:u32)->u32{1+3*self.ordinal()+leaf}
}
struct EventCache<'a>{
    store:&'a mut FeatureCache,new_groups:&'a BTreeSet<u32>,key:Key,stable:bool,
}
impl EventCache<'_>{
    fn fit(&mut self,gate:u32,f:ReadFeature,rows:&[&EventObs])->Result<[Option<u32>;3],&'static str>{
        let delta=rows.iter().copied().filter(|r|self.new_groups.contains(&r.g)).collect::<Vec<_>>();
        let project=|r:&EventObs|(r.state.digit(f.bank,f.digit),r.y,r.n);
        let mass=rows.iter().map(|r|r.n).sum();
        self.store.event_project(3+gate,self.key,f.ordinal(),true,rows.len(),delta.len(),mass,
            rows.iter().copied().map(project),delta.iter().copied().map(project),|b|{
                Ok(std::array::from_fn(|i|b.get(&(i as u32)).filter(|c|c.values().sum::<u64>()>=2)
                    .and_then(mode).map(|v|v.0)))
            })
    }
    fn signed(&mut self,gate:u32,f:ReadFeature,l:&[Option<u32>;3],rows:&[(&EventObs,u32)],
        parent:Option<u32>)->Result<Signed,&'static str>{
        let delta=rows.iter().copied().filter(|(r,_)|self.new_groups.contains(&r.g)).collect::<Vec<_>>();
        let project=|(r,base):(&EventObs,u32)|(r.state.digit(f.bank,f.digit),(base<<16)|r.y,r.n);
        let mass=rows.iter().map(|(r,_)|r.n).sum();
        self.store.event_project(128+gate,self.key,f.ordinal(),self.stable,rows.len(),delta.len(),mass,
            rows.iter().copied().map(project),delta.iter().copied().map(project),|b|{
                let mut result=Signed::default();
                for (&k,c) in b{for (&pair,&n) in c{
                    let base=parent.unwrap_or(pair>>16);let y=pair&65535;
                    result.add_weight(base,l.get(k as usize).copied().flatten().unwrap_or(base),y,n);
                }}
                Ok(result)
            })
    }
    fn confirmation(&mut self,gate:u32,f:ReadFeature,leaf:usize,y:u32,rows:&[(&EventObs,u32)],
        parent:Option<u32>)->Result<BTreeMap<u32,Signed>,&'static str>{
        let selected=rows.iter().copied().filter(|(r,_)|r.state.digit(f.bank,f.digit)==leaf as u32).collect::<Vec<_>>();
        let delta=selected.iter().copied().filter(|(r,_)|self.new_groups.contains(&r.g)).collect::<Vec<_>>();
        let project=|(r,base):(&EventObs,u32)|(r.g,(base<<16)|r.y,r.n);
        let mass=selected.iter().map(|(r,_)|r.n).sum();
        self.store.event_project(256+gate,self.key,3*f.ordinal()+leaf as u32,self.stable,
            selected.len(),delta.len(),mass,selected.iter().copied().map(project),delta.iter().copied().map(project),|b|{
                let mut out=BTreeMap::new();
                for (&g,c) in b{
                    let mut score=Signed::default();
                    for (&pair,&n) in c{score.add_weight(parent.unwrap_or(pair>>16),y,pair&65535,n);}
                    out.insert(g,score);
                }
                Ok(out)
            })
    }
}
impl DiscoveryCredit<'_>{
    fn begin<'b>(&mut self,rs:impl Iterator<Item=(&'b EventObs,u32)>)->Result<(usize,usize),&'static str>{
        self.begin_rows(rs.map(|(r,base)|[r.state.bank[0],r.state.bank[1],r.state.bank[2],base,r.y,r.n as u32]))
    }
    // Fit and discovery rows share an immutable source span. The fourth
    // packed address is only the actual suffix/root baseline on discovery.
    // The GPU derives leaf targets itself; no fitted host leaf is uploaded.
    fn proposal_rows(&mut self,fit:&[&EventObs],discovery:&[(&EventObs,u32)],parent:Option<u32>)
        ->Result<(usize,usize),&'static str>{
        self.geometry_rows(fit.iter().map(|r|
            ([r.state.bank[0],r.state.bank[1],r.state.bank[2],MISSING,MISSING,MISSING],r.y,r.n,false))
            .chain(discovery.iter().map(|(r,y)|
            ([r.state.bank[0],r.state.bank[1],r.state.bank[2],parent.unwrap_or(*y),MISSING,MISSING],r.y,r.n,true))))
    }
    fn proposal(&mut self,span:(usize,usize),f:ReadFeature,fit:&[&EventObs],discovery:&[(&EventObs,u32)],expected:Signed)
        ->Result<Signed,&'static str>{
        if !self.active(){return Ok(expected);}
        let n=fit.len()+discovery.len();
        let code=1|((f.bank as u32)<<2)|((f.digit as u32)<<6);
        let tail=if n>1024{
            let mut order=(0..n as u32).collect::<Vec<_>>();
            order.sort_by_cached_key(|&i|{
                let r=if (i as usize)<fit.len(){fit[i as usize]}else{discovery[i as usize-fit.len()].0};
                (r.state.digit(f.bank,f.digit),r.y,i)
            });
            let perm=self.begin_rows(order.chunks(4).map(|c|{
                let mut row=[MISSING,MISSING,MISSING,0x20000000,MISSING,1];
                for (i,&v) in c.iter().enumerate(){row[[0,1,2,4][i]]=v;}row
            }))?;
            [17,code,MISSING,perm.0 as u32,perm.1 as u32]
        }else{[16,code,MISSING,MISSING,MISSING]};
        self.request(span,tail,expected)
    }
    fn score(&mut self,span:(usize,usize),f:ReadFeature,l:&[Option<u32>;3],expected:Signed)->Result<Signed,&'static str>{
        self.request(span,[f.bank as u32,f.digit as u32,l[0].unwrap_or(MISSING),l[1].unwrap_or(MISSING),l[2].unwrap_or(MISSING)],expected)
    }
}
#[derive(Clone)]
struct Rule{feature:ReadFeature,leaves:[Option<u32>;3]}
#[derive(Clone)]
struct DeepRule{root:ReadFeature,children:BTreeMap<u32,Rule>}
#[derive(Clone,Copy,Default)]
struct DeepAudit{proposed:usize,accepted:usize,gain:u64,loss:u64}
fn recursive_readout(r:&DeepRule,s:EventState,base:u32)->u32{
    r.children.get(&s.digit(r.root.bank,r.root.digit))
        .map_or(base,|c|select(c.feature,&c.leaves,s,base))
}
// Fit and discover a second coordinate inside each first-coordinate
// fibre. Confirmation never searches an alternative. Each accepted
// leaf must beat both possible parent outputs (suffix and frozen root)
// on independent original asset groups, so refusal of the root cannot
// manufacture confirmation credit. This is a depth-two bound.
fn recursive_rule(f:ReadFeature,root:&[Option<u32>;3],fit:&[&EventObs],
    discovery:&[(&EventObs,u32)],confirm:&[(&EventObs,u32)],d:usize,audit:&mut DeepAudit,
    device:&mut DiscoveryCredit<'_>,cache:&mut Option<EventCache<'_>>)
    ->Result<Option<DeepRule>,&'static str>{
    let mut children=BTreeMap::new();
    for i in 0..3u32{
        let gate=f.branch(i);
        let fit=fit.iter().copied().filter(|r|r.state.digit(f.bank,f.digit)==i).collect::<Vec<_>>();
        let discover=discovery.iter().copied().filter(|(r,_)|r.state.digit(f.bank,f.digit)==i).collect::<Vec<_>>();
        let verify=confirm.iter().copied().filter(|(r,_)|r.state.digit(f.bank,f.digit)==i).collect::<Vec<_>>();
        if fit.iter().map(|r|r.n).sum::<u64>()<16||discover.iter().map(|(r,_)|r.n).sum::<u64>()<8||verify.iter().map(|(r,_)|r.n).sum::<u64>()<8||
            fit.iter().map(|r|r.g).collect::<BTreeSet<_>>().len()<2{continue;}
        let span=device.proposal_rows(&fit,&discover,root[i as usize])?;
        let fit_span=event_fit_span(&fit,device)?;
        let mut candidates=Vec::new();
        for bank in 0..BANKS{for digit in 0..d{
            let z=ReadFeature{bank,digit};
            if z==f{continue;}
            let l=fitted_event_leaves(&fit,z,fit_span,device,cache,gate)?;
            let signed=event_signed(&discover,z,&l,root[i as usize],cache,gate)?;
            let index=device.score_index();
            let signed=device.proposal(span,z,&fit,&discover,signed)?;
            candidates.push((z,l,(index,signed)));
        }}
        let scores=candidates.iter().map(|c|c.2).collect::<Vec<_>>();
        if let Some(winner)=device.signed_winner(&scores)?{
            let (z,mut l,_)=candidates[winner];
            for j in 0..3{
                let Some(y)=l[j] else{continue;};
                if root[i as usize]==Some(y){l[j]=None;continue;}
                audit.proposed+=1;
                let (a,credit)=confirmation_credit(&verify,z,j,y,None,device,cache,gate)?;
                let (b,_)=confirmation_credit(&verify,z,j,y,root[i as usize],device,cache,gate)?;
                if a&&b{audit.accepted+=1;audit.gain+=credit.gain;audit.loss+=credit.loss;}
                else{l[j]=None;}
            }
            if l.iter().any(Option::is_some){children.insert(i,Rule{feature:z,leaves:l});}
        }
    }
    Ok(if children.is_empty(){None}else{Some(DeepRule{root:f,children})})
}
fn table(rows:&[&EventObs],f:ReadFeature,fit_only:bool)->[Counts;3]{
    let mut out:[Counts;3]=std::array::from_fn(|_|Counts::new());
    for r in rows{
        if fit_only&&gate_held(r.g){continue;}
        let digit=r.state.digit(f.bank,f.digit);
        if digit<3{add_weight(&mut out[digit as usize],r.y,r.n);}
    }
    out
}
fn event_fit_span(rows:&[&EventObs],device:&mut DiscoveryCredit<'_>)->Result<(usize,usize),&'static str>{
    device.begin_fit(rows.iter().map(|r|([r.state.bank[0],r.state.bank[1],r.state.bank[2],MISSING,MISSING,MISSING],r.y,r.n)))
}
fn fitted_event_leaves(rows:&[&EventObs],f:ReadFeature,span:(usize,usize),device:&mut DiscoveryCredit<'_>,
    cache:&mut Option<EventCache<'_>>,gate:u32)->Result<[Option<u32>;3],&'static str>{
    let expected=if let Some(c)=cache.as_mut(){c.fit(gate,f,rows)?}else{leaves(&table(rows,f,false))};
    if !device.active(){return Ok(expected);}
    let order=if rows.len()>1024{
        let mut order=(0..rows.len() as u32).collect::<Vec<_>>();
        order.sort_by_cached_key(|&i|{
            let r=rows[i as usize];(r.state.digit(f.bank,f.digit),r.y,i)
        });Some(order)
    }else{None};
    device.compact_event_modes(span,1|((f.bank as u32)<<2)|((f.digit as u32)<<6),order.as_deref(),expected)
}
fn leaves(c:&[Counts;3])->[Option<u32>;3]{
    std::array::from_fn(|i|if c[i].values().sum::<u64>()>=2{mode(&c[i]).map(|v|v.0)}else{None})
}
fn select(f:ReadFeature,l:&[Option<u32>;3],s:EventState,base:u32)->u32{
    l.get(s.digit(f.bank,f.digit) as usize).copied().flatten().unwrap_or(base)
}
fn event_signed(rows:&[(&EventObs,u32)],f:ReadFeature,l:&[Option<u32>;3],parent:Option<u32>,
    cache:&mut Option<EventCache<'_>>,gate:u32)->Result<Signed,&'static str>{
    if let Some(c)=cache.as_mut(){return c.signed(gate,f,l,rows,parent);}
    let mut signed=Signed::default();
    for &(r,suffix) in rows{
        let base=parent.unwrap_or(suffix);
        signed.add_weight(base,select(f,l,r.state,base),r.y,r.n);
    }
    Ok(signed)
}
fn role(g:u32)->usize{match g%5{0=>0,1=>1,_=>2}}
#[derive(Default)]
struct Confirmation{
    asset_counts:[usize;3],tokens:u64,discovered_fibres:usize,proposed_leaves:usize,
    accepted_leaves:usize,gain:u64,loss:u64,
}
// Original independent asset group remains the unit of confirmation.
// The same integer shader scores the frozen single-leaf candidate for
// each group; no host answer is put in the packet. Recursive candidates
// request two independent baselines. The native score remains an oracle.
fn confirmation_credit(rows:&[(&EventObs,u32)],f:ReadFeature,leaf:usize,y:u32,
    parent:Option<u32>,device:&mut DiscoveryCredit<'_>,cache:&mut Option<EventCache<'_>>,gate:u32)
    ->Result<(bool,Signed),&'static str>{
    let mut groups=BTreeMap::<u32,Vec<(&EventObs,u32)>>::new();
    for &(r,base) in rows{
        if r.state.digit(f.bank,f.digit)==leaf as u32{
            groups.entry(r.g).or_default().push((r,parent.unwrap_or(base)));
        }
    }
    let mut cached=if let Some(c)=cache.as_mut(){Some(c.confirmation(gate,f,leaf,y,rows,parent)?)}else{None};
    let mut proposal=[None;3];proposal[leaf]=Some(y);
    let mut out=BTreeMap::new();let mut ids=Vec::new();
    for (g,rs) in groups{
        let expected=if let Some(c)=cached.as_mut(){c.remove(&g).ok_or("event cache confirmation group")?}else{
            let mut score=Signed::default();
            for &(r,base) in &rs{score.add_weight(base,y,r.y,r.n);}score
        };
        let span=device.begin(rs.iter().copied())?;
        ids.push(device.score_index());
        out.insert(g,device.score(span,f,&proposal,expected)?);
    }
    if cached.as_ref().is_some_and(|c|!c.is_empty()){return Err("extra cached confirmation group");}
    let (ok,total)=confirm_leaf(&out);
    Ok((device.confirmed(&ids,ok,total)?,total))
}
fn confirm_leaf(groups:&BTreeMap<u32,Signed>)->(bool,Signed){
    let mut total=Signed::default();let mut positive=0usize;let mut negative=0usize;
    for v in groups.values(){
        total.gain+=v.gain;total.loss+=v.loss;total.disagreements+=v.disagreements;
        positive+=(v.gain>v.loss) as usize;negative+=(v.loss>v.gain) as usize;
    }
    // Fixed conservative group-support guard, not a statistical CI.
    (total.admits()&&positive>=2&&positive>negative,total)
}
// Additive metrics for every eligible fibre, including refusals.
#[derive(Clone,Copy,Default,Debug,PartialEq,Eq)]
struct FibreAudit([u64;13]);
impl FibreAudit{
    fn totals(tokens:u64,gain:u64,loss:u64,a:&Confirmation,d:&DeepAudit)->Self{
        Self([tokens,gain,loss,a.tokens,a.discovered_fibres as u64,a.proposed_leaves as u64,
            a.accepted_leaves as u64,a.gain,a.loss,d.proposed as u64,d.accepted as u64,d.gain,d.loss])
    }
    fn difference(self,old:Self)->Self{Self(std::array::from_fn(|i|self.0[i]-old.0[i]))}
    fn add_to(self,t:&mut u64,g:&mut u64,l:&mut u64,a:&mut Confirmation,d:&mut DeepAudit){
        let v=self.0;
        *t+=v[0];*g+=v[1];*l+=v[2];a.tokens+=v[3];a.discovered_fibres+=v[4] as usize;
        a.proposed_leaves+=v[5] as usize;a.accepted_leaves+=v[6] as usize;
        a.gain+=v[7];a.loss+=v[8];d.proposed+=v[9] as usize;d.accepted+=v[10] as usize;d.gain+=v[11];d.loss+=v[12];
    }
    fn valid(self,root:Option<&Rule>,deep:Option<&DeepRule>)->bool{
        let v=self.0;
        v.iter().all(|&x|x<=2_000_000)&&v[0]>=8&&v[3]>=8&&v[1]+v[2]<=v[0]&&v[4]<=1&&
        v[5]<=3*v[4]&&v[6]<=v[5]&&v[7]+v[8]<=v[3]&&v[7]>=v[8]&&
        v[9]<=9*v[4]&&v[10]<=v[9]&&v[11]+v[12]<=v[3]&&v[11]>=v[12]&&
        v[6]==root.map_or(0,|r|r.leaves.iter().flatten().count()) as u64&&
        v[10]==deep.map_or(0,|r|r.children.values().map(|c|c.leaves.iter().flatten().count()).sum::<usize>()) as u64
    }
}
pub struct EventModel{
    model:Model,rules:BTreeMap<Key,Rule>,live:[bool;BANKS],
    gate_tokens:u64,gate_gain:u64,gate_loss:u64,work:usize,
    confirmed:Option<Confirmation>,
    fusion:Option<BTreeMap<Stratum,Signed>>,
    deep:BTreeMap<Key,DeepRule>,deep_audit:DeepAudit,
    event_shadow:Option<Model>,fusion_shadow:Option<Model>,fibre_audit:BTreeMap<Key,FibreAudit>,fusion_credits:FibreCredits,
}
impl EventModel{
    pub fn learn(s:&Source,b:Budget)->Result<Self,&'static str>{
        let obs=event_observations(s)?;
        let mut d=1usize;while 3u32.pow(d as u32)<s.vocab{d+=1;}
        if (H+BANKS)*(d+1)>=NATIVE_WIDTH{return Err("event state carrier");}
        if obs.len().saturating_mul(12)>b.cells{return Err("event cells budget");}
        let feature_work=obs.len().checked_mul(BANKS*d*4+16).ok_or("event work overflow")?;
        let shadow=Source{vocab:s.vocab,rows:s.rows.iter().filter(|(g,_)|!gate_held(*g)).cloned().collect()};
        if shadow.rows.is_empty()||shadow.rows.len()==s.rows.len(){return Err("event disjoint asset gate");}
        let remaining=b.work.checked_sub(feature_work).ok_or("event feature budget")?;
        let base=Model::learn(&shadow,Budget{work:remaining,..b})?;
        let mut groups=BTreeMap::<Key,Vec<&EventObs>>::new();
        for r in &obs{groups.entry(r.state.h.key()).or_default().push(r);}
        let mut rules=BTreeMap::new();let mut live=[false;BANKS];
        let mut gate_tokens=0;let mut gate_gain=0;let mut gate_loss=0;
        for (key,rs) in groups{
            let fit_groups=rs.iter().filter(|r|!gate_held(r.g)).map(|r|r.g).collect::<BTreeSet<_>>();
            let val_groups=rs.iter().filter(|r|gate_held(r.g)).map(|r|r.g).collect::<BTreeSet<_>>();
            let fit=rs.iter().filter(|r|!gate_held(r.g)).count();
            let val=rs.iter().filter(|r|gate_held(r.g)).map(|&r|(r,base.predict(r.state.h).0)).collect::<Vec<_>>();
            if key.0==MISSING||fit<16||fit_groups.len()<2||val.len()<8||val_groups.is_empty(){continue;}
            gate_tokens+=val.len() as u64;
            let mut best=None;let mut best_net=0i64;
            for bank in 0..BANKS{for digit in 0..d{
                let f=ReadFeature{bank,digit};let l=leaves(&table(&rs,f,true));
                let mut signed=Signed::default();
                for &(r,y0) in &val{signed.add(y0,select(f,&l,r.state,y0),r.y);}
                let net=signed.gain as i64-signed.loss as i64;
                if signed.admits()&&net>best_net{best=Some((f,signed));best_net=net;}
            }}
            if let Some((f,signed))=best{
                live[f.bank]=true;gate_gain+=signed.gain;gate_loss+=signed.loss;
                rules.insert(key,Rule{feature:f,leaves:leaves(&table(&rs,f,false))});
            }
        }
        let spent=feature_work.checked_add(base.work).ok_or("event total work")?;
        drop(base);drop(shadow);drop(obs);
        let model=Model::learn(s,Budget{work:b.work.checked_sub(spent).ok_or("event refit budget")?,..b})?;
        let work=spent.checked_add(model.work).ok_or("event final work")?;
        Ok(Self{model,rules,live,gate_tokens,gate_gain,gate_loss,work,confirmed:None,fusion:None,deep:BTreeMap::new(),deep_audit:DeepAudit::default(),event_shadow:None,fusion_shadow:None,fibre_audit:BTreeMap::new(),fusion_credits:FibreCredits::new()})
    }
    /// Three disjoint training asset roles: fit, discovery, confirmation.
    /// Freeze each leaf BEFORE confirmation; no refit of that leaf using
    /// confirmation outcomes. Fall back to the stronger suffix control.
    pub fn learn_confirmed(s:&Source,b:Budget)->Result<Self,&'static str>{
        Self::learn_confirmed_observations(s.vocab,&event_observations(s)?,b,false,&mut DiscoveryCredit::native(),None)
    }
    fn learn_confirmed_observations(vocab:u32,obs:&[EventObs],b:Budget,recursive:bool,device:&mut DiscoveryCredit<'_>,
        reuse:Option<(&EventModel,&BTreeSet<Key>)>)->Result<Self,&'static str>{
        Self::learn_confirmed_fibres(vocab,obs,b,recursive,device,reuse,None,false,None)
    }
    fn learn_confirmed_fibres(vocab:u32,obs:&[EventObs],b:Budget,recursive:bool,device:&mut DiscoveryCredit<'_>,
        reuse:Option<(&EventModel,&BTreeSet<Key>)>,prepared:Option<(Model,Model,usize,[usize;3])>,streamed:bool,
        mut cache:Option<(&mut FeatureCache,&BTreeSet<u32>)>)->Result<Self,&'static str>{
        let local=prepared.is_some();
        let mut d=1usize;while 3u32.pow(d as u32)<vocab{d+=1;}
        if (H+BANKS)*(d+1)>=NATIVE_WIDTH{return Err("confirmed event carrier");}
        let mass=if let Some((_,_,mass,_))=&prepared{*mass}else{
            obs.iter().try_fold(0usize,|a,r|a.checked_add(usize::try_from(r.n).ok()?)).ok_or("confirmed event weighted mass")?
        };
        if mass==0||mass>(if streamed{STREAM_MASS}else{2_000_000})||streamed&&!local{return Err("confirmed event weighted mass");}
        if !streamed&&mass.saturating_mul(12)>b.cells{return Err("confirmed event cells");}
        let feature_work=mass.checked_mul(BANKS*d*(if recursive{8}else{4})+24).ok_or("confirmed event work")?;
        let fit_source=obs.iter().filter(|r|role(r.g)==2)
            .map(|r|Obs{h:r.state.h,y:r.y,g:r.g,n:r.n}).collect::<Vec<_>>();
        let asset_counts:[usize;3]=if let Some((_,_,_,a))=&prepared{*a}else{
            std::array::from_fn(|i|obs.iter().filter(|r|role(r.g)==i).map(|r|r.g).collect::<BTreeSet<_>>().len())
        };
        if asset_counts.iter().any(|&n|n<2){return Err("confirmed event needs three disjoint asset roles");}
        let shadow_reuse=reuse.and_then(|(old,keys)|old.event_shadow.as_ref().map(|m|(m,keys)));
        let (base,prepared_full)=match prepared{
            Some((base,full,_,_))=>(base,Some(full)),
            None=>(Model::learn_observations_device(vocab,&fit_source,Budget{work:b.work.checked_sub(feature_work).ok_or("confirmed feature budget")?,..b},shadow_reuse,device)?,None),
        };
        let mut groups=BTreeMap::<Key,Vec<&EventObs>>::new();
        for r in obs{groups.entry(r.state.h.key()).or_default().push(r);}
        let mut rules=BTreeMap::new();let mut live=[false;BANKS];
        let mut gate_tokens=0u64;let mut gate_gain=0u64;let mut gate_loss=0u64;
        let mut audit=Confirmation{asset_counts,..Confirmation::default()};
        let mut deep=BTreeMap::new();let mut deep_audit=DeepAudit::default();let mut fibre_audit=BTreeMap::new();
        if local{
            let (old,affected)=reuse.ok_or("missing local event predecessor")?;
            for (&key,&a) in &old.fibre_audit{
                if affected.contains(&key){continue;}
                if !a.valid(old.rules.get(&key),old.deep.get(&key)){return Err("prior event fibre audit");}
                a.add_to(&mut gate_tokens,&mut gate_gain,&mut gate_loss,&mut audit,&mut deep_audit);
                if let Some(r)=old.rules.get(&key){live[r.feature.bank]=true;rules.insert(key,r.clone());}
                if let Some(r)=old.deep.get(&key){
                    live[r.root.bank]=true;for c in r.children.values(){live[c.feature.bank]=true;}
                    deep.insert(key,r.clone());
                }
                fibre_audit.insert(key,a);
            }
        }
        for (key,rs) in groups{
            let fit=rs.iter().copied().filter(|r|role(r.g)==2).collect::<Vec<_>>();
            let discovery=rs.iter().copied().filter(|r|role(r.g)==0)
                .map(|r|(r,base.suffix(r.state.h))).collect::<Vec<_>>();
            let confirm=rs.iter().copied().filter(|r|role(r.g)==1)
                .map(|r|(r,base.suffix(r.state.h))).collect::<Vec<_>>();
            if key.0==MISSING||fit.iter().map(|r|r.n).sum::<u64>()<16||discovery.iter().map(|(r,_)|r.n).sum::<u64>()<8||confirm.iter().map(|(r,_)|r.n).sum::<u64>()<8||
                fit.iter().map(|r|r.g).collect::<BTreeSet<_>>().len()<2{continue;}
            // All suffix keys contain this pair, and fit support
            // guarantees the pair fallback exists. An untouched pair
            // cannot acquire a changed fitted suffix. Check it anyway
            // on the exact original discovery and confirmation rows.
            if let Some((old,_))=reuse.filter(|(_,keys)|!keys.contains(&key)){
                let old_base=old.event_shadow.as_ref().ok_or("missing prior event shadow")?;
                if discovery.iter().chain(confirm.iter()).any(|(r,y)|old_base.suffix(r.state.h)!=*y){
                    return Err("unchanged event suffix mismatch");
                }
                let a=*old.fibre_audit.get(&key).ok_or("missing unchanged event fibre audit")?;
                if !a.valid(old.rules.get(&key),old.deep.get(&key)){return Err("prior event fibre audit");}
                if a.0[0]!=discovery.iter().map(|(r,_)|r.n).sum::<u64>()||
                    a.0[3]!=confirm.iter().map(|(r,_)|r.n).sum::<u64>(){
                    return Err("unchanged event evidence mass");
                }
                a.add_to(&mut gate_tokens,&mut gate_gain,&mut gate_loss,&mut audit,&mut deep_audit);
                if let Some(r)=old.rules.get(&key){live[r.feature.bank]=true;rules.insert(key,r.clone());}
                if let Some(r)=old.deep.get(&key){
                    live[r.root.bank]=true;for c in r.children.values(){live[c.feature.bank]=true;}
                    deep.insert(key,r.clone());
                }
                fibre_audit.insert(key,a);continue;
            }
            // Signed credit retains original suffix/target pairs. A new
            // fitted suffix can change on OLD rows; in that case rebuild
            // discovery and confirmation projections, not just delta.
            let mut event_cache=cache.as_mut().map(|(store,new_groups)|{
                let stable=reuse.and_then(|(old,_)|old.event_shadow.as_ref()).is_some_and(|old|
                    discovery.iter().chain(confirm.iter()).all(|(r,y)|new_groups.contains(&r.g)||old.suffix(r.state.h)==*y));
                EventCache{store:&mut **store,new_groups:*new_groups,key,stable}
            });
            let before=FibreAudit::totals(gate_tokens,gate_gain,gate_loss,&audit,&deep_audit);
            gate_tokens+=discovery.iter().map(|(r,_)|r.n).sum::<u64>();audit.tokens+=confirm.iter().map(|(r,_)|r.n).sum::<u64>();
            let span=device.proposal_rows(&fit,&discovery,None)?;
            let fit_span=event_fit_span(&fit,device)?;
            let mut candidates=Vec::new();
            for bank in 0..BANKS{for digit in 0..d{
                let f=ReadFeature{bank,digit};let l=fitted_event_leaves(&fit,f,fit_span,device,&mut event_cache,0)?;
                let signed=event_signed(&discovery,f,&l,None,&mut event_cache,0)?;
                let index=device.score_index();
                let signed=device.proposal(span,f,&fit,&discovery,signed)?;
                candidates.push((f,l,(index,signed)));
            }}
            let scores=candidates.iter().map(|c|c.2).collect::<Vec<_>>();
            if let Some(winner)=device.signed_winner(&scores)?{
                let (f,mut l,(_,signed))=candidates[winner];
                audit.discovered_fibres+=1;gate_gain+=signed.gain;gate_loss+=signed.loss;
                if recursive{
                    if let Some(r)=recursive_rule(f,&l,&fit,&discovery,&confirm,d,&mut deep_audit,device,&mut event_cache)?{
                        live[r.root.bank]=true;
                        for child in r.children.values(){live[child.feature.bank]=true;}
                        deep.insert(key,r);
                    }
                }
                // The confirmation partition never proposes another
                // feature or target. It only accepts/refuses frozen leaves.
                for i in 0..3{
                    let Some(y)=l[i] else{continue;};audit.proposed_leaves+=1;
                    let (ok,credit)=confirmation_credit(&confirm,f,i,y,None,device,&mut event_cache,0)?;
                    if ok{
                        audit.accepted_leaves+=1;audit.gain+=credit.gain;audit.loss+=credit.loss;
                    }else{l[i]=None;}
                }
                if l.iter().any(Option::is_some){
                    live[f.bank]=true;rules.insert(key,Rule{feature:f,leaves:l});
                }
            }
            let a=FibreAudit::totals(gate_tokens,gate_gain,gate_loss,&audit,&deep_audit).difference(before);
            if !a.valid(rules.get(&key),deep.get(&key)){return Err("new event fibre audit");}
            fibre_audit.insert(key,a);
        }
        let spent=feature_work.checked_add(base.work).ok_or("confirmed event total work")?;
        drop(fit_source);
        let full=obs.iter().map(|r|Obs{h:r.state.h,y:r.y,g:r.g,n:r.n}).collect::<Vec<_>>();
        // The fallback may improve/change when fitted on all train.
        // Frozen event leaves are not recalculated. Independent dev
        // is still needed for transfer of the signed confirmation.
        let remaining=if streamed{b.work}else{b.work.checked_sub(spent).ok_or("confirmed refit budget")?};
        let model=match prepared_full{
            Some(model)=>model,
            None=>Model::learn_observations_device(vocab,&full,Budget{work:remaining,..b},reuse.map(|(old,keys)|(&old.model,keys)),device)?,
        };
        if !streamed&&model.work>remaining{return Err("confirmed refit budget");}
        let work=spent.checked_add(model.work).ok_or("confirmed final work")?;
        Ok(Self{model,rules,live,gate_tokens,gate_gain,gate_loss,work,confirmed:Some(audit),fusion:None,deep,deep_audit,event_shadow:Some(base),fusion_shadow:None,fibre_audit,fusion_credits:FibreCredits::new()})
    }
    /// Weld the two existing independently acquired consumers without
    /// selecting a new policy on development labels. Full-train model
    /// identity must be exact, not just equal aggregate accuracy.
    pub fn learn_weld(s:&Source,b:Budget)->Result<Self,&'static str>{
        Self::learn_weld_observations(s.vocab,&event_observations(s)?,b)
    }
    fn learn_weld_observations(vocab:u32,obs:&[EventObs],b:Budget)->Result<Self,&'static str>{
        Self::learn_weld_with(vocab,obs,b,&mut DiscoveryCredit::native(),None)
    }
    fn learn_weld_with(vocab:u32,obs:&[EventObs],b:Budget,device:&mut DiscoveryCredit<'_>,
        reuse:Option<(&EventModel,&BTreeSet<Key>)>)->Result<Self,&'static str>{
        let ordinary=obs.iter().map(|r|Obs{h:r.state.h,y:r.y,g:r.g,n:r.n}).collect::<Vec<_>>();
        let shadow_reuse=reuse.and_then(|(old,keys)|old.fusion_shadow.as_ref().map(|m|(m,keys,&old.fusion_credits)));
        let (gate,_,_,_,_,_,_,spent,shadow,credits)=Fusion::acquire_gate(vocab,&ordinary,b,shadow_reuse,device)?;
        drop(ordinary);
        let remaining=b.work.checked_sub(spent).ok_or("weld fusion work budget")?;
        let mut e=Self::learn_confirmed_observations(vocab,obs,Budget{work:remaining,..b},true,device,reuse)?;
        // Both consumers share the same full-training geometry by
        // construction. The independent standalone fusion remains a
        // regression oracle; it need not fit a second full model here.
        e.work=e.work.checked_add(spent).ok_or("weld work overflow")?;
        e.fusion=Some(gate);e.fusion_shadow=Some(shadow);e.fusion_credits=credits;
        Ok(e)
    }
    // BIDI locality: pair support fixes each eligible event fallback;
    // unsupported fusion pairs have identical suffix/geometry fallback.
    // Untouched evidence therefore never needs to be revisited. The
    // global admission is still calculated from all signed fibre sums.
    fn retained_cells(&self)->usize{
        self.model.retained_cells()+self.event_shadow.as_ref().map_or(0,Model::retained_cells)+
        self.fusion_shadow.as_ref().map_or(0,Model::retained_cells)+self.rules.len()+self.deep.len()+
        self.deep.values().map(|r|r.children.len()).sum::<usize>()+self.fibre_audit.len()+
        self.fusion.as_ref().map_or(0,|g|g.len())+self.fusion_credits.len()+
        self.fusion_credits.values().map(|v|v.len()).sum::<usize>()
    }
    fn extend_weld_fibres(prior:&Self,old:&[EventObs],new:&[EventObs],affected:&BTreeSet<Key>,
        stats:&[HistoryMarginal;3],asset_counts:[usize;3],b:Budget,device:&mut DiscoveryCredit<'_>,streamed:bool,
        mut cache:Option<(&mut FeatureCache,&BTreeSet<u32>)>)
        ->Result<Self,&'static str>{
        fn project(rows:&[EventObs],kind:usize)->Vec<Obs>{
            rows.iter().filter(|r|match kind{0=>true,1=>role(r.g)==2,_=>!gate_held(r.g)})
                .map(|r|Obs{h:r.state.h,y:r.y,g:r.g,n:r.n}).collect()
        }
        let old_fusion=prior.fusion_shadow.as_ref().ok_or("local fusion predecessor")?;
        let fusion=old_fusion.extend_from_fibres(&project(old,2),&project(new,2),affected,&stats[2],b,device,streamed,cache.as_mut().map(|(c,g)|(&mut **c,2,*g)))?;
        let gate_mass=stats[0].mass.checked_sub(stats[2].mass).ok_or("local fusion mass")?;
        if gate_mass==0{return Err("fusion needs disjoint training asset groups");}
        let spent=fusion.work.checked_add(gate_mass.saturating_mul(16)).ok_or("local fusion work overflow")?;
        let mut credits=prior.fusion_credits.clone();
        credits.retain(|key,_|!affected.contains(key));
        let mut device_rows=FusionDeviceRows::new();
        if device.active(){for c in credits.values(){retained_fusion_rows(&mut device_rows,c);}}
        for r in new.iter().filter(|r|gate_held(r.g)){
            let h=r.state.h;let (suffix,depth,support)=fusion.suffix_evidence(h);
            let geometry=fusion.predict_packed(h)?;
            if geometry!=fusion.predict(h).0{return Err("local fusion packed mismatch");}
            if suffix!=geometry{
                let k=fusion.stratum(h,depth,support);
                if device.active(){original_fusion_row(&mut device_rows,k,suffix,geometry,r.y,r.n);}
                credits.entry(h.key()).or_default().entry(k).or_default().add_weight(suffix,geometry,r.y,r.n);
            }
        }
        let gate=aggregate_fusion_device(&credits,device_rows,device)?;
        let remaining=if streamed{b.work}else{b.work.checked_sub(spent).ok_or("local weld fusion work budget")?};
        let budget=Budget{work:remaining,..b};
        let base=prior.event_shadow.as_ref().ok_or("local event predecessor")?
            .extend_from_fibres(&project(old,1),&project(new,1),affected,&stats[1],budget,device,streamed,cache.as_mut().map(|(c,g)|(&mut **c,1,*g)))?;
        let full=prior.model.extend_from_fibres(&project(old,0),&project(new,0),affected,&stats[0],budget,device,streamed,cache.as_mut().map(|(c,g)|(&mut **c,0,*g)))?;
        let mut out=Self::learn_confirmed_fibres(prior.model.pack.len() as u32,new,budget,true,device,
            Some((prior,affected)),Some((base,full,stats[0].mass,asset_counts)),streamed,cache)?;
        out.work=out.work.checked_add(spent).ok_or("local weld work overflow")?;
        out.fusion=Some(gate);out.fusion_shadow=Some(fusion);out.fusion_credits=credits;
        Ok(out)
    }
    /// Complete combined inference checkpoint. No train data is
    /// consulted to restore either the event policy or fusion policy.
    pub fn snapshot(&self,id:&str)->Result<String,&'static str>{
        use std::fmt::Write;
        let a=self.confirmed.as_ref().ok_or("weld snapshot requires confirmed event")?;
        let gate=self.fusion.as_ref().ok_or("weld snapshot requires fusion")?;
        let base=self.model.snapshot(id)?;
        let event=self.event_shadow.as_ref().ok_or("weld event shadow")?.snapshot(id)?;
        let fusion=self.fusion_shadow.as_ref().ok_or("weld fusion shadow")?.snapshot(id)?;
        let mut out=format!("X369WELD3 {id} {} {} {}\n",base.len(),event.len(),fusion.len());
        out.push_str(&base);out.push_str(&event);out.push_str(&fusion);
        writeln!(out,"{} {} {} {}",self.gate_tokens,self.gate_gain,self.gate_loss,self.work).unwrap();
        writeln!(out,"{} {} {} {} {} {} {} {} {}",a.asset_counts[0],a.asset_counts[1],a.asset_counts[2],
            a.tokens,a.discovered_fibres,a.proposed_leaves,a.accepted_leaves,a.gain,a.loss).unwrap();
        writeln!(out,"{}",self.rules.len()).unwrap();
        for (&(p,x),r) in &self.rules{
            writeln!(out,"{p} {x} {} {} {} {} {}",r.feature.bank,r.feature.digit,
                r.leaves[0].unwrap_or(MISSING),r.leaves[1].unwrap_or(MISSING),r.leaves[2].unwrap_or(MISSING)).unwrap();
        }
        writeln!(out,"{}",gate.len()).unwrap();
        for (&(depth,support,family,leaf),v) in gate{
            writeln!(out,"{depth} {support} {family} {leaf} {} {} {}",v.gain,v.loss,v.disagreements).unwrap();
        }
        let a=&self.deep_audit;
        writeln!(out,"{} {} {} {}",a.proposed,a.accepted,a.gain,a.loss).unwrap();
        writeln!(out,"{}",self.deep.len()).unwrap();
        for (&(p,x),r) in &self.deep{
            writeln!(out,"{p} {x} {} {} {}",r.root.bank,r.root.digit,r.children.len()).unwrap();
            for (&i,c) in &r.children{
                writeln!(out,"{i} {} {} {} {} {}",c.feature.bank,c.feature.digit,
                    c.leaves[0].unwrap_or(MISSING),c.leaves[1].unwrap_or(MISSING),c.leaves[2].unwrap_or(MISSING)).unwrap();
            }
        }
        writeln!(out,"{}",self.fibre_audit.len()).unwrap();
        for (&(p,x),a) in &self.fibre_audit{
            write!(out,"{p} {x}").unwrap();
            for v in a.0{write!(out," {v}").unwrap();}
            out.push('\n');
        }
        if aggregate_fusion(&self.fusion_credits)?!=*gate{return Err("weld fusion credit sum");}
        writeln!(out,"{}",self.fusion_credits.len()).unwrap();
        for (&(p,x),strata) in &self.fusion_credits{
            writeln!(out,"{p} {x} {}",strata.len()).unwrap();
            for (&(depth,support,family,leaf),v) in strata{
                writeln!(out,"{depth} {support} {family} {leaf} {} {} {}",v.gain,v.loss,v.disagreements).unwrap();
            }
        }
        if out.len()>128<<20{return Err("weld snapshot bytes");}
        Ok(out)
    }
    pub fn restore(raw:&str,id:&str,b:Budget)->Result<Self,&'static str>{
        if raw.len()>128<<20||!snapshot_identity(id){return Err("weld snapshot extent/identity");}
        let (header,rest)=raw.split_once('\n').ok_or("weld header")?;
        let mut it=header.split_whitespace();
        if it.next()!=Some("X369WELD3")||it.next()!=Some(id){return Err("weld checkpoint identity");}
        let n:usize=number(&mut it)?;let e:usize=number(&mut it)?;let f:usize=number(&mut it)?;
        let end_event=n.checked_add(e).ok_or("weld event extent")?;
        let end=end_event.checked_add(f).ok_or("weld fusion extent")?;
        if it.next().is_some()||end>rest.len()||![n,end_event,end].iter().all(|&k|rest.is_char_boundary(k)){
            return Err("weld model extents");
        }
        let model=Model::restore(&rest[..n],id,b)?;
        let event_shadow=Model::restore(&rest[n..end_event],id,b)?;
        let fusion_shadow=Model::restore(&rest[end_event..end],id,b)?;
        if event_shadow.pack.len()!=model.pack.len()||fusion_shadow.pack.len()!=model.pack.len(){return Err("weld shadow vocabulary");}
        let vocab=model.pack.len() as u32;
        let d=model.codes.encode(0)?.width();
        let mut it=rest[end..].split_whitespace();
        let gate_tokens:u64=number(&mut it)?;let gate_gain:u64=number(&mut it)?;
        let gate_loss:u64=number(&mut it)?;let work:usize=number(&mut it)?;
        let a=Confirmation{asset_counts:[number(&mut it)?,number(&mut it)?,number(&mut it)?],
            tokens:number(&mut it)?,discovered_fibres:number(&mut it)?,proposed_leaves:number(&mut it)?,
            accepted_leaves:number(&mut it)?,gain:number(&mut it)?,loss:number(&mut it)?};
        if a.asset_counts.iter().any(|&n|n<2||n>STREAM_MASS)||a.tokens>STREAM_MASS as u64||
            gate_tokens>STREAM_MASS as u64||gate_gain.checked_add(gate_loss).filter(|&v|v<=gate_tokens).is_none()||
            a.gain.checked_add(a.loss).filter(|&v|v<=a.tokens).is_none()||a.gain<a.loss||
            a.accepted_leaves>a.proposed_leaves||a.proposed_leaves>a.discovered_fibres.saturating_mul(3)||
            work as u64>STREAM_AUDIT_WORK{return Err("weld checkpoint metrics");}
        let mut cells=0usize;let mut live=[false;BANKS];let mut rules=BTreeMap::new();
        let mut accepted=0usize;
        for _ in 0..extent(&mut it,&mut cells,b.cells)?{
            let p:u32=number(&mut it)?;let x:u32=number(&mut it)?;
            let bank:usize=number(&mut it)?;let digit:usize=number(&mut it)?;
            if p>=vocab||x>=vocab||bank>=BANKS||digit>=d||!model.two.contains_key(&(p,x)){
                return Err("weld checkpoint rule domain");
            }
            let mut leaves=[None;3];
            for l in &mut leaves{
                let y:u32=number(&mut it)?;
                if y!=MISSING{if y>=vocab{return Err("weld checkpoint leaf");}*l=Some(y);accepted+=1;}
            }
            if leaves.iter().all(Option::is_none)||rules.insert((p,x),Rule{feature:ReadFeature{bank,digit},leaves}).is_some(){
                return Err("weld checkpoint rule duplicate/empty");
            }
            live[bank]=true;
        }
        if accepted!=a.accepted_leaves||rules.len()>a.discovered_fibres{return Err("weld leaf accounting");}
        let mut gate=BTreeMap::new();
        for _ in 0..extent(&mut it,&mut cells,b.cells)?{
            let depth:usize=number(&mut it)?;let support:u8=number(&mut it)?;
            let family:u8=number(&mut it)?;let leaf:u8=number(&mut it)?;
            let v=Signed{gain:number(&mut it)?,loss:number(&mut it)?,disagreements:number(&mut it)?};
            if depth>H||support>4||family>3||leaf>4||v.disagreements==0||v.disagreements>2_000_000||
                v.gain.checked_add(v.loss).filter(|&n|n<=v.disagreements).is_none()||
                gate.insert((depth,support,family,leaf),v).is_some(){return Err("weld checkpoint gate");}
        }
        let deep_audit=DeepAudit{proposed:number(&mut it)?,accepted:number(&mut it)?,gain:number(&mut it)?,loss:number(&mut it)?};
        if deep_audit.accepted>deep_audit.proposed||deep_audit.gain<deep_audit.loss||
            deep_audit.gain.checked_add(deep_audit.loss).filter(|&n|n<=a.tokens).is_none(){
            return Err("recursive checkpoint accounting");
        }
        let mut deep=BTreeMap::new();let mut count=0usize;
        for _ in 0..extent(&mut it,&mut cells,b.cells)?{
            let p:u32=number(&mut it)?;let x:u32=number(&mut it)?;
            let bank:usize=number(&mut it)?;let digit:usize=number(&mut it)?;
            let root=ReadFeature{bank,digit};
            if p>=vocab||x>=vocab||bank>=BANKS||digit>=d||!model.two.contains_key(&(p,x)){
                return Err("recursive checkpoint root");
            }
            let n=extent(&mut it,&mut cells,b.cells)?;
            if !(1..=3).contains(&n){return Err("recursive checkpoint extent");}
            let mut children=BTreeMap::new();
            for _ in 0..n{
                let i:u32=number(&mut it)?;let bank:usize=number(&mut it)?;let digit:usize=number(&mut it)?;
                let feature=ReadFeature{bank,digit};
                if i>=3||bank>=BANKS||digit>=d||feature==root{return Err("recursive checkpoint feature");}
                let mut leaves=[None;3];
                for l in &mut leaves{
                    let y:u32=number(&mut it)?;
                    if y!=MISSING{if y>=vocab{return Err("recursive checkpoint leaf");}*l=Some(y);count+=1;}
                }
                if leaves.iter().all(Option::is_none)||children.insert(i,Rule{feature,leaves}).is_some(){
                    return Err("recursive checkpoint child");
                }
                live[bank]=true;
            }
            live[root.bank]=true;
            if deep.insert((p,x),DeepRule{root,children}).is_some(){return Err("recursive duplicate root");}
        }
        if count!=deep_audit.accepted{return Err("recursive checkpoint accounting");}
        let mut fibre_audit=BTreeMap::new();let mut total=[0u64;13];
        for _ in 0..extent(&mut it,&mut cells,b.cells)?{
            let p:u32=number(&mut it)?;let x:u32=number(&mut it)?;let key=(p,x);
            let mut v=[0u64;13];for z in &mut v{*z=number(&mut it)?;}
            let fa=FibreAudit(v);
            if p>=vocab||x>=vocab||!model.two.contains_key(&key)||!event_shadow.two.contains_key(&key)||
                !fa.valid(rules.get(&key),deep.get(&key))||fibre_audit.insert(key,fa).is_some(){
                return Err("weld fibre audit domain/accounting");
            }
            for i in 0..13{total[i]=total[i].checked_add(v[i]).ok_or("weld fibre audit overflow")?;}
        }
        if total!=FibreAudit::totals(gate_tokens,gate_gain,gate_loss,&a,&deep_audit).0||
            rules.keys().chain(deep.keys()).any(|k|!fibre_audit.contains_key(k)){
            return Err("weld fibre audit sum");
        }
        let mut fusion_credits=FibreCredits::new();
        for _ in 0..extent(&mut it,&mut cells,b.cells)?{
            let p:u32=number(&mut it)?;let x:u32=number(&mut it)?;let key=(p,x);
            if x>=vocab||(p!=MISSING&&p>=vocab)||!model.two.contains_key(&key)||!fusion_shadow.two.contains_key(&key){
                return Err("weld fusion credit key");
            }
            let n=extent(&mut it,&mut cells,b.cells)?;
            if n==0||n>900{return Err("weld fusion credit extent");}
            let mut strata=BTreeMap::new();
            for _ in 0..n{
                let depth:usize=number(&mut it)?;let support:u8=number(&mut it)?;
                let family:u8=number(&mut it)?;let leaf:u8=number(&mut it)?;
                let v=Signed{gain:number(&mut it)?,loss:number(&mut it)?,disagreements:number(&mut it)?};
                if depth>H||support>4||family>3||leaf>4||v.disagreements==0||v.disagreements>2_000_000||
                    v.gain.checked_add(v.loss).filter(|&n|n<=v.disagreements).is_none()||
                    strata.insert((depth,support,family,leaf),v).is_some(){return Err("weld fusion local credit");}
            }
            if fusion_credits.insert(key,strata).is_some(){return Err("duplicate fusion credit key");}
        }
        if aggregate_fusion(&fusion_credits)?!=gate||it.next().is_some(){return Err("weld fusion credit sum/trailing");}
        let out=Self{model,rules,live,gate_tokens,gate_gain,gate_loss,work,confirmed:Some(a),fusion:Some(gate),deep,deep_audit,
            event_shadow:Some(event_shadow),fusion_shadow:Some(fusion_shadow),fibre_audit,fusion_credits};
        if out.snapshot(id)?!=raw{return Err("noncanonical weld checkpoint");}
        Ok(out)
    }
    fn fusion_readout(&self,h:History)->u32{
        let (suffix,depth,support)=self.model.suffix_evidence(h);
        self.fusion.as_ref().map_or(suffix,|gate|self.model.fusion_choice(gate,h,suffix,depth,support,self.model.predict(h).0))
    }
    fn event_readout(&self,s:EventState)->u32{
        let base=self.fallback(s.h);
        self.rules.get(&s.h.key()).map_or(base,|r|select(r.feature,&r.leaves,s,base))
    }
    fn fallback(&self,h:History)->u32{
        if self.confirmed.is_some(){self.model.suffix(h)}else{self.model.predict(h).0}
    }
    // Exact consumer-relative quotient: the full eight-token history
    // plus only the event digits actually read by acquired rules.
    // Full lexical bank addresses are retained for provenance but
    // must not artificially extend the measured useful state cycle.
    fn cycle_key(&self,s:EventState,used:&BTreeSet<(usize,usize)>)->(History,Vec<u32>){
        (s.h,used.iter().map(|&(bank,digit)|s.digit(bank,digit)).collect())
    }
    fn base_weld(&self,s:EventState)->u32{
        let event=self.event_readout(s);
        if self.fusion.is_some(){
            // Preserve every confirmed event intervention. Fusion may
            // intervene only on the remaining suffix-equal fibre.
            // This priority is structural, not a learned oracle.
            if event==self.model.suffix(s.h){self.fusion_readout(s.h)}else{event}
        }else{event}
    }
    fn reference(&self,s:EventState)->u32{
        let base=self.base_weld(s);
        self.deep.get(&s.h.key()).map_or(base,|r|recursive_readout(r,s,base))
    }
    fn used_event_digits(&self,recursive:bool)->BTreeSet<(usize,usize)>{
        let mut used=self.rules.values().map(|r|(r.feature.bank,r.feature.digit)).collect::<BTreeSet<_>>();
        if recursive{for r in self.deep.values(){
            used.insert((r.root.bank,r.root.digit));
            used.extend(r.children.values().map(|c|(c.feature.bank,c.feature.digit)));
        }}
        used
    }
    pub fn report(&self,s:&Source)->Result<String,&'static str>{
        if s.vocab as usize!=self.model.pack.len(){return Err("event evaluation vocabulary");}
        let mut exact=0u64;let mut geometry=0u64;let mut suffix=0u64;let mut backoff=0u64;let mut tokens=0u64;
        let mut signed=Signed::default();let mut relative_suffix=Signed::default();
        let mut old_context_tokens=0u64;let mut old_context_exact=0u64;let mut old_context_geometry=0u64;
        let mut reopen=0usize;
        let mut event_exact=0u64;let mut fusion_exact=0u64;let mut base_weld_exact=0u64;
        let mut recursion=Signed::default();let mut base_vs_event=Signed::default();
        let mut event_relative=Signed::default();let mut fusion_relative=Signed::default();
        let mut overlap=0u64;let mut conflicts=0u64;let mut fusion_on_event_idle=0u64;
        let mut event_relative_suffix=Signed::default();let mut fusion_relative_suffix=Signed::default();
        for (_,row) in &s.rows{
            let mut live=EventSession::new(self)?;let mut r=EventState::empty();
            for (i,p) in row.windows(2).enumerate(){
                if i==row.len()/2{
                    let words=live.state.as_words().to_vec();
                    live=EventSession::new(self)?;live.restore(words)?;live.verify(r)?;reopen+=1;
                }
                r.advance(p[0]);let y=live.step(p[0])?;live.verify(r)?;
                if y!=self.reference(r){return Err("event F reference mismatch");}
                let g=self.model.predict(r.h).0;let a=self.model.suffix(r.h);
                tokens+=1;exact+=(y==p[1]) as u64;geometry+=(g==p[1]) as u64;
                suffix+=(a==p[1]) as u64;backoff+=(self.model.backoff(r.h)==p[1]) as u64;
                signed.add(g,y,p[1]);relative_suffix.add(a,y,p[1]);
                let e=self.event_readout(r);let f=self.fusion_readout(r.h);
                event_exact+=(e==p[1]) as u64;fusion_exact+=(f==p[1]) as u64;
                event_relative.add(e,y,p[1]);fusion_relative.add(f,y,p[1]);
                let w=self.base_weld(r);base_weld_exact+=(w==p[1]) as u64;
                recursion.add(w,y,p[1]);base_vs_event.add(e,w,p[1]);
                event_relative_suffix.add(a,e,p[1]);fusion_relative_suffix.add(a,f,p[1]);
                overlap+=(e!=a&&f!=a) as u64;
                conflicts+=(e!=a&&f!=a&&e!=f) as u64;
                fusion_on_event_idle+=(e==a&&f!=a) as u64;
                if r.bank.iter().any(|&x|x!=MISSING){
                    old_context_tokens+=1;old_context_exact+=(y==p[1]) as u64;old_context_geometry+=(g==p[1]) as u64;
                }
            }
        }
        if exact+signed.loss!=geometry+signed.gain||exact+relative_suffix.loss!=suffix+relative_suffix.gain{
            return Err("event signed residual identity");
        }
        if exact+event_relative.loss!=event_exact+event_relative.gain||
            exact+fusion_relative.loss!=fusion_exact+fusion_relative.gain||
            event_exact+event_relative_suffix.loss!=suffix+event_relative_suffix.gain||
            fusion_exact+fusion_relative_suffix.loss!=suffix+fusion_relative_suffix.gain{
            return Err("weld signed composition identity");
        }
        if self.fusion.is_some()&&base_vs_event.disagreements!=fusion_on_event_idle{
            return Err("weld nonoverlap intervention identity");
        }
        if exact+recursion.loss!=base_weld_exact+recursion.gain||base_weld_exact+base_vs_event.loss!=event_exact+base_vs_event.gain{return Err("recursive signed identity");}
        let mut samples=Vec::new();let mut cycle32=0usize;let mut cycle128=0usize;
        let mut unique32=0usize;let mut unique128=0usize;let mut repeat8=0usize;let mut baseline_repeat128=0usize;
        let mut baseline_repeat8=0usize;let mut baseline_unique128=0usize;
        let used=self.used_event_digits(true);let event_used=self.used_event_digits(false);
        let mut physical_repeat128=0usize;
        let mut suffix_repeat128=0usize;let mut suffix_unique128=0usize;let mut suffix_repeat8=0usize;
        let mut event_repeat128=0usize;let mut event_unique128=0usize;let mut event_repeat8=0usize;
        let mut fusion_repeat128=0usize;let mut fusion_unique128=0usize;let mut fusion_repeat8=0usize;
        for (_,row) in s.rows.iter().take(64){
            let mut live=EventSession::new(self)?;let mut r=EventState::empty();
            let n=row.len().saturating_sub(1).min(4);let prompt=&row[..n];
            let mut y=0;for &x in prompt{r.advance(x);y=live.step(x)?;live.verify(r)?;}
            let mut base=r.h;let mut base_seen=BTreeSet::new();let mut base_repeat=false;let mut base_out=Vec::new();
            let mut suffix_state=r.h;let mut suffix_seen=BTreeSet::new();let mut suffix_repeat=false;let mut suffix_out=Vec::new();
            let mut event_state=r;let mut event_seen=BTreeSet::new();let mut event_repeat=false;let mut event_out=Vec::new();
            let mut fusion_state=r.h;let mut fusion_seen=BTreeSet::new();let mut fusion_repeat=false;let mut fusion_out=Vec::new();
            let mut seen=BTreeSet::new();let mut physical=BTreeSet::new();let mut windows=BTreeSet::new();
            let mut repeat=false;let mut physical_repeat=false;let mut early=false;let mut out=Vec::new();
            for i in 0..128{
                if !base_seen.insert(base){base_repeat=true;}
                let base_y=self.model.predict(base).0;base_out.push(base_y);base.advance(base_y);
                if !suffix_seen.insert(suffix_state){suffix_repeat=true;}
                let suffix_y=self.model.suffix(suffix_state);suffix_out.push(suffix_y);suffix_state.advance(suffix_y);
                if !event_seen.insert(self.cycle_key(event_state,&event_used)){event_repeat=true;}
                let event_y=self.event_readout(event_state);event_out.push(event_y);event_state.advance(event_y);
                if !fusion_seen.insert(fusion_state){fusion_repeat=true;}
                let fusion_y=self.fusion_readout(fusion_state);fusion_out.push(fusion_y);fusion_state.advance(fusion_y);
                if !physical.insert(live.state.as_words().to_vec()){physical_repeat=true;}
                // The quotient itself is closed under advance, since
                // every retained event digit either persists or is
                // overwritten by the evicted full lexical input.
                if !seen.insert(self.cycle_key(r,&used)){repeat=true;if i<32{early=true;}}
                if y!=self.reference(r){return Err("event generation reference");}
                out.push(y);
                r.advance(y);y=live.step(y)?;live.verify(r)?;
                if i==63{
                    let words=live.state.as_words().to_vec();live=EventSession::new(self)?;live.restore(words)?;live.verify(r)?;
                }
            }
            let repeated_output=out.windows(8).any(|w|!windows.insert(w.to_vec()));
            repeat8+=repeated_output as usize;baseline_repeat128+=base_repeat as usize;
            let mut base_windows=BTreeSet::new();
            baseline_repeat8+=base_out.windows(8).any(|w|!base_windows.insert(w.to_vec())) as usize;
            baseline_unique128+=base_out.iter().copied().collect::<BTreeSet<_>>().len();
            suffix_repeat128+=suffix_repeat as usize;
            suffix_unique128+=suffix_out.iter().copied().collect::<BTreeSet<_>>().len();
            let mut sw=BTreeSet::new();suffix_repeat8+=suffix_out.windows(8).any(|w|!sw.insert(w.to_vec())) as usize;
            event_repeat128+=event_repeat as usize;fusion_repeat128+=fusion_repeat as usize;
            event_unique128+=event_out.iter().copied().collect::<BTreeSet<_>>().len();
            fusion_unique128+=fusion_out.iter().copied().collect::<BTreeSet<_>>().len();
            let mut ew=BTreeSet::new();event_repeat8+=event_out.windows(8).any(|w|!ew.insert(w.to_vec())) as usize;
            let mut fw=BTreeSet::new();fusion_repeat8+=fusion_out.windows(8).any(|w|!fw.insert(w.to_vec())) as usize;
            cycle32+=early as usize;cycle128+=repeat as usize;physical_repeat128+=physical_repeat as usize;
            unique32+=out[..32].iter().copied().collect::<BTreeSet<_>>().len();
            unique128+=out.iter().copied().collect::<BTreeSet<_>>().len();
            if samples.len()<8{samples.push(format!("{{\"prompt_ids\":{:?},\"tokens\":{:?},\"repeated_state\":{}}}",prompt,&out[..32],early));}
        }
        let mut extra=if let Some(a)=&self.confirmed{
            format!(",\"confirmation_asset_counts\":{:?},\"confirmation_tokens\":{},\"discovered_fibres\":{},\"proposed_leaves\":{},\"confirmed_leaves\":{},\"confirmation_gain\":{},\"confirmation_loss\":{}",a.asset_counts,a.tokens,a.discovered_fibres,a.proposed_leaves,a.accepted_leaves,a.gain,a.loss)
        }else{String::new()};
        if self.fusion.is_some(){
            use std::fmt::Write;
            write!(&mut extra,",\"confirmed_event_exact\":{},\"fusion_exact\":{},\"weld_vs_event_gain\":{},\"weld_vs_event_loss\":{},\"weld_vs_fusion_gain\":{},\"weld_vs_fusion_loss\":{},\"intervention_overlap\":{},\"intervention_conflicts\":{},\"fusion_on_event_idle\":{},\"event_repeated_state_prompts_128\":{},\"event_repeated_output_8gram_prompts_128\":{},\"event_unique_token_sum_128\":{},\"fusion_repeated_state_prompts_128\":{},\"fusion_repeated_output_8gram_prompts_128\":{},\"fusion_unique_token_sum_128\":{}",
                event_exact,fusion_exact,event_relative.gain,event_relative.loss,fusion_relative.gain,fusion_relative.loss,
                overlap,conflicts,fusion_on_event_idle,event_repeat128,event_repeat8,event_unique128,
                fusion_repeat128,fusion_repeat8,fusion_unique128).unwrap();
            write!(&mut extra,",\"base_weld_exact\":{},\"base_weld_vs_event_gain\":{},\"base_weld_vs_event_loss\":{},\"recursive_fibres\":{},\"recursive_proposed_leaves\":{},\"recursive_confirmed_leaves\":{},\"recursive_confirmation_gain\":{},\"recursive_confirmation_loss\":{},\"recursive_gain\":{},\"recursive_loss\":{},\"recursive_disagreements\":{}",base_weld_exact,base_vs_event.gain,base_vs_event.loss,self.deep.len(),self.deep_audit.proposed,self.deep_audit.accepted,self.deep_audit.gain,self.deep_audit.loss,recursion.gain,recursion.loss,recursion.disagreements).unwrap();
        }
        let schema=if self.fusion.is_some(){"x369.history-weld-quality.v1"}else if self.confirmed.is_some(){"x369.history-event-confirmed-quality.v1"}else{"x369.history-event-quality.v1"};
        Ok(format!("{{\"schema\":\"{}\",\"tokens\":{},\"exact\":{},\"geometry_exact\":{},\"long_suffix_exact\":{},\"two_token_exact\":{},\"geometry_gain\":{},\"geometry_loss\":{},\"suffix_gain\":{},\"suffix_loss\":{},\"older_context_tokens\":{},\"older_context_exact\":{},\"older_context_geometry_exact\":{},\"selected_fibres\":{},\"active_event_banks\":{:?},\"consumer_event_digits\":{},\"gate_tokens\":{},\"gate_gain\":{},\"gate_loss\":{},\"work_bound\":{},\"packed_ft_parity_tokens\":{},\"reopened_row_states\":{},\"prompt_count\":{},\"repeated_state_prompts_32\":{},\"repeated_state_prompts_128\":{},\"baseline_repeated_state_prompts_128\":{},\"physical_repeated_state_prompts_128\":{},\"repeated_output_8gram_prompts_128\":{},\"baseline_repeated_output_8gram_prompts_128\":{},\"baseline_unique_token_sum_128\":{},\"suffix_repeated_state_prompts_128\":{},\"suffix_repeated_output_8gram_prompts_128\":{},\"suffix_unique_token_sum_128\":{},\"unique_token_sum_32\":{},\"unique_token_sum_128\":{},\"samples\":[{}]{}}}",
            schema,tokens,exact,geometry,suffix,backoff,signed.gain,signed.loss,relative_suffix.gain,relative_suffix.loss,
            old_context_tokens,old_context_exact,old_context_geometry,self.rules.len(),self.live,used.len(),
            self.gate_tokens,self.gate_gain,self.gate_loss,self.work,tokens,reopen,s.rows.len().min(64),
            cycle32,cycle128,baseline_repeat128,physical_repeat128,repeat8,baseline_repeat8,baseline_unique128,suffix_repeat128,suffix_repeat8,suffix_unique128,unique32,unique128,samples.join(","),extra))
    }
}
struct EventSession<'a>{
    model:&'a EventModel,native:NativeSession<'a>,state:Field,transition:Program,
}
fn push(g:&mut Vec<Gate>,gate:Gate)->usize{let k=g.len();g.push(gate);k}
fn choose(g:&mut Vec<Gate>,s:usize,n:usize,z:usize,p:usize)->usize{
    push(g,Gate::Choose{selector:s,negative:n,zero:z,positive:p})
}
impl<'a> EventSession<'a>{
    fn new(model:&'a EventModel)->Result<Self,&'static str>{
        let native=NativeSession::new(&model.model)?;let d=native.d;let stride=d+1;
        let live=H*stride;let sentinel=NATIVE_WIDTH-1;
        let mut t=native.transition.clone();
        // The original padding gather pointed at the first unused
        // chronological coordinate; event banks now occupy that space.
        t.gates[2]=Gate::Gather{source:0,map:(0..NATIVE_WIDTH).map(|i|
            if i<stride||i>=live{sentinel}else{i-stride}).collect()};
        let mut out=t.output;
        let old=(H-1)*stride;
        let trigger=push(&mut t.gates,Gate::Gather{source:0,map:vec![old;NATIVE_WIDTH]});
        let presence=push(&mut t.gates,Gate::Gather{source:0,map:vec![old+d;NATIVE_WIDTH]});
        for bank in 0..BANKS{
            if !model.live[bank]{continue;}
            let at=live+bank*stride;
            let gather=|source:usize|(0..NATIVE_WIDTH).map(|i|
                if (at..at+stride).contains(&i){source+i-at}else{sentinel}).collect();
            let saved=push(&mut t.gates,Gate::Gather{source:0,map:gather(at)});
            let evicted=push(&mut t.gates,Gate::Gather{source:0,map:gather(old)});
            let mut options=[saved;3];options[bank]=evicted;
            let hit=choose(&mut t.gates,trigger,options[0],options[1],options[2]);
            let update=choose(&mut t.gates,presence,saved,saved,hit);
            out=push(&mut t.gates,Gate::Add(out,update));
        }
        t.output=out;
        Ok(Self{model,native,state:Field::constant(NATIVE_WIDTH,0)?,transition:t})
    }
    fn decode(&self,f:&Field)->Result<History,&'static str>{
        let mut trits=f.trits();let stride=self.native.d+1;let live=H*stride;
        if f.width()!=NATIVE_WIDTH||trits[(H+BANKS)*stride..].iter().any(|&v|v!=0){return Err("event padding");}
        for bank in 0..BANKS{
            let a=live+bank*stride;let slot=&trits[a..a+stride];
            if !self.model.live[bank]||slot[self.native.d]==0{
                if slot.iter().any(|&v|v!=0){return Err("event dead or absent register");}
            }else if slot[self.native.d]!=1||
                self.model.model.codes.decode(&Field::from_trits(&slot[..self.native.d])?)?%3!=bank as u32{
                return Err("event register identity");
            }
        }
        trits[live..].fill(0);
        self.native.decode_history(&Field::from_trits(&trits)?)
    }
    fn restore(&mut self,words:Vec<crate::x369::Pair>)->Result<(),&'static str>{
        let f=Field::from_words(NATIVE_WIDTH,words)?;self.decode(&f)?;self.state=f;Ok(())
    }
    fn verify(&self,s:EventState)->Result<(),&'static str>{
        let mut t=vec![0;NATIVE_WIDTH];let stride=self.native.d+1;
        for (i,x) in s.h.0.into_iter().chain(s.bank.into_iter().enumerate().map(|(i,x)|
            if self.model.live[i]{x}else{MISSING})).enumerate(){
            if x==MISSING{continue;}
            let at=i*stride;let input=self.native.token_field(x)?.trits();
            t[at..at+stride].copy_from_slice(&input[..stride]);
        }
        if Field::from_trits(&t)?!=self.state{return Err("event T reference mismatch");}Ok(())
    }
    fn port(&self,h:History)->Result<Port,&'static str>{
        let mut f=self.native.program(h)?;
        if self.model.confirmed.is_some(){
            f.output=push(&mut f.gates,Gate::Literal(self.native.token_field(self.model.fallback(h))?));
        }
        // The event branches must retain their original exact suffix
        // fallback when deciding whether an intervention exists.
        let suffix_output=f.output;
        if self.model.fusion.is_some(){
            // Geometry is already the original packed native F
            // program; suffix is a legal literal. Use that program
            // output for fusion rather than substitute its address.
            let geometry=self.native.program(h)?;
            if self.model.fusion_readout(h)!=self.model.fallback(h){
                // Same program prefix as f, before suffix literal.
                f.output=geometry.output;
            }else{f.output=suffix_output;}
        }
        let ordinary=self.model.rules.get(&h.key());let deep=self.model.deep.get(&h.key());
        if ordinary.is_some()||deep.is_some(){
            // Inline the actual T program into F with input order
            // swapped: the selected memory is the post-input memory.
            // No target, counter or future lexical address enters it.
            let offset=f.gates.len();
            for g in &self.transition.gates{
                let r=|i:usize|offset+i;
                let g=match g{
                    Gate::Input(i) if *i<2=>Gate::Input(1-*i),
                    Gate::Gather{source,map}=>Gate::Gather{source:r(*source),map:map.clone()},
                    Gate::Literal(x)=>Gate::Literal(x.clone()),
                    Gate::Choose{selector,negative,zero,positive}=>Gate::Choose{selector:r(*selector),
                        negative:r(*negative),zero:r(*zero),positive:r(*positive)},
                    Gate::Add(a,b)=>Gate::Add(r(*a),r(*b)),
                    _=>return Err("event transition lowering"),
                };
                f.gates.push(g);
            }
            let updated=offset+self.transition.output;
            if let Some(rule)=ordinary{
            let at=(H+rule.feature.bank)*(self.native.d+1);
            let digit=push(&mut f.gates,Gate::Gather{source:updated,map:vec![at+rule.feature.digit;NATIVE_WIDTH]});
            let present=push(&mut f.gates,Gate::Gather{source:updated,map:vec![at+self.native.d;NATIVE_WIDTH]});
            let base=f.output;let mut l=[base;3];
            for (i,y) in rule.leaves.iter().enumerate(){
                if let Some(y)=y{
                    // A confirmed leaf equal to the suffix is not an
                    // override, so it leaves the fusion branch live.
                    if self.model.fusion.is_none()||*y!=self.model.fallback(h){
                        l[i]=push(&mut f.gates,Gate::Literal(self.native.token_field(*y)?));
                    }
                }
            }
            let out=choose(&mut f.gates,digit,l[0],l[1],l[2]);
            f.output=choose(&mut f.gates,present,base,base,out);
            }
            if let Some(r)=deep{
                let base=f.output;
                let mut branches=[base;3];
                let selectors=|g:&mut Vec<Gate>,feature:ReadFeature|{
                    let at=(H+feature.bank)*(self.native.d+1);
                    let digit=push(g,Gate::Gather{source:updated,map:vec![at+feature.digit;NATIVE_WIDTH]});
                    let present=push(g,Gate::Gather{source:updated,map:vec![at+self.native.d;NATIVE_WIDTH]});
                    (digit,present)
                };
                for (&i,child) in &r.children{
                    let (digit,present)=selectors(&mut f.gates,child.feature);
                    let mut l=[base;3];
                    for (j,y) in child.leaves.iter().enumerate(){
                        if let Some(y)=y{l[j]=push(&mut f.gates,Gate::Literal(self.native.token_field(*y)?));}
                    }
                    let out=choose(&mut f.gates,digit,l[0],l[1],l[2]);
                    branches[i as usize]=choose(&mut f.gates,present,base,base,out);
                }
                let (digit,present)=selectors(&mut f.gates,r.root);
                let out=choose(&mut f.gates,digit,branches[0],branches[1],branches[2]);
                f.output=choose(&mut f.gates,present,base,base,out);
            }
        }
        Ok(Port{output:f,history:self.transition.clone()})
    }
    fn step(&mut self,x:u32)->Result<u32,&'static str>{
        let mut h=self.decode(&self.state)?;h.advance(x);
        let input=self.native.token_field(x)?;
        let r=execute_selected(&input,std::slice::from_ref(&self.state),&[self.port(h)?],
            &Decision{ids:vec![0],signs:vec![1]})?;
        let next=r.next_history.into_iter().next().ok_or("event next state")?;
        if self.decode(&next)?!=h{return Err("event chronological mismatch");}
        let out=self.native.decode_history(&r.unweighted[0])?;
        if out.0[0]==MISSING||out.0[1]!=MISSING{return Err("event F output");}
        self.state=next;Ok(out.0[0])
    }
}
#[path="x369_weld_device.rs"]
mod weld_device;

#[cfg(test)]
mod tests{
    #[test]
    fn x369_stream_chart_work_is_original_chart_envelope(){
        assert_eq!(stream_chart_work(2048),1408);
        assert_eq!(stream_chart_work(65536),2656);
        for v in 2..=65536{assert!(stream_chart_work(v)<=4096);}
    }

    use super::*;
    #[test]
    fn x369_device_fitting_histogram_replay(){
        let rows=[(MISSING,2,7u64),(0,1,4),(0,2,4),(0,1,1),(3,0,2)];
        let mut expected=Bins::new();
        for &(k,y,n) in &rows{add_weight(expected.entry(k).or_default(),y,n);}
        let mut plan=DiscoveryCredit::record();
        assert_eq!(plan.histogram(rows.into_iter(),expected.clone()).unwrap(),expected);
        let raw=plan.reference_table();
        let actual=raw.chunks_exact(12).map(|r|std::array::from_fn(|i|
            u32::from_le_bytes(r[4*i..4*i+4].try_into().unwrap()))).collect::<Vec<[u32;3]>>();
        let mut replay=DiscoveryCredit::replay(&actual);
        assert_eq!(replay.histogram(rows.into_iter(),expected.clone()).unwrap(),expected);
        replay.finish().unwrap();
        let mut wrong=actual;wrong[0][0]+=1;
        assert!(DiscoveryCredit::replay(&wrong).histogram(rows.into_iter(),expected.clone()).is_err());
        let mut plan=DiscoveryCredit::record();
        let span=plan.begin_fit(rows.into_iter().map(|(k,y,n)|([k,MISSING,MISSING,MISSING,MISSING,MISSING],y,n))).unwrap();
        assert_eq!(plan.raw_histogram(span,0,expected.clone()).unwrap(),expected);
        let raw=plan.reference_table();
        let actual=raw.chunks_exact(12).map(|r|std::array::from_fn(|i|
            u32::from_le_bytes(r[4*i..4*i+4].try_into().unwrap()))).collect::<Vec<[u32;3]>>();
        let mut replay=DiscoveryCredit::replay(&actual);
        assert_eq!(replay.raw_histogram((0,0),0,expected.clone()).unwrap(),expected);
        replay.finish().unwrap();
    }
    #[test]
    fn streamed_archive_mass_is_not_a_physical_span(){
        use std::io::Cursor;
        let id="a".repeat(64);
        let mut state=EventState::empty();state.advance(1);
        let mut raw=format!("X369ECREDIT1 {id} 81 3 3000000\n").into_bytes();
        for g in 0..3{credit_row(&mut raw,EventObs{state,y:2,g,n:1},1_000_000).unwrap();}
        let mut reader=CreditReader::open(Cursor::new(&raw),&id).unwrap();
        assert_eq!(reader.mass,3_000_000);
        for g in 0..3{let (r,n)=reader.next().unwrap().unwrap();assert_eq!((r.g,n),(g,1_000_000));}
        assert!(reader.next().unwrap().is_none());
        assert!(EventCredit::restore(&raw,&id).is_err()); // old whole-memory owner unchanged
        let mut delta=Source{vocab:81,rows:Vec::new()};delta.rows.push((3,vec![1,2]));
        let delta=EventCredit::from_source(&delta).unwrap();
        let mut merged=Vec::new();
        merge_credit(CreditReader::open(Cursor::new(&raw),&id).unwrap(),&delta,&id,&mut merged,None).unwrap();
        let mut reopened=CreditReader::open(Cursor::new(&merged),&id).unwrap();
        assert_eq!((reopened.distinct,reopened.mass),(4,3_000_001));
        while reopened.next().unwrap().is_some(){}
        let mut bad=format!("X369ECREDIT1 {id} 81 1 2000001\n").into_bytes();
        credit_row(&mut bad,EventObs{state,y:2,g:0,n:1},2_000_001).unwrap();
        assert!(CreditReader::open(Cursor::new(&bad),&id).unwrap().next().is_err());
    }
    #[test]
    fn streamed_credit_same_packet_and_model_and_bytes_as_memory(){
        use std::io::Cursor;
        let mut old=Source{vocab:81,rows:Vec::new()};
        let mut delta=Source{vocab:81,rows:Vec::new()};
        for g in 0..20{for a in 0..3{for _ in 0..4{
            let mut r=vec![3*a];r.extend(60..68);r.push(10+a);old.rows.push((g,r));
            let mut r=vec![30+3*a];r.extend(70..78);r.push(40+a);delta.rows.push((20+g,r));
            // Also touch a previously retained fibre.
            if g%2==0{delta.rows.push((20+g,vec![3*a,60,61,10+a]));}
        }}}
        let b=Budget{cells:1_000_000,work:100_000_000,scope:24};
        let id="d".repeat(64);let next="e".repeat(64);
        let mut credit=EventCredit::from_source(&old).unwrap();
        let prior=credit.learn(b).unwrap();
        let before=credit.snapshot(&id).unwrap();
        let delta=EventCredit::from_source(&delta).unwrap();
        let local=scan_local(CreditReader::open(Cursor::new(&before),&id).unwrap(),&delta,&prior,b).unwrap();
        assert!(local.audit.affected_old_distinct>0);
        assert!(local.audit.unaffected_fibres>0);
        assert!(local.audit.affected_old_distinct<local.audit.retained_distinct);
        let mut a=DiscoveryCredit::record();let mut z=DiscoveryCredit::record_sealed();
        let expected=credit.extend_local_with(&delta,&prior,b,&mut a).unwrap().0;
        let actual=stream_local_model(&local,&delta,&prior,b,&mut z).unwrap();
        assert_eq!(a.reference_table(),z.reference_table());
        assert_eq!(z.sealed_table().unwrap(),z.reference_table());
        let mut cache=FeatureCache::empty(delta.vocab,FeatureCache::capacity(b));
        let mut k=DiscoveryCredit::record_sealed();
        let cached=stream_local_model_cached(&local,&delta,&prior,b,&mut k,Some(&mut cache)).unwrap();
        assert_eq!(cached.snapshot(&next).unwrap(),actual.snapshot(&next).unwrap());
        assert_eq!(k.json(delta.vocab).unwrap(),z.json(delta.vocab).unwrap());
        assert_eq!(k.sealed_table().unwrap(),z.sealed_table().unwrap());
        assert_eq!(a.json(delta.vocab).unwrap(),z.json(delta.vocab).unwrap());
        assert_eq!(expected.snapshot(&next).unwrap(),actual.snapshot(&next).unwrap());
        let mut merged=Vec::new();
        merge_credit(CreditReader::open(Cursor::new(&before),&id).unwrap(),&delta,&next,&mut merged,None).unwrap();
        credit.extend(delta).unwrap();
        assert_eq!(merged,credit.snapshot(&next).unwrap());
        let reopened=EventCredit::restore(&merged,&next).unwrap();
        assert_eq!(reopened.marginals,credit.marginals);
        // Read all rows and validate EOF, strict order and total.
        let check=|raw:&[u8]|->Result<(),&'static str>{
            let mut r=CreditReader::open(Cursor::new(raw),&id)?;
            while r.next()?.is_some(){}Ok(())
        };
        check(&before).unwrap();
        let mut bad=before.clone();bad.push(0);assert!(check(&bad).is_err());
        let mut bad=before.clone();bad.pop();assert!(check(&bad).is_err());
        let nl=before.iter().position(|&x|x==b'\n').unwrap()+1;
        let mut bad=before.clone();let first=bad[nl..nl+CREDIT_STRIDE].to_vec();
        bad[nl+CREDIT_STRIDE..nl+2*CREDIT_STRIDE].copy_from_slice(&first);
        assert!(check(&bad).is_err());
        let mut bad=before.clone();bad[nl+CREDIT_STRIDE-4..nl+CREDIT_STRIDE].fill(0);
        assert!(check(&bad).is_err());
        let dup=EventCredit::from_source(&old).unwrap();
        assert!(scan_local(CreditReader::open(Cursor::new(&before),&id).unwrap(),&dup,&prior,b).is_err());
    }
    #[test]
    fn x369_recursive_event_cache_rebase_and_fused_proposal(){
        let key=(8,9);let affected=BTreeSet::from([key]);
        let f=ReadFeature{bank:0,digit:0};let root=ReadFeature{bank:1,digit:0};
        let gate=root.branch(1);
        let rows=|a:u32,z:u32|{
            let mut out=Vec::new();
            for g in a..z{for i in 0..64u32{
                let mut h=History::empty();h.advance(8);h.advance(9);
                out.push(EventObs{state:EventState{h,bank:[3*(i%7),1+3*(g%7),MISSING]},y:(i+g)%7,g,n:1+(i%3) as u64});
            }}out
        };
        let mut evidence=Vec::new();let mut store=FeatureCache::empty(81,250_000);
        for (a,z,id,rebase) in [(0,20,"a",false),(20,40,"b",false),(40,60,"c",true)]{
            evidence.extend(rows(a,z));
            let groups=(a..z).collect::<BTreeSet<_>>();
            let fit=evidence.iter().filter(|r|role(r.g)==2).collect::<Vec<_>>();
            let signed=evidence.iter().filter(|r|role(r.g)==0)
                .map(|r|(r,(r.g+rebase as u32)%7)).collect::<Vec<_>>();
            let confirmation=evidence.iter().filter(|r|role(r.g)==1)
                .map(|r|(r,(r.g+rebase as u32)%7)).collect::<Vec<_>>();
            let mut ctx=Some(EventCache{store:&mut store,new_groups:&groups,key,stable:!rebase});
            let mut native=DiscoveryCredit::native();
            let expected=leaves(&table(&fit,f,false));
            assert_eq!(fitted_event_leaves(&fit,f,(0,0),&mut native,&mut ctx,gate).unwrap(),expected);
            let mut record=DiscoveryCredit::record_sealed();
            let span=record.proposal_rows(&fit,&signed,Some(2)).unwrap();
            let expected_score=event_signed(&signed,f,&expected,Some(2),&mut None,gate).unwrap();
            let cached_score=event_signed(&signed,f,&expected,Some(2),&mut ctx,gate).unwrap();
            assert_eq!(cached_score,expected_score);
            record.proposal(span,f,&fit,&signed,cached_score).unwrap();
            assert_eq!(record.sealed_table().unwrap(),record.reference_table());
            assert!(record.json(81).is_ok());
            for parent in [None,Some(2)]{
                let cold=confirmation_credit(&confirmation,f,0,3,parent,&mut native,&mut None,gate).unwrap();
                let warm=confirmation_credit(&confirmation,f,0,3,parent,&mut native,&mut ctx,gate).unwrap();
                assert_eq!(cold,warm);
            }
            drop(ctx);
            if a==20{assert!(store.audit.event_hits.iter().all(|&x|x>0));}
            if rebase{assert!(store.audit.event_hits[0]>0&&store.audit.event_rebases>=2);}
            store.finish(&affected);
            let id=id.repeat(64);let mut bytes=Vec::new();store.encode(&mut bytes,&id).unwrap();
            store=FeatureCache::read(bytes.as_slice(),&id,81,250_000).unwrap();
        }
    }
    #[test]
    fn x369_persistent_hot_credit_preserves_complete_second_packet(){
        use std::io::Cursor;
        fn source(a:u32,z:u32)->Source{
            let mut rows=Vec::new();
            for g in a..z{for i in 0..5u32{
                rows.push((g,vec![i,20+(g+i)%13,40+i,60,61,10+(g+i)%7]));
            }}
            Source{vocab:81,rows}
        }
        let b=Budget{cells:10_000_000,work:1_000_000_000,scope:24};
        let mut credit=EventCredit::from_source(&source(0,80)).unwrap();
        let mut model=credit.learn(b).unwrap();
        let mut id="a".repeat(64);
        let mut cache=FeatureCache::empty(81,250_000);
        for (a,z,c) in [(80,100,"b"),(100,120,"c")]{
            let next=c.repeat(64);
            let delta=EventCredit::from_source(&source(a,z)).unwrap();
            let bytes=credit.snapshot(&id).unwrap();
            let local=scan_local(CreditReader::open(Cursor::new(&bytes),&id).unwrap(),&delta,&model,b).unwrap();
            let mut cold=DiscoveryCredit::record_sealed();
            let expected=stream_local_model(&local,&delta,&model,b,&mut cold).unwrap();
            let mut warm=DiscoveryCredit::record_sealed();
            let actual=stream_local_model_cached(&local,&delta,&model,b,&mut warm,Some(&mut cache)).unwrap();
            assert_eq!(expected.snapshot(&next).unwrap(),actual.snapshot(&next).unwrap());
            assert_eq!(cold.json(81).unwrap(),warm.json(81).unwrap());
            assert_eq!(cold.sealed_table().unwrap(),warm.sealed_table().unwrap());
            if a==100{assert!(cache.audit.hits>0&&cache.audit.reused_rows>0);}
            cache.finish(&delta.fibres);
            assert!(cache.audit.retained_cells>0);
            let mut archive=Vec::new();cache.encode(&mut archive,&next).unwrap();
            cache=FeatureCache::read(archive.as_slice(),&next,81,250_000).unwrap();
            credit.extend(delta).unwrap();model=actual;id=next;
        }
        let exact=EventCredit::from_source(&source(0,120)).unwrap().learn(b).unwrap();
        assert_eq!(model.snapshot(&id).unwrap(),exact.snapshot(&id).unwrap());
    }
    #[test]
    fn x369_local_continuation_preserves_untouched_selected_fibre(){
        // Distinct original local fibres in a common lexical chart.
        // The old model must contain an actual selected refinement.
        let mut old=Source{vocab:81,rows:Vec::new()};
        for g in 0..20{for a in 0..3{for _ in 0..16{
            old.rows.push((g,vec![3*a,60,61,10+a]));
        }}}
        let mut delta=Source{vocab:81,rows:Vec::new()};
        for g in 20..40{for a in 0..3{for _ in 0..16{
            delta.rows.push((g,vec![30+3*a,70,71,40+a]));
        }}}
        let b=Budget{cells:1_000_000,work:100_000_000,scope:24};
        let prior=EventCredit::from_source(&old).unwrap().learn(b).unwrap();
        assert!(prior.model.refined.contains_key(&(60,61)));
        let id="d".repeat(64);
        let prior=EventModel::restore(&prior.snapshot(&id).unwrap(),&id,b).unwrap();
        let mut credit=EventCredit::from_source(&old).unwrap();
        let (m,affected,reused)=credit.extend_local(EventCredit::from_source(&delta).unwrap(),&prior,b).unwrap();
        assert!(affected>0&&reused>0);
        assert!(m.model.refined.contains_key(&(60,61)));
        let full=extend_source(&old,&delta).unwrap();
        let exact=EventCredit::from_source(&full).unwrap().learn(b).unwrap();
        assert_eq!(m.snapshot(&id).unwrap(),exact.snapshot(&id).unwrap());
        assert_eq!(credit.snapshot(&id).unwrap(),EventCredit::from_source(&full).unwrap().snapshot(&id).unwrap());
        assert_eq!(m.report(&full).unwrap(),exact.report(&full).unwrap());
    }
    #[test]
    fn x369_local_continuation_preserves_confirmed_event_and_refusals(){
        let mut old=Source{vocab:81,rows:Vec::new()};
        let mut delta=Source{vocab:81,rows:Vec::new()};
        for g in 0..20{for a in 0..3{for _ in 0..4{
            let mut r=vec![3*a];r.extend(60..68);r.push(10+a);old.rows.push((g,r));
            let mut r=vec![30+3*a];r.extend(70..78);r.push(40+a);delta.rows.push((20+g,r));
        }}}
        let b=Budget{cells:1_000_000,work:100_000_000,scope:24};
        let id="e".repeat(64);
        let mut credit=EventCredit::from_source(&old).unwrap();
        let prior=credit.learn(b).unwrap();
        assert!(prior.rules.contains_key(&(66,67)));
        assert!(prior.fibre_audit.len()>prior.rules.len());
        let prior=EventModel::restore(&prior.snapshot(&id).unwrap(),&id,b).unwrap();
        let (m,affected,reused)=credit.extend_local(EventCredit::from_source(&delta).unwrap(),&prior,b).unwrap();
        assert!(affected>0&&reused>0);
        assert_eq!(m.fibre_audit.get(&(66,67)),prior.fibre_audit.get(&(66,67)));
        let exact=EventCredit::from_source(&extend_source(&old,&delta).unwrap()).unwrap().learn(b).unwrap();
        assert_eq!(m.snapshot(&id).unwrap(),exact.snapshot(&id).unwrap());
        let merged=EventCredit::from_source(&extend_source(&old,&delta).unwrap()).unwrap();
        assert_eq!(credit.marginals,merged.marginals);
        let restored=EventCredit::restore(&credit.snapshot(&id).unwrap(),&id).unwrap();
        assert_eq!(restored.marginals,merged.marginals);
        let mut credit=EventCredit::from_source(&old).unwrap();
        let before=credit.snapshot(&id).unwrap();
        assert!(credit.extend_local(EventCredit::from_source(&delta).unwrap(),&prior,Budget{cells:0,..b}).is_err());
        assert_eq!(before,credit.snapshot(&id).unwrap());
        let mut plan=DiscoveryCredit::record();
        let (planned,_,_)=credit.extend_local_with(&EventCredit::from_source(&delta).unwrap(),&prior,b,&mut plan).unwrap();
        assert_eq!(before,credit.snapshot(&id).unwrap());
        assert_eq!(planned.snapshot(&id).unwrap(),exact.snapshot(&id).unwrap());
        let table=plan.reference_table();
        assert!(!table.is_empty());
        let mut bad=table.clone();let last=bad.len()-1;bad[last]^=0x80;
        assert!(credit.learn_device_local(EventCredit::from_source(&delta).unwrap(),&prior,b,&bad).is_err());
        assert_eq!(before,credit.snapshot(&id).unwrap());
        let replay=credit.learn_device_local(EventCredit::from_source(&delta).unwrap(),&prior,b,&table).unwrap();
        assert_eq!(replay.snapshot(&id).unwrap(),exact.snapshot(&id).unwrap());
        let mut credit=EventCredit::from_source(&old).unwrap();
        let local=credit.discovery_plan_local(EventCredit::from_source(&delta).unwrap(),&prior,b).unwrap();
        let whole=credit.discovery_plan(b).unwrap();
        assert!(local.len()<whole.len());
    }
    #[test]
    fn x369_integrated_recursive_two_event_relation(){
        // Two different evicted tokens, identical last eight inputs.
        // The joint target needs two independent event coordinates.
        let mut s=Source{vocab:81,rows:Vec::new()};
        for g in 0..20{for a in 0..3{for z in 0..3{for _ in 0..4{
            let mut row=vec![3*a,3*z+1];row.extend([70,71,72,73,74,75,76,77]);
            row.push(10+3*a+z);s.rows.push((g,row));
        }}}}
        let b=Budget{cells:1_000_000,work:100_000_000,scope:24};
        let m=EventModel::learn_weld(&s,b).unwrap();
        assert!(m.deep.contains_key(&(76,77)));
        assert!(m.deep_audit.accepted>0);
        for a in 0..3{for z in 0..3{
            let mut live=EventSession::new(&m).unwrap();let mut state=EventState::empty();let mut y=0;
            for x in [27+3*a,28+3*z,70,71,72,73,74,75,76,77]{
                state.advance(x);y=live.step(x).unwrap();live.verify(state).unwrap();
            }
            assert_eq!(y,10+3*a+z);
            assert_eq!(m.reference(state),y);
            let h=live.decode(&live.state).unwrap();
            assert!(crate::x369::DevicePorts::lower(NATIVE_WIDTH,&[live.port(h).unwrap()]).is_ok());
        }}
        let id="c".repeat(64);let raw=m.snapshot(&id).unwrap();
        assert_eq!(EventModel::restore(&raw,&id,b).unwrap().snapshot(&id).unwrap(),raw);
    }
    #[test]
    fn x369_weld_intervention_partition_exact(){
        for suffix in 0..4{for event in 0..4{for fusion in 0..4{for y in 0..4{
            let weld=if event!=suffix{event}else{fusion};
            let delta=|a,b|(b==y) as i32-(a==y) as i32;
            assert_eq!(delta(suffix,weld),delta(suffix,event)+
                if event==suffix{delta(suffix,fusion)}else{0});
            assert_eq!(weld!=event,event==suffix&&fusion!=suffix);
            assert_eq!(delta(suffix,weld),delta(suffix,fusion)+delta(fusion,weld));
        }}}}
    }
    #[test]
    fn x369_event_confirmation_refuses_single_group_and_ties(){
        let mut e=BTreeMap::new();
        e.insert(1,Signed{gain:100,loss:0,disagreements:100});
        assert!(!confirm_leaf(&e).0);
        e.insert(6,Signed{gain:4,loss:0,disagreements:4});
        assert!(confirm_leaf(&e).0);
        e.insert(11,Signed{gain:0,loss:104,disagreements:104});
        assert!(!confirm_leaf(&e).0);
        assert_eq!(role(0),0);assert_eq!(role(1),1);assert_eq!(role(2),2);
    }
    #[test]
    fn x369_event_memory_older_than_eight(){
        let mut s=Source{vocab:81,rows:Vec::new()};
        // The final eight inputs are identical for all three labels.
        // The older token differs only in digit 1, and is evicted into
        // bank zero when the eighth identical suffix token arrives.
        for g in 0..20{for a in 0..3{for _ in 0..4{
            let mut r=vec![3*a];r.extend([70,71,72,73,74,75,76,77]);r.push(10+a);
            s.rows.push((g,r));
        }}}
        let b=Budget{cells:100_000,work:10_000_000,scope:24};
        let m=EventModel::learn(&s,b).unwrap();
        assert!(m.live[0]&&m.gate_gain>m.gate_loss);
        assert!(m.rules.contains_key(&(76,77)));
        for a in 0..3{
            let mut live=EventSession::new(&m).unwrap();let mut r=EventState::empty();let mut out=0;
            for x in [27+3*a,70,71,72,73,74,75,76,77]{
                r.advance(x);out=live.step(x).unwrap();live.verify(r).unwrap();
            }
            assert_eq!(out,10+a);
            let h=live.decode(&live.state).unwrap();
            assert!(crate::x369::DevicePorts::lower(NATIVE_WIDTH,&[live.port(h).unwrap()]).is_ok());
            let words=live.state.as_words().to_vec();
            live=EventSession::new(&m).unwrap();live.restore(words).unwrap();live.verify(r).unwrap();
        }
        let used=m.rules.values().map(|r|(r.feature.bank,r.feature.digit)).collect::<BTreeSet<_>>();
        let mut a=EventState::empty();let mut z=EventState::empty();
        for x in [0,70,71,72,73,74,75,76,77]{a.advance(x);}
        for x in [27,70,71,72,73,74,75,76,77]{z.advance(x);}
        assert_eq!(m.cycle_key(a,&used),m.cycle_key(z,&used));
        for x in (0..81).cycle().take(128){
            assert_eq!(m.reference(a),m.reference(z));
            a.advance(x);z.advance(x);
            assert_eq!(m.cycle_key(a,&used),m.cycle_key(z,&used));
        }
        let report=m.report(&s).unwrap();
        assert!(report.contains("\"packed_ft_parity_tokens\":2160"));
        let confirmed=EventModel::learn_confirmed(&s,b).unwrap();
        // For this fixture the exact suffix control can be as strong as
        // the geometry on some leaves; do not force any unearned gain.
        let a=confirmed.confirmed.as_ref().unwrap();
        assert_eq!(a.asset_counts,[4,4,12]);assert!(a.gain>a.loss);
        let rule=confirmed.rules.get(&(76,77)).unwrap();
        assert_eq!(rule.feature,ReadFeature{bank:0,digit:1});
        assert_eq!(rule.leaves,[None,Some(11),Some(12)]);
        for digit in 0..3{
            let mut live=EventSession::new(&confirmed).unwrap();let mut r=EventState::empty();let mut y=0;
            for x in [27+3*digit,70,71,72,73,74,75,76,77]{
                r.advance(x);y=live.step(x).unwrap();live.verify(r).unwrap();
            }
            assert_eq!(y,10+digit);
        }
        assert!(confirmed.report(&s).unwrap().contains("\"packed_ft_parity_tokens\":2160"));
        let weld=EventModel::learn_weld(&s,b).unwrap();
        for digit in 0..3{
            let mut live=EventSession::new(&weld).unwrap();let mut r=EventState::empty();let mut y=0;
            for x in [27+3*digit,70,71,72,73,74,75,76,77]{
                r.advance(x);y=live.step(x).unwrap();live.verify(r).unwrap();
            }
            assert_eq!(y,weld.reference(r));
            assert_eq!(y,10+digit);
        }
        assert!(weld.report(&s).unwrap().contains("\"packed_ft_parity_tokens\":2160"));
        let id="a".repeat(64);let raw=weld.snapshot(&id).unwrap();
        let reopened=EventModel::restore(&raw,&id,b).unwrap();
        assert_eq!(raw,reopened.snapshot(&id).unwrap());
        assert_eq!(weld.report(&s).unwrap(),reopened.report(&s).unwrap());
        assert!(EventModel::restore(&raw,&"b".repeat(64),b).is_err());
        assert!(EventModel::restore(&(raw.clone()+"0"),&id,b).is_err());
        let old=Source{vocab:s.vocab,rows:s.rows.iter().filter(|(g,_)|*g<10).cloned().collect()};
        let new=Source{vocab:s.vocab,rows:s.rows.iter().filter(|(g,_)|*g>=10).cloned().collect()};
        assert_eq!(parse(&encode_source(&old).unwrap()).unwrap(),old);
        assert!(extend_source(&old,&old).is_err());
        let joined=extend_source(&old,&new).unwrap();
        assert_eq!(joined,s);
        assert_eq!(EventModel::learn_weld(&joined,b).unwrap().snapshot(&id).unwrap(),raw);
        let mut credit=EventCredit::from_source(&old).unwrap();
        let bytes=credit.snapshot(&id).unwrap();
        credit=EventCredit::restore(&bytes,&id).unwrap();
        assert!(credit.extend(EventCredit::from_source(&old).unwrap()).is_err());
        credit.extend(EventCredit::from_source(&new).unwrap()).unwrap();
        assert_eq!(credit.snapshot(&id).unwrap(),EventCredit::from_source(&s).unwrap().snapshot(&id).unwrap());
        assert!(credit.counts.len()<credit.mass);
        assert_eq!(credit.learn(b).unwrap().snapshot(&id).unwrap(),raw);
        // Same fitting/discovery evidence; reverse only confirmation
        // targets to the suffix fallback. No alternative leaf search.
        for (g,r) in &mut s.rows{if role(*g)==1{*r.last_mut().unwrap()=10;}}
        let refused=EventModel::learn_confirmed(&s,b).unwrap();
        assert!(!refused.rules.contains_key(&(76,77)));
        assert_eq!(refused.gate_gain,confirmed.gate_gain);
        assert_eq!(refused.gate_loss,confirmed.gate_loss);
    }
}
