//! Native categorical architecture federation, not a literal neural
//! Transformer/SSM/DEQ implementation. Reuses original context credit,
//! EventState, selected geometry leaf, and independent signed confirmation.
//! Original Leech-LILA: Anatolii Kornienko, DOI 10.5281/zenodo.18784424.
use super::*;

type Address=[u32;6];
type Memory=BTreeMap<Address,Counts>;
type GateKey=[u8;4];
const N:usize=10;
const MAX_ROUNDS:usize=3;
const SCALE:u64=1<<16;
const NAMES:[&str;N]=["recurrent","slot","hyperedge","attention","geometry","graph","refinement","context_graph","last_moment","mean_moment"];

#[derive(Clone,Copy)]
pub(super) struct Recurrent{
    pub(super) state:State,
    // Fixed-size causal 3-phase mod-9 summary; this is not the
    // continuous moment-attention donor or a sufficient quotient claim.
    phase:[u32;3],
    clock:usize,
    // Finite one-hot specialization of Leech causal_moment_scan.
    // M[q,v] is the additive mixed moment; row sums are key mass.
    moment:[[u32;3];3],
}
impl Recurrent{
    pub(super) fn empty()->Self{Self{state:State::empty(),phase:[0;3],clock:0,moment:[[0;3];3]}}
    pub(super) fn advance(&mut self,x:u32){
        let prior=self.state.event.h.0[0];
        if prior!=MISSING{self.moment[(prior%3) as usize][(x%3) as usize]+=1;}
        let j=self.clock;self.phase[j]=(2*self.phase[j]+x%9+1)%9;
        self.clock=(j+1)%3;self.state.advance(x);
    }
    fn moment_read(&self,mean:bool)->[u64;3]{
        if mean{
            std::array::from_fn(|v|self.moment.iter().map(|row|row[v] as u64).sum())
        }else{
            let x=self.state.event.h.0[0];
            if x==MISSING{[0;3]}else{self.moment[(x%3) as usize].map(|n|n as u64)}
        }
    }
    fn addresses(&self)->[Address;6]{
        let h=self.state.event.h.0;let slots=self.state.event.bank;
        let p=self.phase[self.clock]+9*self.phase[(self.clock+1)%3]+81*self.phase[(self.clock+2)%3];
        // The missing marker is distinct from every original token
        // and from the neutral trit. Tags separate heterogeneous nodes.
        let recent=h[0];let prev=h[1];
        let slot=if recent==MISSING{0}else{(recent%3) as usize};
        let older=slots[slot];
        let d=|x:u32|if x==MISSING{3}else{x%3};
        [
            [0,recent,prev,p,0,0],
            [1,recent,older,slot as u32,0,0],
            [2,recent,prev,older,d(h[2]),d(h[3])],
            [3,recent,p,0,0,0],
            [4,recent,prev,d(slots[0]),d(slots[1]),d(slots[2])],
            [5,recent,prev,0,0,0],
        ]
    }
}
fn scan(s:&Source,mut f:impl FnMut(u32,Recurrent,u32)->Result<(),&'static str>)->Result<usize,&'static str>{
    if !(2..=65536).contains(&s.vocab)||s.rows.is_empty(){return Err("architecture source");}
    let mut mass=0usize;
    for (g,row) in &s.rows{
        if row.len()<2||row.iter().any(|&x|x>=s.vocab){return Err("architecture token");}
        let mut r=Recurrent::empty();
        for p in row.windows(2){
            mass=mass.checked_add(1).filter(|&n|n<=2_000_000).ok_or("architecture mass")?;
            r.advance(p[0]);f(*g,r,p[1])?;
        }
    }
    Ok(mass)
}
fn insert(memory:&mut Memory,r:Recurrent,y:u32,n:u64,cells:&mut usize,b:Budget)->Result<(),&'static str>{
    for k in r.addresses(){
        let c=memory.entry(k).or_default();
        if !c.contains_key(&y){*cells=cells.checked_add(1).filter(|&n|n<=b.cells).ok_or("architecture cells")?;}
        add_weight(c,y,n);
    }
    Ok(())
}
fn charge(work:&mut usize,n:usize,b:Budget)->Result<(),&'static str>{
    *work=work.checked_add(n).filter(|&v|v<=b.work).ok_or("architecture work")?;Ok(())
}
type Distribution=BTreeMap<u32,u64>;
fn normalized(c:&Counts,work:&mut usize,b:Budget)->Result<Distribution,&'static str>{
    charge(work,c.len()+1,b)?;
    let n=c.values().sum::<u64>();
    if n<2{return Ok(Distribution::new());}
    Ok(c.iter().filter_map(|(&y,&k)|{let w=k*SCALE/(n+2);(w>0).then_some((y,w))}).collect())
}
fn add_message(dst:&mut Distribution,src:&Distribution,weight:u64,work:&mut usize,b:Budget)->Result<(),&'static str>{
    charge(work,src.len()+1,b)?;
    for (&y,&n) in src{*dst.entry(y).or_default()+=n*weight;}
    Ok(())
}
fn top(d:&Distribution,base:u32)->u32{mode(d).map_or(base,|v|v.0)}
fn mass(c:Option<&Counts>)->u64{c.map_or(0,|c|c.values().sum())}
fn leaf<'a>(m:&'a Model,h:History)->Option<&'a Counts>{
    let r=m.refined.get(&h.key())?;
    r.bins.get(&r.feature.value(h,&m.pack))
}
struct Proposal{key:GateKey,ids:[u32;N],rounds:usize,stable:bool}
fn propose(memory:&Memory,contexts:&Tables,geometry:&Model,r:Recurrent,base:u32,wanted:Option<usize>,
    work:&mut usize,b:Budget)->Result<Proposal,&'static str>{
    let keys=r.addresses();
    let h=r.state.event.h;
    let (_,d,n)=geometry.suffix_evidence(h);
    let key=[d as u8,support_bucket(n),support_bucket(mass(memory.get(&keys[0]))),
        support_bucket(mass(memory.get(&keys[2])))];
    let mut ids=[base;N];
    let all=wanted.is_none();
    if let Some(i)=wanted.filter(|&i|i<3){
        // One exact selected address; no graph or context materialization.
        if let Some(c)=memory.get(&keys[i]){ids[i]=top(&normalized(c,work,b)?,base);}
        return Ok(Proposal{key,ids,rounds:0,stable:false});
    }
    let needs_geometry=all||matches!(wanted,Some(4|7|8|9));
    let mut geometry_mix=Distribution::new();
    if needs_geometry{
        geometry_mix=geometry_distribution(contexts,geometry,r,work,b)?;
        ids[4]=top(&geometry_mix,base);
        if all||matches!(wanted,Some(8|9)){
            // LAST and MEAN contract the same retained moments. Lift
            // residue evidence onto ORIGINAL lexical target support.
            for i in 8..10{
                if !all&&wanted!=Some(i){continue;}
                let m=r.moment_read(i==9);let total=m.iter().sum::<u64>();
                if total==0{ids[i]=ids[4];continue;}
                charge(work,geometry_mix.len()+1,b)?;
                ids[i]=geometry_mix.iter().map(|(&y,&v)|(y,v*(total+1+3*m[(y%3) as usize])))
                    .max_by_key(|&(y,v)|(v,std::cmp::Reverse(y))).map_or(base,|x|x.0);
            }
        }
        if matches!(wanted,Some(4|8|9)){return Ok(Proposal{key,ids,rounds:0,stable:false});}
    }
    let mut nodes=Vec::with_capacity(6);
    for k in keys{
        nodes.push(match memory.get(&k){Some(c)=>normalized(c,work,b)?,None=>Distribution::new()});
    }
    for i in 0..3{ids[i]=top(&nodes[i],base);}
    let mut attention=Distribution::new();
    for (i,src) in nodes.iter().enumerate(){add_message(&mut attention,src,[4,3,5,2,4,1][i],work,b)?;}
    ids[3]=top(&attention,base);
    if wanted==Some(3){return Ok(Proposal{key,ids,rounds:0,stable:false});}
    let mut graph=attention;
    let mut degree=BTreeMap::<u32,u64>::new();
    for src in &nodes{charge(work,src.len(),b)?;for &y in src.keys(){*degree.entry(y).or_default()+=1;}}
    charge(work,graph.len()+1,b)?;
    for (&y,v) in &mut graph{*v*=degree.get(&y).copied().unwrap_or(1);}
    ids[5]=top(&graph,base);
    if wanted==Some(5){return Ok(Proposal{key,ids,rounds:0,stable:false});}
    let mut rounds=0;let mut stable_count=0;
    if all||wanted==Some(6){
        let mut last=ids[5];
        for _ in 0..MAX_ROUNDS{
            let mut next=graph.clone();charge(work,graph.len(),b)?;
            for src in &nodes{
                let weight=if src.contains_key(&last){2}else{1};
                add_message(&mut next,src,weight,work,b)?;
            }
            let y=top(&next,base);rounds+=1;
            if y==last{stable_count+=1;}else{stable_count=0;}
            last=y;
            if stable_count>=2{break;}
        }
        ids[6]=last;
    }
    if all||wanted==Some(7){
        let graph_mass=graph.values().sum::<u64>();
        if graph_mass>0{
            charge(work,graph.len()+1,b)?;
            let norm=graph.iter().map(|(&y,&v)|(y,v*SCALE/graph_mass)).collect();
            add_message(&mut geometry_mix,&norm,4,work,b)?;
        }
        ids[7]=top(&geometry_mix,base);
    }
    Ok(Proposal{key,ids,rounds,stable:stable_count>=2})
}
fn geometry_distribution(contexts:&Tables,geometry:&Model,r:Recurrent,work:&mut usize,b:Budget)
    ->Result<Distribution,&'static str>{
    let geom=match leaf(geometry,r.state.event.h){Some(c)=>normalized(c,work,b)?,None=>Distribution::new()};
    let mut local=Distribution::new();
    let available=r.state.depth();
    for depth in DEPTHS.into_iter().filter(|&i|i<=available){
        if let Some(c)=contexts.get(&r.state.key(depth)){
            add_message(&mut local,&normalized(c,work,b)?,depth as u64,work,b)?;
        }
    }
    add_message(&mut local,&geom,4,work,b)?;
    Ok(local)
}
fn best(s:&[Signed;N])->Option<usize>{
    s.iter().enumerate().filter(|(_,x)|x.admits()).max_by_key(|(i,x)|(x.gain-x.loss,std::cmp::Reverse(*i))).map(|(i,_)|i)
}
pub struct ArchitectureResidual{
    vocab:u32,memory:Memory,routes:BTreeMap<GateKey,u8>,cells:usize,mass:usize,proposed:usize,gain:u64,loss:u64,
}
// Counted original held states are sufficient for this particular
// architecture family: future alternative state updates are not learned
// from them. New feature families require original chronological evidence.
type HeldKey=(u32,Context,[u32;3],[u32;3],u8,u32,[[u32;3];3]);
pub struct ArchitectureCredit{
    vocab:u32,fit:Memory,fit_cells:usize,fit_mass:usize,mass:usize,
    groups:BTreeSet<u32>,held:BTreeMap<HeldKey,u64>,
}
fn held_state(k:&HeldKey)->Recurrent{
    let mut state=State::held(k.1);state.event.bank=k.2;
    Recurrent{state,phase:k.3,clock:k.4 as usize,moment:k.6}
}
impl ArchitectureCredit{
    pub fn from_source(train:&Source,b:Budget)->Result<Self,&'static str>{
        let mut out=Self{vocab:train.vocab,fit:Memory::new(),fit_cells:0,fit_mass:0,mass:0,
            groups:BTreeSet::new(),held:BTreeMap::new()};
        out.mass=scan(train,|g,r,y|{
            out.groups.insert(g);
            if role(g)==2{
                out.fit_mass+=1;insert(&mut out.fit,r,y,1,&mut out.fit_cells,b)?;
            }else{
                *out.held.entry((g,r.state.long,r.state.event.bank,r.phase,r.clock as u8,y,r.moment)).or_default()+=1;
            }
            if out.fit_cells+out.held.len()>b.cells{return Err("architecture credit cells");}
            Ok(())
        })?;
        Ok(out)
    }
    pub fn merged(mut self,delta:Self,b:Budget)->Result<Self,&'static str>{
        if self.vocab!=delta.vocab||delta.groups.iter().any(|g|self.groups.contains(g)){return Err("architecture overlapping source");}
        self.mass=self.mass.checked_add(delta.mass).filter(|&x|x<=2_000_000).ok_or("architecture credit mass")?;
        self.fit_mass+=delta.fit_mass;
        for (k,c) in delta.fit{
            let out=self.fit.entry(k).or_default();
            for (y,n) in c{
                if !out.contains_key(&y){self.fit_cells+=1;}
                add_weight(out,y,n);
            }
        }
        self.held.extend(delta.held);self.groups.extend(delta.groups);
        if self.fit_cells+self.held.len()>b.cells{return Err("architecture credit extension cells");}
        Ok(self)
    }
    pub fn learn(&self,base:&EventModel,context:&ContextResidual,credit:&ContextCredit,b:Budget)->Result<ArchitectureResidual,&'static str>{
        if self.vocab!=context.vocab||credit.vocab!=context.vocab||credit.mass!=context.mass||
            self.mass!=credit.mass||self.groups!=credit.groups{return Err("architecture lineage");}
        let shadow=base.event_shadow.as_ref().ok_or("architecture fit shadow")?;
        let roles:[usize;3]=std::array::from_fn(|k|self.groups.iter().filter(|&&g|role(g)==k).count());
        if roles.iter().any(|&n|n<2)||base.confirmed.as_ref().map(|a|a.asset_counts)!=Some(roles){
            return Err("architecture matching original training roles");
        }
        let mut discovery=BTreeMap::<GateKey,[Signed;N]>::new();let mut work=0;
        for (k,&n) in &self.held{
            if role(k.0)!=0{continue;}
            let r=held_state(k);let a=shadow.suffix(r.state.event.h);
            let p=propose(&self.fit,&credit.fit,shadow,r,a,None,&mut work,b)?;
            let scores=discovery.entry(p.key).or_default();
            for i in 0..N{scores[i].add_weight(a,p.ids[i],k.5,n);}
        }
        let proposed=discovery.iter().filter_map(|(&k,s)|best(s).map(|i|(k,i))).collect::<BTreeMap<_,_>>();
        let mut confirm=BTreeMap::<GateKey,BTreeMap<u32,Signed>>::new();
        for (k,&n) in &self.held{
            if role(k.0)!=1{continue;}
            let r=held_state(k);let a=shadow.suffix(r.state.event.h);
            let p=propose(&self.fit,&credit.fit,shadow,r,a,None,&mut work,b)?;
            if let Some(&i)=proposed.get(&p.key){confirm.entry(p.key).or_default().entry(k.0).or_default().add_weight(a,p.ids[i],k.5,n);}
        }
        let mut routes=BTreeMap::new();let mut gain=0;let mut loss=0;
        for (k,s) in confirm{let (ok,x)=confirm_leaf(&s);if ok{routes.insert(k,proposed[&k] as u8);gain+=x.gain;loss+=x.loss;}}
        let mut memory=self.fit.clone();let mut cells=self.fit_cells;
        for (k,&n) in &self.held{insert(&mut memory,held_state(k),k.5,n,&mut cells,b)?;}
        Ok(ArchitectureResidual{vocab:self.vocab,memory,routes,cells,mass:self.mass,proposed:proposed.len(),gain,loss})
    }
    pub fn snapshot(&self,id:&str)->Result<Vec<u8>,&'static str>{
        let fit=encode_architecture(id,self.vocab,&self.fit,&BTreeMap::new(),self.fit_cells,self.fit_mass,0,0,0)?;
        let mut out=format!("X369ARCHCREDIT2 {id} {} {} {} {} {}\n",self.vocab,self.mass,self.groups.len(),self.held.len(),fit.len()).into_bytes();
        out.extend(fit);
        for &g in &self.groups{out.extend(g.to_le_bytes());}
        for (k,&n) in &self.held{
            out.extend(k.0.to_le_bytes());
            let d=k.1.iter().take_while(|&&v|v!=MISSING).count();out.push(d as u8);
            for &x in &k.1[..d]{out.extend((x as u16).to_le_bytes());}
            for x in k.2{out.extend(x.to_le_bytes());}
            for x in k.3{out.push(x as u8);}
            out.push(k.4);out.extend((k.5 as u16).to_le_bytes());out.extend((n as u32).to_le_bytes());
            for row in k.6{for x in row{out.extend(x.to_le_bytes());}}
        }
        Ok(out)
    }
    pub fn restore(raw:&[u8],id:&str,b:Budget)->Result<Self,&'static str>{
        let nl=raw.iter().position(|&x|x==b'\n').filter(|&n|n<256).ok_or("architecture credit header")?;
        let mut it=std::str::from_utf8(&raw[..nl]).map_err(|_|"architecture credit header")?.split_whitespace();
        if !snapshot_identity(id)||it.next()!=Some("X369ARCHCREDIT2")||it.next()!=Some(id){return Err("architecture credit identity");}
        let vocab:u32=number(&mut it)?;let mass:usize=number(&mut it)?;let ng:usize=number(&mut it)?;
        let nh:usize=number(&mut it)?;let bytes:usize=number(&mut it)?;
        let mut body=&raw[nl+1..];
        if it.next().is_some()||mass==0||mass>2_000_000||ng==0||ng>mass||nh>mass||bytes>body.len(){return Err("architecture credit extent");}
        let fit=ArchitectureResidual::restore(&body[..bytes],id,b)?;body=&body[bytes..];
        if fit.vocab!=vocab||fit.mass>mass||fit.cells+nh>b.cells||!fit.routes.is_empty()||fit.proposed!=0||fit.gain!=0||fit.loss!=0{return Err("architecture fit credit");}
        let mut groups=BTreeSet::new();
        for _ in 0..ng{if !groups.insert(u32::from_le_bytes(take(&mut body)?)){return Err("architecture duplicate group");}}
        let mut held=BTreeMap::new();let mut total=fit.mass;
        for _ in 0..nh{
            let g=u32::from_le_bytes(take(&mut body)?);let d=take::<1>(&mut body)?[0] as usize;
            if !groups.contains(&g)||role(g)==2||d==0||d>L{return Err("architecture held scope");}
            let mut long=[MISSING;L];
            for x in &mut long[..d]{*x=u16::from_le_bytes(take(&mut body)?) as u32;if *x>=vocab{return Err("architecture held token");}}
            let mut banks=[MISSING;3];
            for (i,x) in banks.iter_mut().enumerate(){
                *x=u32::from_le_bytes(take(&mut body)?);
                if *x!=MISSING&&(*x>=vocab||*x%3!=i as u32){return Err("architecture held slot");}
            }
            let mut phase=[0;3];for x in &mut phase{*x=take::<1>(&mut body)?[0] as u32;if *x>=9{return Err("architecture held phase");}}
            let clock=take::<1>(&mut body)?[0];let y=u16::from_le_bytes(take(&mut body)?) as u32;let n=u32::from_le_bytes(take(&mut body)?) as usize;
            let mut moment=[[0u32;3];3];let mut moment_mass=0u64;
            for row in &mut moment{for x in row{*x=u32::from_le_bytes(take(&mut body)?);moment_mass+=*x as u64;}}
            if clock>=3||y>=vocab||n==0||moment_mass>4095||held.insert((g,long,banks,phase,clock,y,moment),n as u64).is_some(){return Err("architecture held cell");}
            total=total.checked_add(n).filter(|&x|x<=mass).ok_or("architecture held mass")?;
        }
        if total!=mass||!body.is_empty(){return Err("architecture credit coverage");}
        Ok(Self{vocab,fit:fit.memory,fit_cells:fit.cells,fit_mass:fit.mass,mass,groups,held})
    }
}
fn encode_architecture(id:&str,vocab:u32,memory:&Memory,routes:&BTreeMap<GateKey,u8>,cells:usize,mass:usize,
    proposed:usize,gain:u64,loss:u64)->Result<Vec<u8>,&'static str>{
    if !snapshot_identity(id){return Err("architecture identity");}
    let mut out=format!("X369ARCH2 {id} {} {} {} {} {} {} {} {}\n",vocab,memory.len(),cells,mass,routes.len(),proposed,gain,loss).into_bytes();
    for (k,c) in memory{
        for x in k{out.extend(x.to_le_bytes());}
        out.extend((c.len() as u32).to_le_bytes());
        for (&y,&n) in c{out.extend((y as u16).to_le_bytes());out.extend((n as u32).to_le_bytes());}
    }
    for (k,&i) in routes{out.extend(k);out.push(i);}
    Ok(out)
}
impl ArchitectureResidual{
    pub fn learn(base:&EventModel,context:&ContextResidual,credit:&ContextCredit,train:&Source,b:Budget)->Result<Self,&'static str>{
        ArchitectureCredit::from_source(train,b)?.learn(base,context,credit,b)
    }
    pub(super) fn read(&self,base:&EventModel,context:&ContextResidual,r:Recurrent,work:&mut usize,b:Budget)
        ->Result<(u32,u32,Option<usize>,usize,bool),&'static str>{
        let (original,prior,_)=context.read(base,r.state,work,b)?;
        self.read_on(&self.memory,&context.counts,&base.model,r,original,prior,work,b)
    }
    fn read_on(&self,memory:&Memory,contexts:&Tables,geometry:&Model,r:Recurrent,original:u32,prior:u32,
        work:&mut usize,b:Budget)->Result<(u32,u32,Option<usize>,usize,bool),&'static str>{
        // Same suffix-idle gate and selected readout for fit and refit.
        if original!=prior||prior!=geometry.suffix(r.state.event.h)||self.routes.is_empty(){
            return Ok((prior,prior,None,0,false));
        }
        let (_,d,n)=geometry.suffix_evidence(r.state.event.h);let keys=r.addresses();
        let key=[d as u8,support_bucket(n),support_bucket(mass(memory.get(&keys[0]))),
            support_bucket(mass(memory.get(&keys[2])))];
        let Some(&i)=self.routes.get(&key)else{return Ok((prior,prior,None,0,false));};
        let p=propose(memory,contexts,geometry,r,prior,Some(i as usize),work,b)?;
        if p.key!=key{return Err("architecture route mismatch");}
        let y=p.ids[i as usize];Ok((prior,y,(y!=prior).then_some(i as usize),p.rounds,p.stable))
    }
    pub(super) fn fit_read(&self,credit:&ArchitectureCredit,contexts:&Tables,geometry:&Model,r:Recurrent,prior:u32,
        work:&mut usize,b:Budget)->Result<u32,&'static str>{
        Ok(self.read_on(&credit.fit,contexts,geometry,r,geometry.suffix(r.state.event.h),prior,work,b)?.1)
    }
    pub(super) fn validate_fit(&self,credit:&ArchitectureCredit,context:&ContextCredit)->Result<(),&'static str>{
        if self.vocab!=credit.vocab||self.mass!=credit.mass||credit.vocab!=context.vocab||
            credit.mass!=context.mass||credit.groups!=context.groups{return Err("joint fit lineage");}
        Ok(())
    }
    // Structural PNF projection of existing typed address stalks. An absent
    // cell is unresolved, NOT negative evidence. Counts share an original
    // corpus, so their sum is NOT a count of independent witnesses.
    // H9 authority and semantic predicate roles are not supplied by token rows.
    pub(super) fn structural_support(&self,r:Recurrent,y:u32,work:&mut usize,b:Budget)
        ->Result<[Option<u64>;6],&'static str>{
        Self::support_on(&self.memory,r,y,work,b)
    }
    pub(super) fn fit_support(&self,credit:&ArchitectureCredit,r:Recurrent,y:u32,work:&mut usize,b:Budget)
        ->Result<[Option<u64>;6],&'static str>{
        Self::support_on(&credit.fit,r,y,work,b)
    }
    fn support_on(memory:&Memory,r:Recurrent,y:u32,work:&mut usize,b:Budget)
        ->Result<[Option<u64>;6],&'static str>{
        let keys=r.addresses();let mut out=[None;6];
        for (i,k) in keys.iter().enumerate(){
            charge(work,1,b)?;
            out[i]=memory.get(k).and_then(|c|c.get(&y)).copied();
        }
        Ok(out)
    }
    /// Demand-first provenance reopening against the admitted chronological
    /// source. No second persistent graph: resolve selected existing address
    /// cells to original group and scan-ordinal witnesses in one source pass.
    /// The development prompts choose audit demands only, never training.
    pub fn structural_witness_report(&self,base:&EventModel,context:&ContextResidual,
        train:&Source,dev:&Source,b:Budget)->Result<String,&'static str>{
        if train.vocab!=self.vocab||dev.vocab!=self.vocab{return Err("structural witness vocabulary");}
        type Demand=(Address,u32);
        let mut demands=BTreeMap::<Demand,(u64,u64,Option<(u32,usize)>)>::new();
        let mut work=0;
        for (_,row) in dev.rows.iter().take(64){
            let n=row.len().saturating_sub(1).min(4);if n==0{return Err("structural witness prompt");}
            let mut r=Recurrent::empty();for &x in &row[..n]{r.advance(x);}
            let y=self.read(base,context,r,&mut work,b)?.1;
            for k in r.addresses(){
                let expected=self.memory.get(&k).and_then(|c|c.get(&y)).copied().unwrap_or(0);
                demands.entry((k,y)).or_insert((expected,0,None));
            }
        }
        if demands.len()>b.cells{return Err("structural witness cells");}
        let mut ordinal=0usize;
        let mass=scan(train,|group,r,y|{
            for k in r.addresses(){
                charge(&mut work,1,b)?;
                if let Some((_,count,first))=demands.get_mut(&(k,y)){
                    *count+=1;if first.is_none(){*first=Some((group,ordinal));}
                }
            }
            ordinal+=1;Ok(())
        })?;
        if mass!=self.mass{return Err("structural witness source mass");}
        let mut observed=0;let mut unresolved=0;let mut rows=Vec::new();
        for ((k,y),(expected,count,first)) in demands{
            if expected!=count{return Err("structural witness source mismatch");}
            if let Some((group,ordinal))=first{
                observed+=1;
                rows.push(format!("{{\"address\":{:?},\"target\":{y},\"count\":{count},\"first_group\":{group},\"first_scan_ordinal\":{ordinal},\"status\":\"observed\"}}",k));
            }else{
                unresolved+=1;
                rows.push(format!("{{\"address\":{:?},\"target\":{y},\"count\":0,\"status\":\"unresolved\"}}",k));
            }
        }
        Ok(format!("{{\"schema\":\"x369.pnf-structural-witness.v1\",\"observed\":{observed},\"unresolved\":{unresolved},\"source_mass\":{mass},\"work\":{work},\"demands\":[{}]}}",rows.join(",")))
    }
    pub(super) fn teacher_exact(&self,base:&EventModel,context:&ContextResidual,dev:&Source,
        work:&mut usize,b:Budget)->Result<(usize,u64,u64),&'static str>{
        if dev.vocab!=self.vocab||context.vocab!=self.vocab{return Err("architecture joint vocabulary");}
        let mut prior=0;let mut exact=0;
        let n=scan(dev,|_,r,y|{let (a,z,_,_,_)=self.read(base,context,r,work,b)?;
            prior+=(a==y) as u64;exact+=(z==y) as u64;Ok(())})?;
        Ok((n,prior,exact))
    }
    pub fn generate(&self,base:&EventModel,context:&ContextResidual,prompt:&[u32],steps:usize,b:Budget)->Result<Vec<u32>,&'static str>{
        if prompt.is_empty()||prompt.len()>4096||steps==0||steps>4096||prompt.iter().any(|&x|x>=self.vocab)||
            self.vocab!=context.vocab{return Err("architecture generation scope");}
        let mut r=Recurrent::empty();for &x in prompt{r.advance(x);}
        let mut work=0;let mut out=Vec::with_capacity(steps);
        for _ in 0..steps{let y=self.read(base,context,r,&mut work,b)?.1;out.push(y);r.advance(y);}
        Ok(out)
    }
    pub fn report(&self,base:&EventModel,context:&ContextResidual,dev:&Source,b:Budget)->Result<String,&'static str>{
        if dev.vocab!=self.vocab{return Err("architecture dev vocabulary");}
        let mut work=0;let mut original=0u64;let mut exact=0u64;let mut credit=Signed::default();let mut methods=[0u64;N];let mut per_method=[Signed::default();N];
        let mut rounds=0usize;let mut stable=0usize;
        let tokens=scan(dev,|_,r,y|{
            let (a,z,m,k,s)=self.read(base,context,r,&mut work,b)?;
            original+=(a==y) as u64;exact+=(z==y) as u64;credit.add(a,z,y);
            if let Some(i)=m{methods[i]+=1;per_method[i].add(a,z,y);}rounds+=k;stable+=s as usize;Ok(())
        })?;
        if exact+credit.loss!=original+credit.gain||
            per_method.iter().map(|v|v.gain).sum::<u64>()!=credit.gain||
            per_method.iter().map(|v|v.loss).sum::<u64>()!=credit.loss||
            per_method.iter().map(|v|v.disagreements).sum::<u64>()!=credit.disagreements{
            return Err("architecture signed identity");
        }
        let evaluation_work=work;
        let mut repeats=[0usize;2];let mut unique=[0usize;2];let mut samples=Vec::new();
        for (_,row) in dev.rows.iter().take(64){
            let prompt=&row[..row.len().saturating_sub(1).min(4)];let mut outputs=[Vec::new(),Vec::new()];
            for i in 0..2{
                let mut r=Recurrent::empty();for &x in prompt{r.advance(x);}
                for _ in 0..128{
                    let y=if i==0{context.read(base,r.state,&mut work,b)?.1}else{self.read(base,context,r,&mut work,b)?.1};
                    outputs[i].push(y);r.advance(y);
                }
                let mut seen=BTreeSet::new();repeats[i]+=outputs[i].windows(8).any(|w|!seen.insert(w.to_vec())) as usize;
                unique[i]+=outputs[i].iter().copied().collect::<BTreeSet<_>>().len();
            }
            if samples.len()<8{samples.push(format!("{{\"prompt_ids\":{:?},\"context\":{:?},\"tokens\":{:?}}}",prompt,outputs[0],outputs[1]));}
        }
        Ok(format!("{{\"schema\":\"x369.architecture-residual.v1\",\"tokens\":{tokens},\"context_exact\":{original},\"exact\":{exact},\"gain\":{},\"loss\":{},\"disagreements\":{},\"methods\":{:?},\"interventions\":{:?},\"method_gain\":{:?},\"method_loss\":{:?},\"addresses\":{},\"cells\":{},\"training_mass\":{},\"proposed\":{},\"confirmed\":{},\"confirmation_gain\":{},\"confirmation_loss\":{},\"refinement_rounds\":{rounds},\"stable_outputs\":{stable},\"evaluation_work\":{evaluation_work},\"total_report_work\":{work},\"context_repeated_8gram_prompts\":{},\"repeated_8gram_prompts\":{},\"context_unique_token_sum\":{},\"unique_token_sum\":{},\"samples\":[{}]}}",
            credit.gain,credit.loss,credit.disagreements,NAMES,methods,per_method.map(|v|v.gain),per_method.map(|v|v.loss),self.memory.len(),self.cells,self.mass,self.proposed,self.routes.len(),self.gain,self.loss,repeats[0],repeats[1],unique[0],unique[1],samples.join(",")))
    }
    pub fn snapshot(&self,id:&str)->Result<Vec<u8>,&'static str>{
        encode_architecture(id,self.vocab,&self.memory,&self.routes,self.cells,self.mass,self.proposed,self.gain,self.loss)
    }
    pub fn restore(raw:&[u8],id:&str,b:Budget)->Result<Self,&'static str>{
        let nl=raw.iter().position(|&x|x==b'\n').filter(|&n|n<256).ok_or("architecture header")?;
        let mut it=std::str::from_utf8(&raw[..nl]).map_err(|_|"architecture header")?.split_whitespace();
        if !snapshot_identity(id)||it.next()!=Some("X369ARCH2")||it.next()!=Some(id){return Err("architecture identity");}
        let vocab:u32=number(&mut it)?;let nk:usize=number(&mut it)?;let cells:usize=number(&mut it)?;
        let mass:usize=number(&mut it)?;let nr:usize=number(&mut it)?;let proposed:usize=number(&mut it)?;
        let gain:u64=number(&mut it)?;let loss:u64=number(&mut it)?;
        if it.next().is_some()||!(2..=65536).contains(&vocab)||mass==0||mass>2_000_000||
            nk==0||nk>cells||cells>b.cells||nr>proposed||proposed>9*5*5*5{return Err("architecture extent");}
        let mut body=&raw[nl+1..];let mut memory=Memory::new();let mut actual=0usize;let mut totals=[0u64;6];
        for _ in 0..nk{
            let mut key=[0;6];for x in &mut key{*x=u32::from_le_bytes(take(&mut body)?);}
            if key[0]>=6{return Err("architecture tag");}
            let n=u32::from_le_bytes(take(&mut body)?) as usize;
            actual=actual.checked_add(n).filter(|&v|v<=cells).ok_or("architecture cell extent")?;
            if n==0||n>vocab as usize{return Err("architecture count extent");}
            let mut c=Counts::new();
            for _ in 0..n{
                let y=u16::from_le_bytes(take(&mut body)?) as u32;let w=u32::from_le_bytes(take(&mut body)?) as u64;
                if y>=vocab||w==0||w>mass as u64||c.insert(y,w).is_some(){return Err("architecture target");}
                totals[key[0] as usize]=totals[key[0] as usize].checked_add(w).filter(|&x|x<=mass as u64).ok_or("architecture tag mass")?;
            }
            if memory.insert(key,c).is_some(){return Err("architecture duplicate address");}
        }
        let mut routes=BTreeMap::new();
        for _ in 0..nr{
            let k=take::<4>(&mut body)?;let i=take::<1>(&mut body)?[0];
            if k[0]>8||k[1..].iter().any(|&x|x>4)||i as usize>=N||routes.insert(k,i).is_some(){return Err("architecture route");}
        }
        if actual!=cells||totals!=[mass as u64;6]||!body.is_empty(){return Err("architecture coverage");}
        Ok(Self{vocab,memory,routes,cells,mass,proposed,gain,loss})
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn x369_architecture_recurrent_causal_addresses_and_snapshot(){
        let b=Budget{cells:10000,work:100000,scope:16};
        let mut a=Recurrent::empty();let mut memory=Memory::new();let mut cells=0;
        for i in 0..24{a.advance(i%3);insert(&mut memory,a,(i+1)%3,1,&mut cells,b).unwrap();}
        let m=ArchitectureResidual{vocab:3,memory,routes:BTreeMap::new(),cells,mass:24,proposed:0,gain:0,loss:0};
        let id="a".repeat(64);let raw=m.snapshot(&id).unwrap();
        assert_eq!(ArchitectureResidual::restore(&raw,&id,b).unwrap().snapshot(&id).unwrap(),raw);
        assert!(ArchitectureResidual::restore(&raw[..raw.len()-1],&id,b).is_err());
        assert!(a.phase.iter().all(|&x|x<9));
        let mut z=a;z.advance(2);assert_eq!(z.state.event.h.0[0],2);
    }
    #[test]
    fn x369_architecture_branch_replays_same_full_state_and_structural_support(){
        let b=Budget{cells:10000,work:100000,scope:16};
        let prefix=[1,2,0,4,3,2,1,0,3,4,0,1,2,3,4,1,2,0,3,4];
        let mut root=Recurrent::empty();for x in prefix{root.advance(x);}
        let mut memory=Memory::new();let mut cells=0;
        insert(&mut memory,root,1,3,&mut cells,b).unwrap();
        let m=ArchitectureResidual{vocab:5,memory,routes:BTreeMap::new(),cells,mass:3,proposed:0,gain:0,loss:0};
        let mut work=0;
        assert_eq!(m.structural_support(root,1,&mut work,b).unwrap(),[Some(3);6]);
        assert_eq!(m.structural_support(root,2,&mut work,b).unwrap(),[None;6]);
        assert_eq!(work,12);
        assert!(m.structural_support(root,1,&mut 0,Budget{work:5,..b}).is_err());
        for first in 0..5{
            let mut branch=root;
            let suffix=[first,2,3,4,1,0,2,3];
            for x in suffix{branch.advance(x);}
            let mut direct=Recurrent::empty();
            for x in prefix.into_iter().chain(suffix){direct.advance(x);}
            assert_eq!(branch.state.long,direct.state.long);
            assert_eq!(branch.state.event.bank,direct.state.event.bank);
            assert_eq!(branch.phase,direct.phase);
            assert_eq!(branch.clock,direct.clock);
            assert_eq!(branch.moment,direct.moment);
            assert_eq!(branch.addresses(),direct.addresses());
        }
        assert_eq!(root.state.long[0],4);
    }
    #[test]
    fn x369_architecture_categorical_moment_matches_direct_prefix(){
        let row=(0..120).map(|i|(i*i+2*i)%17).collect::<Vec<u32>>();
        let mut state=Recurrent::empty();
        for (i,&x) in row.iter().enumerate(){
            state.advance(x);
            let mut direct=[[0u32;3];3];
            for p in row[..=i].windows(2){direct[(p[0]%3) as usize][(p[1]%3) as usize]+=1;}
            assert_eq!(state.moment,direct);
            assert_eq!(state.moment_read(false),direct[(x%3) as usize].map(|v|v as u64));
            assert_eq!(state.moment_read(true),std::array::from_fn(|v|direct.iter().map(|r|r[v] as u64).sum::<u64>()));
        }
    }
    #[test]
    fn x369_architecture_counted_disjoint_credit(){
        let b=Budget{cells:100000,work:100000,scope:16};
        let make=|range:std::ops::Range<u32>|Source{vocab:9,rows:range.map(|g|(g,(0..32).map(|i|(i+g)%9).collect())).collect()};
        let a=make(0..10);let z=make(10..20);let all=make(0..20);let id="b".repeat(64);
        let old=ArchitectureCredit::from_source(&a,b).unwrap();
        let old=ArchitectureCredit::restore(&old.snapshot(&id).unwrap(),&id,b).unwrap();
        let merged=old.merged(ArchitectureCredit::from_source(&z,b).unwrap(),b).unwrap();
        assert_eq!(merged.snapshot(&id).unwrap(),ArchitectureCredit::from_source(&all,b).unwrap().snapshot(&id).unwrap());
        assert!(merged.merged(ArchitectureCredit::from_source(&a,b).unwrap(),b).is_err());
    }
    #[test]
    fn x369_architecture_selected_dependency_matches_full_proposal(){
        let b=Budget{cells:100000,work:10000000,scope:16};
        let source=Source{vocab:9,rows:(0..20).map(|g|(g,(0..32).map(|i|(i*i+i*g+g)%9).collect())).collect()};
        let geometry=Model::learn(&source,b).unwrap();
        let c=ContextCredit::from_source(&source,b).unwrap();
        let a=ArchitectureCredit::from_source(&source,b).unwrap();
        let mut work=0;
        for (k,_) in a.held.iter().take(64){
            let r=held_state(k);let base=geometry.suffix(r.state.event.h);
            let all=propose(&a.fit,&c.fit,&geometry,r,base,None,&mut work,b).unwrap();
            for i in 0..N{
                let one=propose(&a.fit,&c.fit,&geometry,r,base,Some(i),&mut work,b).unwrap();
                assert_eq!(one.key,all.key);assert_eq!(one.ids[i],all.ids[i]);
            }
        }
    }
    #[test]
    fn x369_architecture_distribution_preserves_support_and_ties(){
        let b=Budget{cells:100,work:10000,scope:16};
        let c=Counts::from([(1,2),(2,2)]);let mut work=0;
        let x=normalized(&c,&mut work,b).unwrap();assert_eq!(top(&x,0),1);
        let mut y=Distribution::new();add_message(&mut y,&x,4,&mut work,b).unwrap();
        assert_eq!(x.keys().collect::<Vec<_>>(),y.keys().collect::<Vec<_>>());
        assert!(normalized(&Counts::from([(1,1)]),&mut work,b).unwrap().is_empty());
    }
}
