//! Native categorical architecture federation, not a literal neural
//! Transformer/SSM/DEQ implementation. Reuses original context credit,
//! EventState, selected geometry leaf, and independent signed confirmation.
//! Original Leech-LILA: Anatolii Kornienko, DOI 10.5281/zenodo.18784424.
use super::*;

type Address=[u32;6];
type Memory=BTreeMap<Address,Counts>;
type GateKey=[u8;4];
const N:usize=8;
const MAX_ROUNDS:usize=3;
const SCALE:u64=1<<16;
const NAMES:[&str;N]=["recurrent","slot","hyperedge","attention","geometry","graph","refinement","context_graph"];

#[derive(Clone,Copy)]
struct Recurrent{
    state:State,
    // Fixed-size causal 3-phase mod-9 summary; this is not the
    // continuous moment-attention donor or a sufficient quotient claim.
    phase:[u32;3],
    clock:usize,
}
impl Recurrent{
    fn empty()->Self{Self{state:State::empty(),phase:[0;3],clock:0}}
    fn advance(&mut self,x:u32){
        let j=self.clock;self.phase[j]=(2*self.phase[j]+x%9+1)%9;
        self.clock=(j+1)%3;self.state.advance(x);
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
fn insert(memory:&mut Memory,r:Recurrent,y:u32,cells:&mut usize,b:Budget)->Result<(),&'static str>{
    for k in r.addresses(){
        let c=memory.entry(k).or_default();
        if !c.contains_key(&y){*cells=cells.checked_add(1).filter(|&n|n<=b.cells).ok_or("architecture cells")?;}
        add_weight(c,y,1);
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
    let needs_geometry=all||matches!(wanted,Some(4|7));
    let mut geometry_mix=Distribution::new();
    if needs_geometry{
        geometry_mix=geometry_distribution(contexts,geometry,r,work,b)?;
        ids[4]=top(&geometry_mix,base);
        if wanted==Some(4){return Ok(Proposal{key,ids,rounds:0,stable:false});}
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
impl ArchitectureResidual{
    pub fn learn(base:&EventModel,context:&ContextResidual,credit:&ContextCredit,train:&Source,b:Budget)->Result<Self,&'static str>{
        if train.vocab!=context.vocab||credit.vocab!=context.vocab||credit.mass!=context.mass||
            train.rows.iter().map(|(g,_)|*g).collect::<BTreeSet<_>>()!=credit.groups{return Err("architecture lineage");}
        let shadow=base.event_shadow.as_ref().ok_or("architecture fit shadow")?;
        let mut memory=Memory::new();let mut cells=0;
        let mass=scan(train,|g,r,y|{if role(g)==2{insert(&mut memory,r,y,&mut cells,b)?;}Ok(())})?;
        if mass!=credit.mass{return Err("architecture source mass");}
        let mut discovery=BTreeMap::<GateKey,[Signed;N]>::new();let mut work=0;
        scan(train,|g,r,y|{
            if role(g)!=0{return Ok(());}
            let a=shadow.suffix(r.state.event.h);
            let p=propose(&memory,&credit.fit,shadow,r,a,None,&mut work,b)?;
            let scores=discovery.entry(p.key).or_default();
            for i in 0..N{scores[i].add(a,p.ids[i],y);}
            Ok(())
        })?;
        let proposed=discovery.iter().filter_map(|(&k,s)|best(s).map(|i|(k,i))).collect::<BTreeMap<_,_>>();
        let mut confirm=BTreeMap::<GateKey,BTreeMap<u32,Signed>>::new();
        scan(train,|g,r,y|{
            if role(g)!=1{return Ok(());}
            let a=shadow.suffix(r.state.event.h);
            let p=propose(&memory,&credit.fit,shadow,r,a,None,&mut work,b)?;
            if let Some(&i)=proposed.get(&p.key){confirm.entry(p.key).or_default().entry(g).or_default().add(a,p.ids[i],y);}
            Ok(())
        })?;
        let mut routes=BTreeMap::new();let mut gain=0;let mut loss=0;
        for (k,s) in confirm{let (ok,x)=confirm_leaf(&s);if ok{routes.insert(k,proposed[&k] as u8);gain+=x.gain;loss+=x.loss;}}
        scan(train,|g,r,y|{if role(g)!=2{insert(&mut memory,r,y,&mut cells,b)?;}Ok(())})?;
        Ok(Self{vocab:train.vocab,memory,routes,cells,mass,proposed:proposed.len(),gain,loss})
    }
    fn read(&self,base:&EventModel,context:&ContextResidual,r:Recurrent,work:&mut usize,b:Budget)
        ->Result<(u32,u32,Option<usize>,usize,bool),&'static str>{
        let (original,prior,_)=context.read(base,r.state,work,b)?;
        // Only the unresolved residual: do not overwrite any measured
        // original/context intervention or consult future observations.
        if original!=prior||prior!=base.model.suffix(r.state.event.h)||self.routes.is_empty(){
            return Ok((prior,prior,None,0,false));
        }
        let (_,d,n)=base.model.suffix_evidence(r.state.event.h);let keys=r.addresses();
        let key=[d as u8,support_bucket(n),support_bucket(mass(self.memory.get(&keys[0]))),
            support_bucket(mass(self.memory.get(&keys[2])))];
        let Some(&i)=self.routes.get(&key)else{return Ok((prior,prior,None,0,false));};
        let p=propose(&self.memory,&context.counts,&base.model,r,prior,Some(i as usize),work,b)?;
        if p.key!=key{return Err("architecture route mismatch");}
        let y=p.ids[i as usize];Ok((prior,y,(y!=prior).then_some(i as usize),p.rounds,p.stable))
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
        Ok(format!("{{\"schema\":\"x369.architecture-residual.v1\",\"tokens\":{tokens},\"context_exact\":{original},\"exact\":{exact},\"gain\":{},\"loss\":{},\"disagreements\":{},\"methods\":{:?},\"interventions\":{:?},\"method_gain\":{:?},\"method_loss\":{:?},\"addresses\":{},\"cells\":{},\"training_mass\":{},\"proposed\":{},\"confirmed\":{},\"confirmation_gain\":{},\"confirmation_loss\":{},\"refinement_rounds\":{rounds},\"stable_outputs\":{stable},\"context_repeated_8gram_prompts\":{},\"repeated_8gram_prompts\":{},\"context_unique_token_sum\":{},\"unique_token_sum\":{},\"samples\":[{}]}}",
            credit.gain,credit.loss,credit.disagreements,NAMES,methods,per_method.map(|v|v.gain),per_method.map(|v|v.loss),self.memory.len(),self.cells,self.mass,self.proposed,self.routes.len(),self.gain,self.loss,repeats[0],repeats[1],unique[0],unique[1],samples.join(",")))
    }
    pub fn snapshot(&self,id:&str)->Result<Vec<u8>,&'static str>{
        if !snapshot_identity(id){return Err("architecture identity");}
        let mut out=format!("X369ARCH1 {id} {} {} {} {} {} {} {} {}\n",self.vocab,self.memory.len(),self.cells,self.mass,self.routes.len(),self.proposed,self.gain,self.loss).into_bytes();
        for (k,c) in &self.memory{
            for x in k{out.extend(x.to_le_bytes());}
            out.extend((c.len() as u32).to_le_bytes());
            for (&y,&n) in c{out.extend((y as u16).to_le_bytes());out.extend((n as u32).to_le_bytes());}
        }
        for (k,&i) in &self.routes{out.extend(k);out.push(i);}
        Ok(out)
    }
    pub fn restore(raw:&[u8],id:&str,b:Budget)->Result<Self,&'static str>{
        let nl=raw.iter().position(|&x|x==b'\n').filter(|&n|n<256).ok_or("architecture header")?;
        let mut it=std::str::from_utf8(&raw[..nl]).map_err(|_|"architecture header")?.split_whitespace();
        if !snapshot_identity(id)||it.next()!=Some("X369ARCH1")||it.next()!=Some(id){return Err("architecture identity");}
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
        for i in 0..24{a.advance(i%3);insert(&mut memory,a,(i+1)%3,&mut cells,b).unwrap();}
        let m=ArchitectureResidual{vocab:3,memory,routes:BTreeMap::new(),cells,mass:24,proposed:0,gain:0,loss:0};
        let id="a".repeat(64);let raw=m.snapshot(&id).unwrap();
        assert_eq!(ArchitectureResidual::restore(&raw,&id,b).unwrap().snapshot(&id).unwrap(),raw);
        assert!(ArchitectureResidual::restore(&raw[..raw.len()-1],&id,b).is_err());
        assert!(a.phase.iter().all(|&x|x<9));
        let mut z=a;z.advance(2);assert_eq!(z.state.event.h.0[0],2);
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
