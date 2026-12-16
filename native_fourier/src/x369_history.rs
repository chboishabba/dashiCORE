//! Causal retained history / backward exact-token residual refinement.
//! Original Leech-LILA: Anatolii Kornienko, DOI 10.5281/zenodo.18784424.
//! DASHI extension: ConsumerIndexedResidualRefinementExact and
//! X369WholeSourceIndexedTransportExact. Experimental host consumer;
//! not the original continuous native TaskModel or a GPU speed claim.
use std::collections::{BTreeMap,BTreeSet,HashMap};
use crate::x369_junction_learning::Budget;
use crate::x369::{Field,Program,Gate,Chart,Port,Decision,execute_selected};
use crate::x369_task::{corpus_architecture,TokenCodebook};

const H:usize=8;
// Logical counted mass is distinct from each physical request/span,
// source delta, and active work budget. 8M is an explicit finite archive
// policy, not a new per-dispatch arithmetic or allocation allowance. 16M is the duration-campaign archive quota; per-delta 2M and active 1B work bounds remain unchanged.
// d<=11 => three history work factors <=2352, event <=288,
// fusion <=16; 4096 bounds the canonical cumulative audit per target.
const STREAM_MASS:usize=16_000_000;
const STREAM_AUDIT_WORK:u64=STREAM_MASS as u64*4096;
// Complete ordered score table cap; physical dispatch page cap remains 65,535.
// Whole logical replay bound; each physical shard still has the former 262,140-row cap.
pub const MAX_DISCOVERY_SCORE_ROWS:usize=4_194_240;
const MISSING:u32=u32::MAX;
type Counts=BTreeMap<u32,u64>;
type Key=(u32,u32);
#[derive(Clone,Copy,Debug,PartialEq,Eq,PartialOrd,Ord,Hash)]
pub struct History([u32;H]);
impl History{
    pub fn empty()->Self{Self([MISSING;H])}
    pub fn advance(&mut self,x:u32){self.0.rotate_right(1);self.0[0]=x;}
    fn key(&self)->Key{(self.0[1],self.0[0])}
    fn suffix(&self,n:usize)->Self{let mut z=*self;z.0[n..].fill(MISSING);z}
}
#[derive(Clone,Debug,PartialEq,Eq)]
pub struct Source{pub vocab:u32,pub rows:Vec<(u32,Vec<u32>)>}
pub fn parse(raw:&[u8])->Result<Source,&'static str>{
    let nl=raw.iter().position(|&x|x==b'\n').ok_or("history header")?;
    if nl>128{return Err("history header extent");}
    let mut it=std::str::from_utf8(&raw[..nl]).map_err(|_|"history header encoding")?.split_whitespace();
    if it.next()!=Some("X369HISTORY1"){return Err("history version");}
    let vocab:u32=it.next().ok_or("history vocabulary")?.parse().map_err(|_|"history vocabulary")?;
    let n:usize=it.next().ok_or("history rows")?.parse().map_err(|_|"history rows")?;
    let len:usize=it.next().ok_or("history length")?.parse().map_err(|_|"history length")?;
    if it.next().is_some()||!(2..=65536).contains(&vocab)||n==0||!(2..=4096).contains(&len)||
        n.checked_mul(len).filter(|&x|x<=2_000_000).is_none(){return Err("history source extent");}
    let stride=4+2*len;let body=&raw[nl+1..];
    if body.len()!=n*stride{return Err("history source byte extent");}
    let mut rows=Vec::with_capacity(n);
    for r in body.chunks_exact(stride){
        let g=u32::from_le_bytes(r[..4].try_into().unwrap());
        let ids=r[4..].chunks_exact(2).map(|v|u16::from_le_bytes([v[0],v[1]]) as u32).collect::<Vec<_>>();
        if ids.iter().any(|&x|x>=vocab){return Err("history address");}
        rows.push((g,ids));
    }
    Ok(Source{vocab,rows})
}
// Exact retained chronological acquisition ledger. Row boundaries,
// original asset group IDs and multiplicities are preserved, because
// feature discovery depends on them. This is evidence replay, not
// sufficient-statistic incremental optimization.
pub fn encode_source(s:&Source)->Result<Vec<u8>,&'static str>{
    let len=s.rows.first().ok_or("empty history evidence")?.1.len();
    if !(2..=65536).contains(&s.vocab)||!(2..=4096).contains(&len)||
        s.rows.len().checked_mul(len).filter(|&n|n<=2_000_000).is_none(){
        return Err("history evidence extent");
    }
    let mut out=format!("X369HISTORY1 {} {} {}\n",s.vocab,s.rows.len(),len).into_bytes();
    for (g,r) in &s.rows{
        if r.len()!=len||r.iter().any(|&x|x>=s.vocab){return Err("history evidence row");}
        out.extend(g.to_le_bytes());
        for &x in r{out.extend((x as u16).to_le_bytes());}
    }
    Ok(out)
}
/// Extend only with new whole asset groups. The admitted wrapper binds
/// group IDs to original source provenance. Native code rejects group
/// overlap rather than silently remapping fit/discovery roles.
pub fn extend_source(old:&Source,new:&Source)->Result<Source,&'static str>{
    if old.vocab!=new.vocab||old.rows.is_empty()||new.rows.is_empty(){return Err("history extension identity");}
    let groups=old.rows.iter().map(|(g,_)|*g).collect::<BTreeSet<_>>();
    if new.rows.iter().any(|(g,_)|groups.contains(g)){return Err("history extension repeated group");}
    let mut out=old.clone();out.rows.extend(new.rows.iter().cloned());
    encode_source(&out)?;
    Ok(out)
}
#[derive(Clone,Copy)]
struct Obs{h:History,y:u32,g:u32,n:u64}
fn observations(s:&Source)->Result<Vec<Obs>,&'static str>{
    if !(2..=65536).contains(&s.vocab)||s.rows.is_empty(){return Err("history domain");}
    let mut out=Vec::new();
    for (g,r) in &s.rows{
        if r.len()<2||r.iter().any(|&x|x>=s.vocab){return Err("history original row");}
        let mut h=History::empty();
        for p in r.windows(2){h.advance(p[0]);out.push(Obs{h,y:p[1],g:*g,n:1});}
    }
    Ok(out)
}
fn held(g:u32)->bool{g%4==0}
fn add_weight(c:&mut Counts,y:u32,n:u64){*c.entry(y).or_default()+=n;}
fn mode(c:&Counts)->Option<(u32,u64)>{
    c.iter().map(|(&y,&n)|(y,n)).max_by_key(|&(y,n)|(n,std::cmp::Reverse(y)))
}
fn packed(mut x:u32,d:usize)->u32{
    let mut p=0;for i in 0..d{p|=(x%3)<<(2*i);x/=3;}p
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
enum Feature{Token(usize),Digit(usize,usize),Pair(usize,usize)}
impl Feature{
    fn fit_code(self)->u32{
        match self{
            Self::Token(lag)=>((lag-2) as u32)<<2,
            Self::Digit(lag,i)=>1|(((lag-2) as u32)<<2)|((i as u32)<<6),
            Self::Pair(i,j)=>2|((i as u32)<<2)|((j as u32)<<6),
        }
    }
    fn value(self,h:History,pack:&[u32])->u32{
        let digit=|lag:usize,i:usize|if h.0[lag]==MISSING{3}else{(pack[h.0[lag] as usize]>>(2*i))&3};
        match self{
            Self::Token(lag)=>h.0[lag],
            Self::Digit(lag,i)=>digit(lag,i),
            Self::Pair(i,j)=>digit(2,i)+4*digit(3,j),
        }
    }
}
type Bins=BTreeMap<u32,Counts>;
#[path="x369_discovery_credit.rs"]
mod discovery_credit;
use discovery_credit::DiscoveryCredit;
#[path="x369_feature_cache.rs"]
mod feature_cache;
use feature_cache::FeatureCache;
fn bins(rows:&[&Obs],feature:Feature,pack:&[u32],fit_only:bool)->Bins{
    let mut b=Bins::new();
    for r in rows{if !fit_only||!held(r.g){add_weight(b.entry(feature.value(r.h,pack)).or_default(),r.y,r.n);}}
    b
}
fn history_fit_span(rows:&[&Obs],role:Option<bool>,device:&mut DiscoveryCredit<'_>)
    ->Result<(usize,usize),&'static str>{
    device.begin_fit(rows.iter().copied().filter(|r|role.map_or(true,|v|held(r.g)==v))
        .map(|r|(std::array::from_fn(|i|r.h.0[i+2]),r.y,r.n)))
}
fn device_bins(rows:&[&Obs],feature:Feature,pack:&[u32],role:Option<bool>,span:(usize,usize),
    device:&mut DiscoveryCredit<'_>)->Result<Bins,&'static str>{
    let selected=||rows.iter().copied().filter(|r|role.map_or(true,|v|held(r.g)==v));
    let mut expected=Bins::new();
    for r in selected(){add_weight(expected.entry(feature.value(r.h,pack)).or_default(),r.y,r.n);}
    device.raw_histogram(span,feature.fit_code(),expected)
}
// Bind sparse original histogram cells to their exact preceding score
// positions; no fitted target, mode, hit count or selected feature.
fn histogram_refs(dst:&mut Vec<[u32;6]>,start:usize,b:&Bins,ordinal:usize,tag:u32){
    let mut i=start;
    for (&k,c) in b{for &y in c.keys(){
        dst.push([i as u32,k,y,ordinal as u32,tag,1]);i+=1;
    }}
}
fn predict_bin(b:&Bins,k:u32,base:u32)->u32{
    b.get(&k).filter(|c|c.values().sum::<u64>()>=2).and_then(mode).map_or(base,|v|v.0)
}
// Exact held-out score from sparse sufficient counts. Compute the fitted
// mode once per feature value instead of rescanning its target histogram
// for every validation row. Group identities are still retained by the
// caller for eligibility and the device still consumes original rows.
fn feature_credit(rows:&[&Obs],feature:Feature,pack:&[u32],base:u32)->(Bins,u64){
    let mut fit=Bins::new();let mut val=Bins::new();
    for r in rows{
        let target=if held(r.g){&mut val}else{&mut fit};
        add_weight(target.entry(feature.value(r.h,pack)).or_default(),r.y,r.n);
    }
    let hits=val.iter().map(|(&k,c)|c.get(&predict_bin(&fit,k,base)).copied().unwrap_or(0)).sum();
    (fit,hits)
}
// Exact empirical split credit. Summing children reconstructs the
// original parent counts; both direction requirements are checked.
fn split_gain(b:&Bins,parent:&Counts)->Result<u64,&'static str>{
    let mut recovered=Counts::new();let mut hits=0;
    for c in b.values(){
        hits+=mode(c).ok_or("empty history child")?.1;
        for (&y,&n) in c{*recovered.entry(y).or_default()+=n;}
    }
    if &recovered!=parent{return Err("history backward mass mismatch");}
    hits.checked_sub(mode(parent).ok_or("empty history parent")?.1).ok_or("negative split gain")
}
// Lower an admitted categorical trit to the original whole-field SWAR
// selector. Missing is a distinct fourth branch, never the neutral trit.
fn select4(selector:u32,leaves:[&Field;4])->Result<Field,&'static str>{
    if selector==3{return Ok(leaves[3].clone());}
    if selector>3{return Err("history selector address");}
    Field::constant(leaves[0].width(),selector as i8-1)?.choose(leaves[0],leaves[1],leaves[2])
}
#[derive(Clone)]
struct Refinement{feature:Feature,bins:Bins,fields:BTreeMap<u32,Field>}
// Exact additive marginals needed by cross-fibre backoff. All other
// history fits are local to the pair, including suffix keys and audits.
#[derive(Clone,Default,Debug,PartialEq,Eq)]
struct HistoryMarginal{
    mass:usize,global:Counts,one:BTreeMap<u32,Counts>,groups:BTreeSet<u32>,
}
impl HistoryMarginal{
    fn add(&mut self,r:Obs){
        self.mass+=r.n as usize;
        add_weight(&mut self.global,r.y,r.n);
        add_weight(self.one.entry(r.h.0[0]).or_default(),r.y,r.n);
        self.groups.insert(r.g);
    }
    fn cells(&self)->usize{
        self.global.len()+self.one.len()+self.one.values().map(|c|c.len()).sum::<usize>()+self.groups.len()
    }
    fn added_cells(&self,r:Obs)->usize{
        (!self.global.contains_key(&r.y)) as usize+
        (!self.one.contains_key(&r.h.0[0])) as usize+
        (!self.one.get(&r.h.0[0]).is_some_and(|c|c.contains_key(&r.y))) as usize+
        (!self.groups.contains(&r.g)) as usize
    }
    fn merge(&mut self,delta:&Self){
        self.mass+=delta.mass;
        for (&y,&n) in &delta.global{add_weight(&mut self.global,y,n);}
        for (&k,c) in &delta.one{for (&y,&n) in c{add_weight(self.one.entry(k).or_default(),y,n);}}
        self.groups.extend(delta.groups.iter().copied());
    }
}
#[derive(Clone)]
pub struct Model{
    pack:Vec<u32>,codes:TokenCodebook,global:u32,one:BTreeMap<u32,u32>,two:BTreeMap<Key,u32>,
    long:HashMap<History,(u32,u64)>,refined:BTreeMap<Key,Refinement>,
    pub selected:usize,pub cross_site:usize,pub fit_gain:u64,
    pub validation_tokens:u64,pub validation_base:u64,pub validation_selected:u64,
    pub work:usize,
    pub fit_asset_groups:usize,pub validation_asset_groups:usize,
}
impl Model{
    pub fn learn(s:&Source,b:Budget)->Result<Self,&'static str>{
        Self::learn_observations(s.vocab,&observations(s)?,b)
    }
    fn learn_observations(vocab:u32,rows:&[Obs],b:Budget)->Result<Self,&'static str>{
        Self::learn_observations_reuse(vocab,rows,b,None)
    }
    // The prior model MUST be authenticated to the exact old credit
    // by the continuation owner. Only the local fit decision is reused.
    // The global/one/two/suffix counts and every audit are rebuilt.
    fn learn_observations_reuse(vocab:u32,rows:&[Obs],b:Budget,
        reuse:Option<(&Model,&BTreeSet<Key>)>)->Result<Self,&'static str>{
        Self::learn_observations_device(vocab,rows,b,reuse,&mut DiscoveryCredit::native())
    }
    fn learn_observations_device(vocab:u32,rows:&[Obs],b:Budget,
        reuse:Option<(&Model,&BTreeSet<Key>)>,device:&mut DiscoveryCredit<'_>)->Result<Self,&'static str>{
        Self::learn_observations_device_cached(vocab,rows,b,reuse,device,None)
    }
    fn learn_observations_device_cached(vocab:u32,rows:&[Obs],b:Budget,
        reuse:Option<(&Model,&BTreeSet<Key>)>,device:&mut DiscoveryCredit<'_>,
        mut cache:Option<(&mut FeatureCache,u32,&BTreeSet<u32>)>)->Result<Self,&'static str>{
        if let Some((old,_))=reuse{if old.pack.len()!=vocab as usize{return Err("local reuse vocabulary");}}
        if rows.is_empty()||rows.iter().any(|r|r.n==0){return Err("empty history observations");}
        let mass=rows.iter().try_fold(0usize,|a,r|a.checked_add(usize::try_from(r.n).ok()?))
            .filter(|&n|n<=2_000_000).ok_or("history weighted mass")?;
        let mut d=1;while 3u32.pow(d as u32)<vocab{d+=1;}
        let pack=(0..vocab).map(|x|packed(x,d)).collect::<Vec<_>>();
        // Same original lexical codebook as the existing native learner.
        let codes=corpus_architecture(vocab)?.output_codes;
        for id in 0..vocab{
            let actual=codes.encode(id)?.trits();
            if actual.len()!=d||actual.iter().enumerate().any(|(i,&t)|
                t!=(((pack[id as usize]>>(2*i))&3) as i8)-1){
                return Err("history codebook projection mismatch");
            }
        }
        let fit_asset_groups=rows.iter().filter(|r|!held(r.g)).map(|r|r.g).collect::<BTreeSet<_>>().len();
        let validation_asset_groups=rows.iter().filter(|r|held(r.g)).map(|r|r.g).collect::<BTreeSet<_>>().len();
        let features=(2..H).flat_map(|l|std::iter::once(Feature::Token(l))
            .chain((0..d).map(move |i|Feature::Digit(l,i))))
            .chain((0..d).flat_map(|i|(0..d).map(move |j|Feature::Pair(i,j)))).collect::<Vec<_>>();
        // Counts, chronological observations, suffix keys and retained
        // bins have explicit finite bounds; no unrestricted complexity claim.
        if mass.saturating_mul(8)>b.cells||b.scope<2{return Err("history cell/scope budget");}
        let work=mass.checked_mul(features.len()*4+12).ok_or("history work overflow")?;
        if work>b.work{return Err("history work budget");}
        let mut g=Counts::new();let mut one=BTreeMap::<u32,Counts>::new();
        let mut two=BTreeMap::<Key,Vec<&Obs>>::new();
        let mut long=HashMap::<History,Counts>::new();
        for r in rows{
            add_weight(&mut g,r.y,r.n);add_weight(one.entry(r.h.0[0]).or_default(),r.y,r.n);
            two.entry(r.h.key()).or_default().push(r);
            // Exact suffix control. Do not count an identical truncated
            // history more than once when fewer than eight inputs exist.
            let mut previous=None;
            for n in [3,4,8]{
                let k=r.h.suffix(n);
                if k.0[2]!=MISSING&&previous!=Some(k){add_weight(long.entry(k).or_default(),r.y,r.n);previous=Some(k);}
            }
        }
        let mut m=Self{pack,codes,global:mode(&g).ok_or("empty history source")?.0,
            one:one.iter().map(|(&k,c)|(k,mode(c).unwrap().0)).collect(),
            two:BTreeMap::new(),long:long.into_iter().filter(|(_,c)|c.values().sum::<u64>()>=2)
                .map(|(k,c)|(k,(mode(&c).unwrap().0,c.values().sum::<u64>()))).collect(),refined:BTreeMap::new(),
            selected:0,cross_site:0,fit_gain:0,validation_tokens:0,validation_base:0,validation_selected:0,work,fit_asset_groups,validation_asset_groups};
        let mut cells=mass.saturating_mul(8);
        for (key,rs) in two{
            let mut all=Counts::new();let mut fit=Counts::new();let mut validation=Counts::new();
            let mut fit_groups=BTreeSet::new();let mut val_groups=BTreeSet::new();
            for r in &rs{
                add_weight(&mut all,r.y,r.n);
                if held(r.g){val_groups.insert(r.g);add_weight(&mut validation,r.y,r.n);}else{fit_groups.insert(r.g);add_weight(&mut fit,r.y,r.n);}
            }
            m.two.insert(key,mode(&all).unwrap().0);
            let val=rs.iter().filter(|r|held(r.g)).map(|r|r.n).sum::<u64>();
            if key.0==MISSING||fit_groups.len()<2||val_groups.is_empty()||fit.values().sum::<u64>()<16||val<8{continue;}
            let base=mode(&fit).unwrap().0;
            let base_hits=rs.iter().filter(|r|held(r.g)&&r.y==base).map(|r|r.n).sum::<u64>();
            let mut best=None;let mut best_ordinal=None;let mut best_hits=base_hits;let mut best_gain=0;
            let cached=reuse.filter(|(_,affected)|!affected.contains(&key)).map(|(old,_)|old);
            if let Some(old)=cached{
                if old.two.get(&key)!=m.two.get(&key){return Err("unchanged fibre prior mode mismatch");}
            }
            let candidates=match cached{
                Some(old)=>old.refined.get(&key).map(|r|std::slice::from_ref(&r.feature)).unwrap_or(&[]),
                None=>features.as_slice(),
            };
            let device_select=cached.is_none()&&device.active();
            // All newly fitted fibres use compact original-row summaries.
            // Above the workgroup sorting capacity, only a sorted index
            // permutation is supplied; the GPU still counts and selects.
            let compact=device_select;
            let large=compact&&rs.len()>1024;
            let sorted_order=|feature:Option<Feature>|->Option<Vec<u32>>{
                if !large{return None;}
                let mut order=(0..rs.len() as u32).collect::<Vec<_>>();
                order.sort_by_cached_key(|&i|{
                    let r=rs[i as usize];(feature.map_or(0,|f|f.value(r.h,&m.pack)),r.y,i)
                });
                Some(order)
            };
            let all_span=if device_select{history_fit_span(&rs,None,device)?}else{(0,0)};
            let mut compact_ids=Vec::new();
            let parent_hits=mode(&fit).unwrap().1;
            let compact_span=if compact{
                let span=device.geometry_rows(rs.iter().map(|r|
                    (std::array::from_fn(|i|r.h.0[i+2]),r.y,r.n,held(r.g))))?;
                compact_ids.push(device.score_index());
                device.geometry_summary(span,MISSING,MISSING,sorted_order(None).as_deref(),
                    [parent_hits as u32,base_hits as u32,base])?;
                span
            }else{(0,0)};
            let delta_rows=cache.as_ref().map(|(_,_,groups)|rs.iter().copied()
                .filter(|r|groups.contains(&r.g)).collect::<Vec<_>>()).unwrap_or_default();
            for (ordinal,&f) in candidates.iter().enumerate(){
                let (gain,hits)=if let Some((store,kind,_))=cache.as_mut(){
                    store.score(*kind,key,f,&rs,&delta_rows,&m.pack,&fit,&validation,base)?
                }else{
                    let (child,hits)=feature_credit(&rs,f,&m.pack,base);
                    (split_gain(&child,&fit)?,hits)
                };
                if gain==0&&!compact{continue;}
                if compact{
                    compact_ids.push(device.score_index());
                    device.geometry_summary(compact_span,f.fit_code(),base,sorted_order(Some(f)).as_deref(),
                        [(parent_hits+gain) as u32,hits as u32,base])?;
                }
                if gain>0&&hits>best_hits{best=Some(f);best_ordinal=Some(ordinal);best_hits=hits;best_gain=gain;}
            }
            if device_select{
                let chosen=device.compact_geometry_winner(&compact_ids,best_ordinal,best_hits,best_gain)?;
                best=chosen.map(|i|candidates[i]);
            }
            if let Some(old)=cached{
                if best!=old.refined.get(&key).map(|r|r.feature){return Err("unchanged fibre prior decision mismatch");}
            }
            m.validation_tokens+=val;m.validation_base+=base_hits;m.validation_selected+=best_hits;
            if let Some(f)=best{
                let child=if cached.is_some(){bins(&rs,f,&m.pack,false)}else{device_bins(&rs,f,&m.pack,None,all_span,device)?};
                split_gain(&child,&all)?;
                if let Some(old)=cached{
                    if old.refined.get(&key).map(|r|&r.bins)!=Some(&child){
                        return Err("unchanged fibre prior counts mismatch");
                    }
                }
                cells=cells.checked_add(child.values().map(|c|c.len()).sum::<usize>()).ok_or("history cells overflow")?;
                if cells>b.cells{return Err("history retained cells budget");}
                m.selected+=1;m.cross_site+=matches!(f,Feature::Pair(..)) as usize;m.fit_gain+=best_gain;
                let mut fields=BTreeMap::new();
                for (&k,c) in &child{
                    if c.values().sum::<u64>()>=2{fields.insert(k,m.codes.encode(mode(c).unwrap().0)?);}
                }
                m.refined.insert(key,Refinement{feature:f,bins:child,fields});
            }
        }
        Ok(m)
    }
    // The admitted old model is bound to the exact old credit by the
    // continuation owner. Reopen only pair fibres touched by the delta.
    // Remove their old local audits, replace them with the new audits,
    // and use the additive global/one-token marginals for backoff.
    fn retained_cells(&self)->usize{
        self.one.len()+self.two.len()+self.long.len()+self.refined.len()+
            self.refined.values().map(|r|r.bins.len()+r.bins.values().map(|c|c.len()).sum::<usize>()).sum::<usize>()
    }
    fn extend_from_fibres(&self,old:&[Obs],new:&[Obs],affected:&BTreeSet<Key>,stats:&HistoryMarginal,
        b:Budget,device:&mut DiscoveryCredit<'_>,streamed:bool,
        cache:Option<(&mut FeatureCache,u32,&BTreeSet<u32>)>)->Result<Self,&'static str>{
        if stats.mass==0||stats.mass>(if streamed{STREAM_MASS}else{2_000_000})||
            (!streamed&&stats.mass.saturating_mul(8)>b.cells)||b.scope<2{
            return Err("incremental history cell/scope budget");
        }
        let vocab=self.pack.len() as u32;
        let mut d=1usize;while 3u32.pow(d as u32)<vocab{d+=1;}
        let feature_count=(H-2)*(1+d)+d*d;
        let work=stats.mass.checked_mul(feature_count*4+12).ok_or("incremental history work overflow")?;
        // Preserve the canonical cumulative audit exactly. The streamed
        // caller separately charges affected-row work and retained cells.
        if (!streamed&&work>b.work)||work as u64>STREAM_AUDIT_WORK{return Err("incremental history work budget");}
        if old.iter().chain(new.iter()).any(|r|!affected.contains(&r.h.key())){
            return Err("incremental history fibre domain");
        }
        let untouched=BTreeSet::new();
        let before=if old.is_empty(){None}else{Some(Self::learn_observations_reuse(vocab,old,b,Some((self,&untouched)))?)};
        let after=if new.is_empty(){None}else{Some(Self::learn_observations_device_cached(vocab,new,b,None,device,cache)?)};
        let mut out=self.clone();
        let mut audits=[self.fit_gain,self.validation_tokens,self.validation_base,self.validation_selected];
        if let Some(m)=&before{
            for (a,v) in audits.iter_mut().zip([m.fit_gain,m.validation_tokens,m.validation_base,m.validation_selected]){
                *a=a.checked_sub(v).ok_or("incremental old audit subtraction")?;
            }
            for (k,y) in &m.two{if self.two.get(k)!=Some(y){return Err("incremental old pair mismatch");}}
            for (k,y) in &m.long{if self.long.get(k)!=Some(y){return Err("incremental old suffix mismatch");}}
            for (k,r) in &m.refined{
                if self.refined.get(k).map(|x|(x.feature,&x.bins))!=Some((r.feature,&r.bins)){
                    return Err("incremental old refinement mismatch");
                }
            }
        }
        // Validate completeness of the touched old fibre domain.
        for k in affected{
            if self.two.contains_key(k)!=before.as_ref().is_some_and(|m|m.two.contains_key(k)){
                return Err("incremental old fibre missing");
            }
        }
        out.two.retain(|k,_|!affected.contains(k));
        out.long.retain(|h,_|!affected.contains(&h.key()));
        out.refined.retain(|k,_|!affected.contains(k));
        if let Some(m)=after{
            for (a,v) in audits.iter_mut().zip([m.fit_gain,m.validation_tokens,m.validation_base,m.validation_selected]){
                *a=a.checked_add(v).ok_or("incremental new audit addition")?;
            }
            out.two.extend(m.two);out.long.extend(m.long);out.refined.extend(m.refined);
        }
        out.global=mode(&stats.global).ok_or("incremental empty global marginal")?.0;
        out.one=stats.one.iter().map(|(&k,c)|(k,mode(c).unwrap().0)).collect();
        [out.fit_gain,out.validation_tokens,out.validation_base,out.validation_selected]=audits;
        out.selected=out.refined.len();
        out.cross_site=out.refined.values().filter(|r|matches!(r.feature,Feature::Pair(..))).count();
        out.fit_asset_groups=stats.groups.iter().filter(|&&g|!held(g)).count();
        out.validation_asset_groups=stats.groups.len()-out.fit_asset_groups;
        out.work=work;
        let cells=if streamed{out.retained_cells()}else{
            out.refined.values().flat_map(|r|r.bins.values()).try_fold(stats.mass*8,|a,c|a.checked_add(c.len())).ok_or("incremental history cells overflow")?
        };
        if cells>b.cells{return Err("incremental history retained cells budget");}
        Ok(out)
    }
    pub fn backoff(&self,h:History)->u32{
        self.two.get(&h.key()).or_else(||self.one.get(&h.0[0])).copied().unwrap_or(self.global)
    }
    fn suffix_evidence(&self,h:History)->(u32,usize,u64){
        for n in [8,4,3]{
            let k=h.suffix(n);
            if let Some(&(y,count))=self.long.get(&k){
                // Actual observed context depth, not the nominal probe.
                return (y,k.0.iter().take_while(|&&x|x!=MISSING).count(),count);
            }
        }
        (self.backoff(h),0,0)
    }
    pub fn suffix(&self,h:History)->u32{self.suffix_evidence(h).0}
    pub fn predict(&self,h:History)->(u32,bool){
        let base=self.backoff(h);
        if let Some(r)=self.refined.get(&h.key()){
            let y=predict_bin(&r.bins,r.feature.value(h,&self.pack),base);return (y,y!=base);
        }
        (base,false)
    }
    // Independently execute the same selected categorical relation on
    // original codewords using the existing packed Field::choose owner.
    // Full-address features use their exact leaf; trits use native
    // three-way selection, and two-trit features compose those selectors.
    pub fn predict_packed(&self,h:History)->Result<u32,&'static str>{
        let base=self.codes.encode(self.backoff(h))?;
        let Some(r)=self.refined.get(&h.key()) else{return self.codes.decode(&base);};
        let leaf=|k:u32|r.fields.get(&k).unwrap_or(&base);
        let v=r.feature.value(h,&self.pack);
        let f=match r.feature{
            Feature::Token(_)=>leaf(v).clone(),
            Feature::Digit(..)=>select4(v,[leaf(0),leaf(1),leaf(2),leaf(3)])?,
            Feature::Pair(..)=>{
                let z=v/4;let x=v%4;
                let inner=(0..4u32).map(|a|select4(z,[leaf(a),leaf(a+4),leaf(a+8),leaf(a+12)]))
                    .collect::<Result<Vec<_>,_>>()?;
                select4(x,[&inner[0],&inner[1],&inner[2],&inner[3]])?
            }
        };
        self.codes.decode(&f)
    }
    pub fn report(&self,s:&Source)->Result<String,&'static str>{
        if s.vocab as usize!=self.pack.len(){return Err("history evaluation vocabulary");}
        let rows=observations(s)?;
        let mut base=0;let mut suffix=0;let mut exact=0;let mut changed=0;
        let mut unseen=0;let mut unseen_exact=0;let mut unseen_base=0;
        let mut paired_gain=0;let mut paired_loss=0;
        for r in &rows{
            let a=self.backoff(r.h)==r.y;let (y,c)=self.predict(r.h);
            if self.predict_packed(r.h)?!=y{return Err("history packed forward mismatch");}
            let z=y==r.y;
            base+=a as u64;suffix+=(self.suffix(r.h)==r.y) as u64;exact+=z as u64;changed+=c as u64;
            paired_gain+=(!a&&z) as u64;paired_loss+=(a&&!z) as u64;
            if !self.long.contains_key(&r.h.suffix(8)){
                unseen+=1;unseen_exact+=z as u64;unseen_base+=a as u64;
            }
        }
        if exact+paired_loss!=base+paired_gain{return Err("history signed forward/backward gain mismatch");}
        let mut samples=Vec::new();let mut repeats=0;let mut unique=0;
        for (_,r) in s.rows.iter().take(64){
            let mut h=History::empty();let n=r.len().saturating_sub(1).min(4);
            let prompt=&r[..n];for &x in prompt{h.advance(x);}
            let mut seen=BTreeSet::new();let mut out=Vec::new();let mut cycle=false;
            for _ in 0..32{
                if !seen.insert(h){cycle=true;}
                let y=self.predict_packed(h)?;
                if y!=self.predict(h).0{return Err("history packed generation mismatch");}
                out.push(y);h.advance(y);
            }
            repeats+=cycle as usize;unique+=out.iter().copied().collect::<BTreeSet<_>>().len();
            if samples.len()<8{samples.push(format!("{{\"prompt_ids\":{:?},\"tokens\":{:?},\"repeated_state\":{}}}",prompt,out,cycle));}
        }
        Ok(format!("{{\"schema\":\"x369.history-quality.v1\",\"tokens\":{},\"two_token_exact\":{},\"long_suffix_exact\":{},\"exact\":{},\"changed_predictions\":{},\"paired_gain\":{},\"paired_loss\":{},\"unretained_suffix_tokens\":{},\"unretained_suffix_exact\":{},\"unretained_suffix_backoff_exact\":{},\"selected_fibres\":{},\"cross_site_fibres\":{},\"packed_parity_tokens\":{},\"fit_asset_groups\":{},\"validation_asset_groups\":{},\"fit_split_gain\":{},\"internal_validation_tokens\":{},\"internal_validation_backoff_exact\":{},\"internal_validation_selected_exact\":{},\"work_bound\":{},\"prompt_count\":{},\"repeated_state_prompts\":{},\"unique_token_sum\":{},\"samples\":[{}]}}",
            rows.len(),base,suffix,exact,changed,paired_gain,paired_loss,unseen,unseen_exact,unseen_base,
            self.selected,self.cross_site,rows.len(),self.fit_asset_groups,self.validation_asset_groups,
            self.fit_gain,self.validation_tokens,self.validation_base,self.validation_selected,
            self.work,s.rows.len().min(64),repeats,unique,samples.join(",")))
    }
}

// Independent train-only selection of a signed residual between two
// already admissible consumers. The group reserved for this gate is
// excluded from BOTH shadow fitting and shadow feature selection.
fn gate_held(g:u32)->bool{g%5==0}
type Stratum=(usize,u8,u8,u8); // actual suffix depth, suffix support, feature family, leaf support
type FibreCredits=BTreeMap<Key,BTreeMap<Stratum,Signed>>;
fn aggregate_fusion(credits:&FibreCredits)->Result<BTreeMap<Stratum,Signed>,&'static str>{
    let mut gate=BTreeMap::<Stratum,Signed>::new();
    for strata in credits.values(){for (&k,v) in strata{
        let a=gate.entry(k).or_default();
        a.gain=a.gain.checked_add(v.gain).ok_or("fusion gain overflow")?;
        a.loss=a.loss.checked_add(v.loss).ok_or("fusion loss overflow")?;
        a.disagreements=a.disagreements.checked_add(v.disagreements).ok_or("fusion disagreements overflow")?;
        if a.disagreements>2_000_000||a.gain+a.loss>a.disagreements{return Err("fusion credit extent");}
    }}Ok(gate)
}
// Physical fusion receiver pools actual newly resolved readouts with
// admitted untouched signed fibre statistics, before applying the gate.
type FusionDeviceRows=BTreeMap<Stratum,Vec<[u32;6]>>;
fn retained_fusion_rows(dst:&mut FusionDeviceRows,credits:&BTreeMap<Stratum,Signed>){
    for (&k,v) in credits{
        dst.entry(k).or_default().push([v.gain as u32,v.loss as u32,v.disagreements as u32,0x40000001,0,1]);
    }
}
fn original_fusion_row(dst:&mut FusionDeviceRows,k:Stratum,suffix:u32,geometry:u32,y:u32,n:u64){
    dst.entry(k).or_default().push([suffix,geometry,y,0x40000000,0,n as u32]);
}
fn aggregate_fusion_device(credits:&FibreCredits,mut rows:FusionDeviceRows,device:&mut DiscoveryCredit<'_>)
    ->Result<BTreeMap<Stratum,Signed>,&'static str>{
    let mut gate=aggregate_fusion(credits)?;
    if !device.active(){return Ok(gate);}
    for (&k,v) in &mut gate{
        *v=device.fusion_score(rows.remove(&k).ok_or("missing fusion stratum evidence")?,*v)?;
    }
    if !rows.is_empty(){return Err("extra fusion stratum evidence");}
    Ok(gate)
}
fn support_bucket(n:u64)->u8{match n{0..=1=>0,2..=3=>1,4..=7=>2,8..=15=>3,_=>4}}
#[derive(Clone,Copy,Default,Debug,PartialEq,Eq)]
struct Signed{gain:u64,loss:u64,disagreements:u64}
impl Signed{
    fn add(&mut self,suffix:u32,geometry:u32,y:u32){
        self.add_weight(suffix,geometry,y,1)
    }
    fn add_weight(&mut self,suffix:u32,geometry:u32,y:u32,n:u64){
        if suffix==geometry{return;}
        self.disagreements+=n;
        self.gain+=n*((geometry==y&&suffix!=y) as u64);
        self.loss+=n*((suffix==y&&geometry!=y) as u64);
    }
    fn admits(self)->bool{self.disagreements>=8&&self.gain>self.loss}
}
impl Model{
    fn stratum(&self,h:History,depth:usize,support:u64)->Stratum{
        let (family,leaf)=self.refined.get(&h.key()).map_or((0,0),|r|{
            let family=match r.feature{Feature::Token(_)=>1,Feature::Digit(..)=>2,Feature::Pair(..)=>3};
            let leaf=r.bins.get(&r.feature.value(h,&self.pack)).map_or(0,|c|c.values().sum());
            (family,leaf)
        });
        (depth,support_bucket(support),family,support_bucket(leaf))
    }
}
impl Model{
    fn fusion_choice(&self,gate:&BTreeMap<Stratum,Signed>,h:History,suffix:u32,depth:usize,support:u64,geometry:u32)->u32{
        if suffix!=geometry&&gate.get(&self.stratum(h,depth,support)).map_or(false,|v|v.admits()){
            geometry
        }else{suffix}
    }
}
pub struct Fusion{
    model:Model,gate:BTreeMap<Stratum,Signed>,
    gate_groups:usize,shadow_groups:usize,gate_tokens:u64,
    gate_geometry_gain:u64,gate_geometry_loss:u64,gate_suffix_exact:u64,gate_fused_exact:u64,
    work:usize,
}
impl Fusion{
    pub fn learn(s:&Source,b:Budget)->Result<Self,&'static str>{
        let rows=observations(s)?;
        let (gate,gate_groups,shadow_groups,gate_tokens,gate_geometry_gain,gate_geometry_loss,gate_suffix_exact,spent,_shadow,_credits)=
            Self::acquire_gate(s.vocab,&rows,b,None,&mut DiscoveryCredit::native())?;
        let gate_fused_exact=gate_suffix_exact+gate_geometry_gain-gate_geometry_loss;
        let remaining=b.work.checked_sub(spent).ok_or("fusion work budget")?;
        let model=Model::learn_observations(s.vocab,&rows,Budget{work:remaining,..b})?;
        let work=spent.checked_add(model.work).ok_or("fusion final work")?;
        Ok(Self{model,gate,gate_groups,shadow_groups,gate_tokens,
            gate_geometry_gain,gate_geometry_loss,gate_suffix_exact,gate_fused_exact,work})
    }
    fn acquire_gate(vocab:u32,rows:&[Obs],b:Budget,reuse:Option<(&Model,&BTreeSet<Key>,&FibreCredits)>,device:&mut DiscoveryCredit<'_>)
        ->Result<(BTreeMap<Stratum,Signed>,usize,usize,u64,u64,u64,u64,usize,Model,FibreCredits),&'static str>{
        let shadow=rows.iter().filter(|r|!gate_held(r.g)).copied().collect::<Vec<_>>();
        let gate_rows=rows.iter().filter(|r|gate_held(r.g)).copied().collect::<Vec<_>>();
        if shadow.is_empty()||gate_rows.is_empty(){return Err("fusion needs disjoint training asset groups");}
        let shadow_groups=shadow.iter().map(|r|r.g).collect::<BTreeSet<_>>().len();
        let gate_groups=gate_rows.iter().map(|r|r.g).collect::<BTreeSet<_>>().len();
        let shadow_model=Model::learn_observations_device(vocab,&shadow,b,reuse.map(|(m,k,_)|(m,k)),device)?;
        let mut credits=FibreCredits::new();let mut device_rows=FusionDeviceRows::new();
        let mut reused=BTreeSet::new();
        let mut gate_suffix_exact=0u64;
        for r in &gate_rows{
            let key=r.h.key();
            let (suffix,depth,support)=shadow_model.suffix_evidence(r.h);
            gate_suffix_exact+=r.n*((suffix==r.y) as u64);
            if let Some((old,_,old_credit))=reuse.filter(|(_,keys,_)|!keys.contains(&key)){
                // No fitted pair implies no suffix or refinement
                // support: both predictions use the same backoff, so
                // signed credit is zero even if that backoff changes.
                if old.two.contains_key(&key)!=shadow_model.two.contains_key(&key){
                    return Err("unchanged fusion shadow pair domain");
                }
                if reused.insert(key){
                    if let Some(c)=old_credit.get(&key){
                        if !old.two.contains_key(&key){return Err("unrepresented fusion credit");}
                        if device.active(){retained_fusion_rows(&mut device_rows,c);}
                        credits.insert(key,c.clone());
                    }
                }
                continue;
            }
            let geometry=shadow_model.predict_packed(r.h)?;
            if geometry!=shadow_model.predict(r.h).0{return Err("fusion shadow packed mismatch");}
            if suffix!=geometry{
                let k=shadow_model.stratum(r.h,depth,support);
                if device.active(){original_fusion_row(&mut device_rows,k,suffix,geometry,r.y,r.n);}
                credits.entry(key).or_default().entry(k).or_default().add_weight(suffix,geometry,r.y,r.n);
            }
        }
        let gate=aggregate_fusion_device(&credits,device_rows,device)?;
        let gain=gate.values().filter(|v|v.admits()).map(|v|v.gain).sum::<u64>();
        let loss=gate.values().filter(|v|v.admits()).map(|v|v.loss).sum::<u64>();
        let gate_mass=gate_rows.iter().map(|r|r.n).sum::<u64>();
        let spent=shadow_model.work.checked_add((gate_mass as usize).saturating_mul(16)).ok_or("fusion work overflow")?;
        Ok((gate,gate_groups,shadow_groups,gate_mass,gain,loss,gate_suffix_exact,spent,shadow_model,credits))
    }
    fn choose(&self,h:History,suffix:u32,depth:usize,support:u64,geometry:u32)->u32{
        self.model.fusion_choice(&self.gate,h,suffix,depth,support,geometry)
    }
    pub fn predict(&self,h:History)->Result<u32,&'static str>{
        let (suffix,depth,support)=self.model.suffix_evidence(h);
        let geometry=self.model.predict_packed(h)?;
        let reference=self.model.predict(h).0;
        if geometry!=reference{return Err("fusion packed geometry mismatch");}
        let chosen=self.choose(h,suffix,depth,support,geometry);
        // Both branches are original admissible codewords. The
        // consumer choice is lowered through the same packed selector.
        let a=self.model.codes.encode(suffix)?;let z=self.model.codes.encode(geometry)?;
        let out=Field::constant(a.width(),if chosen==geometry{1}else{-1})?.choose(&a,&a,&z)?;
        let id=self.model.codes.decode(&out)?;
        if id!=chosen{return Err("fusion packed choice mismatch");}
        Ok(id)
    }
    pub fn report(&self,s:&Source)->Result<String,&'static str>{
        if s.vocab as usize!=self.model.pack.len(){return Err("fusion evaluation vocabulary");}
        let rows=observations(s)?;
        let mut exact=0u64;let mut baseline=0u64;let mut geometry=0u64;let mut suffix=0u64;
        let mut sg=Signed::default();let mut fg=Signed::default();
        let mut unseen=0u64;let mut unseen_exact=0u64;let mut unseen_suffix=0u64;let mut unseen_geometry=0u64;
        for r in &rows{
            let a=self.model.suffix(r.h);let z=self.model.predict(r.h).0;let y=self.predict(r.h)?;
            exact+=(y==r.y) as u64;baseline+=(self.model.backoff(r.h)==r.y) as u64;
            geometry+=(z==r.y) as u64;suffix+=(a==r.y) as u64;
            sg.add(a,z,r.y);fg.add(a,y,r.y);
            if !self.model.long.contains_key(&r.h.suffix(8)){
                unseen+=1;unseen_exact+=(y==r.y) as u64;
                unseen_suffix+=(a==r.y) as u64;unseen_geometry+=(z==r.y) as u64;
            }
        }
        if exact+fg.loss!=suffix+fg.gain||geometry+sg.loss!=suffix+sg.gain{
            return Err("fusion signed gain identity");
        }
        let mut samples=Vec::new();let mut cycles=0usize;let mut unique=0usize;
        for (_,r) in s.rows.iter().take(64){
            let mut h=History::empty();let n=r.len().saturating_sub(1).min(4);
            let prompt=&r[..n];for &x in prompt{h.advance(x);}
            let mut seen=BTreeSet::new();let mut out=Vec::new();let mut cycle=false;
            for _ in 0..32{
                if !seen.insert(h){cycle=true;}
                let y=self.predict(h)?;out.push(y);h.advance(y);
            }
            cycles+=cycle as usize;unique+=out.iter().copied().collect::<BTreeSet<_>>().len();
            if samples.len()<8{samples.push(format!("{{\"prompt_ids\":{:?},\"tokens\":{:?},\"repeated_state\":{}}}",prompt,out,cycle));}
        }
        Ok(format!("{{\"schema\":\"x369.history-fusion-quality.v1\",\"tokens\":{},\"two_token_exact\":{},\"geometry_exact\":{},\"long_suffix_exact\":{},\"exact\":{},\"geometry_vs_suffix_gain\":{},\"geometry_vs_suffix_loss\":{},\"geometry_suffix_disagreements\":{},\"fusion_vs_suffix_gain\":{},\"fusion_vs_suffix_loss\":{},\"fusion_suffix_disagreements\":{},\"unretained_suffix_tokens\":{},\"unretained_suffix_exact\":{},\"unretained_suffix_control_exact\":{},\"unretained_suffix_geometry_exact\":{},\"gate_groups\":{},\"shadow_groups\":{},\"gate_tokens\":{},\"gate_suffix_exact\":{},\"gate_selected_exact\":{},\"gate_gain\":{},\"gate_loss\":{},\"selected_strata\":{},\"observed_strata\":{},\"packed_parity_tokens\":{},\"prompt_count\":{},\"repeated_state_prompts\":{},\"unique_token_sum\":{},\"samples\":[{}]}}",
            rows.len(),baseline,geometry,suffix,exact,sg.gain,sg.loss,sg.disagreements,fg.gain,fg.loss,fg.disagreements,
            unseen,unseen_exact,unseen_suffix,unseen_geometry,self.gate_groups,self.shadow_groups,self.gate_tokens,
            self.gate_suffix_exact,self.gate_fused_exact,self.gate_geometry_gain,self.gate_geometry_loss,
            self.gate.values().filter(|v|v.admits()).count(),self.gate.len(),rows.len(),s.rows.len().min(64),cycles,unique,samples.join(",")))
    }
}

// Frozen inference checkpoint of the acquired geometry. This retains
// every selected conditional count and both control readouts, not the
// full discarded training relation required for further learning.
impl Model{
    pub fn snapshot(&self,id:&str)->Result<String,&'static str>{
        use std::fmt::Write;
        if !snapshot_identity(id){return Err("history checkpoint identity");}
        let mut out=format!("X369HMODEL1 {} {}\n",self.pack.len(),id);
        writeln!(out,"{} {} {} {} {} {} {} {}",self.global,self.fit_gain,self.validation_tokens,
            self.validation_base,self.validation_selected,self.work,self.fit_asset_groups,self.validation_asset_groups).unwrap();
        writeln!(out,"{}",self.one.len()).unwrap();
        for (&k,&y) in &self.one{writeln!(out,"{k} {y}").unwrap();}
        writeln!(out,"{}",self.two.len()).unwrap();
        for (&(p,x),&y) in &self.two{writeln!(out,"{p} {x} {y}").unwrap();}
        let mut long=self.long.iter().collect::<Vec<_>>();long.sort_by_key(|(k,_)|**k);
        writeln!(out,"{}",long.len()).unwrap();
        for (h,(y,n)) in long{
            for x in h.0{write!(out,"{x} ").unwrap();}
            writeln!(out,"{y} {n}").unwrap();
        }
        writeln!(out,"{}",self.refined.len()).unwrap();
        for (&(p,x),r) in &self.refined{
            let (kind,a,b)=match r.feature{Feature::Token(l)=>(0,l,0),
                Feature::Digit(l,i)=>(1,l,i),Feature::Pair(i,j)=>(2,i,j)};
            writeln!(out,"{p} {x} {kind} {a} {b} {}",r.bins.len()).unwrap();
            for (&k,counts) in &r.bins{
                write!(out,"{k} {}",counts.len()).unwrap();
                for (&y,&n) in counts{write!(out," {y} {n}").unwrap();}
                out.push('\n');
            }
        }
        if out.len()>128<<20{return Err("history snapshot byte budget");}
        Ok(out)
    }
    pub fn restore(raw:&str,id:&str,b:Budget)->Result<Self,&'static str>{
        if raw.len()>128<<20||!snapshot_identity(id){return Err("history checkpoint extent/identity");}
        let mut it=raw.split_whitespace();
        if it.next()!=Some("X369HMODEL1"){return Err("history checkpoint version");}
        let vocab:u32=number(&mut it)?;
        if !(2..=65536).contains(&vocab)||it.next()!=Some(id){return Err("history checkpoint vocabulary/identity");}
        let mut d=1;while 3u32.pow(d as u32)<vocab{d+=1;}
        let pack=(0..vocab).map(|x|packed(x,d)).collect::<Vec<_>>();
        let codes=corpus_architecture(vocab)?.output_codes;
        let address=|x:u32|if x<vocab{Ok(x)}else{Err("history checkpoint token")};
        let previous=|x:u32|if x==MISSING{Ok(x)}else{address(x)};
        let global=address(number(&mut it)?)?;
        let fit_gain=number(&mut it)?;let validation_tokens=number(&mut it)?;
        let validation_base=number(&mut it)?;let validation_selected=number(&mut it)?;
        let work=number(&mut it)?;let fit_asset_groups=number(&mut it)?;let validation_asset_groups=number(&mut it)?;
        if validation_base>validation_selected||validation_selected>validation_tokens||
            validation_tokens>STREAM_MASS as u64||fit_gain>STREAM_MASS as u64||work as u64>STREAM_AUDIT_WORK{
            return Err("history checkpoint metrics");
        }
        let mut cells=0usize;
        let mut one=BTreeMap::new();
        for _ in 0..extent(&mut it,&mut cells,b.cells)?{
            let x=address(number(&mut it)?)?;let y=address(number(&mut it)?)?;
            if one.insert(x,y).is_some(){return Err("history duplicate one key");}
        }
        if one.is_empty(){return Err("history empty one relation");}
        let mut two=BTreeMap::new();
        for _ in 0..extent(&mut it,&mut cells,b.cells)?{
            let p=previous(number(&mut it)?)?;let x=address(number(&mut it)?)?;
            let y=address(number(&mut it)?)?;
            if two.insert((p,x),y).is_some(){return Err("history duplicate two key");}
        }
        if two.is_empty(){return Err("history empty two relation");}
        let mut long=HashMap::new();
        for _ in 0..extent(&mut it,&mut cells,b.cells)?{
            let mut h=History::empty();
            for x in &mut h.0{*x=previous(number(&mut it)?)?;}
            let depth=h.0.iter().take_while(|&&x|x!=MISSING).count();
            let y=address(number(&mut it)?)?;let n:u64=number(&mut it)?;
            if depth<3||h.0[depth..].iter().any(|&x|x!=MISSING)||!(2..=2_000_000).contains(&n)||
                long.insert(h,(y,n)).is_some(){return Err("history checkpoint suffix");}
        }
        let mut refined=BTreeMap::new();let mut cross_site=0;
        for _ in 0..extent(&mut it,&mut cells,b.cells)?{
            let p=address(number(&mut it)?)?;let x=address(number(&mut it)?)?;
            let kind:u32=number(&mut it)?;let a:usize=number(&mut it)?;let z:usize=number(&mut it)?;
            let feature=match kind{
                0 if (2..H).contains(&a)&&z==0=>Feature::Token(a),
                1 if (2..H).contains(&a)&&z<d=>Feature::Digit(a,z),
                2 if a<d&&z<d=>{cross_site+=1;Feature::Pair(a,z)},
                _=>return Err("history checkpoint feature"),
            };
            if !two.contains_key(&(p,x)){return Err("history checkpoint parent");}
            let mut bins=Bins::new();let mut fields=BTreeMap::new();let mut mass=0u64;
            for _ in 0..extent(&mut it,&mut cells,b.cells)?{
                let k:u32=number(&mut it)?;
                match feature{
                    Feature::Token(_)=>{previous(k)?;},
                    Feature::Digit(..) if k<4=>(),
                    Feature::Pair(..) if k<16=>(),
                    _=>return Err("history checkpoint child key"),
                }
                let mut counts=Counts::new();let mut support=0u64;
                for _ in 0..extent(&mut it,&mut cells,b.cells)?{
                    let y=address(number(&mut it)?)?;let n:u64=number(&mut it)?;
                    if !(1..=2_000_000).contains(&n)||counts.insert(y,n).is_some(){return Err("history checkpoint count");}
                    support=support.checked_add(n).ok_or("history support overflow")?;
                }
                if counts.is_empty()||support>2_000_000{return Err("history checkpoint child mass");}
                mass=mass.checked_add(support).ok_or("history parent overflow")?;
                if support>=2{fields.insert(k,codes.encode(mode(&counts).unwrap().0)?);}
                if bins.insert(k,counts).is_some(){return Err("history duplicate child");}
            }
            if bins.is_empty()||mass>2_000_000||refined.insert((p,x),Refinement{feature,bins,fields}).is_some(){
                return Err("history checkpoint refinement");
            }
        }
        if it.next().is_some(){return Err("history checkpoint trailing data");}
        let selected=refined.len();
        let m=Self{pack,codes,global,one,two,long,refined,selected,cross_site,fit_gain,
            validation_tokens,validation_base,validation_selected,work,fit_asset_groups,validation_asset_groups};
        if m.snapshot(id)?!=raw{return Err("noncanonical history checkpoint");}
        Ok(m)
    }
}
fn snapshot_identity(id:&str)->bool{id.len()==64&&id.bytes().all(|x|x.is_ascii_digit()||(b'a'..=b'f').contains(&x))}
fn number<T:std::str::FromStr>(it:&mut std::str::SplitWhitespace<'_>)->Result<T,&'static str>{
    it.next().ok_or("history checkpoint truncated")?.parse().map_err(|_|"history checkpoint number")
}
fn extent(it:&mut std::str::SplitWhitespace<'_>,used:&mut usize,cap:usize)->Result<usize,&'static str>{
    let n:usize=number(it)?;
    *used=used.checked_add(n).ok_or("history checkpoint cells overflow")?;
    if *used>cap{return Err("history checkpoint cells budget");}Ok(n)
}

// Native F/T receiver on the original 384-site packed carrier.
// Eight slots retain lexical trits plus presence; unused sites are zero.
// Host lookup chooses the fibre, but F executes the actual learned
// categorical gate over packed history and T advances the same state.
// This is not yet one resident dynamically routed GPU program.
const NATIVE_WIDTH:usize=384;
struct NativeSession<'a>{
    model:&'a Model,d:usize,state:Field,transition:Program,
}
impl<'a> NativeSession<'a>{
    fn new(model:&'a Model)->Result<Self,&'static str>{
        let d=model.codes.encode(0)?.width();let stride=d+1;let live=H*stride;
        if live>=NATIVE_WIDTH{return Err("native history carrier width");}
        let mask=Field::from_trits(&(0..NATIVE_WIDTH).map(|i|if i<stride{1}else{0}).collect::<Vec<_>>())?;
        let map=(0..NATIVE_WIDTH).map(|i|if i<stride||i>=live{live}else{i-stride}).collect();
        let transition=Program{width:NATIVE_WIDTH,arity:3,chart:Chart::BalancedResidue,
            gates:vec![Gate::Input(0),Gate::Input(1),Gate::Gather{source:0,map},Gate::Literal(mask),
                Gate::Choose{selector:3,negative:2,zero:2,positive:1}],output:4};
        Ok(Self{model,d,state:Field::constant(NATIVE_WIDTH,0)?,transition})
    }
    fn token_field(&self,id:u32)->Result<Field,&'static str>{
        let mut t=vec![0;NATIVE_WIDTH];t[..self.d].copy_from_slice(&self.model.codes.encode(id)?.trits());
        t[self.d]=1;Field::from_trits(&t)
    }
    fn decode_history(&self,f:&Field)->Result<History,&'static str>{
        if f.width()!=NATIVE_WIDTH{return Err("native history width");}
        let t=f.trits();let stride=self.d+1;
        if t[H*stride..].iter().any(|&x|x!=0){return Err("native history padding");}
        let mut out=History::empty();let mut missing=false;
        for (i,slot) in t[..H*stride].chunks_exact(stride).enumerate(){
            match slot[self.d]{
                0 if slot[..self.d].iter().all(|&x|x==0)=>missing=true,
                1 if !missing=>out.0[i]=self.model.codes.decode(&Field::from_trits(&slot[..self.d])?)?,
                _=>return Err("native history presence/continuity"),
            }
        }
        Ok(out)
    }
    fn restore_state(&mut self,words:Vec<crate::x369::Pair>)->Result<(),&'static str>{
        let f=Field::from_words(NATIVE_WIDTH,words)?;
        self.decode_history(&f)?;self.state=f;Ok(())
    }
    fn program(&self,h:History)->Result<Program,&'static str>{
        let base=self.model.backoff(h);let mut gates=vec![Gate::Input(0),Gate::Input(1)];
        let push=|gates:&mut Vec<Gate>,g:Gate|{let k=gates.len();gates.push(g);k};
        let literal=|gates:&mut Vec<Gate>,id:u32|->Result<usize,&'static str>{
            Ok(push(gates,Gate::Literal(self.token_field(id)?)))
        };
        let selectors=|gates:&mut Vec<Gate>,lag:usize,i:usize|{
            // F reads the PRE-input state, so post-input lag l is
            // pre-input slot l-1. Presence is independent of trit sign.
            let offset=(lag-1)*(self.d+1);
            let a=push(gates,Gate::Gather{source:1,map:vec![offset+i;NATIVE_WIDTH]});
            let p=push(gates,Gate::Gather{source:1,map:vec![offset+self.d;NATIVE_WIDTH]});
            (a,p)
        };
        let choose=|gates:&mut Vec<Gate>,(a,p):(usize,usize),l:[usize;4]|{
            let z=push(gates,Gate::Choose{selector:a,negative:l[0],zero:l[1],positive:l[2]});
            push(gates,Gate::Choose{selector:p,negative:l[3],zero:l[3],positive:z})
        };
        let output=if let Some(r)=self.model.refined.get(&h.key()){
            let leaf=|k:u32|predict_bin(&r.bins,k,base);
            match r.feature{
                Feature::Token(l)=>literal(&mut gates,leaf(h.0[l]))?,
                Feature::Digit(l,i)=>{
                    let q=selectors(&mut gates,l,i);let mut ls=[0;4];
                    for k in 0..4{ls[k]=literal(&mut gates,leaf(k as u32))?;}
                    choose(&mut gates,q,ls)
                }
                Feature::Pair(i,j)=>{
                    let x=selectors(&mut gates,2,i);let z=selectors(&mut gates,3,j);
                    let mut inner=[0;4];
                    for a in 0..4{
                        let mut ls=[0;4];
                        for b in 0..4{ls[b]=literal(&mut gates,leaf((a+4*b) as u32))?;}
                        inner[a]=choose(&mut gates,z,ls);
                    }
                    choose(&mut gates,x,inner)
                }
            }
        }else{literal(&mut gates,base)?};
        Ok(Program{width:NATIVE_WIDTH,arity:2,gates,output,chart:Chart::BalancedResidue})
    }
    fn step(&mut self,x:u32)->Result<u32,&'static str>{
        let mut h=self.decode_history(&self.state)?;h.advance(x);
        let input=self.token_field(x)?;
        let port=Port{output:self.program(h)?,history:self.transition.clone()};
        let r=execute_selected(&input,std::slice::from_ref(&self.state),&[port],
            &Decision{ids:vec![0],signs:vec![1]})?;
        let next=r.next_history.into_iter().next().ok_or("native history port")?;
        if self.decode_history(&next)?!=h{return Err("native T chronology mismatch");}
        let out=self.decode_history(&r.unweighted[0])?;
        if out.0[0]==MISSING||out.0[1]!=MISSING{return Err("native F readout extent");}
        self.state=next;Ok(out.0[0])
    }
}
// Backward liveness on the frozen learned consumer graph. Each
// demanded coordinate (lag,i) forces its whole causal predecessor
// chain (0..lag,i). Preserve both full lexical routing slots. The
// global union is conservative across all possible future routes.
#[derive(Clone,Debug,PartialEq,Eq)]
struct Retention{last:Vec<usize>,presence:usize}
impl Retention{
    fn derive(m:&Model,d:usize)->Self{
        let mut last=vec![1;d];
        for r in m.refined.values(){
            match r.feature{
                Feature::Token(l)=>for a in &mut last{*a=(*a).max(l);},
                Feature::Digit(l,i)=>last[i]=last[i].max(l),
                Feature::Pair(i,j)=>{last[i]=last[i].max(2);last[j]=last[j].max(3);}
            }
        }
        let presence=*last.iter().max().unwrap();
        Self{last,presence}
    }
    fn mask(&self)->Result<Field,&'static str>{
        let d=self.last.len();let stride=d+1;
        Field::from_trits(&(0..NATIVE_WIDTH).map(|i|{
            let lag=i/stride;let site=i%stride;
            (lag<H&&if site==d{lag<=self.presence}else{lag<=self.last[site]}) as i8
        }).collect::<Vec<_>>())
    }
    fn active(&self)->usize{self.last.iter().map(|l|l+1).sum::<usize>()+self.presence+1}
}
// Only the selected geometry consumer is lowered here. The exact
// longer-suffix/fusion consumers would need their own dependencies;
// dropping their history is not justified by this mask.
struct RetainedSession<'a>{native:NativeSession<'a>,retention:Retention,mask:Field}
impl<'a> RetainedSession<'a>{
    fn new(model:&'a Model)->Result<Self,&'static str>{
        let mut native=NativeSession::new(model)?;
        let retention=Retention::derive(model,native.d);let mask=retention.mask()?;
        let p=&mut native.transition;
        let old=p.output;let k=p.gates.len();p.gates.push(Gate::Literal(mask.clone()));
        p.gates.push(Gate::Mul(old,k));p.output=k+1;
        Ok(Self{native,retention,mask})
    }
    // Decode only slots whose complete lexical identity is live.
    // Partial slots are NOT interpreted as token addresses. Native
    // digit/pair F selectors read their retained trits directly.
    fn route_history(&self,f:&Field)->Result<History,&'static str>{
        if f.width()!=NATIVE_WIDTH||f.mul(&self.mask)?!=*f{return Err("retained history dead coordinate");}
        let t=f.trits();let d=self.native.d;let stride=d+1;
        let mut out=History::empty();let mut absent=false;
        for (lag,slot) in t[..H*stride].chunks_exact(stride).enumerate(){
            let present=slot[d];
            match present{
                0 if slot[..d].iter().all(|&v|v==0)=>absent=true,
                1 if !absent&&lag<=self.retention.presence=>{
                    if self.retention.last.iter().all(|&l|lag<=l){
                        out.0[lag]=self.native.model.codes.decode(&Field::from_trits(&slot[..d])?)?;
                    }
                },
                _=>return Err("retained history presence"),
            }
        }
        Ok(out)
    }
    fn restore_state(&mut self,words:Vec<crate::x369::Pair>)->Result<(),&'static str>{
        let f=Field::from_words(NATIVE_WIDTH,words)?;
        self.route_history(&f)?;self.native.state=f;Ok(())
    }
    fn projected(&self,h:History)->Result<Field,&'static str>{
        let mut trits=vec![0;NATIVE_WIDTH];let d=self.native.d;let stride=d+1;
        for (lag,&x) in h.0.iter().enumerate(){
            if x==MISSING{continue;}
            let at=lag*stride;
            trits[at..at+d].copy_from_slice(&self.native.model.codes.encode(x)?.trits());
            trits[at+d]=1;
        }
        Field::from_trits(&trits)?.mul(&self.mask)
    }
    fn verify_state(&self,h:History)->Result<(),&'static str>{
        if self.projected(h)?!=self.native.state{return Err("retained T projection mismatch");}Ok(())
    }
    fn step(&mut self,x:u32)->Result<u32,&'static str>{
        let mut route=self.route_history(&self.native.state)?;route.advance(x);
        let input=self.native.token_field(x)?;
        let port=Port{output:self.native.program(route)?,history:self.native.transition.clone()};
        let r=execute_selected(&input,std::slice::from_ref(&self.native.state),&[port],
            &Decision{ids:vec![0],signs:vec![1]})?;
        let next=r.next_history.into_iter().next().ok_or("retained port state")?;
        self.route_history(&next)?;
        let out=self.native.decode_history(&r.unweighted[0])?;
        if out.0[0]==MISSING||out.0[1]!=MISSING{return Err("retained F extent");}
        self.native.state=next;Ok(out.0[0])
    }
}
impl Model{
    pub fn recurrent_report(&self,s:&Source)->Result<String,&'static str>{
        if s.vocab as usize!=self.pack.len(){return Err("recurrent evaluation vocabulary");}
        let mut tokens=0u64;let mut exact=0u64;let mut reopened=0usize;
        let profile=Retention::derive(self,self.codes.encode(0)?.width());
        for (_,row) in &s.rows{
            let mut session=RetainedSession::new(self)?;let mut h=History::empty();
            for (i,p) in row.windows(2).enumerate(){
                if i==row.len()/2{
                    let words=session.native.state.as_words().to_vec();
                    session=RetainedSession::new(self)?;session.restore_state(words)?;reopened+=1;
                    session.verify_state(h)?;
                }
                h.advance(p[0]);let y=session.step(p[0])?;
                session.verify_state(h)?;
                if y!=self.predict(h).0||y!=self.predict_packed(h)?{return Err("recurrent F/T prediction mismatch");}
                tokens+=1;exact+=(y==p[1]) as u64;
            }
        }
        let mut samples=Vec::new();let mut repeats32=0usize;let mut repeats128=0usize;
        let mut unique32=0usize;let mut unique128=0usize;
        for (_,row) in s.rows.iter().take(64){
            let mut session=RetainedSession::new(self)?;let n=row.len().saturating_sub(1).min(4);
            let prompt=&row[..n];let mut h=History::empty();let mut y=0;
            for &x in prompt{h.advance(x);y=session.step(x)?;session.verify_state(h)?;}
            let mut seen=BTreeSet::new();let mut out=Vec::new();let mut cycle=false;let mut cycle32=false;
            for i in 0..128{
                if !seen.insert(h){cycle=true;if i<32{cycle32=true;}}
                if y!=self.predict(h).0{return Err("recurrent generation parity");}
                out.push(y);
                h.advance(y);y=session.step(y)?;session.verify_state(h)?;
                if i==63{
                    let words=session.native.state.as_words().to_vec();
                    session=RetainedSession::new(self)?;session.restore_state(words)?;session.verify_state(h)?;
                }
            }
            repeats32+=cycle32 as usize;repeats128+=cycle as usize;
            unique32+=out[..32].iter().copied().collect::<BTreeSet<_>>().len();
            unique128+=out.iter().copied().collect::<BTreeSet<_>>().len();
            if samples.len()<8{samples.push(format!("{{\"prompt_ids\":{:?},\"tokens\":{:?},\"repeated_state\":{}}}",prompt,&out[..32],cycle32));}
        }
        Ok(format!("{{\"schema\":\"x369.history-recurrent-quality.v1\",\"tokens\":{},\"exact\":{},\"packed_ft_parity_tokens\":{},\"reopened_row_states\":{},\"carrier_width\":384,\"retained_history_sites\":{},\"full_history_sites\":{},\"last_live_lag_by_digit\":{:?},\"last_live_presence_lag\":{},\"projected_state_parity_tokens\":{},\"prompt_count\":{},\"repeated_state_prompts_32\":{},\"repeated_state_prompts_128\":{},\"unique_token_sum_32\":{},\"unique_token_sum_128\":{},\"samples\":[{}]}}",
            tokens,exact,tokens,reopened,profile.active(),H*(profile.last.len()+1),profile.last,profile.presence,tokens,
            s.rows.len().min(64),repeats32,repeats128,unique32,unique128,samples.join(",")))
    }
}

#[path="x369_event_memory.rs"]
mod event_memory;
pub use event_memory::{EventModel,EventCredit,StreamCreditAudit};

#[cfg(test)]
mod tests{
    #[test]
    fn x369_sparse_feature_credit_matches_original_weighted_receiver(){
        let pack=(0..27).map(|x|packed(x,3)).collect::<Vec<_>>();
        let features=(2..H).flat_map(|l|std::iter::once(Feature::Token(l))
            .chain((0..3).map(move |i|Feature::Digit(l,i))))
            .chain((0..3).flat_map(|i|(0..3).map(move |j|Feature::Pair(i,j)))).collect::<Vec<_>>();
        let mut state=97u64;
        for round in 0..64{
            let mut rows=Vec::new();
            for i in 0..128{
                state=state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let mut h=History::empty();
                for j in 0..(1+i%8){h.advance(((state>>(j*7))%27) as u32);}
                rows.push(Obs{h,y:((state>>32)%27) as u32,g:(i%13) as u32,n:1+(state%11)});
            }
            let rs=rows.iter().collect::<Vec<_>>();
            for &f in &features{
                let base=round%27;
                let original=bins(&rs,f,&pack,true);
                let hits=rs.iter().filter(|r|held(r.g)&&predict_bin(&original,f.value(r.h,&pack),base)==r.y)
                    .map(|r|r.n).sum::<u64>();
                assert_eq!(feature_credit(&rs,f,&pack,base),(original,hits));
            }
        }
    }
    use super::*;
    #[test]
    fn x369_history_cross_site_bidi_and_causal_boundary(){
        // Same immediate context; target depends jointly on two older
        // categorical trits. Each held source group contains all nine
        // combinations; external source uses different token addresses.
        let mut train=Source{vocab:81,rows:Vec::new()};
        for g in 0..8{for a in 0..3{for z in 0..3{
            train.rows.push((g,vec![a,z,70,71,10+a+3*z]));
        }}}
        let b=Budget{cells:100_000,work:10_000_000,scope:24};
        let m=Model::learn(&train,b).unwrap();
        assert!(m.cross_site>0);
        assert!(m.validation_selected>m.validation_base);
        for a in 0..3{for z in 0..3{
            let mut h=History::empty();for x in [a+9,z+9,70,71]{h.advance(x);}
            assert_eq!(m.predict(h).0,10+a+3*z);
            assert_eq!(m.predict_packed(h).unwrap(),10+a+3*z);
        }}
        // All selector branches including missing must commute with
        // the admitted original codeword, not just the learned bins.
        let mut h=History::empty();for x in [70,71]{h.advance(x);}
        assert_eq!(m.predict_packed(h).unwrap(),m.predict(h).0);
        let id="a".repeat(64);let raw=m.snapshot(&id).unwrap();
        let restored=Model::restore(&raw,&id,b).unwrap();
        assert_eq!(raw,restored.snapshot(&id).unwrap());
        assert!(Model::restore(&raw,&"b".repeat(64),b).is_err());
        assert!(Model::restore(&(raw.clone()+"1"),&id,b).is_err());
        assert!(Model::restore(&raw[..raw.len()-1],&id,b).is_err());
        for a in 0..3{for z in 0..3{
            let mut live=NativeSession::new(&restored).unwrap();
            for x in [a+9,z+9,70]{live.step(x).unwrap();}
            let words=live.state.as_words().to_vec();
            live=NativeSession::new(&restored).unwrap();live.restore_state(words).unwrap();
            let mut post=live.decode_history(&live.state).unwrap();post.advance(71);
            let port=Port{output:live.program(post).unwrap(),history:live.transition.clone()};
            // Existing device descriptor compiler only; no device run.
            let device=crate::x369::DevicePorts::lower(NATIVE_WIDTH,&[port]).unwrap();
            assert_eq!(device.descriptors.len(),2);
            assert_eq!(live.step(71).unwrap(),10+a+3*z);
        }}
        assert_eq!(m.report(&train).unwrap(),restored.report(&train).unwrap());
        let dev=Source{vocab:81,rows:vec![(100,vec![9,10,70,71,13]),(101,vec![11,9,70,71,12])]};
        assert!(restored.recurrent_report(&dev).unwrap().contains("\"packed_ft_parity_tokens\":8"));
        let r=observations(&train).unwrap();
        assert_eq!(r.len(),train.rows.len()*4);
        assert_eq!(r[4].h.0[1],MISSING); // new original row resets
        let mut wrong=Counts::new();wrong.insert(1,3);
        assert!(split_gain(&Bins::new(),&wrong).is_err());
    }
    #[test]
    fn x369_history_signed_fusion_gate(){
        let mut signed=Signed::default();
        for _ in 0..7{signed.add(1,2,2);}
        assert!(!signed.admits());signed.add(1,2,1);
        assert!(signed.admits());
        for _ in 0..6{signed.add(1,2,1);}
        assert!(!signed.admits()); // tie refuses
        signed.add(2,2,2);assert_eq!(signed.disagreements,14);
        let mut train=Source{vocab:81,rows:Vec::new()};
        // Each original group has distinct older addresses but shares
        // their two relevant categorical trits. Exact suffix lookup on
        // gate groups cannot recover the relation from unseen addresses.
        for g in 0..20{for a in 0..3{for z in 0..3{
            let p=3*(g%10)+a;let q=3*(g/10)+z;
            train.rows.push((g,vec![p,q,70,71,10+a+3*z]));
        }}}
        let b=Budget{cells:100_000,work:10_000_000,scope:24};
        let m=Fusion::learn(&train,b).unwrap();
        assert_eq!(m.gate_groups,4);assert_eq!(m.shadow_groups,16);
        assert!(m.gate_fused_exact>=m.gate_suffix_exact);
        for a in 0..3{for z in 0..3{
            let mut h=History::empty();for x in [60+a,60+z,70,71]{h.advance(x);}
            let y=m.predict(h).unwrap();assert!(y<81);
        }}
        assert!(m.report(&train).unwrap().contains("\"schema\":\"x369.history-fusion-quality.v1\""));
    }
    #[test]
    fn x369_history_consumer_relative_transport(){
        let mut train=Source{vocab:81,rows:Vec::new()};
        for g in 0..8{for a in 0..3{for z in 0..3{
            train.rows.push((g,vec![a,z,70,71,10+a+3*z]));
        }}}
        let b=Budget{cells:100_000,work:10_000_000,scope:24};
        let m=Model::learn(&train,b).unwrap();
        let mut live=RetainedSession::new(&m).unwrap();
        assert!(live.retention.active()<H*(live.native.d+1));
        // Exact dependency cone: the learned pair needs digit zero at
        // lag three, not the full token there. Other learned fibres
        // may add further requirements, never remove this one.
        assert!(live.retention.last[0]>=3);
        let mut full=History::empty();
        for x in (0..81).cycle().take(256).chain([9,10,70,71]){
            full.advance(x);
            assert_eq!(live.step(x).unwrap(),m.predict(full).0);
            live.verify_state(full).unwrap();
        }
        let words=live.native.state.as_words().to_vec();
        live=RetainedSession::new(&m).unwrap();live.restore_state(words).unwrap();
        live.verify_state(full).unwrap();
        let mut bad=live.native.state.trits();bad[NATIVE_WIDTH-1]=1;
        assert!(live.restore_state(Field::from_trits(&bad).unwrap().as_words().to_vec()).is_err());
        let mut post=live.route_history(&live.native.state).unwrap();post.advance(70);
        let port=Port{output:live.native.program(post).unwrap(),history:live.native.transition.clone()};
        assert!(crate::x369::DevicePorts::lower(NATIVE_WIDTH,&[port]).is_ok());
    }
    #[test]
    fn x369_history_wire_exact_extent(){
        let mut raw=b"X369HISTORY1 81 1 3\n".to_vec();
        raw.extend(7u32.to_le_bytes());for x in [1u16,2,80]{raw.extend(x.to_le_bytes());}
        let s=parse(&raw).unwrap();assert_eq!(s.rows,vec![(7,vec![1,2,80])]);
        raw.push(0);assert!(parse(&raw).is_err());raw.pop();raw.pop();assert!(parse(&raw).is_err());
    }
}
