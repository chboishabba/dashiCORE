//! Bounded exact per-feature sufficient credit for the original history chart.
//! Original Leech-LILA: Anatolii Kornienko, DOI 10.5281/zenodo.18784424.
//! Cache is optional; no selected feature, role, target, or tie rule changes.
//! All physical device requests still use original weighted observations.
use super::*;
use std::io::{Read,Write};
use std::path::Path;

type CacheKey=(u32,Key,u32);
const HEADER:&[u8]=b"X369FEATURE1";
const MAX_CELLS:usize=250_000;
const MAX_BYTES:usize=16*1024*1024;
const MIN_HOT_ROWS:usize=128;

#[derive(Clone,Debug,Default,PartialEq,Eq)]
struct FeatureHist{fit:Bins,val:Bins}
impl FeatureHist{
    fn add(&mut self,r:&Obs,f:Feature,pack:&[u32]){
        let dst=if held(r.g){&mut self.val}else{&mut self.fit};
        add_weight(dst.entry(f.value(r.h,pack)).or_default(),r.y,r.n);
    }
    fn cells(&self)->usize{
        1+self.fit.len()+self.val.len()+self.fit.values().map(|c|c.len()).sum::<usize>()+
            self.val.values().map(|c|c.len()).sum::<usize>()
    }
    fn score(&self,fit:&Counts,val:&Counts,base:u32)->Result<(u64,u64),&'static str>{
        let mut recovered=Counts::new();
        for c in self.val.values(){for (&y,&n) in c{add_weight(&mut recovered,y,n);}}
        if &recovered!=val{return Err("feature cache validation marginal");}
        let gain=split_gain(&self.fit,fit)?;
        let hits=self.val.iter().map(|(&k,c)|c.get(&predict_bin(&self.fit,k,base)).copied().unwrap_or(0)).sum();
        Ok((gain,hits))
    }
}

#[derive(Clone,Copy,Debug,Default,PartialEq,Eq)]
pub(super) struct FeatureCacheAudit{
    pub hits:usize,pub misses:usize,pub reused_rows:usize,pub delta_rows:usize,
    pub rebuilt_rows:usize,pub retained_cells:usize,pub dropped:usize,
    pub event_hits:[usize;3],pub event_misses:[usize;3],pub event_rebases:usize,pub event_reused_rows:usize,
}
pub(super) struct FeatureCache{
    vocab:u32,cap:usize,old:BTreeMap<CacheKey,FeatureHist>,next:BTreeMap<CacheKey,FeatureHist>,
    old_cells:usize,next_cells:usize,pub audit:FeatureCacheAudit,
}
fn word(r:&mut impl Read)->Result<u32,&'static str>{
    let mut x=[0;4];r.read_exact(&mut x).map_err(|_|"feature cache word")?;Ok(u32::from_le_bytes(x))
}
fn write_word(w:&mut impl Write,v:u32)->Result<(),&'static str>{
    w.write_all(&v.to_le_bytes()).map_err(|_|"feature cache write")
}
fn chart(vocab:u32)->Vec<Feature>{
    let mut d=1usize;while 3u32.pow(d as u32)<vocab{d+=1;}
    (2..H).flat_map(|l|std::iter::once(Feature::Token(l))
        .chain((0..d).map(move |i|Feature::Digit(l,i))))
        .chain((0..d).flat_map(|i|(0..d).map(move |j|Feature::Pair(i,j)))).collect()
}
fn valid_bin(f:Feature,k:u32,vocab:u32)->bool{
    match f{Feature::Token(_)=>k==MISSING||k<vocab,Feature::Digit(..)=>k<4,Feature::Pair(..)=>k<16}
}
// Event contexts: root = 0; a recursive branch is 1+3*root_feature+leaf.
// Three independent namespaces preserve fit, discovery and confirmation.
// Packed targets in signed projections retain (suffix baseline, target).
fn event_shape(kind:u32,code:u32,vocab:u32)->Option<u32>{
    let (family,gate,feature)=match kind{
        3..=102=>(0,kind-3,code),
        128..=227=>(1,kind-128,code),
        256..=355=>(2,kind-256,code/3),
        _=>return None,
    };
    let mut d=1;while 3u32.pow(d)<vocab{d+=1;}
    let valid=|f:u32|f/11<3&&f%11<d;
    if !valid(feature)||gate!=0&&!valid((gate-1)/3){return None;}
    Some(family)
}
fn event_cell(family:u32,k:u32,y:u32,vocab:u32)->bool{
    match family{
        0=>k<4&&y<vocab,
        1=>k<4&&(y>>16)<vocab&&(y&65535)<vocab,
        2=>k%5==1&&(y>>16)<vocab&&(y&65535)<vocab,
        _=>false,
    }
}
impl FeatureCache{
    pub(super) fn capacity(b:Budget)->usize{MAX_CELLS.min(b.cells/32)}
    pub(super) fn empty(vocab:u32,cap:usize)->Self{
        Self{vocab,cap:cap.min(MAX_CELLS),old:BTreeMap::new(),next:BTreeMap::new(),
            old_cells:0,next_cells:0,audit:FeatureCacheAudit::default()}
    }
    // IDs are bound to the canonical counted credit and authenticated
    // by the calling receipt. Every loaded histogram is also checked
    // against the actual fit/validation marginals when consumed.
    pub(super) fn open(path:&Path,id:&str,vocab:u32,cap:usize)->Result<Self,&'static str>{
        let f=std::fs::File::open(path).map_err(|_|"feature cache open")?;
        if f.metadata().map_err(|_|"feature cache metadata")?.len()>MAX_BYTES as u64{return Err("feature cache byte cap");}
        Self::read(std::io::BufReader::new(f),id,vocab,cap)
    }
    pub(super) fn read(mut r:impl Read,id:&str,vocab:u32,cap:usize)->Result<Self,&'static str>{
        let mut header=vec![0;HEADER.len()+64];
        r.read_exact(&mut header).map_err(|_|"feature cache header")?;
        if id.len()!=64||&header[..HEADER.len()]!=HEADER||&header[HEADER.len()..]!=id.as_bytes()||
            word(&mut r)?!=vocab{return Err("feature cache identity");}
        let n=word(&mut r)? as usize;
        let declared=word(&mut r)? as usize;
        if n>MAX_CELLS||declared>MAX_CELLS||n>declared{return Err("feature cache extent");}
        let features=chart(vocab);
        let mut cache=Self::empty(vocab,cap);let mut last=None;let mut cells=0usize;
        for _ in 0..n{
            let kind=word(&mut r)?;let p=word(&mut r)?;let x=word(&mut r)?;let code=word(&mut r)?;
            let key=(kind,(p,x),code);
            let feature=if kind<=2{Some(features.iter().copied().find(|f|f.fit_code()==code).ok_or("feature cache chart")?)}else{None};
            let event=event_shape(kind,code,vocab);
            if (feature.is_none()&&event.is_none())||p>=vocab||x>=vocab||last.is_some_and(|z|z>=key){return Err("feature cache key");}
            last=Some(key);
            let mut h=Some(FeatureHist::default());let mut extent=1usize;
            for role in 0..2{
                let count=word(&mut r)? as usize;
                if (event.is_none()&&count==0)||(event.is_some()&&role==1&&count!=0)||
                    count>MAX_CELLS||cells.saturating_add(extent).saturating_add(count)>declared{
                    return Err("feature cache histogram extent");
                }
                let mut prev=None;let mut mass=0u64;
                for _ in 0..count{
                    let k=word(&mut r)?;let y=word(&mut r)?;let v=word(&mut r)? as u64;
                    let valid=if let Some(f)=feature{valid_bin(f,k,vocab)&&y<vocab}
                        else{event_cell(event.unwrap(),k,y,vocab)};
                    if !valid||v==0||prev.is_some_and(|z|z>=(k,y)){
                        return Err("feature cache histogram order");
                    }
                    mass=mass.checked_add(v).filter(|&m|m<=2_000_000).ok_or("feature cache histogram mass")?;
                    extent+=1+(prev.map_or(true,|(old,_)|old!=k) as usize);
                    prev=Some((k,y));
                    if cache.old_cells+extent>cache.cap{h=None;}
                    if let Some(h)=h.as_mut(){
                        (if role==0{&mut h.fit}else{&mut h.val}).entry(k).or_default().insert(y,v);
                    }
                }
            }
            cells=cells.checked_add(extent).filter(|&v|v<=declared).ok_or("feature cache cell extent")?;
            // Validate the entire old archive, allocating only entries
            // within the current cap, even if the old cache was larger.
            if let Some(h)=h{
                if h.cells()!=extent{return Err("feature cache reconstructed extent");}
                cache.old_cells+=extent;cache.old.insert(key,h);
            }else{cache.audit.dropped+=1;}
        }
        let mut tail=[0;1];
        if cells!=declared||r.read(&mut tail).map_err(|_|"feature cache tail")?!=0{return Err("feature cache coverage");}
        Ok(cache)
    }
    pub(super) fn score(&mut self,kind:u32,key:Key,f:Feature,rows:&[&Obs],delta:&[&Obs],
        pack:&[u32],fit:&Counts,val:&Counts,base:u32)->Result<(u64,u64),&'static str>{
        let k=(kind,key,f.fit_code());
        let old=self.old.remove(&k);
        let mut h=if let Some(mut h)=old{
            self.old_cells-=h.cells();
            for r in delta{h.add(r,f,pack);}
            self.audit.hits+=1;self.audit.reused_rows+=rows.len()-delta.len();
            self.audit.delta_rows+=delta.len();h
        }else{
            let mut h=FeatureHist::default();
            for r in rows{h.add(r,f,pack);}
            self.audit.misses+=1;self.audit.rebuilt_rows+=rows.len();h
        };
        let score=h.score(fit,val,base)?;
        let cells=h.cells();
        if rows.len()>=MIN_HOT_ROWS&&self.next_cells.saturating_add(self.old_cells).saturating_add(cells)<=self.cap{
            self.next_cells+=cells;self.next.insert(k,std::mem::take(&mut h));
        }else{self.audit.dropped+=1;}
        Ok(score)
    }
    // Exact additive event projection; caller supplies the original role
    // and root/leaf restriction. Rebase-dependent projections are reusable
    // only after checking old suffix predictions on the original rows.
    pub(super) fn event_project<T>(&mut self,kind:u32,key:Key,code:u32,stable:bool,
        rows:usize,delta_rows:usize,mass:u64,
        all:impl Iterator<Item=(u32,u32,u64)>,delta:impl Iterator<Item=(u32,u32,u64)>,
        consume:impl FnOnce(&Bins)->Result<T,&'static str>)->Result<T,&'static str>{
        let family=event_shape(kind,code,self.vocab).ok_or("event cache chart")?;
        let k=(kind,key,code);
        let evaluate=|h:&FeatureHist|{
            if !h.val.is_empty()||h.fit.values().flat_map(|c|c.values()).sum::<u64>()!=mass{
                return Err("event cache projected mass");
            }
            consume(&h.fit)
        };
        // A second confirmation baseline consumes the same underlying
        // group/suffix/target tensor, without appending the delta again.
        if let Some(h)=self.next.get(&k){return evaluate(h);}
        let old=self.old.remove(&k);
        if let Some(h)=&old{self.old_cells-=h.cells();}
        if !stable&&old.is_some(){self.audit.event_rebases+=1;}
        let prior=if stable{old}else{None};
        let reuse=prior.is_some();
        let mut h=prior.unwrap_or_default();
        let mut add=|bin:u32,y:u32,n:u64|->Result<(),&'static str>{
            if !event_cell(family,bin,y,self.vocab)||n==0||n>2_000_000{return Err("event cache projected cell");}
            add_weight(h.fit.entry(bin).or_default(),y,n);Ok(())
        };
        if reuse{
            for (bin,y,n) in delta{add(bin,y,n)?;}
            let reused=rows.checked_sub(delta_rows).ok_or("event cache delta extent")?;
            self.audit.hits+=1;self.audit.reused_rows+=reused;
            self.audit.event_hits[family as usize]+=1;self.audit.event_reused_rows+=reused;
            self.audit.delta_rows+=delta_rows;
        }else{
            for (bin,y,n) in all{add(bin,y,n)?;}
            self.audit.misses+=1;self.audit.rebuilt_rows+=rows;
            self.audit.event_misses[family as usize]+=1;
        }
        let result=evaluate(&h)?;
        let cells=h.cells();
        if rows>=MIN_HOT_ROWS&&self.next_cells.saturating_add(self.old_cells).saturating_add(cells)<=self.cap{
            self.next_cells+=cells;self.next.insert(k,h);
        }else{self.audit.dropped+=1;}
        Ok(result)
    }
    // Every old untouched entry is still valid under the disjoint union.
    // Entries in touched fibres that were no longer visited are stale and
    // MUST NOT be retained. Rebuild them if they become eligible later.
    pub(super) fn finish(&mut self,affected:&BTreeSet<Key>){
        for (k,h) in std::mem::take(&mut self.old){
            if !affected.contains(&k.1)&&self.next_cells+h.cells()<=self.cap{
                self.next_cells+=h.cells();self.next.insert(k,h);
            }else{self.audit.dropped+=1;}
        }
        self.old_cells=0;self.audit.retained_cells=self.next_cells;
    }
    pub(super) fn write(&self,path:&Path,id:&str)->Result<(),&'static str>{
        let f=std::fs::OpenOptions::new().create_new(true).write(true).open(path).map_err(|_|"feature cache create")?;
        let mut out=std::io::BufWriter::new(f);self.encode(&mut out,id)?;
        out.flush().map_err(|_|"feature cache flush")?;
        out.get_ref().sync_all().map_err(|_|"feature cache sync")
    }
    pub(super) fn encode(&self,mut w:impl Write,id:&str)->Result<(),&'static str>{
        if id.len()!=64||!self.old.is_empty()||self.next_cells>self.cap{return Err("feature cache final identity");}
        w.write_all(HEADER).and_then(|_|w.write_all(id.as_bytes())).map_err(|_|"feature cache header write")?;
        for x in [self.vocab,self.next.len() as u32,self.next_cells as u32]{write_word(&mut w,x)?;}
        for (&(kind,(p,x),code),h) in &self.next{
            for x in [kind,p,x,code]{write_word(&mut w,x)?;}
            for dst in [&h.fit,&h.val]{
                write_word(&mut w,dst.values().map(|c|c.len()).sum::<usize>() as u32)?;
                for (&k,c) in dst{for (&y,&n) in c{
                    for x in [k,y,u32::try_from(n).map_err(|_|"feature cache count")?]{write_word(&mut w,x)?;}
                }}
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    fn data(g:u32,n:usize)->Vec<Obs>{
        (0..n).map(|i|{
            let mut h=History::empty();for x in [((i*3+g as usize)%27) as u32,8,9]{h.advance(x);}
            Obs{h,y:((i+g as usize)%7) as u32,g:g+(i%4) as u32,n:1+(i%3) as u64}
        }).collect()
    }
    fn marg(rows:&[&Obs])->(Counts,Counts){
        let mut a=Counts::new();let mut b=Counts::new();
        for r in rows{add_weight(if held(r.g){&mut b}else{&mut a},r.y,r.n);}
        (a,b)
    }
    #[test]
    fn x369_feature_cache_two_acquisitions_exact(){
        let pack=(0..27).map(|x|packed(x,3)).collect::<Vec<_>>();
        let key=(8,9);let keys=BTreeSet::from([key]);
        let old=data(0,256);let delta=data(4,48);
        let rs=old.iter().collect::<Vec<_>>();let ds=delta.iter().collect::<Vec<_>>();
        let mut joined=rs.clone();joined.extend(&ds);
        let id="a".repeat(64);let mut first=FeatureCache::empty(27,250_000);
        let (fit,val)=marg(&rs);
        for f in chart(27){let (bins,hits)=feature_credit(&rs,f,&pack,1);
            assert_eq!(first.score(0,key,f,&rs,&rs,&pack,&fit,&val,1).unwrap(),(split_gain(&bins,&fit).unwrap(),hits));}
        first.finish(&keys);
        let mut raw=Vec::new();first.encode(&mut raw,&id).unwrap();
        let mut second=FeatureCache::read(raw.as_slice(),&id,27,250_000).unwrap();
        let (fit,val)=marg(&joined);
        for f in chart(27){let (bins,hits)=feature_credit(&joined,f,&pack,2);
            assert_eq!(second.score(0,key,f,&joined,&ds,&pack,&fit,&val,2).unwrap(),(split_gain(&bins,&fit).unwrap(),hits));}
        assert_eq!(second.audit.hits,chart(27).len());
        assert_eq!(second.audit.reused_rows,rs.len()*chart(27).len());
        second.finish(&keys);
        let mut cold=FeatureCache::empty(27,250_000);
        for f in chart(27){cold.score(0,key,f,&joined,&joined,&pack,&fit,&val,2).unwrap();}
        cold.finish(&keys);assert_eq!(second.next,cold.next);
        let mut bad=raw.clone();bad.push(0);assert!(FeatureCache::read(bad.as_slice(),&id,27,250_000).is_err());
        assert!(FeatureCache::read(raw.as_slice(),&"b".repeat(64),27,250_000).is_err());
        let limited=FeatureCache::read(raw.as_slice(),&id,27,0).unwrap();
        assert!(limited.old.is_empty()&&limited.old_cells==0&&limited.audit.dropped>0);
        let mut wrong=FeatureCache::read(raw.as_slice(),&id,27,250_000).unwrap();
        let f=chart(27)[0];let key0=(0,key,f.fit_code());
        let hist=wrong.old.get_mut(&key0).unwrap();
        *hist.fit.values_mut().next().unwrap().values_mut().next().unwrap()+=1;
        assert!(wrong.score(0,key,f,&joined,&ds,&pack,&fit,&val,2).is_err());
        let mut stale=FeatureCache::read(raw.as_slice(),&id,27,250_000).unwrap();
        stale.finish(&keys);assert!(stale.next.is_empty());
    }
}
