//! Causal retained history / backward exact-token residual refinement.
//! Original Leech-LILA: Anatolii Kornienko, DOI 10.5281/zenodo.18784424.
//! DASHI extension: ConsumerIndexedResidualRefinementExact and
//! X369WholeSourceIndexedTransportExact. Experimental host consumer;
//! not the original continuous native TaskModel or a GPU speed claim.
use std::collections::{BTreeMap,BTreeSet,HashMap};
use crate::x369_junction_learning::Budget;
use crate::x369::Field;
use crate::x369_task::{corpus_architecture,TokenCodebook};

const H:usize=8;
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
#[derive(Clone,Copy)]
struct Obs{h:History,y:u32,g:u32}
fn observations(s:&Source)->Result<Vec<Obs>,&'static str>{
    if !(2..=65536).contains(&s.vocab)||s.rows.is_empty(){return Err("history domain");}
    let mut out=Vec::new();
    for (g,r) in &s.rows{
        if r.len()<2||r.iter().any(|&x|x>=s.vocab){return Err("history original row");}
        let mut h=History::empty();
        for p in r.windows(2){h.advance(p[0]);out.push(Obs{h,y:p[1],g:*g});}
    }
    Ok(out)
}
fn held(g:u32)->bool{g%4==0}
fn add(c:&mut Counts,y:u32){*c.entry(y).or_default()+=1;}
fn mode(c:&Counts)->Option<(u32,u64)>{
    c.iter().map(|(&y,&n)|(y,n)).max_by_key(|&(y,n)|(n,std::cmp::Reverse(y)))
}
fn packed(mut x:u32,d:usize)->u32{
    let mut p=0;for i in 0..d{p|=(x%3)<<(2*i);x/=3;}p
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
enum Feature{Token(usize),Digit(usize,usize),Pair(usize,usize)}
impl Feature{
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
fn bins(rows:&[&Obs],feature:Feature,pack:&[u32],fit_only:bool)->Bins{
    let mut b=Bins::new();
    for r in rows{if !fit_only||!held(r.g){add(b.entry(feature.value(r.h,pack)).or_default(),r.y);}}
    b
}
fn predict_bin(b:&Bins,k:u32,base:u32)->u32{
    b.get(&k).filter(|c|c.values().sum::<u64>()>=2).and_then(mode).map_or(base,|v|v.0)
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
struct Refinement{feature:Feature,bins:Bins,fields:BTreeMap<u32,Field>}
pub struct Model{
    pack:Vec<u32>,codes:TokenCodebook,global:u32,one:BTreeMap<u32,u32>,two:BTreeMap<Key,u32>,
    long:HashMap<History,u32>,refined:BTreeMap<Key,Refinement>,
    pub selected:usize,pub cross_site:usize,pub fit_gain:u64,
    pub validation_tokens:u64,pub validation_base:u64,pub validation_selected:u64,
    pub work:usize,
    pub fit_asset_groups:usize,pub validation_asset_groups:usize,
}
impl Model{
    pub fn learn(s:&Source,b:Budget)->Result<Self,&'static str>{
        let rows=observations(s)?;
        let mut d=1;while 3u32.pow(d as u32)<s.vocab{d+=1;}
        let pack=(0..s.vocab).map(|x|packed(x,d)).collect::<Vec<_>>();
        // Same original lexical codebook as the existing native learner.
        let codes=corpus_architecture(s.vocab)?.output_codes;
        for id in 0..s.vocab{
            let actual=codes.encode(id)?.trits();
            if actual.len()!=d||actual.iter().enumerate().any(|(i,&t)|
                t!=(((pack[id as usize]>>(2*i))&3) as i8)-1){
                return Err("history codebook projection mismatch");
            }
        }
        let fit_asset_groups=s.rows.iter().filter(|(g,_)|!held(*g)).map(|(g,_)|*g).collect::<BTreeSet<_>>().len();
        let validation_asset_groups=s.rows.iter().filter(|(g,_)|held(*g)).map(|(g,_)|*g).collect::<BTreeSet<_>>().len();
        let features=(2..H).flat_map(|l|std::iter::once(Feature::Token(l))
            .chain((0..d).map(move |i|Feature::Digit(l,i))))
            .chain((0..d).flat_map(|i|(0..d).map(move |j|Feature::Pair(i,j)))).collect::<Vec<_>>();
        // Counts, chronological observations, suffix keys and retained
        // bins have explicit finite bounds; no unrestricted complexity claim.
        if rows.len().saturating_mul(8)>b.cells||b.scope<2{return Err("history cell/scope budget");}
        let work=rows.len().checked_mul(features.len()*4+12).ok_or("history work overflow")?;
        if work>b.work{return Err("history work budget");}
        let mut g=Counts::new();let mut one=BTreeMap::<u32,Counts>::new();
        let mut two=BTreeMap::<Key,Vec<&Obs>>::new();
        let mut long=HashMap::<History,Counts>::new();
        for r in &rows{
            add(&mut g,r.y);add(one.entry(r.h.0[0]).or_default(),r.y);
            two.entry(r.h.key()).or_default().push(r);
            // Exact suffix control. Do not count an identical truncated
            // history more than once when fewer than eight inputs exist.
            let mut previous=None;
            for n in [3,4,8]{
                let k=r.h.suffix(n);
                if k.0[2]!=MISSING&&previous!=Some(k){add(long.entry(k).or_default(),r.y);previous=Some(k);}
            }
        }
        let mut m=Self{pack,codes,global:mode(&g).ok_or("empty history source")?.0,
            one:one.iter().map(|(&k,c)|(k,mode(c).unwrap().0)).collect(),
            two:BTreeMap::new(),long:long.into_iter().filter(|(_,c)|c.values().sum::<u64>()>=2)
                .map(|(k,c)|(k,mode(&c).unwrap().0)).collect(),refined:BTreeMap::new(),
            selected:0,cross_site:0,fit_gain:0,validation_tokens:0,validation_base:0,validation_selected:0,work,fit_asset_groups,validation_asset_groups};
        let mut cells=rows.len().saturating_mul(8);
        for (key,rs) in two{
            let mut all=Counts::new();let mut fit=Counts::new();
            let mut fit_groups=BTreeSet::new();let mut val_groups=BTreeSet::new();
            for r in &rs{
                add(&mut all,r.y);
                if held(r.g){val_groups.insert(r.g);}else{fit_groups.insert(r.g);add(&mut fit,r.y);}
            }
            m.two.insert(key,mode(&all).unwrap().0);
            let val=rs.iter().filter(|r|held(r.g)).count() as u64;
            if key.0==MISSING||fit_groups.len()<2||val_groups.is_empty()||fit.values().sum::<u64>()<16||val<8{continue;}
            let base=mode(&fit).unwrap().0;
            let base_hits=rs.iter().filter(|r|held(r.g)&&r.y==base).count() as u64;
            let mut best=None;let mut best_hits=base_hits;let mut best_gain=0;
            for &f in &features{
                let child=bins(&rs,f,&m.pack,true);
                let gain=split_gain(&child,&fit)?;
                if gain==0{continue;}
                let hits=rs.iter().filter(|r|held(r.g)&&predict_bin(&child,f.value(r.h,&m.pack),base)==r.y).count() as u64;
                if hits>best_hits{best=Some(f);best_hits=hits;best_gain=gain;}
            }
            m.validation_tokens+=val;m.validation_base+=base_hits;m.validation_selected+=best_hits;
            if let Some(f)=best{
                let child=bins(&rs,f,&m.pack,false);
                split_gain(&child,&all)?;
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
    pub fn backoff(&self,h:History)->u32{
        self.two.get(&h.key()).or_else(||self.one.get(&h.0[0])).copied().unwrap_or(self.global)
    }
    pub fn suffix(&self,h:History)->u32{
        for n in [8,4,3]{if let Some(&y)=self.long.get(&h.suffix(n)){return y;}}
        self.backoff(h)
    }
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

#[cfg(test)]
mod tests{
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
        let r=observations(&train).unwrap();
        assert_eq!(r.len(),train.rows.len()*4);
        assert_eq!(r[4].h.0[1],MISSING); // new original row resets
        let mut wrong=Counts::new();wrong.insert(1,3);
        assert!(split_gain(&Bins::new(),&wrong).is_err());
    }
    #[test]
    fn x369_history_wire_exact_extent(){
        let mut raw=b"X369HISTORY1 81 1 3\n".to_vec();
        raw.extend(7u32.to_le_bytes());for x in [1u16,2,80]{raw.extend(x.to_le_bytes());}
        let s=parse(&raw).unwrap();assert_eq!(s.rows,vec![(7,vec![1,2,80])]);
        raw.push(0);assert!(parse(&raw).is_err());raw.pop();raw.pop();assert!(parse(&raw).is_err());
    }
}
