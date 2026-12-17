//! Weighted event discovery and independent confirmation credit: original native signed score is
//! an independent oracle, not a device input. Device scores, when
//! supplied, must match every original candidate before selection.
use super::*;
const MAX_ROWS:usize=1_000_000;
const MAX_REQUESTS:usize=65_535;
const MAX_VISITS:usize=100_000_000;
// Per-dispatch limits stay unchanged. Aggregate limits are a separate,
// finite planning budget, not permission for unbounded source acquisition.
const MAX_PLAN_ROWS:usize=128_000_000;
const MAX_PLAN_REQUESTS:usize=MAX_DISCOVERY_SCORE_ROWS;
const MAX_PLAN_VISITS:usize=8_000_000_000;
const MAX_PLAN_BYTES:usize=2048<<20;
// The previous aggregate limits are now the unchanged *resident shard*
// limits. A shard never cuts a decision away from any score it reads.
const MAX_SHARD_REQUESTS:usize=262_140;
const MAX_SHARD_VISITS:usize=400_000_000;
const MAX_SHARD_BYTES:usize=96<<20;
const MAX_SHARDS:usize=128;
const MAX_TOTAL_PAGES:usize=512;
const MAX_PAGES:usize=64;
const MAX_PAGE_BYTES:usize=24<<20;

#[derive(Default)]
struct DiscoveryPage {
    rows:Vec<[u32;6]>,
    requests:Vec<[u32;7]>,
    spans:std::collections::BTreeMap<(usize,usize),u32>,
    visits:usize,
    sort_work:usize,sort_requests:usize,ordered_work:usize,
}
impl DiscoveryPage {
    // A logical request is indivisible. No host score addition or
    // per-page winner selection: replay receives original ordered scores.
    fn add(&mut self,source:&[[u32;6]],mut q:[u32;7],
        caps:[usize;4])->Result<bool,&'static str>{
        let start=q[0] as usize;let count=q[1] as usize;
        let end=start.checked_add(count).filter(|&n|n<=source.len())
            .ok_or("discovery page span")?;
        if count==0{return Err("empty discovery page span");}
        let key=(start,count);
        let old=self.spans.get(&key).copied();
        // Large compact summaries additionally reference a packed
        // permutation span. Both original source and permutation stay
        // together and are rebased independently inside the same page.
        let permutation=if matches!(q[2],13|15){
            let a=q[5] as usize;let n=q[6] as usize;
            let b=a.checked_add(n).filter(|&n|n<=source.len()).ok_or("discovery permutation span")?;
            if n==0||a<end&&start<b{return Err("overlapping discovery permutation");}
            Some((a,n))
        }else{None};
        let extra=permutation.filter(|k|!self.spans.contains_key(k)).map_or(0,|k|k.1);
        let rows=self.rows.len()+(if old.is_some(){0}else{count})+extra;
        let requests=self.requests.len()+1;
        let visits=self.visits+count+permutation.map_or(0,|k|k.1);
        let log=count.next_power_of_two().trailing_zeros() as usize;
        let sort_work=self.sort_work+if matches!(q[2],11|14){count.next_power_of_two()*(1+log*(log+1)/2)}else{0};
        let sort_requests=self.sort_requests+(matches!(q[2],11|14) as usize);
        let ordered_work=self.ordered_work+if matches!(q[2],13|15){count}else{0};
        if sort_work>32_000_000||sort_requests>8192||ordered_work>8_000_000||
            rows>caps[0]||requests>caps[1]||visits>caps[2]||
            4*(6*rows+7*requests)>caps[3]{return Ok(false);}
        q[0]=match old{Some(v)=>v,None=>{
            let v=self.rows.len() as u32;
            self.rows.extend_from_slice(&source[start..end]);
            self.spans.insert(key,v);v
        }};
        if let Some(k)=permutation{
            q[5]=if let Some(&v)=self.spans.get(&k){v}else{
                let v=self.rows.len() as u32;self.rows.extend_from_slice(&source[k.0..k.0+k.1]);
                self.spans.insert(k,v);v
            };
        }
        self.requests.push(q);self.visits=visits;
        self.sort_work=sort_work;self.sort_requests=sort_requests;self.ordered_work=ordered_work;Ok(true)
    }
    fn bytes(&self)->usize{4*(6*self.rows.len()+7*self.requests.len())}
    // A page is its five u32 header fields followed by the original
    // six-word rows and seven-word requests in shader order.
    fn packed(&self,out:&mut Vec<u8>,vocab:u32,d:u32,prior:u32){
        for v in [vocab,d,prior,self.rows.len() as u32,self.requests.len() as u32]{
            out.extend_from_slice(&v.to_le_bytes());
        }
        for row in &self.rows{for v in row{out.extend_from_slice(&v.to_le_bytes());}}
        for row in &self.requests{for v in row{out.extend_from_slice(&v.to_le_bytes());}}
    }
    fn json(&self,vocab:u32,d:u32)->String{
        format!("{{\"schema\":\"x369.history-discovery.v3\",\"vocab\":{vocab},\"digits\":{d},\"rows\":{:?},\"requests\":{:?}}}",self.rows,self.requests)
    }
}
fn discovery_pages(source:&[[u32;6]],queries:&[[u32;7]],caps:[usize;4])
    ->Result<Vec<DiscoveryPage>,&'static str>{
    let mut pages=Vec::new();let mut page=DiscoveryPage::default();let mut bytes=0usize;
    for &q in queries{
        if !page.add(source,q,caps)?{
            if page.requests.is_empty(){return Err("single discovery request exceeds page budget");}
            bytes+=page.bytes();
            if bytes>MAX_SHARD_BYTES||pages.len()+1>=MAX_PAGES{return Err("discovery aggregate page budget");}
            pages.push(std::mem::take(&mut page));
            if !page.add(source,q,caps)?{return Err("single discovery request exceeds page budget");}
        }
    }
    if page.requests.is_empty(){return Err("empty device discovery plan");}
    if bytes+page.bytes()>MAX_SHARD_BYTES{return Err("discovery aggregate page bytes");}
    pages.push(page);Ok(pages)
}

// Safe boundaries of the ordered ordinary score carrier. A decision
// can read sparse scores; its entire interval is indivisible even
// if it contains other decisions. Last endpoints must retain the
// producer's decision order for canonical suffix replay.
fn dependency_cuts(rows:&[[u32;6]],requests:&[[u32;7]],scores:usize)
    ->Result<(Vec<usize>,Vec<usize>),&'static str>{
    if scores==0{return Err("empty discovery score carrier");}
    let mut end_at=vec![0usize;scores];let mut lasts=Vec::with_capacity(requests.len());
    for q in requests{
        let a=q[0] as usize;let n=q[1] as usize;
        let span=rows.get(a..a.checked_add(n).ok_or("decision extent")?).ok_or("decision span")?;
        let first=span.first().ok_or("empty decision")?[0] as usize;
        let last=(span.last().unwrap()[0] as usize).checked_add(1).ok_or("decision endpoint")?;
        if last>scores||first>=last||span.windows(2).any(|r|r[0][0]>=r[1][0])||
            lasts.last().is_some_and(|&old|old>last){
            return Err("noncanonical discovery dependency order");
        }
        end_at[first]=end_at[first].max(last);lasts.push(last);
    }
    let mut cuts=vec![0];let mut until=0;
    for (i,end) in end_at.into_iter().enumerate(){
        until=until.max(end).max(i+1);
        if until==i+1{cuts.push(until);}
    }
    Ok((cuts,lasts))
}
struct EncodedShard{
    score_start:usize,decision_start:usize,pages:usize,bytes:usize,packet:Vec<u8>,
}
pub(super) struct DiscoveryCredit<'a>{
    sealed_scores:Option<Vec<[u32;3]>>,
    record:bool,actual:Option<&'a [[u32;3]]>,cursor:usize,visits:usize,
    rows:Vec<[u32;6]>,requests:Vec<[u32;7]>,
    decision_rows:Vec<[u32;6]>,decision_requests:Vec<[u32;7]>,
    decision_expected:Vec<[u32;3]>,decision_actual:Option<&'a [[u32;3]]>,decision_cursor:usize,
}
impl<'a> DiscoveryCredit<'a>{
    pub(super) fn native()->Self{Self{sealed_scores:None,record:false,actual:None,cursor:0,visits:0,rows:Vec::new(),requests:Vec::new(),
        decision_rows:Vec::new(),decision_requests:Vec::new(),decision_expected:Vec::new(),decision_actual:None,decision_cursor:0}}
    pub(super) fn record()->Self{Self{record:true,..Self::native()}}
    pub(super) fn record_sealed()->Self{Self{sealed_scores:Some(Vec::new()),..Self::record()}}
    // Native expected values acquired during the ORIGINAL record pass.
    // Never add this transcript to the GPU packet. Equality of every
    // actual score and decision implies identical deterministic replay.
    pub(super) fn sealed_table(&self)->Result<Vec<u8>,&'static str>{
        let scores=self.sealed_scores.as_ref().ok_or("unsealed score recorder")?;
        if !self.record||scores.is_empty()||scores.len()!=self.requests.len()||
            self.decision_expected.len()!=self.decision_requests.len(){return Err("sealed discovery coverage");}
        let mut out=Vec::with_capacity(12*(scores.len()+self.decision_expected.len()+1));
        if !self.decision_expected.is_empty(){
            for x in [0x58334450,scores.len() as u32,self.decision_expected.len() as u32]{out.extend(x.to_le_bytes());}
        }
        for r in scores.iter().chain(&self.decision_expected){for x in r{out.extend(x.to_le_bytes());}}
        Ok(out)
    }
    pub(super) fn replay(actual:&'a [[u32;3]])->Self{Self{actual:Some(actual),..Self::native()}}
    pub(super) fn active(&self)->bool{self.record||self.actual.is_some()}
    fn log_request_inventory(&self){
        let mut counts=[0usize;16];let mut decisions=[0usize;16];let mut max_span=[0u32;16];
        for q in &self.requests{
            let k=q[2] as usize;if k<counts.len(){counts[k]+=1;max_span[k]=max_span[k].max(q[1]);}
        }
        for q in &self.decision_requests{let k=q[2] as usize;if k<decisions.len(){decisions[k]+=1;}}
        eprintln!("discovery request inventory (kind index 0..15): scores={counts:?}; decisions={decisions:?}; max_source_span={max_span:?}");
    }
    fn extent_refusal(&self,reason:&'static str)->&'static str{
        self.log_request_inventory();
        eprintln!("discovery capacity refusal: {reason}; score_rows={} decision_rows={} original_rows={} decision_refs={} visits={}; logical limits requests={} rows={} visits={}",
            self.requests.len(),self.decision_requests.len(),self.rows.len(),self.decision_rows.len(),self.visits,
            MAX_PLAN_REQUESTS,MAX_PLAN_ROWS,MAX_PLAN_VISITS);
        reason
    }
    pub(super) fn replay_program(actual:&'a [[u32;3]])->Result<Self,&'static str>{
        if let Some(&[0x58334450,score,decision])=actual.first(){
            let n=score as usize;let m=decision as usize;
            if n==0||n.checked_add(m)!=Some(actual.len()-1)||n+m>MAX_PLAN_REQUESTS{
                return Err("device discovery program extent");
            }
            let (scores,decisions)=actual[1..].split_at(n);
            Ok(Self{actual:Some(scores),decision_actual:Some(decisions),..Self::native()})
        }else{
            // Legacy score-only packets are retained for non-decision
            // test fixtures; a requested decision cannot be omitted.
            if actual.len()>MAX_PLAN_REQUESTS{return Err("legacy discovery table extent");}
            Ok(Self::replay(actual))
        }
    }
    pub(super) fn score_index(&self)->usize{
        if self.record{self.requests.len()}else{self.cursor}
    }
    // All referenced ordinary scores precede this second device stage.
    // No native winner/acceptance bit is present in the device packet.
    fn decision(&mut self,kind:u32,indices:&[usize],expected:[u32;3])->Result<[u32;3],&'static str>{
        let rows=indices.iter().map(|&i|[i as u32,0,0,0,0,1]).collect::<Vec<_>>();
        self.decision_with_rows(kind,&rows,expected)
    }
    fn decision_with_rows(&mut self,kind:u32,rows:&[[u32;6]],expected:[u32;3])->Result<[u32;3],&'static str>{
        if rows.is_empty()||!self.active(){return Ok(expected);}
        if rows.len()>65_535{
            eprintln!("indivisible decision span kind={kind} refs={} limit=65535",rows.len());
            return Err(self.extent_refusal("discovery decision span budget"));
        }
        if rows.windows(2).any(|w|w[0][0]>=w[1][0])||rows.iter().any(|r|r[0] as usize>=self.score_index()){
            return Err("discovery decision source indices");
        }
        if self.record{
            if self.requests.len()+self.decision_requests.len()>=MAX_PLAN_REQUESTS||
                self.rows.len()+self.decision_rows.len()+rows.len()>MAX_PLAN_ROWS{
                return Err(self.extent_refusal("discovery decision extent"));
            }
            self.visits=self.visits.checked_add(rows.len()).filter(|&n|n<=MAX_PLAN_VISITS).ok_or_else(||self.extent_refusal("discovery decision visit budget"))?;
            let start=self.decision_rows.len();
            self.decision_rows.extend_from_slice(rows);
            self.decision_requests.push([start as u32,rows.len() as u32,kind,0,MISSING,MISSING,MISSING]);
            self.decision_expected.push(expected);
        }
        if self.actual.is_some(){
            let got=*self.decision_actual.and_then(|a|a.get(self.decision_cursor)).ok_or("missing device decision")?;
            if got!=expected{return Err("device nonlinear decision mismatch");}
            self.decision_cursor+=1;return Ok(got);
        }
        Ok(expected)
    }
    // Original weighted observations, with a validation-role bit in the
    // unused packed-address word. No histogram counts or feature winners.
    pub(super) fn geometry_rows(&mut self,rows:impl Iterator<Item=([u32;6],u32,u64,bool)>)
        ->Result<(usize,usize),&'static str>{
        self.begin_rows(rows.map(|(addresses,y,n,val)|{
            let mut raw=0u128;
            for (i,x) in addresses.into_iter().enumerate(){
                raw|=((if x==MISSING{65536}else{x}) as u128)<<(17*i);
            }
            [raw as u32,(raw>>32) as u32,(raw>>64) as u32,
                ((raw>>96) as u32)|0x80000080|((val as u32)<<6),y,n as u32]
        }))
    }
    pub(super) fn geometry_summary(&mut self,span:(usize,usize),code:u32,base:u32,
        order:Option<&[u32]>,expected:[u32;3])->Result<(),&'static str>{
        let tail=self.compact_tail(span,code,base,order,false)?;
        let got=self.request(span,tail,
            Signed{gain:expected[0] as u64,loss:expected[1] as u64,disagreements:expected[2] as u64})?;
        if [got.gain as u32,got.loss as u32,got.disagreements as u32]!=expected{
            return Err("compact geometry summary mismatch");
        }
        Ok(())
    }
    fn compact_tail(&mut self,span:(usize,usize),code:u32,base:u32,order:Option<&[u32]>,event:bool)
        ->Result<[u32;5],&'static str>{
        Ok(if let Some(order)=order{
            if self.record&&order.len()!=span.1{return Err("compact permutation extent");}
            let perm=self.begin_rows(order.chunks(4).map(|c|{
                let mut r=[MISSING,MISSING,MISSING,0x20000000,MISSING,1];
                for (i,&v) in c.iter().enumerate(){r[[0,1,2,4][i]]=v;}
                r
            }))?;
            [if event{15}else{13},code,base,perm.0 as u32,perm.1 as u32]
        }else{[if event{14}else{11},code,base,MISSING,MISSING]})
    }
    pub(super) fn compact_event_modes(&mut self,span:(usize,usize),code:u32,order:Option<&[u32]>,
        expected:[Option<u32>;3])->Result<[Option<u32>;3],&'static str>{
        if !self.active(){return Ok(expected);}
        let tail=self.compact_tail(span,code,MISSING,order,true)?;
        let e=expected.map(|x|x.unwrap_or(MISSING));
        let got=self.request(span,tail,Signed{gain:e[0] as u64,loss:e[1] as u64,disagreements:e[2] as u64})?;
        Ok([got.gain,got.loss,got.disagreements].map(|v|if v==MISSING as u64{None}else{Some(v as u32)}))
    }
    pub(super) fn compact_geometry_winner(&mut self,ids:&[usize],winner:Option<usize>,hits:u64,gain:u64)
        ->Result<Option<usize>,&'static str>{
        let expected=[winner.map_or(0,|i|i as u32+1),hits as u32,gain as u32];
        let actual=self.decision(12,ids,expected)?;
        Ok(actual[0].checked_sub(1).map(|i|i as usize))
    }
    pub(super) fn geometry_winner(&mut self,rows:&[[u32;6]],winner:Option<usize>,hits:u64,gain:u64)
        ->Result<Option<usize>,&'static str>{
        let expected=[winner.map_or(0,|i|i as u32+1),hits as u32,gain as u32];
        let actual=self.decision_with_rows(9,rows,expected)?;
        Ok(actual[0].checked_sub(1).map(|i|i as usize))
    }
    pub(super) fn event_modes(&mut self,rows:&[[u32;6]],expected:[Option<u32>;3])
        ->Result<[Option<u32>;3],&'static str>{
        let v=self.decision_with_rows(10,rows,expected.map(|x|x.unwrap_or(MISSING)))?;
        Ok(v.map(|x|if x==MISSING{None}else{Some(x)}))
    }
    // Strict positive net, original enumeration order wins ties.
    pub(super) fn signed_winner(&mut self,candidates:&[(usize,Signed)])->Result<Option<usize>,&'static str>{
        let mut best=0u32;let mut net=0u32;
        for (i,(_,v)) in candidates.iter().enumerate(){
            if v.admits()&&v.gain-v.loss>net as u64{best=i as u32+1;net=(v.gain-v.loss) as u32;}
        }
        let ids=candidates.iter().map(|(i,_)|*i).collect::<Vec<_>>();
        let actual=self.decision(5,&ids,[best,net,0])?;
        Ok(actual[0].checked_sub(1).map(|i|i as usize))
    }
    pub(super) fn confirmed(&mut self,ids:&[usize],accepted:bool,total:Signed)->Result<bool,&'static str>{
        let actual=self.decision(6,ids,[accepted as u32,total.gain as u32,total.loss as u32])?;
        Ok(actual[0]==1)
    }
    // New contributions are original paired readouts and targets.
    // Untouched contributions are authenticated retained fibre credit,
    // not a precomputed global gate or admission bit.
    pub(super) fn fusion_score(&mut self,rows:Vec<[u32;6]>,expected:Signed)->Result<Signed,&'static str>{
        if !self.active(){return Ok(expected);}
        if rows.is_empty(){return Err("missing fusion credit rows");}
        let span=self.begin_rows(rows.into_iter())?;
        let i=self.score_index();
        let score=self.request(span,[7,0,MISSING,MISSING,MISSING],expected)?;
        let actual=self.decision(8,&[i],[score.admits() as u32,score.gain as u32,score.loss as u32])?;
        if (actual[0]==1)!=score.admits(){return Err("fusion admission mismatch");}
        Ok(score)
    }
    pub(super) fn begin_rows(&mut self,rs:impl Iterator<Item=[u32;6]>)
        ->Result<(usize,usize),&'static str>{
        if !self.record{return Ok((0,0));}
        let start=self.rows.len();
        for r in rs{
            if self.rows.len()+self.decision_rows.len()>=MAX_PLAN_ROWS||r[5]==0||r[5]>2_000_000{return Err(self.extent_refusal("discovery row extent"));}
            self.rows.push(r);
        }
        Ok((start,self.rows.len()-start))
    }
    pub(super) fn request(&mut self,span:(usize,usize),tail:[u32;5],expected:Signed)
        ->Result<Signed,&'static str>{
        if self.record{
            if self.requests.len()+self.decision_requests.len()>=MAX_PLAN_REQUESTS||span.1==0{return Err(self.extent_refusal("discovery request extent"));}
            self.visits=self.visits.checked_add(span.1+if matches!(tail[0],13|15){tail[4] as usize}else{0}).filter(|&n|n<=MAX_PLAN_VISITS).ok_or_else(||self.extent_refusal("discovery visit budget"))?;
            self.requests.push([span.0 as u32,span.1 as u32,tail[0],tail[1],tail[2],tail[3],tail[4]]);
            if let Some(scores)=&mut self.sealed_scores{
                let row=[expected.gain,expected.loss,expected.disagreements];
                if row.iter().any(|&x|x>u32::MAX as u64){return Err("sealed discovery score range");}
                scores.push(row.map(|x|x as u32));
            }
        }
        if let Some(actual)=self.actual{
            let row=actual.get(self.cursor).ok_or("missing device discovery score")?;
            self.cursor+=1;
            let got=Signed{gain:row[0] as u64,loss:row[1] as u64,disagreements:row[2] as u64};
            if got!=expected{return Err("device discovery signed score mismatch");}
            return Ok(got);
        }
        Ok(expected)
    }
    // Six original u17 addresses (65536 is missing) occupy 102 bits.
    // The fourth word's high bit distinguishes raw fitting rows from
    // signed observations and v2 projected rows.
    pub(super) fn begin_fit(&mut self,rows:impl Iterator<Item=([u32;6],u32,u64)>)
        ->Result<(usize,usize),&'static str>{
        self.begin_rows(rows.map(|(addresses,y,n)|{
            let mut raw=0u128;
            for (i,x) in addresses.into_iter().enumerate(){
                raw|=((if x==MISSING{65536}else{x}) as u128)<<(17*i);
            }
            [raw as u32,(raw>>32) as u32,(raw>>64) as u32,((raw>>96) as u32)|0x80000000,y,n as u32]
        }))
    }
    pub(super) fn raw_histogram(&mut self,span:(usize,usize),code:u32,expected:Bins)
        ->Result<Bins,&'static str>{
        if !self.active()||expected.is_empty(){return Ok(expected);}
        let mut result=Bins::new();
        for (&k,counts) in &expected{
            let mass=counts.values().sum::<u64>();
            for (&y,&n) in counts{
                let v=self.request(span,[4,code,k,y,MISSING],Signed{gain:n,loss:0,disagreements:mass})?;
                result.entry(k).or_default().insert(y,v.gain);
            }
        }
        Ok(result)
    }
    // One request per occupied (feature address,target) cell.
    // Input rows contain projected ORIGINAL observations, never counts
    // precomputed by the oracle. Output = target count, zero, bin mass.
    pub(super) fn histogram(&mut self,rows:impl Iterator<Item=(u32,u32,u64)>,expected:Bins)
        ->Result<Bins,&'static str>{
        if !self.active()||expected.is_empty(){return Ok(expected);}
        let span=self.begin_rows(rows.map(|(k,y,n)|[k,MISSING,MISSING,MISSING,y,n as u32]))?;
        let mut result=Bins::new();
        for (&k,counts) in &expected{
            let mass=counts.values().sum::<u64>();
            for (&y,&n) in counts{
                let v=self.request(span,[3,k,y,MISSING,MISSING],Signed{gain:n,loss:0,disagreements:mass})?;
                result.entry(k).or_default().insert(y,v.gain);
            }
        }
        Ok(result)
    }
    #[cfg(test)]
    pub(super) fn reference_table(&self)->Vec<u8>{
        let mut out=Vec::new();
        for q in &self.requests{
            let mut s=Signed::default();
            for r in &self.rows[q[0] as usize..(q[0]+q[1]) as usize]{
                if matches!(q[2],11|13|14|15){
                    // Independent reference by sparse target/feature counts.
                    // Process the complete span once, below this row loop.
                    continue;
                }
                if q[2]==7{
                    if r[3]==0x40000001{
                        s.gain+=r[0] as u64;s.loss+=r[1] as u64;s.disagreements+=r[2] as u64;
                    }else{s.add_weight(r[0],r[1],r[2],r[5] as u64);}
                    continue;
                }
                if q[2]==4{
                    let raw=(r[0] as u128)|((r[1] as u128)<<32)|((r[2] as u128)<<64)|(((r[3]&0x3f) as u128)<<96);
                    let addr=|i:u32|((raw>>(17*i))&0x1ffff) as u32;
                    let digit=|x:u32,j:u32|if x==65536{3}else{x/3u32.pow(j)%3};
                    let a=(q[3]>>2)&15;let b=(q[3]>>6)&15;
                    let key=match q[3]&3{
                        0=>{let v=addr(a);if v==65536{MISSING}else{v}},
                        1=>digit(addr(a),b),
                        2=>digit(addr(0),a)+4*digit(addr(1),b),
                        _=>unreachable!(),
                    };
                    if key==q[4]{s.disagreements+=r[5] as u64;if r[4]==q[5]{s.gain+=r[5] as u64;}}
                    continue;
                }
                if q[2]==3{
                    if r[0]==q[3]{s.disagreements+=r[5] as u64;if r[4]==q[4]{s.gain+=r[5] as u64;}}
                    continue;
                }
                let a=r[q[2] as usize];
                if a==MISSING{continue;}
                let y=q[4+(a/3u32.pow(q[3])%3) as usize];
                if y!=MISSING{s.add_weight(r[3],y,r[4],r[5] as u64);}
            }
            if matches!(q[2],11|13|14|15){
                let mut fit=Bins::new();let mut val=Bins::new();
                for r in &self.rows[q[0] as usize..(q[0]+q[1]) as usize]{
                    let raw=(r[0] as u128)|((r[1] as u128)<<32)|((r[2] as u128)<<64)|(((r[3]&0x3f) as u128)<<96);
                    let addr=|i:u32|((raw>>(17*i))&0x1ffff) as u32;
                    let digit=|x:u32,j:u32|if x==65536{3}else{x/3u32.pow(j)%3};
                    let code=q[3];let a=(code>>2)&15;let b=(code>>6)&15;
                    let k=if code==MISSING{0}else{match code&3{
                        0=>{let x=addr(a);if x==65536{MISSING}else{x}},
                        1=>digit(addr(a),b),2=>digit(addr(0),a)+4*digit(addr(1),b),_=>unreachable!(),
                    }};
                    add_weight((if r[3]&64!=0{&mut val}else{&mut fit}).entry(k).or_default(),r[4],r[5] as u64);
                }
                if matches!(q[2],14|15){
                    let v=[0,1,2].map(|k|fit.get(&k).filter(|c|c.values().sum::<u64>()>=2)
                        .and_then(mode).map_or(MISSING,|x|x.0) as u64);
                    s=Signed{gain:v[0],loss:v[1],disagreements:v[2]};
                }else{
                    let base=if q[3]==MISSING{mode(&fit[&0]).unwrap().0}else{q[4]};
                    s.gain=fit.values().map(|c|mode(c).unwrap().1).sum();
                    s.loss=val.iter().map(|(&k,c)|c.get(&predict_bin(&fit,k,base)).copied().unwrap_or(0)).sum();
                    s.disagreements=base as u64;
                }
            }
            for x in [s.gain,s.loss,s.disagreements]{out.extend((x as u32).to_le_bytes());}
        }
        if self.decision_expected.is_empty(){return out;}
        let mut program=Vec::new();
        for v in [0x58334450,self.requests.len() as u32,self.decision_expected.len() as u32]{
            program.extend(v.to_le_bytes());
        }
        program.extend(out);
        for row in &self.decision_expected{for v in row{program.extend(v.to_le_bytes());}}
        program
    }
    pub(super) fn finish(&self)->Result<(),&'static str>{
        if let Some(a)=self.actual{if self.cursor!=a.len(){return Err("extra device discovery scores");}}
        if let Some(a)=self.decision_actual{if self.decision_cursor!=a.len(){return Err("extra device decisions");}}
        Ok(())
    }
    fn encode_shard(&self,lo:usize,hi:usize,lasts:&[usize],vocab:u32,d:u32,limit:usize,binary:bool)
        ->Result<EncodedShard,&'static str>{
        let dl=lasts.partition_point(|&end|end<=lo);
        let dh=lasts.partition_point(|&end|end<=hi);
        if hi-lo+dh-dl>limit{return Err("resident shard request budget");}
        let visits=self.requests[lo..hi].iter().chain(&self.decision_requests[dl..dh])
            .map(|q|q[1] as usize+if matches!(q[2],13|15){q[6] as usize}else{0}).sum::<usize>();
        if visits>MAX_SHARD_VISITS{return Err("resident shard visit budget");}
        let pages=discovery_pages(&self.rows,&self.requests[lo..hi],[MAX_ROWS,MAX_REQUESTS,MAX_VISITS,MAX_PAGE_BYTES])?;
        let mut page_count=pages.len();let mut bytes=pages.iter().map(|p|p.bytes()).sum::<usize>();
        let packet=if dl==dh{
            if binary{
                let mut out=Vec::with_capacity(bytes+20*page_count);
                for p in &pages{p.packed(&mut out,vocab,d,0);}
                out
            }else{
            let text=if pages.len()==1{pages[0].json(vocab,d)}else{
                let payload=pages.iter().map(|p|p.json(vocab,d)).collect::<Vec<_>>().join(",");
                format!("{{\"schema\":\"x369.history-discovery-pages.v1\",\"pages\":[{payload}]}}")
            };
            text.into_bytes()}
        }else{
            let mut rows=Vec::new();let mut requests=Vec::new();
            for &q in &self.decision_requests[dl..dh]{
                let mut local=q;local[0]=rows.len() as u32;
                for &r in &self.decision_rows[q[0] as usize..q[0] as usize+q[1] as usize]{
                    let index=r[0] as usize;
                    if index<lo||index>=hi{return Err("discovery shard split dependency");}
                    let mut rr=r;rr[0]=(index-lo) as u32;rows.push(rr);
                }
                requests.push(local);
            }
            let decisions=discovery_pages(&rows,&requests,[MAX_ROWS,MAX_REQUESTS,MAX_VISITS,MAX_PAGE_BYTES])?;
            page_count+=decisions.len();bytes+=decisions.iter().map(|p|p.bytes()).sum::<usize>();
            if page_count>MAX_PAGES||bytes>MAX_SHARD_BYTES{return Err("resident shard page budget");}
            if binary{
                let mut out=Vec::with_capacity(bytes+20*page_count);
                for p in &pages{p.packed(&mut out,vocab,d,0);}
                for p in &decisions{p.packed(&mut out,vocab,d,(hi-lo) as u32);}
                out
            }else{
            let mut payload=pages.iter().map(|p|p.json(vocab,d)).collect::<Vec<_>>();
            for p in decisions{
                payload.push(format!("{{\"schema\":\"x369.history-discovery-decisions.v1\",\"vocab\":{vocab},\"digits\":{d},\"prior_scores\":{},\"rows\":{:?},\"requests\":{:?}}}",hi-lo,p.rows,p.requests));
            }
            let payload=payload.join(",");
            format!("{{\"schema\":\"x369.history-discovery-program.v1\",\"pages\":[{payload}]}}").into_bytes()}
        };
        Ok(EncodedShard{score_start:lo,decision_start:dl,pages:page_count,bytes,packet})
    }
    fn split_shards(&self,cuts:&[usize],lasts:&[usize],vocab:u32,d:u32,limit:usize,out:&mut Vec<EncodedShard>,binary:bool)
        ->Result<(),&'static str>{
        let lo=cuts[0];let hi=*cuts.last().unwrap();
        match self.encode_shard(lo,hi,lasts,vocab,d,limit,binary){
            Ok(shard)=>{
                if out.len()>=MAX_SHARDS||
                    out.iter().map(|s|s.pages).sum::<usize>()+shard.pages>MAX_TOTAL_PAGES||
                    out.iter().map(|s|s.bytes).sum::<usize>()+shard.bytes>MAX_PLAN_BYTES{
                    return Err(self.extent_refusal("discovery total shard budget"));
                }
                out.push(shard);Ok(())
            }
            Err(_e) if cuts.len()>2=>{
                // Split nearest half of the SCORE extent, never inside
                // a dependency interval. Every recursion shrinks.
                let mid=cuts.partition_point(|&i|i<lo+(hi-lo)/2).clamp(1,cuts.len()-2);
                self.split_shards(&cuts[..=mid],lasts,vocab,d,limit,out,binary)?;
                self.split_shards(&cuts[mid..],lasts,vocab,d,limit,out,binary)
            }
            Err(e)=>{
                eprintln!("indivisible discovery dependency scores=[{lo},{hi}) reason={e}");
                Err(self.extent_refusal("indivisible discovery shard budget"))
            }
        }
    }
    pub(super) fn json(&self,vocab:u32)->Result<String,&'static str>{
        String::from_utf8(self.wire(vocab,false)?).map_err(|_|"discovery JSON encoding")
    }
    pub(super) fn wire(&self,vocab:u32,binary:bool)->Result<Vec<u8>,&'static str>{
        if !self.record||self.requests.is_empty(){return Err("empty device discovery plan");}
        let mut d=1;while 3u32.pow(d)<vocab{d+=1;}
        self.log_request_inventory();
        let (cuts,lasts)=dependency_cuts(&self.decision_rows,&self.decision_requests,self.requests.len())?;
        let mut shards=Vec::new();
        self.split_shards(&cuts,&lasts,vocab,d,MAX_SHARD_REQUESTS,&mut shards,binary)?;
        eprintln!("discovery plan: score_rows={} decision_rows={} original_rows={} decision_refs={} visits={} shards={} pages={} binary_payload={}",
            self.requests.len(),self.decision_requests.len(),self.rows.len(),self.decision_rows.len(),self.visits,shards.len(),
            shards.iter().map(|s|s.pages).sum::<usize>(),shards.iter().map(|s|s.bytes).sum::<usize>());
        if binary{
            let mut out=Vec::with_capacity(12+shards.iter().map(|s|12+s.packet.len()).sum::<usize>());
            out.extend_from_slice(b"X369DP01");
            out.extend_from_slice(&(shards.len() as u32).to_le_bytes());
            for s in shards{
                for v in [s.score_start,s.decision_start,s.pages]{out.extend_from_slice(&(v as u32).to_le_bytes());}
                out.extend_from_slice(&s.packet);
            }
            return Ok(out);
        }
        if shards.len()==1{return Ok(shards.pop().unwrap().packet);}
        let payload=shards.into_iter().map(|s|format!("{{\"score_start\":{},\"decision_start\":{},\"packet\":{}}}",s.score_start,s.decision_start,String::from_utf8(s.packet).expect("native JSON"))).collect::<Vec<_>>().join(",");
        Ok(format!("{{\"schema\":\"x369.history-discovery-shards.v1\",\"shards\":[{payload}]}}").into_bytes())
    }
}

#[cfg(test)]
mod page_tests {
    use super::*;
    #[test]
    fn discovery_pages_preserve_exact_order_and_spans(){
        let source=(0..9).map(|i|[i,0,0,0,0,1]).collect::<Vec<_>>();
        let queries=[[0,3,3,0,0,0,0],[0,3,3,1,0,0,0],[3,3,3,2,0,0,0],
            [6,3,3,3,0,0,0],[0,3,3,4,0,0,0]];
        let pages=discovery_pages(&source,&queries,[6,2,6,1024]).unwrap();
        assert_eq!(pages.len(),3);assert_eq!(pages[0].rows.len(),3);
        let mut i=0;
        for page in pages{
            for q in page.requests{
                let orig=queries[i];let a=q[0] as usize;let b=orig[0] as usize;let n=q[1] as usize;
                assert_eq!(q[1..],orig[1..]);
                assert_eq!(page.rows[a..a+n],source[b..b+n]);i+=1;
            }
        }
        assert_eq!(i,queries.len());
        assert!(discovery_pages(&source,&queries,[2,2,6,1024]).is_err());
        assert!(discovery_pages(&source,&[[8,2,3,0,0,0,0]],[6,2,6,1024]).is_err());
    }
}

#[cfg(test)]
mod shard_tests{
    use super::*;
    #[test]
    fn x369_compact_permutation_page_remaps_both_spans(){
        let mut c=DiscoveryPage::default();
        let source=vec![[0,1,2,0,1,1],[3,4,5,0,1,1],
            [0,1,MISSING,0x20000000,MISSING,1],
            [1,0,MISSING,0x20000000,MISSING,1]];
        let caps=[4,2,10,1024];
        assert!(c.add(&source,[0,2,13,0,1,2,1],caps).unwrap());
        assert!(c.add(&source,[0,2,13,1,1,3,1],caps).unwrap());
        assert_eq!(c.rows,source);assert_eq!(c.requests[0][5],2);assert_eq!(c.requests[1][5],3);
        let mut c=DiscoveryPage::default();
        assert!(c.add(&source,[0,2,13,0,1,3,1],caps).unwrap());
        assert_eq!(c.requests[0][5],2);assert_eq!(c.rows[2],source[3]);
        assert!(c.add(&source,[0,2,13,0,1,1,1],caps).is_err());
    }
    #[test]
    fn x369_discovery_dependency_shards_keep_original_ordinals(){
        let rows=vec![[1,0,0,0,0,1],[3,0,0,0,0,1],[2,0,0,0,0,1],[5,0,0,0,0,1],[7,0,0,0,0,1]];
        let q=vec![[0,2,5,0,0,0,0],[2,2,5,0,0,0,0],[4,1,6,0,0,0,0]];
        let (cuts,lasts)=dependency_cuts(&rows,&q,9).unwrap();
        assert_eq!(cuts,vec![0,1,6,7,8,9]);assert_eq!(lasts,vec![4,6,8]);
        let mut c=DiscoveryCredit::record();
        c.rows=vec![[0,1,2,0,1,1]];
        c.requests=vec![[0,1,0,0,1,MISSING,MISSING];9];
        c.decision_rows=rows;c.decision_requests=q;
        let mut shards=Vec::new();
        c.split_shards(&cuts,&lasts,3,1,7,&mut shards,false).unwrap();
        assert!(shards.len()>1);
        assert_eq!(shards[0].score_start,0);assert_eq!(shards[0].decision_start,0);
        assert!(shards.iter().any(|s|s.score_start==6&&s.decision_start==2));
        assert!(c.split_shards(&cuts,&lasts,3,1,6,&mut Vec::new(),false).is_err());
    }
}
