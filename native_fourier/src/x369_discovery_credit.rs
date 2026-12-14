//! Weighted event discovery and independent confirmation credit: original native signed score is
//! an independent oracle, not a device input. Device scores, when
//! supplied, must match every original candidate before selection.
use super::*;
const MAX_ROWS:usize=1_000_000;
const MAX_REQUESTS:usize=65_535;
const MAX_VISITS:usize=100_000_000;
pub(super) struct DiscoveryCredit<'a>{
    record:bool,actual:Option<&'a [[u32;3]]>,cursor:usize,visits:usize,
    rows:Vec<[u32;6]>,requests:Vec<[u32;7]>,
}
impl<'a> DiscoveryCredit<'a>{
    pub(super) fn native()->Self{Self{record:false,actual:None,cursor:0,visits:0,rows:Vec::new(),requests:Vec::new()}}
    pub(super) fn record()->Self{Self{record:true,..Self::native()}}
    pub(super) fn replay(actual:&'a [[u32;3]])->Self{Self{actual:Some(actual),..Self::native()}}
    pub(super) fn begin<'b>(&mut self,rs:impl Iterator<Item=(&'b EventObs,u32)>)
        ->Result<(usize,usize),&'static str>{
        if !self.record{return Ok((0,0));}
        let start=self.rows.len();
        for (r,base) in rs{
            if self.rows.len()>=MAX_ROWS||r.n==0||r.n>2_000_000{return Err("discovery row extent");}
            self.rows.push([r.state.bank[0],r.state.bank[1],r.state.bank[2],base,r.y,r.n as u32]);
        }
        Ok((start,self.rows.len()-start))
    }
    pub(super) fn score(&mut self,span:(usize,usize),f:ReadFeature,l:&[Option<u32>;3],expected:Signed)
        ->Result<Signed,&'static str>{
        if self.record{
            if self.requests.len()>=MAX_REQUESTS||span.1==0{return Err("discovery request extent");}
            self.visits=self.visits.checked_add(span.1).filter(|&n|n<=MAX_VISITS).ok_or("discovery visit budget")?;
            self.requests.push([span.0 as u32,span.1 as u32,f.bank as u32,f.digit as u32,
                l[0].unwrap_or(MISSING),l[1].unwrap_or(MISSING),l[2].unwrap_or(MISSING)]);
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
    #[cfg(test)]
    pub(super) fn reference_table(&self)->Vec<u8>{
        let mut out=Vec::new();
        for q in &self.requests{
            let mut s=Signed::default();
            for r in &self.rows[q[0] as usize..(q[0]+q[1]) as usize]{
                let a=r[q[2] as usize];
                if a==MISSING{continue;}
                let y=q[4+(a/3u32.pow(q[3])%3) as usize];
                if y!=MISSING{s.add_weight(r[3],y,r[4],r[5] as u64);}
            }
            for x in [s.gain,s.loss,s.disagreements]{out.extend((x as u32).to_le_bytes());}
        }
        out
    }
    pub(super) fn finish(&self)->Result<(),&'static str>{
        if let Some(a)=self.actual{if self.cursor!=a.len(){return Err("extra device discovery scores");}}
        Ok(())
    }
    pub(super) fn json(&self,vocab:u32)->Result<String,&'static str>{
        if !self.record||self.requests.is_empty(){return Err("empty device discovery plan");}
        let mut d=1;while 3u32.pow(d)<vocab{d+=1;}
        Ok(format!("{{\"schema\":\"x369.history-discovery.v1\",\"vocab\":{vocab},\"digits\":{d},\"rows\":{:?},\"requests\":{:?}}}",self.rows,self.requests))
    }
}
