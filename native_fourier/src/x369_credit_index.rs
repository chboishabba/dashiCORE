//! Exact sparse reverse index for the canonical streamed X369 credit.
//! SLR donor pattern: SharedIncidence / checked reverse postings and
//! IncrementalBinaryMoments (chboishabba/slr). This index contains no new
//! learning policy. It retains additive marginals plus byte-addressed fibre
//! postings so a successor reopens only touched historical fibres.
//! Original Leech-LILA attribution remains with the enclosing X369 owner.
use super::*;
use std::io::{Read,Write,Seek,SeekFrom};
use std::path::Path;

const MAGIC:&[u8]=b"X369CINDEX1";
const MAX_INDEX_BYTES:u64=256<<20;

#[derive(Clone,Debug,PartialEq,Eq)]
pub(super) struct CreditIndex{
    pub vocab:u32,pub distinct:usize,pub mass:usize,
    pub stats:[HistoryMarginal;3],
    pub fibres:BTreeMap<Key,(usize,usize)>, // distinct-row start,count
}
pub(super) struct IndexBuilder{
    vocab:u32,stats:[HistoryMarginal;3],fibres:BTreeMap<Key,(usize,usize)>,
    distinct:usize,mass:usize,last:Option<EventObs>,
}
impl IndexBuilder{
    pub fn new(vocab:u32)->Self{Self{vocab,stats:std::array::from_fn(|_|HistoryMarginal::default()),
        fibres:BTreeMap::new(),distinct:0,mass:0,last:None}}
    pub fn push(&mut self,r:EventObs,count:u32)->Result<(),&'static str>{
        if count==0||count>2_000_000||self.last.is_some_and(|x|x>=r){return Err("credit index row order");}
        let key=r.state.h.key();
        match self.fibres.get_mut(&key){
            Some((start,n))=>{
                if *start+*n!=self.distinct{return Err("credit index noncontiguous fibre");}
                *n+=1;
            }
            None=>{self.fibres.insert(key,(self.distinct,1));}
        }
        let row=EventObs{n:count as u64,..r};
        marginal_add(&mut self.stats,row);
        self.distinct+=1;self.mass=self.mass.checked_add(count as usize).ok_or("credit index mass")?;
        self.last=Some(r);Ok(())
    }
    pub fn finish(self,distinct:usize,mass:usize)->Result<CreditIndex,&'static str>{
        if self.distinct!=distinct||self.mass!=mass||self.stats[0].mass!=mass||
            self.fibres.values().map(|x|x.1).sum::<usize>()!=distinct{return Err("credit index coverage");}
        Ok(CreditIndex{vocab:self.vocab,distinct,mass,stats:self.stats,fibres:self.fibres})
    }
}

fn u32w(w:&mut impl Write,x:u32)->Result<(),&'static str>{w.write_all(&x.to_le_bytes()).map_err(|_|"credit index write")}
fn u64w(w:&mut impl Write,x:u64)->Result<(),&'static str>{w.write_all(&x.to_le_bytes()).map_err(|_|"credit index write")}
fn u32r(r:&mut impl Read)->Result<u32,&'static str>{let mut b=[0;4];r.read_exact(&mut b).map_err(|_|"credit index word")?;Ok(u32::from_le_bytes(b))}
fn u64r(r:&mut impl Read)->Result<u64,&'static str>{let mut b=[0;8];r.read_exact(&mut b).map_err(|_|"credit index word")?;Ok(u64::from_le_bytes(b))}
fn usize32(x:u32)->usize{x as usize}

fn write_counts(w:&mut impl Write,c:&Counts)->Result<(),&'static str>{
    u32w(w,u32::try_from(c.len()).map_err(|_|"credit index count extent")?)?;
    for (&k,&n) in c{u32w(w,k)?;u64w(w,n)?;}Ok(())
}
fn read_counts(r:&mut impl Read,vocab:u32)->Result<Counts,&'static str>{
    let n=usize32(u32r(r)?);if n>vocab as usize{return Err("credit index target count");}
    let mut out=Counts::new();let mut old=None;
    for _ in 0..n{
        let y=u32r(r)?;let v=u64r(r)?;
        if y>=vocab||v==0||v>STREAM_MASS as u64||old.is_some_and(|x|x>=y){return Err("credit index target row");}
        old=Some(y);out.insert(y,v);
    }Ok(out)
}
fn write_marginal(w:&mut impl Write,m:&HistoryMarginal)->Result<(),&'static str>{
    u64w(w,m.mass as u64)?;write_counts(w,&m.global)?;
    u32w(w,u32::try_from(m.one.len()).map_err(|_|"credit index one extent")?)?;
    for (&k,c) in &m.one{u32w(w,k)?;write_counts(w,c)?;}
    u32w(w,u32::try_from(m.groups.len()).map_err(|_|"credit index group extent")?)?;
    for &g in &m.groups{u32w(w,g)?;}Ok(())
}
fn read_marginal(r:&mut impl Read,vocab:u32)->Result<HistoryMarginal,&'static str>{
    let mass=usize::try_from(u64r(r)?).map_err(|_|"credit index marginal mass")?;
    if mass>STREAM_MASS{return Err("credit index marginal mass");}
    let global=read_counts(r,vocab)?;
    let n=usize32(u32r(r)?);if n>vocab as usize+1{return Err("credit index one extent");}
    let mut one=BTreeMap::new();let mut old=None;
    for _ in 0..n{
        let k=u32r(r)?;
        if k>=vocab||old.is_some_and(|x|x>=k){return Err("credit index one order");}
        old=Some(k);one.insert(k,read_counts(r,vocab)?);
    }
    let n=usize32(u32r(r)?);if n>STREAM_MASS{return Err("credit index groups extent");}
    let mut groups=BTreeSet::new();let mut prev=None;
    for _ in 0..n{
        let g=u32r(r)?;
        if prev.is_some_and(|x|x>=g){return Err("credit index group order");}
        prev=Some(g);groups.insert(g);
    }
    let out=HistoryMarginal{mass,global,one,groups};
    if out.global.values().sum::<u64>()!=mass as u64||
        out.one.values().flat_map(|c|c.values()).sum::<u64>()!=mass as u64{return Err("credit index marginal coverage");}
    Ok(out)
}
impl CreditIndex{
    pub fn write(&self,path:&Path,id:&str)->Result<(),&'static str>{
        if !snapshot_identity(id)||self.distinct==0||self.distinct>self.mass||self.mass>STREAM_MASS||
            self.stats[0].mass!=self.mass{return Err("credit index identity");}
        let f=std::fs::OpenOptions::new().write(true).create_new(true).open(path).map_err(|_|"credit index create")?;
        let mut w=BufWriter::new(f);
        let header=format!("X369CINDEX1 {id} {} {} {} {}\n",self.vocab,self.distinct,self.mass,self.fibres.len());
        w.write_all(header.as_bytes()).map_err(|_|"credit index header write")?;
        for m in &self.stats{write_marginal(&mut w,m)?;}
        let mut cursor=0usize;
        for (&(p,x),&(start,count)) in &self.fibres{
            if start!=cursor||count==0{return Err("credit index fibre coverage");}
            for v in [p,x]{u32w(&mut w,v)?;}u64w(&mut w,start as u64)?;u32w(&mut w,count as u32)?;
            cursor+=count;
        }
        if cursor!=self.distinct{return Err("credit index fibre tail");}
        w.flush().map_err(|_|"credit index flush")?;w.get_ref().sync_all().map_err(|_|"credit index sync")
    }
    pub fn open(path:&Path,id:&str)->Result<Self,&'static str>{
        let f=std::fs::File::open(path).map_err(|_|"credit index open")?;
        if f.metadata().map_err(|_|"credit index metadata")?.len()>MAX_INDEX_BYTES{return Err("credit index bytes");}
        let mut r=BufReader::new(f);let mut header=Vec::new();
        loop{let mut b=[0;1];r.read_exact(&mut b).map_err(|_|"credit index header")?;
            if b[0]==b'\n'{break;} if header.len()>192{return Err("credit index header extent");} header.push(b[0]);}
        let raw=std::str::from_utf8(&header).map_err(|_|"credit index encoding")?;
        let mut it=raw.split_whitespace();
        if it.next()!=Some("X369CINDEX1")||it.next()!=Some(id){return Err("credit index version/identity");}
        let vocab:u32=it.next().ok_or("credit index vocab")?.parse().map_err(|_|"credit index vocab")?;
        let distinct:usize=it.next().ok_or("credit index distinct")?.parse().map_err(|_|"credit index distinct")?;
        let mass:usize=it.next().ok_or("credit index mass")?.parse().map_err(|_|"credit index mass")?;
        let nf:usize=it.next().ok_or("credit index fibres")?.parse().map_err(|_|"credit index fibres")?;
        if it.next().is_some()||!(2..=65536).contains(&vocab)||distinct==0||distinct>mass||mass>STREAM_MASS||nf==0||nf>distinct{
            return Err("credit index header values");
        }
        let stats=[read_marginal(&mut r,vocab)?,read_marginal(&mut r,vocab)?,read_marginal(&mut r,vocab)?];
        let mut fibres=BTreeMap::new();let mut last=None;let mut cursor=0usize;
        for _ in 0..nf{
            let key=(u32r(&mut r)?,u32r(&mut r)?);let start=usize::try_from(u64r(&mut r)?).map_err(|_|"credit index fibre start")?;
            let count=usize32(u32r(&mut r)?);
            if (key.0!=MISSING&&key.0>=vocab)||key.1>=vocab||last.is_some_and(|x|x>=key)||start!=cursor||count==0||cursor+count>distinct{
                return Err("credit index fibre row");
            }
            last=Some(key);cursor+=count;fibres.insert(key,(start,count));
        }
        let mut extra=[0;1];
        if cursor!=distinct||stats[0].mass!=mass||r.read(&mut extra).map_err(|_|"credit index tail")?!=0{return Err("credit index coverage");}
        Ok(Self{vocab,distinct,mass,stats,fibres})
    }
}

fn parse_header(mut f:&std::fs::File,id:&str)->Result<(usize,u32,usize,usize),&'static str>{
    let mut r=BufReader::new(f.try_clone().map_err(|_|"credit index clone")?);let mut h=Vec::new();
    loop{let mut b=[0;1];r.read_exact(&mut b).map_err(|_|"credit indexed header")?;
        if b[0]==b'\n'{break;}if h.len()>160{return Err("credit indexed header extent");}h.push(b[0]);}
    let n=h.len()+1;let raw=std::str::from_utf8(&h).map_err(|_|"credit indexed header encoding")?;
    let mut it=raw.split_whitespace();
    if it.next()!=Some("X369ECREDIT1")||it.next()!=Some(id){return Err("credit indexed identity");}
    let vocab:u32=it.next().ok_or("credit indexed vocab")?.parse().map_err(|_|"credit indexed vocab")?;
    let distinct:usize=it.next().ok_or("credit indexed distinct")?.parse().map_err(|_|"credit indexed distinct")?;
    let mass:usize=it.next().ok_or("credit indexed mass")?.parse().map_err(|_|"credit indexed mass")?;
    if it.next().is_some(){return Err("credit indexed header");}Ok((n,vocab,distinct,mass))
}
fn parse_row(raw:&[u8;CREDIT_STRIDE],vocab:u32)->Result<(EventObs,u32),&'static str>{
    let mut x=raw.chunks_exact(4).map(|b|u32::from_le_bytes(b.try_into().unwrap()));
    let mut state=EventState::empty();for k in &mut state.h.0{*k=x.next().unwrap();}
    for k in &mut state.bank{*k=x.next().unwrap();}
    let y=x.next().unwrap();let g=x.next().unwrap();let count=x.next().unwrap();
    let depth=state.h.0.iter().take_while(|&&v|v!=MISSING).count();
    if depth==0||state.h.0[..depth].iter().any(|&v|v>=vocab)||state.h.0[depth..].iter().any(|&v|v!=MISSING)||
        state.bank.iter().enumerate().any(|(i,&v)|v!=MISSING&&(v>=vocab||v%3!=i as u32))||
        (depth<H&&state.bank.iter().any(|&v|v!=MISSING))||y>=vocab||count==0||count>2_000_000{return Err("credit indexed row");}
    Ok((EventObs{state,y,g,n:1},count))
}
pub(super) fn affected_rows(path:&Path,id:&str,index:&CreditIndex,keys:&BTreeSet<Key>)
    ->Result<Vec<EventObs>,&'static str>{
    let mut f=std::fs::File::open(path).map_err(|_|"credit indexed open")?;
    let (header,vocab,distinct,mass)=parse_header(&f,id)?;
    if vocab!=index.vocab||distinct!=index.distinct||mass!=index.mass{return Err("credit/index header mismatch");}
    let mut out=Vec::new();
    for key in keys{
        let Some(&(start,count))=index.fibres.get(key) else{continue;};
        let offset=header.checked_add(start.checked_mul(CREDIT_STRIDE).ok_or("credit indexed offset")?).ok_or("credit indexed offset")?;
        f.seek(SeekFrom::Start(offset as u64)).map_err(|_|"credit indexed seek")?;
        let mut previous=None;
        for _ in 0..count{
            let mut raw=[0;CREDIT_STRIDE];f.read_exact(&mut raw).map_err(|_|"credit indexed fibre bytes")?;
            let (r,n)=parse_row(&raw,vocab)?;
            if r.state.h.key()!=*key||previous.is_some_and(|p|p>=r){return Err("credit indexed fibre identity");}
            previous=Some(r);out.push(EventObs{n:n as u64,..r});
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests{
    use super::*;
    use std::io::Cursor;
    #[test]
    fn index_roundtrip_and_checked_fibre_address(){
        let mut b=IndexBuilder::new(27);let mut rows=Vec::new();
        for g in 0..12u32{for x in [2u32,3,4]{
            let mut h=History::empty();h.advance(8);h.advance(x);
            rows.push(EventObs{state:EventState{h,bank:[0,1,2]},y:(g+x)%7,g,n:1});
        }}
        rows.sort();for r in rows{b.push(r,1).unwrap();}
        let i=b.finish(36,36).unwrap();assert_eq!(i.stats[0].mass,36);
        let mut bytes=Vec::new(); // exercise marginal codec without filesystem
        for m in &i.stats{write_marginal(&mut bytes,m).unwrap();}
        let mut c=Cursor::new(bytes);
        for m in &i.stats{assert_eq!(&read_marginal(&mut c,27).unwrap(),m);}
    }
}
