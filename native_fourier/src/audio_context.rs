//! Finite bidirectional temporal chord inference. Exact integer cost
//! intervals, not a claim of calibrated musical-function probabilities.
use crate::audio_chord_rank::{Candidate,rank};
#[derive(Clone,Debug,PartialEq,Eq)]
pub struct State{pub root:Option<u8>,pub mask:u16,pub lower:u32,pub upper:u32}
#[derive(Clone,Copy,Debug)]
pub struct Weights{pub fifth:u32,pub support:u32,pub silence:u32}
#[derive(Debug)]
pub struct Context{pub best_upper:u64,pub through_lower:Vec<Vec<u64>>,pub survivors:Vec<Vec<usize>>}
fn transition(a:&State,b:&State,w:Weights)->u64{
    match (a.root,b.root){
        (Some(x),Some(y))=>{
            let d=(7*x as u32+12-((7*y as u32)%12))%12;
            u64::from(d.min(12-d))*u64::from(w.fifth)+
            u64::from((a.mask^b.mask).count_ones())*u64::from(w.support)
        }
        (None,None)=>0,
        _=>u64::from(w.silence),
    }
}
/// Every state on every optimal path for any admitted realization of the
/// emission costs survives. An individual survivor is not proof it is
/// jointly realizable. Forward/backward messages use the same transition.
pub fn resolve(frames:&[Vec<State>],w:Weights)->Result<Context,&'static str>{
    if frames.is_empty()||frames.len()>512||frames.iter().any(|f|f.is_empty()||f.len()>205||
        f.iter().any(|s|s.lower>s.upper||s.mask>=4096||
            match s.root{Some(r)=>r>=12||s.mask==0,None=>s.mask!=0})){
        return Err("invalid context frame");
    }
    let work=frames.windows(2).map(|f|f[0].len()*f[1].len()).sum::<usize>();
    if work>22_000_000{return Err("context transition budget");}
    let n=frames.len();
    let mut lo=vec![frames[0].iter().map(|s|u64::from(s.lower)).collect::<Vec<_>>()];
    let mut hi=frames[0].iter().map(|s|u64::from(s.upper)).collect::<Vec<_>>();
    for i in 1..n{
        let mut l=Vec::with_capacity(frames[i].len());let mut u=Vec::with_capacity(frames[i].len());
        for b in &frames[i]{
            let mut ml=u64::MAX;let mut mu=u64::MAX;
            for (j,a) in frames[i-1].iter().enumerate(){
                let t=transition(a,b,w);ml=ml.min(lo[i-1][j]+t);mu=mu.min(hi[j]+t);
            }
            l.push(ml+u64::from(b.lower));u.push(mu+u64::from(b.upper));
        }
        lo.push(l);hi=u;
    }
    let best_upper=*hi.iter().min().ok_or("empty terminal")?;
    let mut back=frames[n-1].iter().map(|s|u64::from(s.lower)).collect::<Vec<_>>();
    let mut through=vec![Vec::new();n];let mut survivors=vec![Vec::new();n];
    for i in (0..n).rev(){
        through[i]=frames[i].iter().enumerate().map(|(j,s)|lo[i][j]+back[j]-u64::from(s.lower)).collect();
        survivors[i]=through[i].iter().enumerate().filter(|(_,v)|**v<=best_upper).map(|(j,_)|j).collect();
        if i>0{
            back=frames[i-1].iter().map(|a|u64::from(a.lower)+frames[i].iter().enumerate()
                .map(|(j,b)|transition(a,b,w)+back[j]).min().unwrap()).collect();
        }
    }
    Ok(Context{best_upper,through_lower:through,survivors})
}
/// Transparent heuristic adapter from the original ranker. Include the
/// entire named vocabulary when delta=12. Emission grid bands enclose
/// the represented heuristic score, NOT an unknown physical truth.
/// Silence uses the original threshold. Labels remain separate even
/// when root and support coincide.
pub fn rank_sequence(chroma:&[[f64;12]],fraction:f64,min_peak:f64,delta:f64,w:Weights)
    ->Result<(Vec<Vec<Candidate>>,Context),&'static str>{
    if chroma.is_empty()||chroma.len()>512{return Err("context length");}
    let mut labels=Vec::new();let mut frames=Vec::new();
    for c in chroma{
        let names=rank(c,fraction,min_peak,delta,None)?;
        let states=if names.is_empty(){vec![State{root:None,mask:0,lower:0,upper:0}]}
        else{names.iter().map(|c|{let x=c.cost*1000.;
            State{root:Some(c.root),mask:c.mask,lower:x.floor() as u32,upper:x.ceil() as u32}}).collect()};
        labels.push(names);frames.push(states);
    }
    Ok((labels,resolve(&frames,w)?))
}
#[cfg(test)]
mod tests{
 use super::*;
 fn s(root:u8,mask:u16)->State{State{root:Some(root),mask,lower:0,upper:0}}
 #[test]fn aliases_and_fifths(){
    let mask=(1<<0)|(1<<3)|(1<<7)|(1<<9);
    let f=vec![vec![s(4,1<<4)],vec![s(0,mask),s(9,mask)],vec![s(2,1<<2)]];
    let w=Weights{fifth:1,support:0,silence:0};
    assert_eq!(resolve(&f,w).unwrap().survivors[1],vec![1]);
    let f=vec![vec![s(0,mask),s(9,mask)]];
    assert_eq!(resolve(&f,w).unwrap().survivors[0],vec![0,1]);
 }
}
