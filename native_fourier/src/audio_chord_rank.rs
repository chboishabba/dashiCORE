//! Transparent approximate ranking of chord names, not a calibrated probability.
//! Same pitch support always receives the same cost, including different roots.
pub const SHAPES:[(&str,&[u8]);17]=[
 ("maj",&[0,4,7]),("min",&[0,3,7]),("dim",&[0,3,6]),("aug",&[0,4,8]),
 ("sus2",&[0,2,7]),("sus4",&[0,5,7]),("7",&[0,4,7,10]),("maj7",&[0,4,7,11]),
 ("m7",&[0,3,7,10]),("mMaj7",&[0,3,7,11]),("m7b5",&[0,3,6,10]),
 ("dim7",&[0,3,6,9]),("6",&[0,4,7,9]),("m6",&[0,3,7,9]),
 ("9",&[0,2,4,7,10]),("maj9",&[0,2,4,7,11]),("m9",&[0,2,3,7,10])
];
#[derive(Clone,Debug,PartialEq)]
pub struct Candidate {pub root:u8,pub quality:&'static str,pub mask:u16,pub cost:f64}
pub fn rank(chroma:&[f64;12], fraction:f64,min_peak:f64,delta:f64,
            support:Option<(u16,u16)>)->Result<Vec<Candidate>,&'static str>{
    if !fraction.is_finite()||fraction<=0.||fraction>1.||!min_peak.is_finite()||min_peak<0.
        ||!delta.is_finite()||delta<0.||chroma.iter().any(|v|!v.is_finite()||*v<0.){
        return Err("invalid chord rank input");
    }
    if let Some((r,p))=support{if p>=4096||r & !p!=0{return Err("invalid support");}}
    let peak=chroma.iter().copied().fold(0.,f64::max);
    if peak<=min_peak{return Ok(vec![]);}
    let mut occupancy=[0.;12];for i in 0..12{occupancy[i]=(chroma[i]/peak/fraction).min(1.);}
    let mut out=Vec::new();
    for root in 0..12u8{for &(quality,shape) in &SHAPES{
        let mask=shape.iter().fold(0u16,|m,&p|m|(1u16<<((p+root)%12)));
        if let Some((r,p))=support{if mask&r!=r||mask&!p!=0{continue;}}
        let cost=(0..12).map(|i|((if mask&(1<<i)!=0{1.}else{0.})-occupancy[i]).abs()).sum();
        out.push(Candidate{root,quality,mask,cost});
    }}
    out.sort_by(|a,b|a.cost.total_cmp(&b.cost).then(a.root.cmp(&b.root)).then(a.quality.cmp(b.quality)));
    if let Some(best)=out.first().map(|x|x.cost){out.retain(|x|x.cost-best<=delta+1e-9);}
    Ok(out)
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test] fn all_exact_templates_and_aliases(){
        for r in 0..12u8{for &(_,shape) in &SHAPES{
            let mut c=[0.;12];let mut m=0u16;
            for &p in shape{let q=(r+p)%12;c[q as usize]=1.;m|=1<<q;}
            let got=rank(&c,0.3,0.,0.,None).unwrap();
            assert!(!got.is_empty()&&got.iter().all(|x|x.mask==m));
        }}
        let c=[1.,0.,0.,1.,0.,0.,0.,1.,0.,1.,0.,0.];
        let got=rank(&c,0.3,0.,0.,None).unwrap();
        assert!(got.iter().any(|x|x.root==0&&x.quality=="m6"));
        assert!(got.iter().any(|x|x.root==9&&x.quality=="m7b5"));
        assert!(rank(&[0.;12],0.3,0.,0.,None).unwrap().is_empty());
    }
}

#[derive(Clone,Debug)]
pub struct BoundedCandidate {pub root:u8,pub quality:&'static str,pub mask:u16,pub lower:f64,pub upper:f64}
#[derive(Debug)]
pub struct ChordBounds {pub silence_possible:bool,pub candidates:Vec<BoundedCandidate>}
/// Sound outer rank of the original heuristic on an admitted chroma box,
/// in exact arithmetic. This is NOT a physical chord posterior.
/// All same-mask aliases remain tied. Silence threshold is independent.
pub fn rank_bounded(lo:&[f64;12],hi:&[f64;12],fraction:f64,min_peak:f64)
    ->Result<ChordBounds,&'static str>{
    if !fraction.is_finite()||fraction<=0.||fraction>1.||!min_peak.is_finite()||min_peak<0.
        || lo.iter().zip(hi).any(|(&l,&u)|!l.is_finite()||!u.is_finite()||l<0.||l>u){
        return Err("invalid chroma box");
    }
    let pl=lo.iter().copied().fold(0.,f64::max);
    let pu=hi.iter().copied().fold(0.,f64::max);
    if pu<=min_peak{return Ok(ChordBounds{silence_possible:true,candidates:vec![]});}
    let mut a=[0.;12];let mut b=[0.;12];
    for i in 0..12{
        let other_hi=(0..12).filter(|&j|j!=i).map(|j|hi[j]).fold(0.,f64::max);
        let other_lo=(0..12).filter(|&j|j!=i).map(|j|lo[j]).fold(0.,f64::max);
        let dl=lo[i].max(other_hi);let du=hi[i].max(other_lo);
        a[i]=if dl==0.{0.}else{(lo[i]/dl/fraction).min(1.)};
        b[i]=if du==0.{0.}else{(hi[i]/du/fraction).min(1.)};
    }
    let mut out=Vec::new();
    for root in 0..12u8{for &(quality,shape) in &SHAPES{
        let mask=shape.iter().fold(0u16,|m,&p|m|(1u16<<((p+root)%12)));
        let mut lower=0.;let mut upper=0.;
        for i in 0..12{
            if mask&(1u16<<i)!=0{lower+=1.-b[i];upper+=1.-a[i];}
            else{lower+=a[i];upper+=b[i];}
        }
        out.push(BoundedCandidate{root,quality,mask,lower,upper});
    }}
    // Shared terms cancel in score differences. A mask is optimal
    // somewhere in the occupancy BOX iff it is optimal at its own
    // favourable corner (upper on members, lower on nonmembers).
    // This box is still an outer approximation to realizable chroma.
    let mut masks:Vec<u16>=out.iter().map(|c|c.mask).collect();
    masks.sort_unstable();masks.dedup();
    let survivors:Vec<u16>=masks.iter().copied().filter(|&m|{
        masks.iter().all(|&n|{
            let mut diff=0.;
            let mut changed=m^n;
            while changed!=0{
                let i=changed.trailing_zeros() as usize;changed&=changed-1;
                diff+=if m&(1u16<<i)!=0{1.-2.*b[i]}else{2.*a[i]-1.};
            }
            diff<=1e-9
        })
    }).collect();
    out.retain(|c|survivors.binary_search(&c.mask).is_ok());
    Ok(ChordBounds{silence_possible:pl<=min_peak,candidates:out})
}
#[cfg(test)]
mod bounded_tests{
    use super::*;
    #[test]fn exact_aliases_and_silence(){
        let c=[1.,0.,0.,1.,0.,0.,0.,1.,0.,1.,0.,0.];
        let b=rank_bounded(&c,&c,0.3,0.).unwrap();
        let p=rank(&c,0.3,0.,0.,None).unwrap();
        assert!(!b.silence_possible);
        assert_eq!(b.candidates.iter().map(|c|c.mask).collect::<std::collections::BTreeSet<_>>(),
                   p.iter().map(|c|c.mask).collect());
        assert!(b.candidates.iter().any(|c|c.root==0&&c.quality=="m6"));
        assert!(b.candidates.iter().any(|c|c.root==9&&c.quality=="m7b5"));
        assert!(rank_bounded(&[0.;12],&[0.;12],0.3,0.).unwrap().candidates.is_empty());
        assert!(rank_bounded(&[0.;12],&[1.;12],0.3,0.).unwrap().silence_possible);
    }
}
