//! Exact real-input antipodal chart for the full Heisenberg spectrum.
//! Original Paper 10 and R2P2 antipodal orbit owners: retain fixed DC,
//! one member of each scalar conjugate pair, and the whole plus block.
//! This is a storage/readback codec, NOT yet a packed GPU transform.
use crate::reference::Coeff;
type R<T> = Result<T,&'static str>;
fn dim(rank:u32)->R<usize>{
    if !(1..=crate::heisenberg::MAX_PAIRS).contains(&rank){return Err("real Heisenberg rank")}
    Ok(3usize.pow(rank))
}
fn neg(mut x:usize,d:usize)->usize{
    let(mut p,mut y)=(1,0);
    while p<d{y+=(3-x%3)%3*p;x/=3;p*=3;}y
}
fn antipode(i:usize,d:usize)->usize{neg(i/d,d)*d+neg(i%d,d)}
fn conj([a,b]:Coeff)->R<Coeff>{
    Ok([a.checked_sub(b).ok_or("conjugate overflow")?,
        b.checked_neg().ok_or("conjugate overflow")?])
}
/// Packed layout: fixed DC and ascending scalar representatives, then B_+.
/// A rational (integer) DC has zero omega coefficient; this is checked.
pub fn pack(rank:u32,full:&[Coeff])->R<Vec<Coeff>>{
    let d=dim(rank)?;let l=d*d;
    if full.len()!=3*l||full[0][1]!=0{return Err("real spectral shape or DC")}
    let mut out=Vec::with_capacity(l+(l+1)/2);
    for i in 0..l{
        let j=antipode(i,d);
        if i<=j{
            if conj(full[i])?!=full[j]{return Err("scalar antipodal mismatch")}
            out.push(full[i]);
        }
    }
    for i in 0..l{
        if conj(full[l+i])?!=full[2*l+i]{return Err("central conjugate mismatch")}
        out.push(full[l+i]);
    }
    Ok(out)
}
pub fn unpack(rank:u32,packed:&[Coeff])->R<Vec<Coeff>>{
    let d=dim(rank)?;let l=d*d;
    if packed.len()!=l+(l+1)/2||packed[0][1]!=0{return Err("packed real spectral shape or DC")}
    let mut out=vec![[0;2];3*l];let mut k=0;
    for i in 0..l{
        let j=antipode(i,d);
        if i<=j{out[i]=packed[k];out[j]=conj(packed[k])?;k+=1;}
    }
    for i in 0..l{out[l+i]=packed[k+i];out[2*l+i]=conj(packed[k+i])?;}
    Ok(out)
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn real_orbits(){
        for rank in 1..=6{
            let d=dim(rank).unwrap();let l=d*d;
            let mut p=(0..l+(l+1)/2).map(|i|[i as i128%11-5,i as i128%7-3]).collect::<Vec<_>>();
            p[0][1]=0;
            let full=unpack(rank,&p).unwrap();assert_eq!(pack(rank,&full).unwrap(),p);
            assert_eq!((0..l).filter(|&i|antipode(i,d)==i).count(),1);
            assert!((0..l).all(|i|antipode(antipode(i,d),d)==i));
            let mut bad=full.clone();bad[2*l][0]+=1;assert!(pack(rank,&bad).is_err());
            let mut bad=p.clone();bad[0][1]=1;assert!(unpack(rank,&bad).is_err());
        }
    }
}
