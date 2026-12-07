//! JMD/DASHI. Exact outward integer envelopes of a declared nonnegative
//! linear observation model. Not a physical magnitude-mixture guarantee.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bounds { pub lower: Vec<u64>, pub upper: Vec<u64> }
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome { Enclosed(Bounds), Inconsistent }
fn ceil_div(a:u128,b:u128)->u128 {a/b+u128::from(a%b!=0)}
fn sum_products(a:&[u64], b:&[u64])->Result<u128,&'static str>{
    a.iter().zip(b).try_fold(0u128, |s,(&c,&x)|
        s.checked_add(c as u128*x as u128).ok_or("row sum overflow"))
}
/// Unknowns are arbitrary nonnegative REAL amplitudes in declared grid units;
/// coefficient and band entries are exact integers in matching units.
/// Returned bounds are outward integers, not a claim of integer source values.
/// Inconsistent is a sound refusal; Enclosed does not prove feasibility.
/// Every column must have a nonzero measured coefficient. No silent saturation.
pub fn enclose(rows:&[Vec<u64>], bands:&[(u64,u64)], sweeps:usize)
    ->Result<Outcome,&'static str>{
    let n=rows.first().ok_or("empty rows")?.len();
    if n==0 || n>128 || rows.len()!=bands.len() || rows.len()>65537
        || rows.len().checked_mul(n).map_or(true,|v|v>8_388_736)
        || !(1..=64).contains(&sweeps)
        || rows.iter().any(|a|a.len()!=n) || bands.iter().any(|&(l,u)|l>u){
        return Err("invalid envelope shape");
    }
    let mut lower=vec![0u64;n]; let mut upper=vec![u64::MAX;n];
    let mut observed=vec![false;n];
    for (row,&(_,u)) in rows.iter().zip(bands){
        for (j,&c) in row.iter().enumerate(){if c>0{
            observed[j]=true;
            upper[j]=upper[j].min(ceil_div(u as u128,c as u128) as u64);
        }}
    }
    if observed.iter().any(|v| !v){return Err("unobserved column");}
    for _ in 0..sweeps{
        let mut changed=false;
        for (row,&(l,u)) in rows.iter().zip(bands){
            let (l,u)=(l as u128,u as u128);
            let mut sl=sum_products(row,&lower)?;
            let mut su=sum_products(row,&upper)?;
            if sl>u || su<l {return Ok(Outcome::Inconsistent);}
            for (j,&c0) in row.iter().enumerate(){
                if c0==0 {continue;}
                let c=c0 as u128;
                let other_l=sl-c*lower[j] as u128;
                let other_u=su-c*upper[j] as u128;
                if other_l>u {return Ok(Outcome::Inconsistent);}
                let nl=lower[j].max((l.saturating_sub(other_u)/c) as u64);
                let nu=upper[j].min(ceil_div(u-other_l,c) as u64);
                if nl>nu{return Ok(Outcome::Inconsistent);}
                changed |= nl!=lower[j] || nu!=upper[j];
                lower[j]=nl;upper[j]=nu;
                sl=other_l.checked_add(c*nl as u128).ok_or("row sum overflow")?;
                su=other_u.checked_add(c*nu as u128).ok_or("row sum overflow")?;
                if sl>u || su<l {return Ok(Outcome::Inconsistent);}
            }
        }
        if !changed{break;}
    }
    Ok(Outcome::Enclosed(Bounds{lower,upper}))
}
/// Exact physical-positive support on the admitted model only:
/// any lower >0 guarantees an active source; upper==0 excludes it.
/// Tiny positive amplitudes can remain unresolved after grid rounding.
pub fn pitch_support(notes:&[u8], b:&Bounds)->Result<(u16,u16),&'static str>{
    if notes.len()!=b.lower.len() || notes.len()!=b.upper.len()
        || notes.iter().any(|&p|p>127) || b.lower.iter().zip(&b.upper).any(|(l,u)|l>u){
        return Err("invalid support axis");
    }
    let (mut required,mut possible)=(0u16,0u16);
    for (j,&p) in notes.iter().enumerate(){
        let bit=1u16<<(p%12);
        if b.lower[j]>0{required|=bit;}
        if b.upper[j]>0{possible|=bit;}
    }
    Ok((required,possible))
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test] fn acquisition(){
        let first=enclose(&[vec![1,1]],&[(6,6)],8).unwrap();
        assert_eq!(first,Outcome::Enclosed(Bounds{lower:vec![0,0],upper:vec![6,6]}));
        let second=enclose(&[vec![1,1],vec![1,0]],&[(6,6),(4,4)],8).unwrap();
        assert_eq!(second,Outcome::Enclosed(Bounds{lower:vec![4,2],upper:vec![4,2]}));
        assert_eq!(enclose(&[vec![1],vec![1]],&[(1,1),(2,2)],8).unwrap(),Outcome::Inconsistent);
        assert_eq!(enclose(&[vec![2]],&[(1,1)],8).unwrap(),Outcome::Enclosed(Bounds{lower:vec![0],upper:vec![1]}));
        assert!(enclose(&[vec![0]],&[(0,0)],8).is_err());
    }
    #[test] fn support(){
        let b=Bounds{lower:vec![1,0,0],upper:vec![2,0,3]};
        let (r,p)=pitch_support(&[48,52,55],&b).unwrap();
        assert_eq!((r,p),(1,129));
        assert_eq!(crate::audio::feasible_masks(r,p).unwrap(),vec![1,129]);
    }
}

/// Physical additive-magnitude band from a calibrated coherent magnitude
/// interval and independent per-source magnitude caps, all in the same units.
/// For any complex sources z_j, |sum z_j| <= sum |z_j| and the deficit
/// is <= 2 sum_{j != pivot}|z_j| for EVERY pivot. Choosing the largest cap
/// minimizes that upper bound. Caps cannot be inferred from the mixture.
pub fn coherent_magnitude_band(measured:(u64,u64),caps:&[u64])->Result<(u64,u64),&'static str>{
    if measured.0>measured.1||caps.is_empty()||caps.len()>128{return Err("invalid calibrated band");}
    let total:u128=caps.iter().map(|&v|v as u128).sum();
    let largest=*caps.iter().max().ok_or("empty caps")? as u128;
    let upper=total.min(measured.1 as u128+2*(total-largest));
    if upper < measured.0 as u128{return Err("inconsistent calibrated source caps");}
    Ok((measured.0,u64::try_from(upper).map_err(|_|"magnitude band overflow")?))
}
#[cfg(test)]
mod coherent_tests{
    use super::*;
    #[test]fn cancellation_and_isolation(){
        assert_eq!(coherent_magnitude_band((0,0),&[3,3]).unwrap(),(0,6));
        assert_eq!(coherent_magnitude_band((4,5),&[10]).unwrap(),(4,5));
        assert_eq!(coherent_magnitude_band((4,5),&[10,1]).unwrap(),(4,7));
        assert!(coherent_magnitude_band((5,6),&[1,1]).is_err());
    }
}
