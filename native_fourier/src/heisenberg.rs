//! Original 369 Heisenberg central Fourier plan. Positive forward convention.
//! A distinct tensor geometry, not the cyclic FFT at the same length.
pub const MAX_PAIRS:u32=6;
pub fn plan(pairs:u32,inverse:bool)->Result<Vec<[u32;4]>, &'static str>{
    if !(1..=MAX_PAIRS).contains(&pairs){return Err("Heisenberg pairs outside 1..6");}
    let d=3u32.pow(pairs);let n=3*d*d;let inv=u32::from(inverse);
    // mode 0: all central/b digits; mode 1: a digits only in central zero;
    // mode 2: spectral block pack; mode 3: exact inverse pack.
    let mut stages=vec![[n,1,0,inv]];
    for j in 0..pairs{stages.push([n,3*3u32.pow(j),0,inv]);}
    for j in 0..pairs{stages.push([n,3*d*3u32.pow(j),1,inv]);}
    stages.push([n,d,2,inv]);
    if inverse{stages.reverse();stages[0][2]=3;}
    Ok(stages)
}
/// Fuse consecutive digit axes, keeping the centre-zero bypass separate.
pub fn fused_plan(pairs:u32,inverse:bool)->Result<Vec<[u32;4]>, &'static str>{
    let p=plan(pairs,false)?;
    let mut out=Vec::new();let mut i=0;
    while i+1<p.len(){
        let [n,stride,mode,_]=p[i];
        let mut count=1usize;
        while count<4 && i+count+1<p.len() && p[i+count][2]==mode {
            count+=1;
        }
        out.push([n,stride,mode+4,2*(count as u32)+u32::from(inverse)]);
        i+=count;
    }
    out.push([p[0][0],3u32.pow(pairs),if inverse{3}else{2},u32::from(inverse)]);
    if inverse{out.reverse();}
    Ok(out)
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn fused_reverse(){
        for p in 1..=6{
            let f=fused_plan(p,false).unwrap();let i=fused_plan(p,true).unwrap();
            assert_eq!(f.len(),i.len());
            for (a,b) in f[..f.len()-1].iter().zip(i[1..].iter().rev()){
                assert_eq!(&a[..3],&b[..3]);assert_eq!(a[3]+1,b[3]);
            }
        }
        assert_eq!(fused_plan(6,false).unwrap().len(),5);
    }
    #[test]fn bounds_and_reverse(){
        assert!(plan(0,false).is_err());assert!(plan(7,true).is_err());
        for p in 1..=6{
            let f=plan(p,false).unwrap();let i=plan(p,true).unwrap();
            assert_eq!(f.len(),2*p as usize+2);assert_eq!(f[0][0],3u32.pow(2*p+1));
            assert_eq!(i[0][2],3);
            for (a,b) in f[..f.len()-1].iter().zip(i[1..].iter().rev()){
                assert_eq!(&a[..3],&b[..3]);assert_eq!(b[3],1);
            }
        }
    }
}
