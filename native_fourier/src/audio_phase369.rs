//! Exact 6/9 phase observation on the original 18-residue carrier.
//! Coefficients are signed integer coordinates (apply independently to real
//! and imaginary coordinates). No assertion of physical source control.
fn ix(r:usize,i:usize,j:usize)->usize{r+3*((3*i+4*j)%6)}
pub fn observe(x:&[i64;18])->([i128;6],[i128;9],[i64;6]){
    let mut a=[0i128;6];let mut b=[0i128;9];let mut z=[0i64;6];
    for h in 0..18{a[h%6]+=x[h] as i128;b[h%9]+=x[h] as i128;}
    for r in 0..3{for j in 1..3{z[2*r+j-1]=x[ix(r,1,j)];}}
    (a,b,z)
}
pub fn reconstruct(a:&[i128;6],b:&[i128;9],z:&[i64;6])->Result<[i64;18],&'static str>{
    // Bound incoming totals before arithmetic, including adversarial callers.
    let max=3i128*(i64::MAX as i128+1);
    if a.iter().chain(b).any(|v|*v < -max || *v>max){return Err("invalid phase totals");}
    let mut x=[0i128;18];
    for r in 0..3{
        x[ix(r,1,1)]=z[2*r] as i128;x[ix(r,1,2)]=z[2*r+1] as i128;
        x[ix(r,1,0)]=a[r+3]-x[ix(r,1,1)]-x[ix(r,1,2)];
        for j in 0..3{x[ix(r,0,j)]=b[r+3*j]-x[ix(r,1,j)];}
        if (0..3).map(|j|x[ix(r,0,j)]).sum::<i128>()!=a[r]{return Err("incompatible phase totals");}
    }
    let mut out=[0i64;18];for (o,v) in out.iter_mut().zip(x){*o=i64::try_from(v).map_err(|_|"coefficient overflow")?;}
    Ok(out)
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test] fn exact_basis(){
        for h in 0..18{
            let mut x=[0;18];x[h]=1;let (a,b,z)=observe(&x);
            assert_eq!(reconstruct(&a,&b,&z).unwrap(),x);
        }
        let x=[i64::MIN;18];let(a,b,z)=observe(&x);assert_eq!(reconstruct(&a,&b,&z).unwrap(),x);
        let mut a=a;a[0]+=1;assert!(reconstruct(&a,&b,&z).is_err());
    }
}
