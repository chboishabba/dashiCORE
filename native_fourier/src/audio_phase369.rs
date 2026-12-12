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

/// Controlled three-phase POWER receiver. For stationary coherent a,b and
/// omega=exp(2pi i/3), p[j]=|b+a*omega^j|^2. Recovers total power,
/// complex cross product a*conj(b), and unordered individual powers.
/// No independent-source control or calibration is inferred from the data.
#[derive(Clone,Copy,Debug)]
pub struct PhasePower {
    pub total:f64,
    pub cross:[f64;2],
    pub unordered:[f64;2],
}
pub fn phase_power(p:[f64;3])->Result<PhasePower,&'static str>{
    if p.iter().any(|v|!v.is_finite()||*v<0.){return Err("invalid power");}
    let scale=p.iter().copied().fold(0.,f64::max);
    if scale==0.{return Ok(PhasePower{total:0.,cross:[0.;2],unordered:[0.;2]});}
    let [p0,p1,p2]=p.map(|v|v/scale);
    let s=(p0+p1+p2)/3.;
    let q=[(2.*p0-p1-p2)/6.,(p2-p1)/(2.*3f64.sqrt())];
    let v=q[0]*q[0]+q[1]*q[1];
    let d=s*s-4.*v;
    // This tolerance is for floating arithmetic, not measurement error.
    if d < -64.*f64::EPSILON{return Err("incompatible stationary phase powers");}
    let large=(s+d.max(0.).sqrt())/2.;
    let small=if large==0.{0.}else{(v/large).min(large)};
    let result=PhasePower{total:s*scale,cross:q.map(|x|x*scale),
        unordered:[small*scale,large*scale]};
    if !result.total.is_finite()||result.cross.iter().chain(&result.unordered).any(|x|!x.is_finite()){
        return Err("phase power overflow");
    }
    Ok(result)
}
#[cfg(test)]
mod power_tests{
    use super::*;
    #[test] fn cancellation_and_order(){
        let f=phase_power([0.,3.,3.]).unwrap();
        assert!((f.total-2.).abs()<1e-12);
        assert!((f.cross[0]+1.).abs()<1e-12);
        assert!(f.unordered.iter().all(|x|(x-1.).abs()<1e-7));
        assert!(phase_power([1.,0.,0.]).is_err());
        assert_eq!(phase_power([0.;3]).unwrap().unordered,[0.;2]);
        assert_eq!(phase_power([2.;3]).unwrap().unordered,[0.,2.]);
    }
}
