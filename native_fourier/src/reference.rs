//! Two signed reference contrasts on the original Eisenstein coefficient.
//! Johl Brown / DASHI, ChatGPT-assisted; classical complex polarization.
//! Reference access is a declared intervention, not inferred from intensity.
type R<T>=Result<T,&'static str>;
pub type Coeff=[i128;2];
fn add(a:i128,b:i128)->R<i128>{a.checked_add(b).ok_or("reference overflow")}
fn sub(a:i128,b:i128)->R<i128>{a.checked_sub(b).ok_or("reference overflow")}
fn mul(a:i128,b:i128)->R<i128>{a.checked_mul(b).ok_or("reference overflow")}
fn norm([a,b]:Coeff)->R<i128>{add(sub(mul(a,a)?,mul(a,b)?)?,mul(b,b)?)}
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub struct Intensities {
    pub plus_one:i128,pub minus_one:i128,pub plus_omega:i128,pub minus_omega:i128,
}
impl Intensities {
    /// Synthetic forward reference model. A real acquisition owner must
    /// independently supply the calibrated four intensity values.
    pub fn measure([a,b]:Coeff)->R<Self>{
        Ok(Self{plus_one:norm([add(a,1)?,b])?,minus_one:norm([sub(a,1)?,b])?,
            plus_omega:norm([a,add(b,1)?])?,minus_omega:norm([a,sub(b,1)?])?})
    }
    /// Reopen exact integer coefficient; reject inconsistent calibrated
    /// intensity packets, not just contrast numerators of wrong parity.
    pub fn reopen(&self)->R<Coeff>{
        if [self.plus_one,self.minus_one,self.plus_omega,self.minus_omega].iter().any(|&v|v<0){
            return Err("negative intensity")
        }
        let p=sub(self.plus_one,self.minus_one)?;
        let q=sub(self.plus_omega,self.minus_omega)?;
        let a=add(mul(2,p)?,q)?;let b=add(p,mul(2,q)?)?;
        if a%6!=0||b%6!=0{return Err("nonintegral reference packet")}
        let z=[a/6,b/6];
        if Self::measure(z)?!=*self{return Err("inconsistent reference intensity")}
        Ok(z)
    }
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test] fn two_signed_references(){
        for a in -20..=20{for b in -20..=20{
            let z=[a,b];assert_eq!(Intensities::measure(z).unwrap().reopen().unwrap(),z);
        }}
        let a=Intensities::measure([0,1]).unwrap();let b=Intensities::measure([-1,-1]).unwrap();
        assert_eq!(a.plus_one,b.plus_one);assert_eq!(a.minus_one,b.minus_one);
        assert_ne!(a,b);
        let mut bad=a;bad.plus_omega+=1;assert!(bad.reopen().is_err());
        assert!(Intensities::measure([i128::MAX,1]).is_err());
    }
}
