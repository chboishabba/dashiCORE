//! Exact prime-power cyclotomic coefficient execution of the original Plan.
//! Johl Brown / DASHI; ChatGPT-assisted. Classical cyclotomic polynomial
//! and Cooley–Tukey prior art. Not the floating/GPU scalar path.
//! Z[zeta_(3^m)] in the power basis, Phi=1+X^h+X^(2h).
//! Checked i128 refusal instead of wrap, no implicit rounding or CRT.
use crate::Plan;
type R<T> = Result<T, &'static str>;
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ring { pub order: usize, h: usize, degree: usize }
impl Ring {
    pub fn new(order: usize) -> R<Self> {
        if order == 1 { return Ok(Self { order, h: 0, degree: 1 }); }
        let mut t = order;
        while t > 1 && t % 3 == 0 { t /= 3; }
        if t != 1 || order > 243 { return Err("unsupported cyclotomic order"); }
        Ok(Self { order, h: order/3, degree: 2*(order/3) })
    }
    pub fn integer(&self, x: i128) -> Vec<i128> {
        let mut a = vec![0; self.degree]; a[0] = x; a
    }
    fn check(&self, a: &[i128]) -> R<()> {
        if a.len() != self.degree { Err("wrong cyclotomic carrier") } else { Ok(()) }
    }
    fn accumulate(&self, a: &mut [i128], i: usize, v: i128) -> R<()> {
        let j=i%self.order;
        if j < self.degree { a[j]=a[j].checked_add(v).ok_or("coefficient overflow")?; }
        else {
            for k in [j-2*self.h,j-self.h] {
                a[k]=a[k].checked_sub(v).ok_or("coefficient overflow")?;
            }
        }
        Ok(())
    }
    pub fn shift(&self, a: &[i128], exponent: usize) -> R<Vec<i128>> {
        self.check(a)?;
        let mut out=self.integer(0);
        for (i,&v) in a.iter().enumerate() { self.accumulate(&mut out,i+exponent%self.order,v)?; }
        Ok(out)
    }
    pub fn mul(&self, a:&[i128], b:&[i128]) -> R<Vec<i128>> {
        self.check(a)?; self.check(b)?;
        let mut out=self.integer(0);
        for (i,&x) in a.iter().enumerate() {
            for (j,&y) in b.iter().enumerate() {
                if x!=0 && y!=0 { self.accumulate(&mut out,i+j,x.checked_mul(y).ok_or("coefficient overflow")?)?; }
            }
        }
        Ok(out)
    }
    pub fn add_into(&self, a:&mut [i128], b:&[i128]) -> R<()> {
        self.check(a)?; self.check(b)?;
        for (x,y) in a.iter_mut().zip(b) { *x=x.checked_add(*y).ok_or("coefficient overflow")?; }
        Ok(())
    }
    /// Positive-exponent forward, negative-exponent inverse. Original
    /// Plan controls gather/stages; unlike roots64 no trig evaluation.
    /// Inverse is deliberately returned UNNORMALIZED, with exact divisor n.
    pub fn execute(&self, plan:&Plan, x:&[Vec<i128>]) -> R<(Vec<Vec<i128>>,usize)> {
        let n=plan.n as usize;
        if n==0 || self.order%n!=0 || x.len()!=n { return Err("incompatible root/field"); }
        if x.iter().any(|a|self.check(a).is_err()) {return Err("wrong cyclotomic carrier");}
        // Plan has public fields: rederive it from stage radices, reject mutation.
        let rs:Vec<u32>=plan.stages.iter().rev().map(|s|s.radix).collect();
        let canonical=Plan::new(plan.n,&rs,plan.inverse)?;
        if canonical.gather!=plan.gather || canonical.stages!=plan.stages {return Err("plan mismatch");}
        let mut data:Vec<_>=plan.gather.iter().map(|&i|x[i as usize].clone()).collect();
        for s in &plan.stages {
            let span=s.span as usize; let radix=s.radix as usize; let m=span/radix;
            let mut out=vec![self.integer(0);n];
            for i in 0..n {
                let base=i/span*span;let k=i%span;
                for j in 0..radix {
                    let e=(j*k*(self.order/span))%self.order;
                    let exponent=if plan.inverse {(self.order-e)%self.order} else {e};
                    let v=self.shift(&data[base+j*m+k%m],exponent)?;
                    self.add_into(&mut out[i],&v)?;
                }
            }
            data=out;
        }
        Ok((data,if plan.inverse {n} else {1}))
    }
    pub fn divide_exact(&self, data:&mut [Vec<i128>], divisor:usize) -> R<()> {
        if divisor==0 { return Err("zero divisor"); }
        let d=divisor as i128;
        if data.iter().any(|a|self.check(a).is_err() || a.iter().any(|v|v%d!=0)) { return Err("nonintegral normalization"); }
        for a in data { for v in a { *v/=d; } }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn exact_higher_roots_and_original_stages() {
        for order in [1,3,9,27,81] {
            let ring=Ring::new(order).unwrap();
            let mut n=order;let mut rs=vec![];while n>1 {rs.push(3);n/=3;}
            let f=Plan::new(order as u32,&rs,false).unwrap();
            let b=Plan::new(order as u32,&rs,true).unwrap();
            let x:Vec<_>=(0..order).map(|i|ring.integer((i*i+7*i) as i128%23-11)).collect();
            let (y,d)=ring.execute(&f,&x).unwrap();assert_eq!(d,1);
            for k in 0..order {
                let mut expected=ring.integer(0);
                for (j,v) in x.iter().enumerate() { ring.add_into(&mut expected,&ring.shift(v,j*k).unwrap()).unwrap(); }
                assert_eq!(y[k],expected);
            }
            let (mut z,d)=ring.execute(&b,&y).unwrap();
            ring.divide_exact(&mut z,d).unwrap();assert_eq!(z,x);
        }
    }
    #[test] fn exact_refusals() {
        assert!(Ring::new(6).is_err());
        let r=Ring::new(9).unwrap();
        assert!(r.mul(&r.integer(i128::MAX),&r.integer(2)).is_err());
        let mut x=vec![r.integer(1)];
        assert!(r.divide_exact(&mut x,3).is_err());
        let mut p=Plan::new(9,&[3,3],false).unwrap();p.gather[0]=9;
        assert!(r.execute(&p,&vec![r.integer(0);9]).is_err());
    }
}
