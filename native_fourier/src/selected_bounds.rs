//! Checked Q40 enclosure carrier for the original selected Fourier plan.
//! No libm, no hidden float promotion. Inputs are exact grid intervals.
//! Machin pi bound independently reproducible by rational alternating sums.
use super::{Plan,SelectedWork,selected_fold};
use std::collections::BTreeMap;
pub const SCALE:i128=1i128<<40;
type R<T>=Result<T,&'static str>;
fn checked(v:Option<i128>)->R<i128>{v.ok_or("interval integer overflow")}
fn ceil_div(x:i128,d:i128)->R<i128>{
    let q=x.div_euclid(d);
    checked(q.checked_add(i128::from(x.rem_euclid(d)!=0)))
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct Interval{lo:i128,hi:i128}
impl Interval{
    pub fn new(lo:i128,hi:i128)->R<Self>{
        if lo>hi{return Err("interval order")}Ok(Self{lo,hi})
    }
    pub const fn exact(x:i128)->Self{Self{lo:x,hi:x}}
    pub fn endpoints(self)->[i128;2]{[self.lo,self.hi]}
    pub fn add(self,b:Self)->R<Self>{
        Self::new(checked(self.lo.checked_add(b.lo))?,checked(self.hi.checked_add(b.hi))?)
    }
    pub fn neg(self)->R<Self>{Self::new(checked(self.hi.checked_neg())?,checked(self.lo.checked_neg())?)}
    pub fn sub(self,b:Self)->R<Self>{self.add(b.neg()?)}
    pub fn div(self,d:i128)->R<Self>{
        if d<=0{return Err("interval divisor")}
        Self::new(self.lo.div_euclid(d),ceil_div(self.hi,d)?)
    }
    pub fn mul(self,b:Self)->R<Self>{
        let mut lo=i128::MAX;let mut hi=i128::MIN;
        for a in self.endpoints(){for c in b.endpoints(){
            let p=checked(a.checked_mul(c))?;lo=lo.min(p);hi=hi.max(p);
        }}
        Self::new(lo.div_euclid(SCALE),ceil_div(hi,SCALE)?)
    }
    pub fn times_integer(self,n:i128)->R<Self>{
        let a=checked(self.lo.checked_mul(n))?;let b=checked(self.hi.checked_mul(n))?;
        Self::new(a.min(b),a.max(b))
    }
    /// Fixed-grid enclosure of an exact rational.
    pub fn ratio(n:i128,d:i128)->R<Self>{
        if d<=0{return Err("interval divisor")}
        let x=checked(n.checked_mul(SCALE))?;
        Self::new(x.div_euclid(d),ceil_div(x,d)?)
    }
    /// Divide by a strictly positive interval.
    pub fn quotient(self,b:Self)->R<Self>{
        if b.lo<=0{return Err("interval denominator crosses zero")}
        let mut lo=i128::MAX;let mut hi=i128::MIN;
        for a in self.endpoints(){for d in b.endpoints(){
            let x=checked(a.checked_mul(SCALE))?;
            lo=lo.min(x.div_euclid(d));hi=hi.max(ceil_div(x,d)?);
        }}
        Self::new(lo,hi)
    }
    /// Squaring retains the exact zero lower endpoint on sign crossing.
    pub fn square(self)->R<Self>{
        let a=checked(self.lo.checked_abs())?;let b=checked(self.hi.checked_abs())?;
        let lo=if self.lo<=0&&self.hi>=0{0}else{a.min(b)};
        let hi=a.max(b);
        Self::new(checked(lo.checked_mul(lo))?/SCALE,ceil_div(checked(hi.checked_mul(hi))?,SCALE)?)
    }
    pub fn sqrt(self)->R<Self>{
        if self.lo<0{return Err("negative interval square root")}
        let a=checked(self.lo.checked_mul(SCALE))? as u128;
        let b=checked(self.hi.checked_mul(SCALE))? as u128;
        fn floor_root(n:u128)->u128{
            let mut lo=0u128;let mut hi=1u128<<64;
            while hi-lo>1{let m=(lo+hi)/2;if m<=n/m{lo=m}else{hi=m}}
            lo
        }
        let l=floor_root(a);let h=floor_root(b);
        Self::new(l as i128,(h+u128::from(h*h!=b)) as i128)
    }
    pub fn abs_upper(self)->R<i128>{
        Ok(checked(self.lo.checked_abs())?.max(checked(self.hi.checked_abs())?))
    }
    pub fn widen(self,r:i128)->R<Self>{
        if r<0{return Err("interval radius")}
        Self::new(checked(self.lo.checked_sub(r))?,checked(self.hi.checked_add(r))?)
    }
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct ComplexBox{pub re:Interval,pub im:Interval}
impl ComplexBox{
    pub const ZERO:Self=Self{re:Interval::exact(0),im:Interval::exact(0)};
    pub fn add(self,b:Self)->R<Self>{Ok(Self{re:self.re.add(b.re)?,im:self.im.add(b.im)?})}
    pub fn mul(self,b:Self)->R<Self>{
        Ok(Self{re:self.re.mul(b.re)?.sub(self.im.mul(b.im)?)?,
            im:self.re.mul(b.im)?.add(self.im.mul(b.re)?)?})
    }
    pub fn div(self,d:i128)->R<Self>{Ok(Self{re:self.re.div(d)?,im:self.im.div(d)?})}
    pub fn conj(self)->R<Self>{Ok(Self{re:self.re,im:self.im.neg()?})}
}
/// exp(2 pi i k/n), exact rational turns. Reduce before multiplication;
/// quadrant rotates an interval on [0,pi/2]. Use Taylor through degree
/// 21 (cosine's degree-21 coefficient is zero), with remainder <=
/// 2^22/22! < 2^-40. Every operation rounds outwards.
pub fn unit_turn(k:i128,n:i128)->R<ComplexBox>{
    if n<=0||n>i128::MAX/4{return Err("turn denominator")}
    let t=k.rem_euclid(n)*4;let quadrant=t/n;let remainder=t%n;
    let one=Interval::exact(SCALE);let zero=Interval::exact(0);
    let (c,s)=if remainder==0{(one,zero)}else{
        let pi=Interval::new(3454217652357,3454217652358)?;
        // Reduce the rational fraction before evaluating the angle.
        // Very large denominators may refuse checked products.
        let x=pi.times_integer(remainder)?.div(n)?.div(2)?;
        let xx=x.mul(x)?;let mut ct=one;let mut st=x;
        let mut c=ct;let mut s=st;
        for j in 1..=10i128{
            ct=ct.mul(xx)?.neg()?.div((2*j-1)*(2*j))?;
            st=st.mul(xx)?.neg()?.div((2*j)*(2*j+1))?;
            c=c.add(ct)?;s=s.add(st)?;
        }
        (c.widen(1)?,s.widen(1)?)
    };
    let (re,im)=match quadrant{0=>(c,s),1=>(s.neg()?,c),2=>(c.neg()?,s.neg()?),_=>(s,c.neg()?)};
    Ok(ComplexBox{re,im})
}
/// Bound exp(2 pi i t) for t on the Q40 turn grid. Reduce the lower
/// endpoint exactly; any remaining phase variation is bounded by
/// 2*pi*width (coordinatewise Lipschitz) and intersected with [-1,1].
pub fn phase_turns(t:Interval)->R<ComplexBox>{
    let [l,h]=t.endpoints();
    let width=checked(h.checked_sub(l))?;
    let full=Interval::new(-SCALE,SCALE)?;
    if width>=SCALE{return Ok(ComplexBox{re:full,im:full})}
    let v=unit_turn(l,SCALE)?;
    let eps=Interval::exact(6908435304716).mul(Interval::exact(width))?.endpoints()[1];
    let clamp=|a:Interval|->R<Interval>{
        let [l,h]=a.widen(eps)?.endpoints();
        Interval::new(l.max(-SCALE),h.min(SCALE))
    };
    Ok(ComplexBox{re:clamp(v.re)?,im:clamp(v.im)?})
}

/// Lazy, plan-owned root cache. Source and selected predecessor memo are
/// per execution; no stale reuse. Root generation has a separate budget.
pub struct SelectedBounds{plan:Plan,roots:BTreeMap<u32,ComplexBox>}
#[derive(Clone,Copy,Debug,Default,PartialEq,Eq)]
pub struct BoundWork{pub selected:SelectedWork,pub new_roots:usize,pub root_hits:usize}
impl SelectedBounds{
    pub fn new(n:u32,radices:&[u32],inverse:bool)->R<Self>{
        Ok(Self{plan:Plan::new(n,radices,inverse)?,roots:BTreeMap::new()})
    }
    pub fn plan(&self)->&Plan{&self.plan}
    pub fn execute(&mut self,input:&[ComplexBox],outputs:&[u32],budget:usize,root_budget:usize)
        ->R<(Vec<ComplexBox>,BoundWork)>{
        let p=&self.plan;
        if budget==0||budget>16_000_000||input.len()!=p.n as usize||
            outputs.len()>p.n as usize||outputs.iter().any(|&k|k>=p.n){
            return Err("bounded selected domain")
        }
        let mut work=BoundWork{selected:SelectedWork{validated_inputs:input.len(),outputs:outputs.len(),
            ..SelectedWork::default()},..BoundWork::default()};
        let mut memo=BTreeMap::new();let roots=&mut self.roots;
        let mut new_roots=0;let mut root_hits=0;
        let mut add=|v:ComplexBox,a:ComplexBox,k:u32|{
            let b=if let Some(&b)=roots.get(&k){root_hits+=1;b}else{
                if new_roots>=root_budget{return Err("bounded root budget")}
                let b=unit_turn(if p.inverse{k as i128}else{-(k as i128)},p.n as i128)?;
                roots.insert(k,b);new_roots+=1;b
            };
            v.add(a.mul(b)?)
        };
        let out=outputs.iter().map(|&k|selected_fold(p,input,p.stages.len(),k,budget,&mut memo,
            &mut work.selected,ComplexBox::ZERO,&mut add,&mut |v,n|v.div(n as i128)))
            .collect::<R<Vec<_>>>()?;
        work.new_roots=new_roots;work.root_hits=root_hits;
        Ok((out,work))
    }
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn exact_cardinals_and_inverse(){
        assert_eq!(unit_turn(1,4).unwrap(),ComplexBox{re:Interval::exact(0),im:Interval::exact(SCALE)});
        let input=[ComplexBox{re:Interval::exact(SCALE),im:Interval::exact(0)};3];
        let mut p=SelectedBounds::new(3,&[3],false).unwrap();
        let (v,w)=p.execute(&input,&[0,1,2],100,3).unwrap();
        assert_eq!(v[0].re,Interval::exact(3*SCALE));
        for a in &v[1..]{for x in [a.re,a.im]{let [l,h]=x.endpoints();assert!(l<=0&&0<=h);}}
        assert!(w.new_roots>0);
        assert_eq!(p.execute(&input,&[0,1,2],100,0).unwrap().1.new_roots,0);
        assert!(p.execute(&input,&[0],1,0).is_err());
        assert!(Interval::exact(i128::MAX).mul(Interval::exact(SCALE)).is_err());
    }
}
