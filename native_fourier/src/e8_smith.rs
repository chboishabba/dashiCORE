//! Exact original E8 Smith chart adapter to native cyclotomic stages.
//! Original chart and U/R/D from dashi_agda #1579/#1580, pinned 237e3b73e0da38bc1b6e8eecbb33f5c7ee18e63d.
//! Johl Brown / DASHI, ChatGPT-assisted; classical Smith/Fourier.
//! Bounded dense host reference, no GPU dispatch or performance claim.
use crate::{Plan,cyclotomic::Ring};
type Mat=[[i64;8];8];
type V=[i64;8];
type R<T>=Result<T,&'static str>;
const I:Mat=[[1,0,0,0,0,0,0,0],[0,1,0,0,0,0,0,0],[0,0,1,0,0,0,0,0],[0,0,0,1,0,0,0,0],[0,0,0,0,1,0,0,0],[0,0,0,0,0,1,0,0],[0,0,0,0,0,0,1,0],[0,0,0,0,0,0,0,1]];
const H:Mat=[[1,0,0,0,0,-1,0,0],[1,0,0,0,0,-2,1,0],[0,1,0,0,0,0,-1,-1],[0,1,0,0,0,0,-2,-1],[0,0,1,0,-1,0,0,-1],[0,0,1,0,-2,1,0,-1],[0,0,0,1,-1,0,-1,0],[0,0,0,1,-2,0,-1,1]];
const HI:Mat=[[2,-1,1,-1,0,0,0,0],[1,-1,3,-2,1,-1,-1,1],[2,-2,2,-2,3,-2,-1,1],[1,-1,2,-2,1,-1,1,0],[1,-1,1,-1,1,-1,0,0],[1,-1,1,-1,0,0,0,0],[0,0,1,-1,0,0,0,0],[1,-1,1,-1,1,-1,-1,1]];
const D:Mat=[[2,1,0,0,0,-1,0,-1],[1,3,1,-1,0,-1,-1,-2],[2,2,3,-1,-1,-1,-1,-3],[1,2,1,1,-1,-1,-1,-2],[1,1,1,0,1,-1,-1,-2],[1,1,0,0,0,1,-1,-1],[0,1,0,0,0,0,1,-1],[1,1,1,-1,0,-1,0,0]];
const B:Mat=[[1,-1,0,0,0,1,0,1],[-1,0,-1,1,0,1,1,2],[-2,-2,0,1,1,1,1,3],[-1,-2,-1,2,1,1,1,2],[-1,-1,-1,0,2,1,1,2],[-1,-1,0,0,0,2,1,1],[0,-1,0,0,0,0,2,1],[-1,-1,-1,1,0,1,0,3]];
const G:Mat=[[2,-1,0,0,0,0,0,0],[-1,2,-1,0,0,0,0,0],[0,-1,2,-1,0,0,0,-1],[0,0,-1,2,-1,0,0,0],[0,0,0,-1,2,-1,0,0],[0,0,0,0,-1,2,-1,0],[0,0,0,0,0,-1,2,0],[0,0,-1,0,0,0,0,2]];
const SECTION:[[i64;4];8]=[[0,1,2,2],[2,1,2,2],[2,0,2,1],[1,2,1,2],[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]];
fn mm(a:&Mat,b:&Mat)->Mat{
    std::array::from_fn(|i|std::array::from_fn(|j|(0..8).map(|k|a[i][k]*b[k][j]).sum()))
}
fn mv(a:&Mat,b:&V)->V{std::array::from_fn(|i|(0..8).map(|j|a[i][j]*b[j]).sum())}
fn pow(a:&Mat,n:usize)->Mat{(0..n).fold(I,|x,_|mm(a,&x))}
fn tr(a:&Mat)->Mat{std::array::from_fn(|i|std::array::from_fn(|j|a[j][i]))}
fn add(a:&V,b:&V)->V{std::array::from_fn(|i|a[i]+b[i])}
fn rep(mut k:usize)->V{
    let z:[i64;4]=std::array::from_fn(|_|{let d=k%3;k/=3;d as i64});
    std::array::from_fn(|i|(0..4).map(|j|SECTION[i][j]*z[j]).sum())
}
pub struct E8Plan{
    pub depth:usize,pub shape:[usize;8],pub size:usize,pub ring:Ring,
    gather:Vec<usize>,rows:Mat,den:i64,
}
impl E8Plan{
    pub fn new(depth:usize,max_cells:usize)->R<Self>{
        // Exact integer matrix products are bounded at this depth.
        if depth>3{return Err("dense E8 depth budget")}
        let size=81usize.pow(depth as u32);
        if size>max_cells{return Err("dense E8 cell budget")}
        let shape=std::array::from_fn(|i|3usize.pow(((depth+i%2)/2) as u32));
        let order=*shape.iter().max().unwrap();
        let ring=Ring::new(order)?;
        let den=3i64.pow(depth as u32);
        if mm(&H,&HI)!=I||mm(&HI,&H)!=I{return Err("chart inverse")}
        let l=mm(&mm(&H,&D),&HI);
        let expected:Mat=std::array::from_fn(|i|std::array::from_fn(|j|
            if i%2==0 {(j==i+1) as i64}else{3*((j==i) as i64)-3*((j==i-1) as i64)}));
        if l!=expected{return Err("original refinement conjugacy")}
        let rect:Mat=std::array::from_fn(|i|std::array::from_fn(|j|if i==j{shape[i] as i64}else{0}));
        let dn=pow(&D,depth);let bn=pow(&B,depth);
        let left=mm(&mm(&mm(&H,&bn),&HI),&rect);
        let right=mm(&mm(&H,&dn),&HI);
        if left.iter().flatten().any(|v|v%den!=0) ||
           right.iter().enumerate().any(|(i,row)|row.iter().any(|v|v%(shape[i] as i64)!=0)){
            return Err("rectangular ideal mismatch")
        }
        let steps:Vec<Vec<V>>=(0..depth).map(|n|{
            let a=mm(&H,&pow(&D,n));(0..81).map(|k|mv(&a,&rep(k))).collect()
        }).collect();
        let mut gather=Vec::with_capacity(size);
        let mut seen=vec![false;size];
        for i in 0..size {
            let(mut j,mut x)=(i,[0;8]);
            for step in &steps{x=add(&x,&step[j%81]);j/=81}
            let a=(0..8).fold(0usize,|acc,k|acc*shape[k]+x[k].rem_euclid(shape[k] as i64) as usize);
            if std::mem::replace(&mut seen[a],true){return Err("chart collision")}
            gather.push(a);
        }
        Ok(Self{depth,shape,size,ring,gather,rows:mm(&mm(&G,&bn),&HI),den})
    }
    /// Original lattice label -> exact Smith dual axis coordinate.
    /// Bound inputs to avoid silent integer overflow, even on hostile labels.
    pub fn frequency(&self,k:&V)->R<[usize;8]>{
        if k.iter().any(|v|v.unsigned_abs()>1_000_000){return Err("dual label bound")}
        let row=mv(&tr(&self.rows),k);
        let mut out=[0;8];
        for i in 0..8{
            let v=row[i].checked_mul(self.shape[i] as i64).ok_or("dual overflow")?;
            if v%self.den!=0{return Err("nonintegral dual label")}
            out[i]=(v/self.den).rem_euclid(self.shape[i] as i64) as usize;
        }
        Ok(out)
    }
    pub fn frequency_index(&self,k:&V)->R<usize>{
        Ok(self.frequency(k)?.iter().zip(self.shape).fold(0,|a,(v,m)|a*m+*v))
    }
    fn axes(&self,mut a:Vec<Vec<i128>>,inverse:bool)->R<Vec<Vec<i128>>>{
        let mut stride=1;
        for m in self.shape.into_iter().rev(){
            if m==1{continue}
            let mut rs=vec![];let mut v=m;
            while v>1{rs.push(3);v/=3}
            let p=Plan::new(m as u32,&rs,inverse)?;
            for start in (0..self.size).step_by(m*stride){
                for off in 0..stride{
                    let row:Vec<_>=(0..m).map(|j|a[start+off+j*stride].clone()).collect();
                    let (out,_)=self.ring.execute(&p,&row)?;
                    for (j,x) in out.into_iter().enumerate(){a[start+off+j*stride]=x}
                }
            }
            stride*=m;
        }
        Ok(a)
    }
    pub fn forward(&self,x:&[Vec<i128>])->R<Vec<Vec<i128>>>{
        if x.len()!=self.size||x.iter().any(|v|v.len()!=self.ring.integer(0).len()){return Err("field shape")}
        let mut a=vec![self.ring.integer(0);self.size];
        for (i,&j) in self.gather.iter().enumerate(){a[j]=x[i].clone()}
        self.axes(a,false)
    }
    /// Exact integer cyclotomic inverse when divisibility is paid;
    /// otherwise preserve the unnormalized numerator via inverse_scaled.
    pub fn inverse_scaled(&self,y:&[Vec<i128>])->R<(Vec<Vec<i128>>,usize)>{
        if y.len()!=self.size||y.iter().any(|v|v.len()!=self.ring.integer(0).len()){return Err("field shape")}
        let a=self.axes(y.to_vec(),true)?;
        Ok((self.gather.iter().map(|&i|a[i].clone()).collect(),self.size))
    }
    pub fn inverse(&self,y:&[Vec<i128>])->R<Vec<Vec<i128>>>{
        let(mut x,n)=self.inverse_scaled(y)?;
        self.ring.divide_exact(&mut x,n)?;Ok(x)
    }
    /// Selected exact coefficient over explicitly sparse input support.
    /// No claim that unknown or omitted support has been acquired.
    pub fn selected_sparse(&self,entries:&[(usize,i128)],k:&V)->R<Vec<i128>>{
        let freq=self.frequency(k)?;
        let mut out=self.ring.integer(0);
        let mut previous=None;
        for &(i,v) in entries{
            if i>=self.size||previous.map_or(false,|j|i<=j){return Err("ordered distinct support required")}
            previous=Some(i);
            let mut a=self.gather[i];let mut e=0;
            for j in (0..8).rev(){let m=self.shape[j];e+=(a%m)*freq[j]*(self.ring.order/m);a/=m}
            self.ring.add_into(&mut out,&self.ring.shift(&self.ring.integer(v),e)?)?;
        }
        Ok(out)
    }
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test] fn actual_e8_chart_and_inverse(){
        for n in 0..=2 {
            let p=E8Plan::new(n,6561).unwrap();
            let x:Vec<_>=(0..p.size).map(|i|p.ring.integer((i%11) as i128-5)).collect();
            let y=p.forward(&x).unwrap();assert_eq!(p.inverse(&y).unwrap(),x);
            let entries:Vec<_>=x.iter().enumerate().map(|(i,v)|(i,v[0])).collect();
            for i in 0..8 {let k=I[i];assert_eq!(p.selected_sparse(&entries,&k).unwrap(),y[p.frequency_index(&k).unwrap()]);}
        }
    }
    #[test] fn actual_higher_root_depth_three(){
        assert!(E8Plan::new(3,6561).is_err());
        let p=E8Plan::new(3,531441).unwrap();assert_eq!(p.ring.order,9);
        assert_eq!(p.shape,[3,9,3,9,3,9,3,9]);
        let k=I[0];let zero=[0;8];
        assert_eq!(p.selected_sparse(&[(0,7),(530000,-2)],&zero).unwrap(),p.ring.integer(5));
        let a=p.selected_sparse(&[(530000,1)],&k).unwrap();
        let f=p.frequency(&k).unwrap();
        let mut i=p.gather[530000];let mut exponent=0;
        for j in (0..8).rev(){exponent+=(i%p.shape[j])*f[j]*(9/p.shape[j]);i/=p.shape[j]}
        assert_eq!(a,p.ring.shift(&p.ring.integer(1),exponent).unwrap());
        assert!(p.selected_sparse(&[(2,1),(2,1)],&k).is_err());
    }
}

// Original metric dual conductor, independent of dense address allocation.
// D*=B=I-w^2 and D B=3I. One exact downward label division is possible
// iff D k is divisible by 3 componentwise. Stop at first failure.
pub fn conductor(depth:usize,k:[i64;8])->R<usize>{
    if depth>64{return Err("conductor depth budget")}
    let mut x=k.map(i128::from);
    let mut r=depth;
    while r>0{
        let mut next=[0i128;8];
        for i in 0..8{
            for j in 0..8{
                next[i]=next[i].checked_add((D[i][j] as i128).checked_mul(x[j]).ok_or("conductor overflow")?).ok_or("conductor overflow")?;
            }
        }
        if next.iter().any(|v|v%3!=0){break}
        x=next.map(|v|v/3);r-=1;
    }
    Ok(r)
}
/// The local adjacent-kernel relative phase mark, independent of global
/// absolute phase offset. The given entries are the actual Rz local
/// addresses, not a global field with hidden high-order twiddles.
pub fn local_reference(entries:&[(usize,i128)],p:usize)->R<crate::reference::Intensities>{
    if p>=81{return Err("local frequency label")}
    let plan=E8Plan::new(1,81)?;
    let z=plan.selected_sparse(entries,&rep(p))?;
    crate::reference::Intensities::measure([z[0],z[1]])
}
#[cfg(test)]
mod reference_tests{
    use super::*;
    #[test] fn conductor_and_actual_reference(){
        for n in 0..=3{
            let p=E8Plan::new(n,531441).unwrap();
            for k in I{
                let mut z=k;
                for j in 0..=n{
                    let c=conductor(n,z).unwrap();
                    assert!(c<=n-j);
                    if j==n{assert_eq!(c,0);assert_eq!(p.frequency_index(&z).unwrap(),0)}
                    z=mv(&B,&z);
                }
            }
        }
        let plan=E8Plan::new(1,81).unwrap();
        let entries=[(0,3),(17,-2),(80,1)];
        for p in 0..81{
            let expected=plan.selected_sparse(&entries,&rep(p)).unwrap();
            assert_eq!(local_reference(&entries,p).unwrap().reopen().unwrap().as_slice(),expected.as_slice());
        }
    }
}


impl E8Plan {
    /// Native positive-exponent Smith spectrum, encoded in the original
    /// opposed coefficient observations. No phase-sign convention change.
    pub fn forward_pleccative(&self,x:&[Vec<i128>])->R<Vec<Vec<crate::cyclotomic::Opposed>>>{
        self.forward(x)?.iter().map(|a|self.ring.encode_pleccative(a)).collect()
    }
    pub fn inverse_pleccative_scaled(&self,y:&[Vec<crate::cyclotomic::Opposed>])->R<(Vec<Vec<i128>>,usize)>{
        if y.len()!=self.size{return Err("field shape")}
        let raw=y.iter().map(|a|self.ring.decode_pleccative(a)).collect::<R<Vec<_>>>()?;
        self.inverse_scaled(&raw)
    }
    pub fn inverse_pleccative(&self,y:&[Vec<crate::cyclotomic::Opposed>])->R<Vec<Vec<i128>>>{
        let(mut x,n)=self.inverse_pleccative_scaled(y)?;
        self.ring.divide_exact(&mut x,n)?;Ok(x)
    }
    pub fn selected_pleccative(&self,entries:&[(usize,i128)],k:&V)->R<Vec<crate::cyclotomic::Opposed>>{
        self.ring.encode_pleccative(&self.selected_sparse(entries,k)?)
    }
}
#[cfg(test)]
mod pleccative_tests{
    use super::*;
    #[test] fn actual_dense_and_selected_encoded_receiver(){
        for n in 0..=2{
            let p=E8Plan::new(n,6561).unwrap();
            let x:Vec<_>=(0..p.size).map(|i|p.ring.integer((i%13) as i128-6)).collect();
            let y=p.forward_pleccative(&x).unwrap();
            assert_eq!(p.inverse_pleccative(&y).unwrap(),x);
            let entries:Vec<_>=x.iter().enumerate().map(|(i,v)|(i,v[0])).collect();
            for k in I{
                assert_eq!(p.selected_pleccative(&entries,&k).unwrap(),y[p.frequency_index(&k).unwrap()]);
            }
        }
        let p=E8Plan::new(3,531441).unwrap();
        let entries=[(0,2),(177,3),(530000,-5)];
        for k in I{
            let q=p.selected_pleccative(&entries,&k).unwrap();
            assert_eq!(q.len(),3);
            assert_eq!(p.ring.decode_pleccative(&q).unwrap(),p.selected_sparse(&entries,&k).unwrap());
        }
        assert!(p.selected_pleccative(&[(2,1),(2,1)],&I[0]).is_err());
    }
}


/// Exact selected character on an explicitly sparse ramified field, with
/// NO dense E8Plan or 81^depth gather. The address digits and integer
/// Gram numerator are the original owners, not independent ternary
/// Fourier phases. The existing Ring bounds order to 243 (depth <=10).
/// Positive exponent, same as E8Plan::selected_sparse.
pub fn selected_sparse_depth(depth:usize,entries:&[(u128,i128)],k:&V,max_entries:usize)->R<Vec<i128>>{
    if depth>10{return Err("sparse E8 depth budget")}
    if entries.len()>max_entries{return Err("sparse E8 support budget")}
    if k.iter().any(|v|v.unsigned_abs()>1_000_000){return Err("dual label bound")}
    let size=81u128.pow(depth as u32);
    let den=3i128.pow(depth as u32);
    let order=3usize.pow(((depth+1)/2) as u32);
    let ring=Ring::new(order)?;
    // At depth <=10 the original i64 matrix powers are bounded by
    // max-row-sum(B)^10 <= 16^10; G has row sum <=5 in abs value.
    // Compute the dual row in i128, reduce modulo den immediately.
    let gb=mm(&G,&pow(&B,depth));
    let mut row=[0i128;8];
    for j in 0..8{
        for i in 0..8{
            row[j]=row[j].checked_add((k[i] as i128).checked_mul(gb[i][j] as i128).ok_or("dual overflow")?).ok_or("dual overflow")?;
        }
        row[j]=row[j].rem_euclid(den);
    }
    // Actual digit section R; row at layer t is k^T G B^n D^t.
    // A residue lookup costs depth*81, independent of quotient size.
    let mut phases=Vec::with_capacity(depth);
    for _ in 0..depth{
        let mut phase=[0i128;81];
        for (j,v) in phase.iter_mut().enumerate(){
            let z=rep(j);
            for i in 0..8{*v+=row[i]*z[i] as i128;}
            *v=v.rem_euclid(den);
        }
        phases.push(phase);
        row=std::array::from_fn(|j|(0..8).map(|i|row[i]*D[i][j] as i128).sum::<i128>().rem_euclid(den));
    }
    let mut out=ring.integer(0);
    let mut previous=None;
    for &(index,v) in entries{
        if index>=size || previous.map_or(false,|j|index<=j){return Err("ordered distinct support required")}
        previous=Some(index);
        let mut i=index;let mut numerator=0i128;
        for phase in &phases{
            numerator=(numerator+phase[(i%81) as usize]).rem_euclid(den);i/=81;
        }
        let scaled=numerator*order as i128;
        if scaled%den!=0{return Err("nonintegral character exponent")}
        let e=(scaled/den) as usize;
        ring.add_into(&mut out,&ring.shift(&ring.integer(v),e)?)?;
    }
    Ok(out)
}
pub fn selected_pleccative_depth(depth:usize,entries:&[(u128,i128)],k:&V,max_entries:usize)->R<Vec<crate::cyclotomic::Opposed>>{
    let v=selected_sparse_depth(depth,entries,k,max_entries)?;
    Ring::new(3usize.pow(((depth+1)/2) as u32))?.encode_pleccative(&v)
}
#[cfg(test)]
mod sparse_depth_tests{
    use super::*;
    #[test] fn no_dense_gather_selected_character(){
        for n in 0..=3{
            let p=E8Plan::new(n,531441).unwrap();
            let entries:Vec<_>=(0..p.size).step_by(97).take(33).map(|i|(i,(i%11) as i128-5)).collect();
            let sparse:Vec<_>=entries.iter().map(|&(i,v)|(i as u128,v)).collect();
            for k in I{
                assert_eq!(selected_sparse_depth(n,&sparse,&k,33).unwrap(),p.selected_sparse(&entries,&k).unwrap());
            }
        }
        // Depth ten's quotient cannot be allocated as a dense field.
        let n=10;let entries=[(0,2),(81u128.pow(n as u32)-1,-3)];
        let r=Ring::new(243).unwrap();
        assert_eq!(selected_sparse_depth(n,&entries,&[0;8],2).unwrap(),r.integer(-1));
        for k in I{
            let p=selected_pleccative_depth(n,&entries,&k,2).unwrap();
            assert_eq!(p.len(),81);
            assert_eq!(r.decode_pleccative(&p).unwrap(),selected_sparse_depth(n,&entries,&k,2).unwrap());
        }
        assert!(selected_sparse_depth(11,&[],&I[0],0).is_err());
        assert!(selected_sparse_depth(10,&entries,&I[0],1).is_err());
        assert!(selected_sparse_depth(0,&[(1,1)],&I[0],1).is_err());
        assert!(selected_sparse_depth(2,&[(2,1),(2,1)],&I[0],2).is_err());
    }
}
