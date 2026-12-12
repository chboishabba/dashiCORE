//! Structured sparse Weyl consumers of the same H_r group law as heisenberg.rs.
//! Paper 10: retain phase and translation, compose words before applying.
//! Existing SignedWord dot and Ring.add_monomial are the arithmetic owners.
//! Exact checked integer coefficients; no GPU fallback, no floating promotion.
use crate::{cyclotomic::Ring,packed::SignedWord,reference::Coeff};
use std::collections::BTreeMap;
type R<T> = Result<T,&'static str>;

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct Weyl { pub a:u32, pub b:u32, pub c:u32 }
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum Sector { Plus, Minus }
impl Sector { fn factor(self)->u32 { match self {Self::Plus=>1,Self::Minus=>2} } }

fn dimension(rank:u32)->R<u32>{
    if !(1..=crate::heisenberg::MAX_PAIRS).contains(&rank){return Err("Weyl rank")}
    Ok(3u32.pow(rank))
}
fn validate(g:Weyl,d:u32)->R<()>{
    if g.a>=d||g.b>=d||g.c>=3{Err("Weyl coordinate")}else{Ok(())}
}
fn add(mut a:u32,mut b:u32,d:u32)->u32{
    let(mut p,mut out)=(1,0);
    while p<d{out+=(a%3+b%3)%3*p;a/=3;b/=3;p*=3;}out
}
fn signed(mut x:u32,rank:u32)->R<SignedWord>{
    let(mut support,mut positive)=(0u64,0u64);
    for j in 0..rank{
        let v=x%3;x/=3;
        if v!=0{support|=1u64<<j;}if v==1{positive|=1u64<<j;}
    }
    if x!=0{return Err("unrepresented ternary digits")}
    SignedWord::new(support,positive)
}
fn dot(a:SignedWord,b:SignedWord)->u32{a.dot(b).rem_euclid(3) as u32}

/// g*h: h acts first. Preserve original b_g.a_h central cocycle.
pub fn compose(rank:u32,g:Weyl,h:Weyl)->R<Weyl>{
    let d=dimension(rank)?;validate(g,d)?;validate(h,d)?;
    Ok(Weyl{a:add(g.a,h.a,d),b:add(g.b,h.b,d),
        c:(g.c+h.c+dot(signed(g.b,rank)?,signed(h.a,rank)?))%3})
}
/// Chronological input: first element acts first, last element acts last.
pub fn compile_word(rank:u32,word:&[Weyl])->R<Weyl>{
    dimension(rank)?;
    let mut g=Weyl{a:0,b:0,c:0};
    for &h in word{g=compose(rank,h,g)?;}Ok(g)
}
fn add_shift(r:&Ring,acc:&mut Coeff,z:Coeff,e:u32)->R<()>{
    for (i,v) in z.into_iter().enumerate(){
        if v!=0{r.add_monomial(acc,(e as usize+i)%3,v)?;}
    }
    Ok(())
}
fn multiply_add_shift(r:&Ring,acc:&mut Coeff,x:Coeff,y:Coeff,e:u32)->R<()>{
    // Four coefficient products, reduced by the ORIGINAL Ring producer.
    // No degree-sized temporary or dense representation matrix.
    for (i,a) in x.into_iter().enumerate(){for (j,b) in y.into_iter().enumerate(){
        if a!=0&&b!=0{
            let v=a.checked_mul(b).ok_or("Weyl coefficient overflow")?;
            r.add_monomial(acc,(e as usize+i+j)%3,v)?;
        }
    }}
    Ok(())
}
/// For a SINGLE word (after group-law composition) one gather and phase per
/// state coefficient. Complexity O(word length*rank + d*rank), no d*d block.
pub fn apply_word(rank:u32,sector:Sector,word:&[Weyl],state:&[Coeff])->R<Vec<Coeff>>{
    let d=dimension(rank)?;
    if state.len()!=d as usize{return Err("Weyl state shape")}
    let g=compile_word(rank,word)?;let r=Ring::new(3)?;
    let b=signed(g.b,rank)?;let s=sector.factor();let mut out=vec![[0;2];d as usize];
    for x in 0..d{
        let e=s*(g.c+dot(b,signed(x,rank)?))%3;
        add_shift(&r,&mut out[add(x,g.a,d) as usize],state[x as usize],e)?;
    }
    Ok(out)
}
/// Sparse group-algebra action on one selected Schrödinger sector.
/// Fold central phases on identical (a,b), then discard exact zero rows.
/// The supplied support is explicit: unknown support discovery is NOT free.
pub fn apply_sparse(rank:u32,sector:Sector,terms:&[(Weyl,Coeff)],state:&[Coeff])->R<Vec<Coeff>>{
    let d=dimension(rank)?;
    if state.len()!=d as usize{return Err("Weyl state shape")}
    let r=Ring::new(3)?;let s=sector.factor();
    let mut rows:BTreeMap<(u32,u32),Coeff>=BTreeMap::new();
    for &(g,w) in terms{
        validate(g,d)?;
        add_shift(&r,rows.entry((g.a,g.b)).or_insert([0;2]),w,s*g.c%3)?;
    }
    let xs=(0..d).map(|x|signed(x,rank)).collect::<R<Vec<_>>>()?;
    let mut out=vec![[0;2];d as usize];
    for ((a,b),w) in rows{
        if w==[0;2]{continue}
        let bs=xs[b as usize];
        for x in 0..d{
            let e=s*dot(bs,xs[x as usize])%3;
            multiply_add_shift(&r,&mut out[add(x,a,d) as usize],w,state[x as usize],e)?;
        }
    }
    Ok(out)
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn chronological_word_and_order(){
        let t=Weyl{a:1,b:0,c:0};let m=Weyl{a:0,b:1,c:0};
        for rank in 1..=6{
            let d=dimension(rank).unwrap();
            let x=(0..d).map(|i|[i as i128%7-3,i as i128%5-2]).collect::<Vec<_>>();
            for s in [Sector::Plus,Sector::Minus]{
                let a=apply_word(rank,s,&[t,m],&x).unwrap();
                let b=apply_word(rank,s,&[m],&apply_word(rank,s,&[t],&x).unwrap()).unwrap();
                assert_eq!(a,b);
                assert_ne!(a,apply_word(rank,s,&[m,t],&x).unwrap());
                assert_eq!(a,apply_sparse(rank,s,&[(compile_word(rank,&[t,m]).unwrap(),[1,0])],&x).unwrap());
            }
        }
    }
    #[test]fn central_cancellation_and_refusal(){
        let x=vec![[1,2];3];let g=|c|Weyl{a:1,b:2,c};
        let terms=[(g(0),[1,0]),(g(1),[1,0]),(g(2),[1,0])];
        for s in [Sector::Plus,Sector::Minus]{
            assert_eq!(apply_sparse(1,s,&terms,&x).unwrap(),vec![[0,0];3]);
            assert!(apply_sparse(1,s,&[(g(3),[0,0])],&x).is_err());
            assert!(apply_sparse(1,s,&[(g(0),[i128::MAX,0])],&[[2,0];3]).is_err());
        }
    }
}
