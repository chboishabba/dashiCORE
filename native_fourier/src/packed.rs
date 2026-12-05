//! Packed support/sign scalar kernels, not general complex FFT arithmetic.
//! Donor: BalancedTritBitFibre and dashiRTX triadic_sign_compact_encode_swar.c
//! a07cf0e00114261825caf34b8e4ba7b962735c29 (dense ABI, NOT locality codec).
#[derive(Clone, Copy, Debug)]
pub struct SignedWord { pub support:u64, pub positive:u64 }
impl SignedWord {
    pub fn new(support:u64,positive:u64)->Result<Self,&'static str>{
        if positive & !support != 0 {return Err("sign on inactive trit");}
        Ok(Self{support,positive})
    }
    /// Exact signed sum within a supplied phase or consumer mask.
    pub fn sum_on(self,mask:u64)->i32{
        let s=self.support&mask;
        2*(self.positive&s).count_ones() as i32-s.count_ones() as i32
    }
    pub fn dot(self,b:Self)->i32{
        let live=self.support&b.support;
        let opposite=(self.positive^b.positive)&live;
        live.count_ones() as i32-2*opposite.count_ones() as i32
    }
    /// A+B*omega for a ternary-valued tensor Fourier coefficient.
    /// Three disjoint phase masks partition the declared valid word.
    pub fn eisenstein(self,phase:[u64;3],valid:u64)->Result<[i32;2],&'static str>{
        if phase[0]&phase[1]!=0 || phase[0]&phase[2]!=0 || phase[1]&phase[2]!=0 ||
            phase[0]|phase[1]|phase[2]!=valid || self.support&!valid!=0 ||
            self.positive&!self.support!=0 {return Err("invalid phase partition");}
        let a=self.sum_on(phase[0]);let b=self.sum_on(phase[1]);let c=self.sum_on(phase[2]);
        Ok([a-c,b-c])
    }
}
/// Literal arithmetic structure of the donor's eight-byte-lane dense ABI.
/// Mask bit2=first, bit1=second, bit0=third. Valid states use gated signs.
pub fn dense_codes(support:u64,positive:u64)->Result<u64,&'static str>{
    const L:u64=0x0101010101010101;
    const VALID:u64=0x0707070707070707;
    if (support|positive)&!VALID!=0 || positive&!support!=0{return Err("invalid packed carrier");}
    let a=(support>>2)&L;let b=(support>>1)&L;let c=support&L;
    let sa=(positive>>2)&L;let sb=(positive>>1)&L;let sc=positive&L;
    let ab=a&b;let ac=a&c;let bc=b&c;let abc=ab&c;
    let base=a+(a<<3)+b+(b<<1)+ab+(ab<<1)+c+ac+bc+abc;
    let sign=sa+(sa&b)+(sa&c)+(sa&b&c)+sb+(sb&c)+sc;
    Ok(base+sign)
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test] fn all_dense_symbols_and_packed_lanes(){
    let mut states=Vec::new();
    for s in 0u64..8{for p in 0u64..8{if p&!s==0{states.push((s,p));}}}
    assert_eq!(states.len(),27);
    for k in 0..27 {let(mut s,mut p,mut want)=(0,0,0);
        for lane in 0..8 {let i=(k+lane*7)%27;s|=states[i].0<<(8*lane);p|=states[i].1<<(8*lane);want|=(i as u64)<<(8*lane);}
        assert_eq!(dense_codes(s,p).unwrap(),want);
    }
 }
 #[test] fn exact_signed_correlation(){
    for a in 0u32..81{for b in 0u32..81{
        let(mut x,mut y)=(a,b);let(mut sx,mut px,mut sy,mut py)=(0,0,0,0);let mut dot=0;
        let mut sums=[0i32;3];let mut masks=[0u64;3];
        for i in 0..4 {let u=(x%3) as i32-1;let v=(y%3) as i32-1;x/=3;y/=3;
            if u!=0{sx|=1<<i;}if u==1{px|=1<<i;}
            if v!=0{sy|=1<<i;}if v==1{py|=1<<i;}
            dot+=u*v;sums[i%3]+=u;masks[i%3]|=1<<i;
        }
        let x=SignedWord::new(sx,px).unwrap();let y=SignedWord::new(sy,py).unwrap();
        assert_eq!(x.dot(y),dot);assert_eq!(x.eisenstein(masks,15).unwrap(),[sums[0]-sums[2],sums[1]-sums[2]]);
    }}
 }
}

// Original locality-preserving codec table (not the dense state ABI).
// dashi_agda scripts/benchmark_ternary_nine_optimal_dilation.py,
// master 57e509d29202b85cbea10964911bd100fa818d81, blob e20adc050eb91dd881abe8bb64b088103e615258.
const LOCALITY:[u16;27]=[22,4,5,16,1,7,18,19,21,14,2,3,8,0,6,24,17,20,11,10,15,13,9,12,28,25,29];
pub fn encode9_locality(trits:[i8;9])->Result<u16,&'static str>{
    let mut out=0u16;
    for block in trits.chunks_exact(3){
        let mut rank=0usize;
        for &t in block {
            if !(-1..=1).contains(&t){return Err("nontrit");}
            rank=rank*3+(t+1) as usize;
        }
        out=(out<<5)|LOCALITY[rank];
    }
    Ok(out)
}
pub fn decode9_locality(code:u16)->Result<[i8;9],&'static str>{
    if code>=1<<15{return Err("outside locality carrier");}
    let mut out=[0i8;9];
    for b in 0..3{
        let c=(code>>(10-5*b))&31;
        let rank=LOCALITY.iter().position(|&v|v==c).ok_or("unused locality code")?;
        for (j,div) in [9,3,1].iter().enumerate(){out[3*b+j]=((rank/ *div)%3) as i8-1;}
    }
    Ok(out)
}
#[cfg(test)]
mod locality_tests{
    use super::*;
    #[test] fn all_original_addresses(){
        let mut seen=std::collections::BTreeSet::new();
        for n in 0..19683u32{let mut a=[0i8;9];let mut q=n;
            for v in a.iter_mut().rev(){*v=(q%3) as i8-1;q/=3;}
            let c=encode9_locality(a).unwrap();
            assert!(seen.insert(c));assert_eq!(decode9_locality(c).unwrap(),a);
            for i in 0..9{if a[i]<1{let mut b=a;b[i]+=1;
                assert!((c^encode9_locality(b).unwrap()).count_ones()<=2);
            }}
        }
        assert_eq!(seen.len(),19683);
        for c in 0..32768u16{assert_eq!(decode9_locality(c).is_ok(),seen.contains(&c));}
    }
}
