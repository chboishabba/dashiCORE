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
