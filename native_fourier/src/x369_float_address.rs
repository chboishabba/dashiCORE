//! Exact IEEE address chart transported to the existing packed trit Field.
//! Donors: BinaryFloatingPoint.ExactDyadic / SignedScale, the radix-scaled
//! Tekum bridge, and BalancedTritBitFibre. This is representation transport,
//! not a lossy quantizer, ternary floating ALU, or claim of compression.
use crate::x369::Field;

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum Format{Binary32,Binary64}
impl Format{
    fn parts(self)->(u32,u32,i32){match self{Self::Binary32=>(8,23,127),Self::Binary64=>(11,52,1023)}}
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum ExactValue{
    Finite{negative:bool,significand:u64,scale:i32},
    Infinity{negative:bool},
    NaN{negative:bool,payload:u64},
}
/// Deliberately lossy historical migration. Separate from exact address
/// transport and its strict primitive inverse. Both signed zeros map to 0;
/// every nonzero finite value, including a subnormal, maps to its sign.
/// NaNs and infinities are not admissible learned relationships.
pub fn sign_zero_word(format:Format,raw:u64)->Result<i8,&'static str>{
    let (e,f,_)=format.parts();
    let top=e+f;
    if top<63 && raw>>(top+1)!=0{return Err("noncanonical binary32 word");}
    let exponent=(raw>>f)&((1u64<<e)-1);
    let fraction=raw&((1u64<<f)-1);
    if exponent==(1u64<<e)-1{return Err("nonfinite historical coefficient");}
    if exponent==0&&fraction==0{return Ok(0);}
    Ok(if raw>>top==0{1}else{-1})
}
pub fn sign_zero_field(format:Format,raw:&[u64])->Result<Field,&'static str>{
    let values=raw.iter().map(|&v|sign_zero_word(format,v)).collect::<Result<Vec<_>,_>>()?;
    Field::from_trits(&values)
}

/// Fixed trit depths for centered unsigned fields (not a global common denominator).
fn depth(bits:u32)->usize{
    let mut count=0;let mut capacity=1u64;
    while capacity < (1u64<<bits){capacity*=3;count+=1;}
    count
}
fn encode_unsigned(values:&[u64],bits:u32)->Result<Vec<Field>,&'static str>{
    let mut n=values.iter().map(|&v|v as i64-(1i64<<(bits-1))).collect::<Vec<_>>();
    let mut out=Vec::new();
    for _ in 0..depth(bits){
        let d=n.iter().map(|&x|((x+1).rem_euclid(3)-1) as i8).collect::<Vec<_>>();
        for (x,&v) in n.iter_mut().zip(&d){*x=(*x-v as i64)/3;}
        out.push(Field::from_trits(&d)?);
    }
    if n.iter().any(|&v|v!=0){return Err("address capacity");}
    Ok(out)
}
fn decode_unsigned(planes:&[Field],width:usize,bits:u32)->Result<Vec<u64>,&'static str>{
    if planes.len()!=depth(bits)||planes.iter().any(|p|p.width()!=width){return Err("address shape");}
    let mut n=vec![0i64;width];
    for p in planes.iter().rev(){
        for (x,d) in n.iter_mut().zip(p.trits()){*x=3*(*x)+d as i64;}
    }
    n.into_iter().map(|v|{
        let u=v+(1i64<<(bits-1));
        if u<0||u>=(1i64<<bits){Err("uninhabited IEEE address")}else{Ok(u as u64)}
    }).collect()
}
#[derive(Clone,Debug)]
pub struct FloatAddressBank{
    pub format:Format,
    /// -1 for negative, +1 for positive, including signed zero and NaN.
    pub orientation:Field,
    pub scale_address:Vec<Field>,
    pub fraction_address:Vec<Field>,
}
impl FloatAddressBank{
    /// Input is raw source bits (zero-extended for binary32). Never execute
    /// a floating instruction; preserve even signaling NaN payload bits.
    pub fn from_bits(format:Format,raw:&[u64])->Result<Self,&'static str>{
        if raw.is_empty()||raw.len()>1<<20{return Err("address bank width");}
        let (e,f,_)=format.parts();let top=e+f;
        if top<63 && raw.iter().any(|&v|v>>(top+1)!=0){return Err("noncanonical binary32 word");}
        let s=raw.iter().map(|&v|if v>>top==0{1}else{-1}).collect::<Vec<_>>();
        let ex=raw.iter().map(|&v|(v>>f)&((1u64<<e)-1)).collect::<Vec<_>>();
        let fr=raw.iter().map(|&v|v&((1u64<<f)-1)).collect::<Vec<_>>();
        Ok(Self{format,orientation:Field::from_trits(&s)?,
            scale_address:encode_unsigned(&ex,e)?,fraction_address:encode_unsigned(&fr,f)?})
    }
    pub fn to_bits(&self)->Result<Vec<u64>,&'static str>{
        let (e,f,_)=self.format.parts();let n=self.orientation.width();
        let sign=self.orientation.trits();
        if sign.iter().any(|&v|v==0){return Err("uninhabited IEEE orientation");}
        let ex=decode_unsigned(&self.scale_address,n,e)?;
        let fr=decode_unsigned(&self.fraction_address,n,f)?;
        Ok(sign.into_iter().zip(ex).zip(fr).map(|((s,a),b)|
            ((s<0) as u64)<<(e+f)|a<<f|b).collect())
    }
    pub fn exact_values(&self)->Result<Vec<ExactValue>,&'static str>{
        let (e,f,bias)=self.format.parts();
        Ok(self.to_bits()?.into_iter().map(|v|{
            let negative=v>>(e+f)!=0;
            let exp=(v>>f)&((1u64<<e)-1);
            let fraction=v&((1u64<<f)-1);
            if exp==(1u64<<e)-1{
                if fraction==0{ExactValue::Infinity{negative}}
                else{ExactValue::NaN{negative,payload:fraction}}
            }else if exp==0{
                ExactValue::Finite{negative,significand:fraction,scale:1-bias-f as i32}
            }else{
                ExactValue::Finite{negative,significand:(1u64<<f)+fraction,scale:exp as i32-bias-f as i32}
            }
        }).collect())
    }
    /// Exact original primitive embedding into the binary comparator chart.
    /// Canonical zero is +0; no float instruction or tolerance.
    pub fn from_trit_field(format:Format,field:&Field)->Result<Self,&'static str>{
        let (e,f,bias)=format.parts();let one=(bias as u64)<<f;
        let raw=field.trits().into_iter().map(|v|match v{
            -1=>one|(1u64<<(e+f)),0=>0,1=>one,_=>unreachable!()
        }).collect::<Vec<_>>();
        Self::from_bits(format,&raw)
    }
    /// Strict inverse on the primitive image. The full address bank remains
    /// the lossless fallback for signed zero and all nonprimitive values.
    pub fn to_trit_field(&self)->Result<Field,&'static str>{
        let (e,f,bias)=self.format.parts();let one=(bias as u64)<<f;
        let neg=one|(1u64<<(e+f));
        let xs=self.to_bits()?.into_iter().map(|v|{
            if v==0{Ok(0)}else if v==one{Ok(1)}else if v==neg{Ok(-1)}
            else{Err("outside canonical primitive trit image")}
        }).collect::<Result<Vec<_>,_>>()?;
        Field::from_trits(&xs)
    }
    pub fn plane_count(&self)->usize{1+self.scale_address.len()+self.fraction_address.len()}
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn raw_roundtrip_and_exact_semantics(){
        for (fmt,words,count) in [
            (Format::Binary32,vec![0,0x80000000,1,0x00800000,0x3f800000,0x7f7fffff,0x7f800000,0xff800000,0x7f800001,0xffc00042],22),
            (Format::Binary64,vec![0,0x8000000000000000,1,0x0010000000000000,0x3ff0000000000000,0x7fefffffffffffff,0x7ff0000000000000,0xfff0000000000000,0x7ff0000000000001,0xfff8000000000042],41)]{
            let b=FloatAddressBank::from_bits(fmt,&words).unwrap();
            assert_eq!(b.to_bits().unwrap(),words);assert_eq!(b.plane_count(),count);
            let a=b.exact_values().unwrap();let (_,f,bias)=fmt.parts();
            assert_eq!(a[1],ExactValue::Finite{negative:true,significand:0,scale:1-bias-f as i32});
            assert_eq!(a[2],ExactValue::Finite{negative:false,significand:1,scale:1-bias-f as i32});
            assert_eq!(a[4],ExactValue::Finite{negative:false,significand:1u64<<f,scale:-(f as i32)});
            assert_eq!(a[6],ExactValue::Infinity{negative:false});
            assert_eq!(a[8],ExactValue::NaN{negative:false,payload:1});
        }
    }
    #[test]
    fn primitive_float_square(){
        let f=Field::from_trits(&(0..384).map(|i|(i%3) as i8-1).collect::<Vec<_>>()).unwrap();
        for format in [Format::Binary32,Format::Binary64]{
            let b=FloatAddressBank::from_trit_field(format,&f).unwrap();
            assert_eq!(b.to_trit_field().unwrap(),f);
            let (e,k,_)=format.parts();
            let z=FloatAddressBank::from_bits(format,&[1u64<<(e+k)]).unwrap();
            assert!(z.to_trit_field().is_err());
            assert_eq!(z.to_bits().unwrap(),vec![1u64<<(e+k)]);
        }
    }
    #[test]
    fn mixed_scales_and_tail(){
        let mut state=1u64;
        for n in [1,31,32,33,65,384]{
            let raw=(0..n).map(|_|{state=state.wrapping_mul(6364136223846793005).wrapping_add(1);state}).collect::<Vec<_>>();
            for fmt in [Format::Binary32,Format::Binary64]{
                let words=raw.iter().map(|&v|if fmt==Format::Binary32{v&0xffffffff}else{v}).collect::<Vec<_>>();
                let mut b=FloatAddressBank::from_bits(fmt,&words).unwrap();
                assert_eq!(b.to_bits().unwrap(),words);
                b.orientation=Field::from_trits(&vec![0;n]).unwrap();
                assert!(b.to_bits().is_err());
            }
        }
        assert!(FloatAddressBank::from_bits(Format::Binary32,&[1u64<<32]).is_err());
    }
    #[test]
    fn historical_sign_zero_is_not_exact_inverse(){
        for (format,words) in [
            (Format::Binary32,vec![0,0x80000000,1,0x80000001,0x7f7fffff,0xff7fffff,0x3f000000]),
            (Format::Binary64,vec![0,0x8000000000000000,1,0x8000000000000001,0x7fefffffffffffff,0xffefffffffffffff,0x3fe0000000000000])]{
            let s=sign_zero_field(format,&words).unwrap();
            assert_eq!(s.trits(),vec![0,0,1,-1,1,-1,1]);
            assert_eq!(FloatAddressBank::from_bits(format,&words).unwrap().to_bits().unwrap(),words);
        }
        for (format,word) in [(Format::Binary32,0x7f800000),(Format::Binary32,0xffc00001),
            (Format::Binary64,0x7ff0000000000000),(Format::Binary64,0xfff0000000000001),
            (Format::Binary32,1u64<<32)]{
            assert!(sign_zero_word(format,word).is_err());
        }
    }

}
