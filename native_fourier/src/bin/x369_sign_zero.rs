//! Historical interchange only. Packed primitive sign/zero projection;
//! not a model compiler or a replacement for the exact IEEE codec.
use dashi_native_fourier::x369_float_address::{Format,sign_zero_field};
use std::io::{Read,Write};
fn run()->Result<(),Box<dyn std::error::Error>>{
    let a=std::env::args().collect::<Vec<_>>();
    if a.len()!=3{return Err("usage: x369_sign_zero binary32|binary64 coordinate_count".into());}
    let (fmt,bytes)=match a[1].as_str(){
        "binary32"=>(Format::Binary32,4usize),"binary64"=>(Format::Binary64,8usize),
        _=>return Err("unsupported source format".into())
    };
    let n:usize=a[2].parse()?;
    if n==0||n>1<<20{return Err("migration shard width".into());}
    let mut raw=Vec::new();
    std::io::stdin().take((n*bytes+1) as u64).read_to_end(&mut raw)?;
    if raw.len()!=n*bytes{return Err("historical raw length mismatch".into());}
    let words=raw.chunks_exact(bytes).map(|v|{
        let mut w=[0u8;8];w[..bytes].copy_from_slice(v);u64::from_le_bytes(w)
    }).collect::<Vec<_>>();
    let f=sign_zero_field(fmt,&words)?;
    let mut out=std::io::stdout().lock();
    for pair in f.as_words(){for word in pair{out.write_all(&word.to_le_bytes())?;}}
    out.flush()?;Ok(())
}
fn main(){if let Err(e)=run(){eprintln!("{e}");std::process::exit(1);}}
