//! Exact serialized FP64 dictionary and projected-frame transport.
//! No device access, no fallback, no physical calibration claim.
use std::io::{self,Read,Write};
use std::fs::File;
use dashi_native_fourier::audio::{HarmonicReceiver,Projection};
use dashi_native_fourier::audio_stream::{AcousticStream,CpuMagnitude,HarmonicFamily};
use dashi_native_fourier::audio_chord_rank::rank;
const MAGIC:&[u8;8]=b"DASHIA01";
const ROWS:usize=90;
const NOTES:usize=45;
fn get_u32(r:&mut impl Read)->io::Result<u32>{let mut a=[0;4];r.read_exact(&mut a)?;Ok(u32::from_le_bytes(a))}
fn get_f64(r:&mut impl Read)->io::Result<f64>{let mut a=[0;8];r.read_exact(&mut a)?;Ok(f64::from_le_bytes(a))}
fn config(rate:u32,n:u32)->Result<(),&'static str>{
    if !(8000..=192000).contains(&rate)||!(4..=65536).contains(&n)||n%2!=0{return Err("invalid audio config");}
    Ok(())
}
fn main()->Result<(),Box<dyn std::error::Error>>{
    let a:Vec<_>=std::env::args().collect();
    if a.len()==4 && a[1]=="prepare"{
        let rate:u32=a[2].parse()?;let n:u32=a[3].parse()?;config(rate,n)?;
        let families=[HarmonicFamily{decay:1.2,fundamental:1.},HarmonicFamily{decay:0.45,fundamental:0.18}];
        let b=AcousticStream::new_bank(CpuMagnitude::new(n)?,rate,n as usize,0,(40..=84).collect(),6,&families,32,0.1)?;
        let mut w=io::BufWriter::new(io::stdout().lock());
        w.write_all(MAGIC)?;w.write_all(&rate.to_le_bytes())?;w.write_all(&n.to_le_bytes())?;
        for r in b.receivers(){for row in r.normalized_columns(){for v in row{w.write_all(&v.to_le_bytes())?;}}}
        w.flush()?;return Ok(());
    }
    if a.len()!=3||a[1]!="fit"{return Err("usage: audio_projected prepare RATE N | fit DICTIONARY".into());}
    let mut f=io::BufReader::new(File::open(&a[2])?);
    let mut magic=[0;8];f.read_exact(&mut magic)?;if &magic!=MAGIC{return Err("invalid dictionary magic".into());}
    let rate=get_u32(&mut f)?;let n=get_u32(&mut f)?;config(rate,n)?;
    let bins=n as usize/2+1;let mut receivers=Vec::new();
    for _ in 0..2{
        let mut cols=Vec::new();
        for _ in 0..NOTES{let mut row=Vec::with_capacity(bins);for _ in 0..bins{row.push(get_f64(&mut f)?);}cols.push(row);}
        receivers.push(HarmonicReceiver::from_normalized((40..=84).collect(),cols)?);
    }
    if f.read(&mut [0u8;1])?!=0{return Err("dictionary trailing bytes".into());}
    let mut input=io::stdin().lock();let mut out=io::BufWriter::new(io::stdout().lock());
    let mut last=None;
    loop{
        let mut ts=[0u8;8];if input.read(&mut ts[..1])?==0{break;}input.read_exact(&mut ts[1..])?;
        let end=u64::from_le_bytes(ts);
        if end<n as u64||last.map_or(false,|x|end<=x){return Err("unordered projection frame".into());}last=Some(end);
        let mut z=Vec::with_capacity(ROWS);for _ in 0..ROWS{z.push(get_f64(&mut input)?);}
        let energy=get_f64(&mut input)?;
        let mut fits=Vec::new();
        for (j,r) in receivers.iter().enumerate(){
            fits.push(r.fit_projected(&Projection{z:z[j*NOTES..(j+1)*NOTES].to_vec(),energy},32,0.1)?);
        }
        let (family,fit)=fits.iter().enumerate().min_by(|a,b|a.1.residual_l2.total_cmp(&b.1.residual_l2)).ok_or("empty fits")?;
        let candidates=rank(&fit.chroma,0.3,0.,0.,None)?;
        write!(out,"{{\"end_sample\":{},\"selected_family\":{},\"residual_l2\":{},\"dual_gap\":{},\"kkt\":{},\"dual_violation\":{},\"family_residuals\":[{},{}],\"bass_candidate\":",end,family,fit.residual_l2,fit.dual_gap,fit.projected_gradient_inf,fit.dual_violation,fits[0].residual_l2,fits[1].residual_l2)?;
        match fit.bass_candidate{Some(p)=>write!(out,"{}",p)?,None=>write!(out,"null")?}
        write!(out,",\"chroma\":[")?;
        for (i,v) in fit.chroma.iter().enumerate(){if i>0{write!(out,",")?;}write!(out,"{}",v)?;}
        write!(out,"],\"notes\":[")?;
        for (i,(p,v)) in fit.note_amplitudes.iter().enumerate(){if i>0{write!(out,",")?;}write!(out,"[{},{}]",p,v)?;}
        write!(out,"],\"chord_candidates\":[")?;
        for (i,c) in candidates.iter().enumerate(){if i>0{write!(out,",")?;}write!(out,"{{\"root_pc\":{},\"quality\":\"{}\",\"mask\":{},\"cost\":{}}}",c.root,c.quality,c.mask,c.cost)?;}
        writeln!(out,"]}}")?;out.flush()?;
    }
    Ok(())
}
