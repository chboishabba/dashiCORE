//! Explicit CPU reference ingestion of raw signed LE PCM16 mono.
//! Use a capture/decoder process outside this executable; no microphone
//! permission or recording persistence is acquired by this program.
use std::io::{self,Read,Write};
use dashi_native_fourier::audio_stream::{CpuMagnitude,AcousticStream,HarmonicFamily};
fn main()->Result<(),Box<dyn std::error::Error>>{
    let args:Vec<String>=std::env::args().collect();
    if args.len()!=4{
        return Err("usage: audio_chords RATE FFT_LENGTH HOP < mono-s16le.raw".into());
    }
    let rate:u32=args[1].parse()?;let n:u32=args[2].parse()?;let hop:usize=args[3].parse()?;
    let backend=CpuMagnitude::new(n)?;
    let families=[HarmonicFamily{decay:1.2,fundamental:1.},HarmonicFamily{decay:0.45,fundamental:0.18}];
    let mut a=AcousticStream::new_bank(backend,rate,hop,0,(40u8..=84).collect(),6,&families,32,0.1)?;
    eprintln!("backend={} rate={} window={} hop={} approximate note evidence; not certified chord labels",a.backend_identity(),rate,n,hop);
    let mut input=io::stdin().lock();let mut output=io::BufWriter::new(io::stdout().lock());
    let mut raw=[0u8;8192];let mut carry=None;
    loop{
        let bytes=input.read(&mut raw)?;
        if bytes==0{break;}
        let mut samples=Vec::with_capacity((bytes+1)/2);
        let mut i=0;
        if let Some(lo)=carry.take(){samples.push(i16::from_le_bytes([lo,raw[0]])as f64/32768.);i=1;}
        while i+1<bytes{samples.push(i16::from_le_bytes([raw[i],raw[i+1]])as f64/32768.);i+=2;}
        if i<bytes{carry=Some(raw[i]);}
        a.push_bank(a.next_sample(),&samples,|end,fits|{
            let (family,f)=fits.iter().enumerate().min_by(|a,b|a.1.residual_l2.total_cmp(&b.1.residual_l2)).ok_or("empty bank")?;
            let candidates=dashi_native_fourier::audio_chord_rank::rank(&f.chroma,0.3,0.,0.,None)?;
            write!(output,"{{\"end_sample\":{},\"residual_l2\":{},\"kkt\":{},\"bass_candidate\":",end,f.residual_l2,f.projected_gradient_inf).map_err(|_|"output error")?;
            match f.bass_candidate{Some(p)=>write!(output,"{}",p),None=>write!(output,"null")}.map_err(|_|"output error")?;
            write!(output,",\"dual_gap\":{},\"dual_violation\":{},\"chroma\":[",f.dual_gap,f.dual_violation).map_err(|_|"output error")?;
            for (i,v) in f.chroma.iter().enumerate(){if i>0{write!(output,",").map_err(|_|"output error")?;}write!(output,"{}",v).map_err(|_|"output error")?;}
            write!(output,"],\"notes\":[").map_err(|_|"output error")?;
            for (i,(p,v)) in f.note_amplitudes.iter().enumerate(){if i>0{write!(output,",").map_err(|_|"output error")?;}write!(output,"[{},{}]",p,v).map_err(|_|"output error")?;}
            write!(output,"],\"selected_family\":{},\"family_residuals\":[",family).map_err(|_|"output error")?;
            for (i,fit) in fits.iter().enumerate(){if i>0{write!(output,",").map_err(|_|"output error")?;}write!(output,"{}",fit.residual_l2).map_err(|_|"output error")?;}
            write!(output,"],\"chord_candidates\":[").map_err(|_|"output error")?;
            for (i,c) in candidates.iter().enumerate(){if i>0{write!(output,",").map_err(|_|"output error")?;}
                write!(output,"{{\"root_pc\":{},\"quality\":\"{}\",\"mask\":{},\"cost\":{}}}",c.root,c.quality,c.mask,c.cost).map_err(|_|"output error")?;}
            writeln!(output,"]}}").map_err(|_|"output error")?;output.flush().map_err(|_|"output error")?;
            Ok(())
        })?;
    }
    if carry.is_some(){return Err("truncated PCM sample".into());}
    output.flush()?;Ok(())
}
