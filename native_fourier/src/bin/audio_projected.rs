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
    if a.len()!=3||!matches!(a[1].as_str(),"fit"|"fit-bounded"){return Err("usage: audio_projected prepare RATE N | fit DICTIONARY | fit-bounded DICTIONARY".into());}
    let bounded=a[1]=="fit-bounded";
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
    let mut previous:Option<(Vec<f64>,Vec<f64>,(f64,f64))>=None;
    loop{
        let mut ts=[0u8;8];if input.read(&mut ts[..1])?==0{break;}input.read_exact(&mut ts[1..])?;
        let end=u64::from_le_bytes(ts);
        if end<n as u64||last.map_or(false,|x|end<x||(!bounded&&end==x)){return Err("unordered projection frame".into());}
        let revision=last==Some(end);last=Some(end);
        let mut z=Vec::with_capacity(ROWS);for _ in 0..ROWS{z.push(get_f64(&mut input)?);}
        if bounded{
            let mut hi=Vec::with_capacity(ROWS);for _ in 0..ROWS{hi.push(get_f64(&mut input)?);}
            let mut energy=(get_f64(&mut input)?,get_f64(&mut input)?);
            if z.iter().zip(&hi).any(|(&l,&u)|!l.is_finite()||!u.is_finite()||l<0.||l>u)||
                !energy.0.is_finite()||!energy.1.is_finite()||energy.0<0.||energy.0>energy.1{
                return Err("invalid projection revision".into());
            }
            if revision{
                let (l,u,q)=previous.as_ref().ok_or("missing prior revision")?;
                for j in 0..ROWS{z[j]=z[j].max(l[j]);hi[j]=hi[j].min(u[j]);}
                energy=(energy.0.max(q.0),energy.1.min(q.1));
                if z.iter().zip(&hi).any(|(l,u)|l>u)||energy.0>energy.1{return Err("disjoint projection revisions".into());}
            }
            previous=Some((z.clone(),hi.clone(),energy));
            let mut fits=Vec::new();
            for (j,r) in receivers.iter().enumerate(){
                fits.push(r.fit_bounded(&z[j*NOTES..(j+1)*NOTES],&hi[j*NOTES..(j+1)*NOTES],energy,32,0.1)?);
            }
            let upper=fits.iter().map(|f|f.optimum_upper).fold(f64::INFINITY,f64::min);

            let mut masks=std::collections::BTreeSet::new();
            let mut silence=false;
            let mut named=Vec::new();
            for f in &fits{
                if f.optimum_lower<=upper{
                    let b=dashi_native_fourier::audio_chord_rank::rank_bounded(&f.chroma_lower,&f.chroma_upper,0.3,0.)?;
                    silence|=b.silence_possible;
                    for c in b.candidates{masks.insert(c.mask);named.push((c.root,c.quality,c.mask));}
                }
            }
            named.sort_unstable();named.dedup();
            let determined=(silence&&masks.is_empty())||(!silence&&masks.len()==1);
            let mut priority:Vec<usize>=(0..NOTES).collect();
            priority.sort_by(|&i,&j|{
                let width=|k:usize| (hi[k]-z[k])+(hi[k+NOTES]-z[k+NOTES]);
                width(j).total_cmp(&width(i)).then(i.cmp(&j))
            });
            write!(out,"{{\"end_sample\":{},\"model_mask_determined\":{},\"silence_possible\":{},\"possible_masks\":[",end,determined,silence)?;
            for (i,m) in masks.iter().enumerate(){if i>0{write!(out,",")?;}write!(out,"{}",m)?;}
            write!(out,"],\"chord_candidates\":[")?;
            for (i,(r,q,m)) in named.iter().enumerate(){if i>0{write!(out,",")?;}write!(out,"{{\"root_pc\":{},\"quality\":\"{}\",\"mask\":{}}}",r,q,m)?;}
            write!(out,"],\"pair_priority\":[")?;
            for (i,j) in priority.iter().enumerate(){if i>0{write!(out,",")?;}write!(out,"{}",j)?;}
            // Distinct mask disagreement, not duplicate label counts.
            // Positive baseline preserves acquisition on coupled notes.
            write!(out,"],\"pair_weights\":[")?;
            for j in 0..NOTES{
                let bit=1u16<<((40+j)%12);
                let count=masks.iter().filter(|&&m|m&bit!=0).count() as f64;
                let p=if masks.is_empty(){0.}else{count/masks.len() as f64};
                if j>0{write!(out,",")?;}write!(out,"{}",1.+4.*p*(1.-p))?;
            }
            write!(out,"],\"projection_widths\":[")?;
            for j in 0..ROWS{if j>0{write!(out,",")?;}write!(out,"{}",hi[j]-z[j])?;}
            write!(out,"],\"bounded_model_diagnostics\":[")?;
            for (j,f) in fits.iter().enumerate(){
                if j>0{write!(out,",")?;}
                write!(out,"{{\"family\":{},\"retained\":{},\"optimum_lower\":{},\"optimum_upper\":{},\"gap_upper\":{},\"prediction_radius\":{},\"candidate_chroma\":[",j,f.optimum_lower<=upper,f.optimum_lower,f.optimum_upper,f.gap_upper,f.prediction_radius)?;
                for (i,v) in f.chroma.iter().enumerate(){if i>0{write!(out,",")?;}write!(out,"{}",v)?;}
                write!(out,"]}}")?;
            }
            writeln!(out,"]}}")?;out.flush()?;continue;
        }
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
