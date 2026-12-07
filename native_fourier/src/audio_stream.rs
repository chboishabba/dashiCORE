//! Bounded, causal PCM windows and acoustic magnitude execution.
//! Uses the original Plan/gather/Stage/roots64. CPU is an explicit
//! reference backend, not a hidden Vulkan fallback.
use crate::{Plan,Weights,choose_radices};
use crate::audio::{HarmonicReceiver,Fit};
pub trait MagnitudeBackend {
    fn len(&self)->usize;
    fn identity(&self)->&'static str;
    fn magnitude(&mut self, windowed:&[f64])->Result<Vec<f64>,&'static str>;
}
pub struct CpuMagnitude {
    plan:Plan, roots:Vec<[f64;2]>, a:Vec<[f64;2]>, b:Vec<[f64;2]>,
    logical_n:usize, real_roots:Option<Vec<[f64;2]>>,
}
impl CpuMagnitude {
    pub fn new(n:u32)->Result<Self,&'static str>{
        if !(2..=65536).contains(&n){return Err("audio FFT length");}
        let real_roots=if n%2==0{Some(crate::audio_real_fft::roots(n as usize)?)}else{None};
        let logical_n=n as usize;
        let n=if real_roots.is_some(){n/2}else{n};
        let rs=choose_radices(n,Weights{arithmetic:1,movement:1,dispatch:0})?;
        let plan=Plan::new(n,&rs,false)?;
        let roots=plan.roots64();
        Ok(Self{plan,roots,a:vec![[0.;2];n as usize],b:vec![[0.;2];n as usize],logical_n,real_roots})
    }
    pub fn complex_spectrum(&mut self,x:&[f64])->Result<Vec<[f64;2]>,&'static str>{
        if x.len()!=self.len() || x.iter().any(|v|!v.is_finite()){return Err("invalid FFT input");}
        for (i,&j) in self.plan.gather.iter().enumerate(){let j=j as usize;
            self.a[i]=if self.real_roots.is_some(){[x[2*j],x[2*j+1]]}else{[x[j],0.]};}
        let n=self.plan.n as usize;
        for s in &self.plan.stages{
            let span=s.span as usize;let radix=s.radix as usize;let m=span/radix;
            for i in 0..n{
                let base=i/span*span;let k=i%span;
                let (mut re,mut im)=(0.,0.);
                for j in 0..radix{
                    let v=self.a[base+j*m+k%m];
                    let w=self.roots[(j*k*(n/span))%n];
                    re+=v[0]*w[0]-v[1]*w[1];im+=v[0]*w[1]+v[1]*w[0];
                }
                self.b[i]=[re,im];
            }
            std::mem::swap(&mut self.a,&mut self.b);
        }
        if let Some(roots)=&self.real_roots{return crate::audio_real_fft::unpack(&self.a,roots);}
        let out=self.a[..=n/2].to_vec();
        if out.iter().any(|v|v.iter().any(|x|!x.is_finite())){return Err("FFT overflow");}
        Ok(out)
    }
}
impl MagnitudeBackend for CpuMagnitude {
    fn len(&self)->usize{self.logical_n}
    fn identity(&self)->&'static str{if self.real_roots.is_some(){"cpu-plan-packed-real-f64"}else{"cpu-plan-f64"}}
    fn magnitude(&mut self,x:&[f64])->Result<Vec<f64>,&'static str>{
        let out:Vec<f64>=self.complex_spectrum(x)?.iter().map(|v|v[0].hypot(v[1])).collect();
        if out.iter().any(|v|!v.is_finite()){return Err("FFT overflow");}
        Ok(out)
    }
}
/// Exclusive sample-index timestamps: a frame ending at e covers [e-N,e).
/// No automatic padding, reordering, gap repair or partial-frame emission.
pub struct PcmWindows {
    ring:Vec<f64>, scratch:Vec<f64>, window:Vec<f64>,
    hop:usize, write:usize, filled:usize, next:u64, until:usize, poisoned:bool,
}
impl PcmWindows {
    pub fn new(n:usize,hop:usize,start:u64)->Result<Self,&'static str>{
        if !(2..=65536).contains(&n) || hop==0 || hop>n{return Err("window or hop size");}
        let window=(0..n).map(|i|0.5-0.5*(std::f64::consts::TAU*i as f64/(n-1) as f64).cos()).collect();
        Ok(Self{ring:vec![0.;n],scratch:vec![0.;n],window,hop,write:0,filled:0,next:start,until:n,poisoned:false})
    }
    pub fn next_sample(&self)->u64{self.next}
    /// Explicit discontinuity handling. Old window state is discarded.
    pub fn reset(&mut self,start:u64){
        self.ring.fill(0.);self.scratch.fill(0.);self.write=0;self.filled=0;
        self.next=start;self.until=self.ring.len();self.poisoned=false;
    }
    pub fn push<F>(&mut self,start:u64,samples:&[f64],mut emit:F)->Result<(),&'static str>
    where F:FnMut(u64,&[f64])->Result<(),&'static str>{
        if self.poisoned{return Err("stream poisoned; explicit reset required");}
        if start!=self.next{return Err("PCM discontinuity");}
        if samples.len()>1_048_576 || self.next.checked_add(samples.len() as u64).is_none()
            || samples.iter().any(|v|!v.is_finite() || v.abs()>1.0){
            return Err("invalid PCM chunk");
        }
        let n=self.ring.len();
        for &v in samples{
            self.ring[self.write]=v;self.write=(self.write+1)%n;
            self.filled=(self.filled+1).min(n);self.next+=1;self.until-=1;
            if self.until==0{
                debug_assert_eq!(self.filled,n);
                for i in 0..n{self.scratch[i]=self.ring[(self.write+i)%n]*self.window[i];}
                self.until=self.hop;
                if let Err(e)=emit(self.next,&self.scratch){self.poisoned=true;return Err(e);}
            }
        }
        Ok(())
    }
}
/// Same window/backend used for dictionary and observation. Fixed harmonic
/// family, not a learned or universally calibrated physical instrument model.
#[derive(Clone,Copy,Debug)]
pub struct HarmonicFamily {pub decay:f64,pub fundamental:f64}
pub struct AcousticStream<B:MagnitudeBackend>{
    backend:B, receivers:Vec<HarmonicReceiver>, pcm:PcmWindows,
    sweeps:usize, bass_fraction:f64,
}
impl<B:MagnitudeBackend> AcousticStream<B>{
    pub fn new(backend:B,rate:u32,hop:usize,start:u64,notes:Vec<u8>,
               harmonics:usize,decay:f64,sweeps:usize,bass_fraction:f64)
               ->Result<Self,&'static str>{
        Self::new_bank(backend,rate,hop,start,notes,harmonics,&[HarmonicFamily{decay,fundamental:1.}],sweeps,bass_fraction)
    }
    pub fn new_bank(mut backend:B,rate:u32,hop:usize,start:u64,notes:Vec<u8>,harmonics:usize,
                    families:&[HarmonicFamily],sweeps:usize,bass_fraction:f64)->Result<Self,&'static str>{
        let n=backend.len();
        if !(8000..=192000).contains(&rate) || notes.is_empty() || notes.len()>128
            || notes.iter().any(|&p|p>127) || notes.windows(2).any(|w|w[0]>=w[1])
            || !(1..=16).contains(&harmonics) || families.is_empty() || families.len()>4
            || families.iter().any(|f| !f.decay.is_finite() || f.decay<0. || f.decay>4. || !f.fundamental.is_finite() || f.fundamental<=0. || f.fundamental>1.)
            || (n/2+1).checked_mul(notes.len()).and_then(|x|x.checked_mul(families.len())).map_or(true,|x|x>8_388_736)
            || !(1..=256).contains(&sweeps) || !bass_fraction.is_finite()
            || bass_fraction<=0. || bass_fraction>1. {
            return Err("invalid acoustic configuration");
        }
        let pcm=PcmWindows::new(n,hop,start)?;
        let mut receivers=Vec::with_capacity(families.len());
        let mut fixture=vec![0.;n];
        for family in families{
        let mut columns=Vec::with_capacity(notes.len());
        for &p in &notes{
            let f=440.*2f64.powf((p as f64-69.)/12.);
            if f>=rate as f64/2.{return Err("fundamental outside Nyquist");}
            fixture.fill(0.);
            for h in 1..=harmonics{
                if f*h as f64>=rate as f64/2.{break;}
                let w=std::f64::consts::TAU*f*h as f64/rate as f64;
                let amp=(h as f64).powf(-family.decay)*if h==1{family.fundamental}else{1.};
                for i in 0..n{fixture[i]+=amp*(w*i as f64).cos()*pcm.window[i];}
            }
            let col=backend.magnitude(&fixture)?;
            if col.len()!=n/2+1{return Err("backend spectrum shape");}
            columns.push(col);
        }
        receivers.push(HarmonicReceiver::new(notes.clone(),columns)?);
        }
        Ok(Self{backend,receivers,pcm,sweeps,bass_fraction})
    }
    pub fn receivers(&self)->&[HarmonicReceiver]{&self.receivers}
    pub fn backend_identity(&self)->&'static str{self.backend.identity()}
    pub fn next_sample(&self)->u64{self.pcm.next_sample()}
    pub fn reset(&mut self,start:u64){self.pcm.reset(start);}
    pub fn push<F>(&mut self,start:u64,samples:&[f64],mut emit:F)->Result<(),&'static str>
    where F:FnMut(u64,Fit)->Result<(),&'static str>{
        if self.receivers.len()!=1{return Err("use push_bank for multiple harmonic families");}
        self.push_bank(start,samples,|end,mut fits|emit(end,fits.pop().ok_or("empty bank")?))
    }
    pub fn push_bank<F>(&mut self,start:u64,samples:&[f64],mut emit:F)->Result<(),&'static str>
    where F:FnMut(u64,Vec<Fit>)->Result<(),&'static str>{
        let (b,rs)=(&mut self.backend,&self.receivers);
        let sweeps=self.sweeps;let fraction=self.bass_fraction;
        self.pcm.push(start,samples,|end,x|{
            let y=b.magnitude(x)?;
            let fits=rs.iter().map(|r|r.fit(&y,sweeps,fraction)).collect::<Result<Vec<_>,_>>()?;
            emit(end,fits)
        })
    }
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn causal_chunks_and_reset(){
        let mut p=PcmWindows::new(8,3,100).unwrap();let mut seen=vec![];
        p.push(100,&[0.;5],|_,_|panic!("early frame")).unwrap();
        p.push(105,&[0.;9],|t,_|{seen.push(t);Ok(())}).unwrap();
        assert_eq!(seen,vec![108,111,114]);
        assert!(p.push(115,&[0.],|_,_|Ok(())).is_err());
        p.reset(200);
        assert!(p.push(200,&[0.;8],|_,_|Err("consumer failed")).is_err());
        assert!(p.push(208,&[0.],|_,_|Ok(())).is_err());
        p.reset(208);
        assert!(p.push(208,&[f64::NAN],|_,_|Ok(())).is_err());
    }
    #[test]fn original_plan_against_direct_dft(){
        for n in [2,6,8,12,18,27,48]{
            let mut b=CpuMagnitude::new(n).unwrap();
            let x:Vec<f64>=(0..n).map(|i|((i*7+3)%11)as f64-5.).collect();
            let y=b.complex_spectrum(&x).unwrap();
            for k in 0..=n as usize/2{
                let (mut re,mut im)=(0.,0.);
                for (i,&v) in x.iter().enumerate(){
                    let a=-std::f64::consts::TAU*(i*k)as f64/n as f64;
                    re+=v*a.cos();im+=v*a.sin();
                }
                assert!((y[k][0]-re).abs()<1e-9 && (y[k][1]-im).abs()<1e-9);
            }
        }
    }
    #[test]fn real_window_silence(){
        let b=CpuMagnitude::new(1024).unwrap();
        let mut a=AcousticStream::new(b,8000,256,0,vec![60,64,67],3,1.,32,0.1).unwrap();
        let mut seen=0;
        a.push(0,&[0.;1280],|_,f|{assert_eq!(f.bass_candidate,None);
            assert_eq!(f.residual_l2,0.);seen+=1;Ok(())}).unwrap();
        assert_eq!(seen,2);
    }
}
