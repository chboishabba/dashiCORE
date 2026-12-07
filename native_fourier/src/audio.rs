//! JMD/DASHI downstream acoustic spectrum receiver.
//! Classical harmonic dictionaries and NNLS retain attribution.
//! Input is magnitude (not power) of a declared windowed real FFT.
//! No FFT, audio device, instrument identity, GPU fallback or root inference here.
#[derive(Clone,Debug)]
pub struct Projection {pub z:Vec<f64>,pub energy:f64}

#[derive(Debug)]
pub struct BoundedFit {
    pub note_amplitudes:Vec<(u8,f64)>,
    pub chroma:[f64;12],
    pub bass_candidate:Option<u8>,
    pub optimum_lower:f64,
    pub optimum_upper:f64,
    pub gap_upper:f64,
    pub prediction_radius:f64,
    /// Outer bounds on every optimal coefficient under the admitted model.
    pub chroma_lower:[f64;12],
    pub chroma_upper:[f64;12],
}
pub struct HarmonicReceiver {
    bins: usize,
    notes: Vec<u8>,
    columns: Vec<Vec<f64>>,
    gram: Vec<Vec<f64>>,
    mass: Vec<f64>,
    strong_lower: Option<f64>,
}
#[derive(Debug)]
pub struct Fit {
    pub note_amplitudes: Vec<(u8, f64)>,
    pub chroma: [f64; 12],
    pub bass_candidate: Option<u8>,
    pub residual_l2: f64,
    pub projected_gradient_inf: f64,
    /// Approximate primal-dual gap (floating-point diagnostic, not certified).
    pub dual_gap: f64,
    pub dual_violation: f64,
}
impl HarmonicReceiver {
    /// Caller supplies window/tuning/instrument matched magnitude columns.
    /// Columns are normalized here; returned amplitudes are in that basis.
    pub fn new(notes: Vec<u8>, columns: Vec<Vec<f64>>) -> Result<Self, &'static str> {
        Self::construct(notes,columns,false)
    }
    /// Reuse an exact exported normalized dictionary, without rescaling.
    pub fn from_normalized(notes:Vec<u8>,columns:Vec<Vec<f64>>)->Result<Self,&'static str>{
        Self::construct(notes,columns,true)
    }
    pub fn normalized_columns(&self)->&[Vec<f64>]{&self.columns}
    fn construct(notes:Vec<u8>, mut columns:Vec<Vec<f64>>, normalized:bool)->Result<Self,&'static str>{
        let n=notes.len();
        if n==0 || n>128 || n!=columns.len() || notes.iter().any(|&p| p>127)
            || notes.windows(2).any(|w| w[0]>=w[1]) {return Err("invalid note axis");}
        let bins=columns[0].len();
        if bins==0 || bins>65537 || n.checked_mul(bins).map_or(true, |v|v>8_388_736) {
            return Err("dictionary budget");}
        for c in &mut columns {
            if c.len()!=bins || c.iter().any(|v| !v.is_finite() || *v<0.0) {return Err("invalid column");}
            let norm=c.iter().map(|v|v*v).sum::<f64>().sqrt();
            if !norm.is_finite() || norm<=0.0 {return Err("invalid column norm");}
            if normalized {
                if (norm-1.).abs()>1e-12{return Err("dictionary not normalized");}
            }else{for v in c {*v/=norm;}}
        }
        let gram:Vec<Vec<f64>>=columns.iter().map(|a|columns.iter().map(|b|a.iter().zip(b).map(|(x,y)|x*y).sum()).collect()).collect();
        let mass=columns.iter().map(|c|c.iter().sum()).collect();
        let strong_lower=strong_convexity_lower(&gram);
        Ok(Self{bins,notes,columns,gram,mass,strong_lower})
    }
    /// Bounded cyclic coordinate descent, nonnegative magnitude model.
    /// Reports residual and KKT diagnostic, never asserts converged by iteration count.
    pub fn fit(&self, spectrum:&[f64], sweeps:usize, bass_fraction:f64) -> Result<Fit,&'static str> {
        if spectrum.len()!=self.bins || spectrum.iter().any(|v|!v.is_finite() || *v<0.0)
            || !(1..=256).contains(&sweeps) || !bass_fraction.is_finite()
            || bass_fraction<=0.0 || bass_fraction>1.0 {return Err("invalid fit input");}
        let z:Vec<f64>=self.columns.iter().map(|c|c.iter().zip(spectrum).map(|(a,b)|a*b).sum()).collect();
        if z.iter().any(|v|!v.is_finite()){return Err("projection overflow");}
        let x=self.solve_z(&z,sweeps)?;
        let (chroma,bass)=self.summarize(&x,bass_fraction);
        let mut rem=spectrum.to_vec();
        for (c,&a) in self.columns.iter().zip(&x) {for (r,&v) in rem.iter_mut().zip(c){*r-=a*v;}}
        let residual_l2=rem.iter().map(|v|v*v).sum::<f64>().sqrt();
        // A nonnegative dictionary permits a common negative shift of the
        // residual into the dual cone A^T u <= 0. Direct dots avoid relying
        // on cancellation in Gram objective evaluation.
        let mut shift=0.0f64;
        for c in &self.columns {
            let total=c.iter().sum::<f64>();
            let dot=c.iter().zip(&rem).map(|(a,b)|a*b).sum::<f64>();
            shift=shift.max(dot/total);
        }
        let dual:Vec<f64>=rem.iter().map(|v|v-shift).collect();
        let dual_value=dual.iter().zip(spectrum).map(|(u,y)|u*y-0.5*u*u).sum::<f64>();
        let dual_gap=0.5*residual_l2*residual_l2-dual_value;
        let dual_violation=self.columns.iter().map(|c|c.iter().zip(&dual).map(|(a,b)|a*b).sum::<f64>()).fold(0.0,f64::max);
        let mut kkt=0.0f64;
        for j in 0..x.len(){
            let g=self.gram[j].iter().zip(&x).map(|(a,b)|a*b).sum::<f64>()-z[j];
            kkt=kkt.max(if x[j]>0.0 {g.abs()} else {(-g).max(0.0)});
        }
        if !dual_gap.is_finite() || !dual_violation.is_finite() || !residual_l2.is_finite() || !kkt.is_finite() || chroma.iter().any(|v|!v.is_finite()){return Err("diagnostic overflow");}
        Ok(Fit{note_amplitudes:self.notes.iter().copied().zip(x).collect(),chroma,bass_candidate:bass,residual_l2,projected_gradient_inf:kkt,dual_gap,dual_violation})
    }

    fn solve_z(&self,z:&[f64],sweeps:usize)->Result<Vec<f64>,&'static str>{
        let mut x=vec![0.0;self.notes.len()];
        for _ in 0..sweeps {for j in 0..x.len(){
            let gx:f64=self.gram[j].iter().zip(&x).map(|(a,b)|a*b).sum();
            x[j]=(x[j]+(z[j]-gx)/self.gram[j][j]).max(0.0);
            if !x[j].is_finite(){return Err("fit overflow");}
        }}
        Ok(x)
    }
    fn summarize(&self,x:&[f64],bass_fraction:f64)->([f64;12],Option<u8>){
        let mut chroma=[0.0;12];
        let max=x.iter().copied().fold(0.0,f64::max);
        let mut bass=None;
        for (&p,&a) in self.notes.iter().zip(x) {
            chroma[(p%12) as usize]+=a;
            if bass.is_none() && max>0.0 && a>=max*bass_fraction {bass=Some(p);}
        }
        (chroma,bass)
    }
    /// The only frame-dependent statistics needed by the fixed-dictionary
    /// quadratic objective. Compute once on the declared spectrum or
    /// supply from a separately admitted resident projection.
    pub fn project(&self,spectrum:&[f64])->Result<Projection,&'static str>{
        if spectrum.len()!=self.bins || spectrum.iter().any(|v|!v.is_finite()||*v<0.){
            return Err("invalid projection input");
        }
        let z=self.columns.iter().map(|c|c.iter().zip(spectrum).map(|(a,b)|a*b).sum::<f64>()).collect::<Vec<_>>();
        let energy=spectrum.iter().map(|v|v*v).sum::<f64>();
        if !energy.is_finite()||z.iter().any(|v|!v.is_finite()){return Err("projection overflow");}
        Ok(Projection{z,energy})
    }
    /// Explicit projected consumer. Statistics must come from THIS
    /// dictionary, normalization and frame. Shape/necessary numerical
    /// checks do not establish that provenance. No physical certainty.
    /// Near an exact fit use the original direct residual path if needed;
    /// subtraction in the quadratic expression can lose precision.
    pub fn fit_projected(&self,p:&Projection,sweeps:usize,bass_fraction:f64)->Result<Fit,&'static str>{
        if p.z.len()!=self.notes.len()||!p.energy.is_finite()||p.energy<0.
            || p.z.iter().any(|v|!v.is_finite()||*v<0.)
            || !(1..=256).contains(&sweeps)||!bass_fraction.is_finite()
            || bass_fraction<=0.||bass_fraction>1.{return Err("invalid projected fit");}
        let x=self.solve_z(&p.z,sweeps)?;
        let gx:Vec<f64>=self.gram.iter().map(|r|r.iter().zip(&x).map(|(a,b)|a*b).sum()).collect();
        let zx=p.z.iter().zip(&x).map(|(a,b)|a*b).sum::<f64>();
        let xgx=gx.iter().zip(&x).map(|(a,b)|a*b).sum::<f64>();
        let residual_sq=p.energy-2.*zx+xgx;
        let tol=128.*f64::EPSILON*(p.energy+2.*zx.abs()+xgx.abs());
        if !residual_sq.is_finite()||!tol.is_finite()||residual_sq < -tol{return Err("inconsistent projected objective");}
        let shift=(0..x.len()).map(|j|(p.z[j]-gx[j])/self.mass[j]).fold(0.,f64::max);
        let massx=self.mass.iter().zip(&x).map(|(a,b)|a*b).sum::<f64>();
        let dual_gap=xgx-zx+shift*massx+0.5*self.bins as f64*shift*shift;
        let dual_violation=(0..x.len()).map(|j|p.z[j]-gx[j]-shift*self.mass[j]).fold(0.,f64::max);
        let kkt=(0..x.len()).map(|j|{let g=gx[j]-p.z[j];if x[j]>0.{g.abs()}else{(-g).max(0.)}}).fold(0.,f64::max);
        let (chroma,bass)=self.summarize(&x,bass_fraction);
        if !dual_gap.is_finite()||!dual_violation.is_finite()||!kkt.is_finite()
            || chroma.iter().any(|v|!v.is_finite()){return Err("projected diagnostic overflow");}
        Ok(Fit{note_amplitudes:self.notes.iter().copied().zip(x).collect(),chroma,bass_candidate:bass,
            residual_l2:residual_sq.max(0.).sqrt(),projected_gradient_inf:kkt,dual_gap,dual_violation})
    }
    /// The true same-dictionary projections are assumed to lie in these
    /// bands. All results are exact-arithmetic bounds evaluated in f64;
    /// not directed-rounding certificates or physical source guarantees.
    /// Never substitute a sparse head for a full projection in fit_projected.
    pub fn fit_bounded(&self,lo:&[f64],hi:&[f64],energy:(f64,f64),sweeps:usize,bass_fraction:f64)
        ->Result<BoundedFit,&'static str>{
        if lo.len()!=self.notes.len()||hi.len()!=lo.len()||
           lo.iter().zip(hi).any(|(&l,&u)| !l.is_finite()||!u.is_finite()||l<0.||l>u)||
           !energy.0.is_finite()||!energy.1.is_finite()||energy.0<0.||energy.0>energy.1||
           !(1..=256).contains(&sweeps)||!bass_fraction.is_finite()||bass_fraction<=0.||bass_fraction>1.{
            return Err("invalid projection bands");
        }
        let mid:Vec<f64>=lo.iter().zip(hi).map(|(&l,&u)|l+0.5*(u-l)).collect();
        let x=self.solve_z(&mid,sweeps)?;
        let gx:Vec<f64>=self.gram.iter().map(|r|r.iter().zip(&x).map(|(a,b)|a*b).sum()).collect();
        let g:f64=gx.iter().zip(&x).map(|(a,b)|a*b).sum();
        let zl:f64=lo.iter().zip(&x).map(|(a,b)|a*b).sum();
        let zu:f64=hi.iter().zip(&x).map(|(a,b)|a*b).sum();
        let t=(0..x.len()).map(|j|(hi[j]-gx[j])/self.mass[j]).fold(0.,f64::max);
        let cx:f64=self.mass.iter().zip(&x).map(|(a,b)|a*b).sum();
        let gap=g-zl+t*cx+0.5*self.bins as f64*t*t;
        let pl=0.5*(energy.0-2.*zu+g);
        let pu=0.5*(energy.1-2.*zl+g);
        let scale=energy.1+2.*zu+g.abs()+t*cx+0.5*self.bins as f64*t*t;
        if [gap,pl,pu,scale].iter().any(|v|!v.is_finite()) {return Err("bounded fit overflow");}
        // Roundoff tolerance is diagnostic only. Negative bounds beyond it
        // contradict the supplied statistics (or numerical implementation).
        let tol=512.*f64::EPSILON*scale;
        if gap < -tol || pu < -tol{return Err("inconsistent bounded projection");}
        let mut gap_upper=gap.max(0.);
        // Strong convexity gives a second objective-gap bound:
        // gap <= ||projected gradient residual||^2 / (2 lambda).
        // Uniform over z in the admitted box. Retain the old bound
        // if conditioning cannot be established.
        if let Some(lam)=self.strong_lower{
            let mut r2=0.;let mut e2=0.;
            for j in 0..x.len(){
                let g=gx[j]-mid[j];let r=if x[j]>0.{g}else{g.min(0.)};
                r2+=r*r;let e=0.5*(hi[j]-lo[j]);e2+=e*e;
            }
            let s=r2.sqrt()+e2.sqrt();let b=s*s/(2.*lam);
            if b.is_finite(){gap_upper=gap_upper.min(b+tol);}
        }
        let optimum_lower=(pl.max(0.)-gap_upper).max(0.);
        let optimum_upper=pu.max(0.);
        if optimum_lower>optimum_upper+tol{return Err("inconsistent objective bands");}
        let (chroma,bass)=self.summarize(&x,bass_fraction);
        if chroma.iter().any(|v|!v.is_finite())||! (2.*gap_upper).is_finite(){return Err("bounded fit overflow");}
        let radius=(2.*gap_upper).sqrt();
        let (chroma_lower,chroma_upper)=self.optimal_chroma_box(&gx,&x,lo,hi,radius,energy.1)?;
        Ok(BoundedFit{note_amplitudes:self.notes.iter().copied().zip(x).collect(),
            chroma,bass_candidate:bass,optimum_lower:optimum_lower.min(optimum_upper),
            optimum_upper,gap_upper,prediction_radius:radius,chroma_lower,chroma_upper})
    }

    /// For an NNLS optimum x*, ||Ax*|| <= ||y|| by radial optimality.
    /// Nonnegative dictionary then gives x*_j <= ||y||/||A_j||.
    /// The prediction ball implies |(Gx*)_j-(Gx)_j| <= ||A_j|| radius.
    /// Propagate these row slabs over the nonnegative Gram matrix.
    /// f64 evaluation is diagnostic, not a directed-rounding certificate.
    fn optimal_chroma_box(&self,gx:&[f64],x:&[f64],zlo:&[f64],zhi:&[f64],radius:f64,energy_hi:f64)
        ->Result<([f64;12],[f64;12]),&'static str>{
        let n=self.notes.len();
        let norms:Vec<f64>=(0..n).map(|j|self.gram[j][j].sqrt()).collect();
        if norms.iter().any(|v|!v.is_finite()||*v<=0.){return Err("invalid Gram diagonal");}
        let mut lo=vec![0.;n];
        let mut hi:Vec<f64>=norms.iter().map(|v|energy_hi.sqrt()/v).collect();
        let row_lo:Vec<f64>=(0..n).map(|j|(gx[j]-norms[j]*radius).max(0.)).collect();
        let row_hi:Vec<f64>=(0..n).map(|j|gx[j]+norms[j]*radius).collect();
        for _ in 0..8 {
            for i in 0..n {
                // Compute others directly to avoid subtraction of nearly equal row totals.
                // Tighten the diagonal variable only; cycling all rows is O(n^2).
                let mut l=0.;let mut u=0.;
                for j in 0..n {if i!=j{l+=self.gram[i][j]*lo[j];u+=self.gram[i][j]*hi[j];}}
                let d=self.gram[i][i];
                let slack=512.*f64::EPSILON*(row_hi[i].abs()+u.abs()+l.abs()+1.);
                let a=((row_lo[i]-u-slack)/d).max(0.);
                let b=((row_hi[i]-l+slack)/d).max(0.);
                if !a.is_finite()||!b.is_finite(){return Err("coefficient enclosure overflow");}
                lo[i]=lo[i].max(a);hi[i]=hi[i].min(b);
                if lo[i]>hi[i]{return Err("inconsistent coefficient enclosure");}
            }
        }
        // Strongly convex normal equations: use a residual-certified
        // approximate inverse lower eigenvalue when available.
        // The f64 residual is not a formally directed-rounded proof.
        if let Some(lam)=self.strong_lower{
            let mut r2=0.;let mut e2=0.;
            for j in 0..n{
                let mid=zlo[j]+0.5*(zhi[j]-zlo[j]);
                let g=gx[j]-mid;
                let r=if x[j]>0.{g}else{g.min(0.)};
                r2+=r*r;let e=0.5*(zhi[j]-zlo[j]);e2+=e*e;
            }
            let rr=(r2.sqrt()+e2.sqrt())/lam;
            if rr.is_finite(){
                for j in 0..n{
                    let slack=512.*f64::EPSILON*(x[j].abs()+rr+1.);
                    lo[j]=lo[j].max((x[j]-rr-slack).max(0.));
                    hi[j]=hi[j].min(x[j]+rr+slack);
                    if lo[j]>hi[j]{return Err("inconsistent conditioned enclosure");}
                }
            }
        }
        let mut l=[0.;12];let mut u=[0.;12];
        for (j,&p) in self.notes.iter().enumerate(){l[(p%12) as usize]+=lo[j];u[(p%12) as usize]+=hi[j];}
        if l.iter().chain(&u).any(|v|!v.is_finite()){return Err("chroma enclosure overflow");}
        Ok((l,u))
    }

}

/// For symmetric PSD G, if ||I-GH||_inf<1, then G is invertible and
/// lambda_min(G) >= (1-||I-GH||_inf)/||H||_inf by Neumann series.
/// Approximate H via pivoted Gauss-Jordan; check actual residual rather
/// than assume the factorization succeeded. No bound for singular G.
/// This is a floating diagnostic estimate with margin, not a certified
/// directed-rounded matrix norm or a physical observation guarantee.
fn strong_convexity_lower(g:&[Vec<f64>])->Option<f64>{
    let n=g.len();
    let mut a=g.to_vec();let mut h=vec![vec![0.;n];n];
    for i in 0..n{h[i][i]=1.;}
    for j in 0..n{
        let k=(j..n).max_by(|&x,&y|a[x][j].abs().total_cmp(&a[y][j].abs()))?;
        if !a[k][j].is_finite()||a[k][j].abs()<1e-14{return None;}
        a.swap(j,k);h.swap(j,k);
        let d=a[j][j];
        for l in 0..n{a[j][l]/=d;h[j][l]/=d;}
        let ar=a[j].clone();let hr=h[j].clone();
        for i in 0..n{if i!=j{
            let f=a[i][j];
            for l in 0..n{a[i][l]-=f*ar[l];h[i][l]-=f*hr[l];}
        }}
    }
    if h.iter().flatten().any(|v|!v.is_finite()){return None;}
    let hn=h.iter().map(|r|r.iter().map(|v|v.abs()).sum::<f64>()).fold(0.,f64::max);
    let gn=g.iter().map(|r|r.iter().map(|v|v.abs()).sum::<f64>()).fold(0.,f64::max);
    let mut rho=0.0f64;
    for i in 0..n{
        let mut s=0.;
        for j in 0..n{
            let v=(0..n).map(|k|g[i][k]*h[k][j]).sum::<f64>();
            if !v.is_finite(){return None;}
            s+=((if i==j{1.}else{0.})-v).abs();
        }
        rho=rho.max(s);
    }
    let margin=512.*f64::EPSILON*n as f64*(1.+gn*hn);
    let rho=rho+margin;
    let lam=(1.-rho)/(hn*(1.+margin));
    if rho<1.&&lam.is_finite()&&lam>0.{Some(lam)}else{None}
}

/// Enumerate every binary pitch-class support consistent with independent
/// lower/upper occupancy bounds. These are caller-calibrated bounds, not
/// confidence intervals certified by NNLS. A result is not a chord-root label.
pub fn feasible_masks(required:u16, possible:u16)->Result<Vec<u16>, &'static str>{
    if possible>=4096 || required & !possible != 0 {return Err("invalid support bounds");}
    Ok((0u16..4096).filter(|m| m & required == required && m & !possible == 0).collect())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn overtones_and_silence(){
        let a=HarmonicReceiver::new(vec![48,55],vec![vec![1.,1.,0.],vec![0.,1.,1.]]).unwrap();
        let f=a.fit(&[1.,3.,2.],64,0.1).unwrap();
        assert!(f.residual_l2<1e-10 && f.projected_gradient_inf<1e-10);
        assert_eq!(f.bass_candidate,Some(48));
        assert!((f.chroma[0]-2f64.sqrt()).abs()<1e-10);
        assert!((f.chroma[7]-2.*2f64.sqrt()).abs()<1e-10);
        assert_eq!(a.fit(&[0.;3],4,0.1).unwrap().bass_candidate,None);
        assert!(a.fit(&[f64::NAN;3],4,0.1).is_err());
    }
    #[test] fn projection_matches_direct(){
        let a=HarmonicReceiver::new(vec![48,55],vec![vec![1.,1.,0.],vec![0.,1.,1.]]).unwrap();
        for y in [[1.,3.,2.],[1.,0.,3.],[0.;3]] {
            let direct=a.fit(&y,32,0.1).unwrap();
            let projected=a.fit_projected(&a.project(&y).unwrap(),32,0.1).unwrap();
            assert_eq!(direct.note_amplitudes,projected.note_amplitudes);
            assert!((direct.residual_l2-projected.residual_l2).abs()<1e-7);
            assert!((direct.dual_gap-projected.dual_gap).abs()<1e-10);
        }
    }
    #[test] fn bounded_projection_contains_optimum(){
        let a=HarmonicReceiver::new(vec![48,55],vec![vec![1.,1.,0.],vec![0.,1.,1.]]).unwrap();
        let p=a.project(&[1.,3.,2.]).unwrap();
        let f=a.fit_bounded(&p.z,&p.z,(p.energy,p.energy),64,0.1).unwrap();
        assert!(f.optimum_lower<1e-10 && f.optimum_upper<1e-10);
        let lo:Vec<_>=p.z.iter().map(|v|v*0.99).collect();
        let hi:Vec<_>=p.z.iter().map(|v|v*1.01).collect();
        let f=a.fit_bounded(&lo,&hi,(p.energy,p.energy),64,0.1).unwrap();
        assert_eq!(f.optimum_lower,0.);
        assert!(f.gap_upper>=0.);
    }
    #[test] fn conditioning_or_refusal(){
        assert!(strong_convexity_lower(&[vec![1.,0.],vec![0.,1.]]).unwrap()>0.99);
        assert!(strong_convexity_lower(&[vec![1.,1.],vec![1.,1.]]).is_none());
        let a=HarmonicReceiver::new(vec![48,55],vec![vec![1.,1.,0.],vec![0.,1.,1.]]).unwrap();
        let p=a.project(&[1.,3.,2.]).unwrap();
        let f=a.fit_bounded(&p.z,&p.z,(p.energy,p.energy),64,0.1).unwrap();
        assert!(f.chroma_lower[0]<=2f64.sqrt() && f.chroma_upper[0]>=2f64.sqrt());
        assert!(f.chroma_lower[7]<=2.*2f64.sqrt() && f.chroma_upper[7]>=2.*2f64.sqrt());
    }
    #[test] fn support_interval(){
        assert_eq!(feasible_masks(1,7).unwrap(),vec![1,3,5,7]);
        assert_eq!(feasible_masks(0,4095).unwrap().len(),4096);
        assert!(feasible_masks(8,7).is_err());
    }
}
