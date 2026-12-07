//! Classical real FFT packing, reused by JMD/DASHI original-plan audio.
//! Input z is the ordinary negative-sign complex DFT of even+i*odd samples.
pub fn unpack(z:&[[f64;2]], roots:&[[f64;2]])->Result<Vec<[f64;2]>,&'static str>{
    let m=z.len();
    if m==0 || m>32768 || roots.len()!=m+1
        || z.iter().chain(roots).any(|v|v.iter().any(|x|!x.is_finite())){
        return Err("invalid packed spectrum");
    }
    let mut out=Vec::with_capacity(m+1);
    for k in 0..=m{
        let a=z[k%m];let v=z[(m-k%m)%m];let b=[v[0],-v[1]];
        let d=[a[0]-b[0],a[1]-b[1]];let w=roots[k];
        // (a+b-i*w*(a-b))/2.
        let wd=[w[0]*d[0]-w[1]*d[1],w[0]*d[1]+w[1]*d[0]];
        let y=[0.5*(a[0]+b[0]+wd[1]),0.5*(a[1]+b[1]-wd[0])];
        if y.iter().any(|x|!x.is_finite()){return Err("packed spectrum overflow");}
        out.push(y);
    }
    Ok(out)
}
pub fn roots(n:usize)->Result<Vec<[f64;2]>,&'static str>{
    if n<2 || n>65536 || n%2!=0{return Err("even real FFT length required");}
    Ok((0..=n/2).map(|k|{
        if k==0{[1.,0.]}else if k==n/2{[-1.,0.]}else{
            let a=-std::f64::consts::TAU*k as f64/n as f64;[a.cos(),a.sin()]
        }
    }).collect())
}
