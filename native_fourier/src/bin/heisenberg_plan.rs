use dashi_native_fourier::heisenberg::{plan,fused_plan};
fn main()->Result<(),String>{
    let a:Vec<_>=std::env::args().collect();
    if a.len()!=3 && !(a.len()==4 && a[3]=="--fused"){return Err("usage: heisenberg_plan PAIRS forward|inverse [--fused]".into());}
    let n:u32=a[1].parse().map_err(|_|"invalid pairs")?;
    let inverse=match a[2].as_str(){"forward"=>false,"inverse"=>true,_=>return Err("invalid direction".into())};
    let stages=if a.len()==4{fused_plan(n,inverse)}else{plan(n,inverse)};
    println!("{:?}",stages.map_err(str::to_string)?);Ok(())
}
