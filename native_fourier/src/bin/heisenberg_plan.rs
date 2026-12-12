use dashi_native_fourier::heisenberg::plan;
fn main()->Result<(),String>{
    let a:Vec<_>=std::env::args().collect();
    if a.len()!=3{return Err("usage: heisenberg_plan PAIRS forward|inverse".into());}
    let n:u32=a[1].parse().map_err(|_|"invalid pairs")?;
    let inverse=match a[2].as_str(){"forward"=>false,"inverse"=>true,_=>return Err("invalid direction".into())};
    println!("{:?}",plan(n,inverse).map_err(str::to_string)?);Ok(())
}
