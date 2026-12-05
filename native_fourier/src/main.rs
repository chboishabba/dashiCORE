use dashi_native_fourier::{choose_radices,Plan,Weights};
fn main() -> Result<(),String> {
    let args:Vec<_>=std::env::args().collect();
    if args.len()!=3 {return Err("usage: dashi-native-fourier N forward|inverse".into());}
    let n:u32=args[1].parse().map_err(|_|"invalid length")?;
    let inverse=match args[2].as_str(){"forward"=>false,"inverse"=>true,_=>return Err("invalid direction".into())};
    let radices=choose_radices(n,Weights{arithmetic:1,movement:1,dispatch:100}).map_err(str::to_string)?;
    let p=Plan::new(n,&radices,inverse).map_err(str::to_string)?;
    print!("{{\"gather\":{:?},\"stages\":[",p.gather);
    for (i,s) in p.stages.iter().enumerate(){
        if i>0 {print!(",");}
        print!("[{},{},{},{}]",s.n,s.span,s.radix,s.normalize);
    }
    println!("]}}");
    Ok(())
}
