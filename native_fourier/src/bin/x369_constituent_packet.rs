//! Host-only learned-constituent acceptance packet. No device open.
//! Separate the exact CPU oracle from the non-oracle dispatch schedule.
use dashi_native_fourier::x369::{Field,Variable,Decision,execute_selected};
use dashi_native_fourier::x369_junction_learning::{Network,Expert,Basis,Episode,Step,Readout,Budget};
use dashi_native_fourier::x369_constituent::discover;
use dashi_native_fourier::x369_resident_plan::{DispatchPlan,ResidentPlan};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;

fn run(dir:&Path)->Result<(),Box<dyn std::error::Error>>{
    let f=Basis{variables:vec![Variable::Input(0),Variable::Gather{input:0,map:vec![1,0]}],terms:vec![vec![0],vec![1]]};
    let t=Basis{variables:vec![Variable::Input(2)],terms:vec![vec![0]]};
    let n=Network{width:2,experts:vec![Expert{f:f.clone(),t:t.clone()},Expert{f,t}]};
    let train=vec![
        Episode{steps:vec![Step{x:vec![1,0],selected:vec![0]}],
            labels:vec![Readout{terms:vec![(1,0,0)],target:1,penalty:None},Readout{terms:vec![(1,0,1)],target:-1,penalty:None}]},
        Episode{steps:vec![Step{x:vec![0,1],selected:vec![1]}],
            labels:vec![Readout{terms:vec![(1,1,0)],target:-1,penalty:None},Readout{terms:vec![(1,1,1)],target:1,penalty:None}]}
    ];
    let j=n.unroll(&train)?;
    let d=discover(&j,Budget{cells:100000,work:10000000,scope:12},100000,32)?.ok_or("no fit")?;
    if d.solution.optimum.loss!=0||d.fabric.capacity().generators!=3{return Err("shared acquisition failed".into());}
    let ports=n.lower(&d.fabric.expand(&d.solution)?)?;
    let h=[Field::constant(2,0)?,Field::constant(2,1)?];
    let mut inputs=Vec::new();let mut decisions=Vec::new();
    let mut state=h.to_vec();
    for a in -1i8..=1{for b in -1i8..=1{
        let x=Field::from_trits(&[a,b])?;
        let ids=if (a+b)%2==0{vec![0,1]}else{vec![1]};
        let decision=Decision{signs:vec![1;ids.len()],ids};
        let r=execute_selected(&x,&state,&ports,&decision)?;
        let y=Field::from_trits(&[(a-b+1).rem_euclid(3)-1,(b-a+1).rem_euclid(3)-1])?;
        if r.unweighted.iter().any(|o|o!=&y){return Err("independent held-out modular difference".into());}
        state=r.next_history;inputs.push(x);decisions.push(decision);
    }}
    let dispatch=DispatchPlan::prepare(&h,&ports,&inputs,&decisions)?;
    let diagnostic=ResidentPlan::prepare(&h,&ports,&inputs,&decisions)?;
    if dispatch.device.descriptors[0]!=dispatch.device.descriptors[2]{
        return Err("canonical program not shared".into());
    }
    let y=diagnostic.steps.iter().map(|s|&s.expected_output).collect::<Vec<_>>();
    let h=diagnostic.steps.iter().map(|s|&s.expected_history).collect::<Vec<_>>();
    let oracle=format!("{{\"schema\":\"x369.oracle.v1\",\"outputs\":{:?},\"histories\":{:?}}}",y,h);
    for (name,data) in [("dispatch.json",dispatch.json()),("oracle.json",oracle)]{
        let mut f=OpenOptions::new().write(true).create_new(true).open(dir.join(name))?;
        f.write_all(data.as_bytes())?;f.sync_all()?;
    }
    println!("PASS learned modular-difference packet; independent input pairs 9; canonical coefficients 3; no device");
    Ok(())
}
fn main(){
    let mut args=std::env::args_os();args.next();
    let dir=args.next().expect("output directory");
    assert!(args.next().is_none(),"one output directory");
    if let Err(e)=run(Path::new(&dir)){eprintln!("{e}");std::process::exit(1);}
}
