//! Consumer-relative, worst-case reference acquisition on calibrated closed
//! prediction intervals. JMD/DASHI integration; interval sweep/minimax prior art.
use std::collections::{BTreeMap,BTreeSet};
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct Band {pub label:u16,pub lower:i64,pub upper:i64}
#[derive(Clone,Debug)]
pub struct Query {pub id:u32,pub cost:u32,pub bands:Vec<Band>}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct Choice {pub id:u32,pub worst_remaining:usize,pub guaranteed_removed:usize,pub cost:u32}
fn validate(labels:&BTreeSet<u16>,bands:&[Band])->Result<(), &'static str>{
    if labels.is_empty() || labels.len()>4096 || bands.is_empty() || bands.len()>65536
        || bands.iter().any(|b|b.lower>b.upper || !labels.contains(&b.label)){
        return Err("invalid prediction bands");
    }
    if bands.iter().map(|b|b.label).collect::<BTreeSet<_>>()!=*labels{
        return Err("missing candidate prediction");
    }
    Ok(())
}
/// Exact maximum number of DISTINCT labels compatible with one acquired value.
/// Closed intervals: insert starts, measure, then remove ends at each endpoint.
fn worst_remaining(bands:&[Band])->usize{
    let mut events:BTreeMap<i64,(Vec<u16>,Vec<u16>)>=BTreeMap::new();
    for b in bands{
        events.entry(b.lower).or_default().0.push(b.label);
        events.entry(b.upper).or_default().1.push(b.label);
    }
    let mut live:BTreeMap<u16,usize>=BTreeMap::new();
    let mut worst=0;
    for (_, (starts,ends)) in events{
        for label in starts{*live.entry(label).or_insert(0)+=1;}
        worst=worst.max(live.len());
        for label in ends{
            let count=live.get_mut(&label).expect("valid closed interval");
            *count-=1;
            if *count==0{live.remove(&label);}
        }
    }
    worst
}
/// Select one query by exact guaranteed label reduction per unit of cost.
/// Ties prefer fewer worst-case survivors, then smaller stable query ID.
/// Guarantee applies to a point reading (or point report with error already
/// included in predicted bands). Arbitrary acquired intervals can retain more.
/// No positive guaranteed gain => None. This is one-step, not globally
/// optimal adaptive scheduling. All possible labels and prediction bands
/// must have been supplied by an admitted physical model.
pub fn select(labels:&BTreeSet<u16>,queries:&[Query])->Result<Option<Choice>, &'static str>{
    if labels.is_empty() || labels.len()>4096 || queries.len()>256
        || queries.iter().try_fold(0usize,|s,q|s.checked_add(q.bands.len())).map_or(true,|s|s>1_048_576){
        return Err("invalid reference budget");
    }
    let mut ids=BTreeSet::new();let mut best:Option<Choice>=None;
    for q in queries{
        if q.cost==0 || !ids.insert(q.id){return Err("invalid query identity/cost");}
        validate(labels,&q.bands)?;
        let w=worst_remaining(&q.bands);
        let gain=labels.len()-w;
        if gain==0{continue;}
        let c=Choice{id:q.id,worst_remaining:w,guaranteed_removed:gain,cost:q.cost};
        let better=match best{
            None=>true,
            Some(b)=>{
                let l=(gain as u128)*(b.cost as u128);
                let r=(b.guaranteed_removed as u128)*(q.cost as u128);
                l>r || (l==r && (w,q.id)<(b.worst_remaining,b.id))
            }
        };
        if better{best=Some(c);}
    }
    Ok(best)
}
/// Filter labels using an acquired interval, not merely a midpoint.
/// Prediction intervals MUST already include calibrated model error.
/// Empty result is a model mismatch, not permission to invent a chord.
pub fn retain(labels:&BTreeSet<u16>,bands:&[Band],lower:i64,upper:i64)
    ->Result<BTreeSet<u16>, &'static str>{
    if lower>upper{return Err("invalid acquired interval");}
    validate(labels,bands)?;
    Ok(bands.iter().filter(|b|b.lower<=upper && lower<=b.upper).map(|b|b.label).collect())
}
#[cfg(test)]
mod tests{
    use super::*;
    fn b(label:u16,lower:i64,upper:i64)->Band{Band{label,lower,upper}}
    #[test] fn closed_and_distinct(){
        assert_eq!(worst_remaining(&[b(0,0,1),b(1,1,2)]),2);
        assert_eq!(worst_remaining(&[b(0,0,4),b(0,2,6),b(1,7,9)]),1);
        let labels=BTreeSet::from([0,1]);
        let shared=Query{id:0,cost:1,bands:vec![b(0,0,1),b(1,1,2)]};
        assert_eq!(select(&labels,&[shared]).unwrap(),None);
        let sep=Query{id:1,cost:2,bands:vec![b(0,0,4),b(0,2,6),b(1,7,9)]};
        assert_eq!(select(&labels,&[sep.clone()]).unwrap().unwrap().guaranteed_removed,1);
        assert_eq!(retain(&labels,&sep.bands,6,7).unwrap(),labels);
        assert_eq!(retain(&labels,&sep.bands,7,8).unwrap(),BTreeSet::from([1]));
    }
    #[test] fn ratio_and_coverage(){
        let labels=BTreeSet::from([0,1,2]);
        let cheap=Query{id:1,cost:1,bands:vec![b(0,0,0),b(1,0,0),b(2,1,1)]};
        let costly=Query{id:0,cost:3,bands:vec![b(0,0,0),b(1,1,1),b(2,2,2)]};
        assert_eq!(select(&labels,&[costly,cheap]).unwrap().unwrap().id,1);
        assert!(select(&labels,&[Query{id:0,cost:1,bands:vec![b(0,0,0)]}]).is_err());
    }
}
