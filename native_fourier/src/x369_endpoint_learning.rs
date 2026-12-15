//! Bounded endpoint-only credit acquisition on the existing packed F/T ABI.
//! Candidate axis (one lane = one whole local operator hypothesis), not
//! a dense neuronal truth table. Original Leech-LILA: Anatolii Kornienko.
//! A declared basis, scalar latent carrier, fixed orientation and known
//! input/endpoint labels only. No inferred latent labels or universal clock.
use crate::x369::{Chart,Field,Gate,Port,Program};
use std::collections::{BTreeSet,VecDeque};

fn bal(x:i8)->i8{(x+1).rem_euclid(3)-1}
fn trit(x:i8)->bool{(-1..=1).contains(&x)}
fn digits(mut id:usize,n:usize)->Vec<i8>{
    (0..n).map(|_|{let v=id%3;id/=3;v as i8-1}).collect()
}
pub(crate) fn field(w:usize,t:i8)->Result<Field,&'static str>{Field::from_trits(&vec![t;w])}
pub(crate) fn valid_basis(b:&[Vec<usize>],arity:usize)->bool{
    let mut seen=BTreeSet::new();
    !b.is_empty() && b.iter().all(|t|t.len()<=2*arity &&
        t.iter().all(|&i|i<arity) && !t.windows(2).any(|w|w[0]>w[1]) &&
        !t.windows(3).any(|w|w[0]==w[2]) && seen.insert(t.clone()))
}
pub(crate) fn compile(w:usize,arity:usize,basis:&[Vec<usize>],coeff:&[Field])->Result<Program,&'static str>{
    if basis.len()!=coeff.len(){return Err("coefficient basis mismatch");}
    let mut gates:Vec<Gate>=(0..arity).map(Gate::Input).collect();
    let mut output=None;
    for (t,c) in basis.iter().zip(coeff){
        if c.as_words().iter().all(|p|p[0]==0){continue;}
        let mut prod=None;
        for &i in t{
            prod=Some(match prod{None=>i,Some(j)=>{let k=gates.len();gates.push(Gate::Mul(j,i));k}});
        }
        let k=gates.len();gates.push(Gate::Literal(c.clone()));
        let term=match prod{None=>k,Some(j)=>{let a=gates.len();gates.push(Gate::Mul(j,k));a}};
        output=Some(match output{None=>term,Some(j)=>{let a=gates.len();gates.push(Gate::Add(j,term));a}});
    }
    let output=output.unwrap_or_else(||{let i=gates.len();gates.push(Gate::Constant(0));i});
    Ok(Program{width:w,arity,gates,output,chart:Chart::BalancedResidue})
}

struct Tile{start:usize,width:usize,ports:Port,live:Vec<u32>}
pub struct EndpointBank{
    f:Vec<Vec<usize>>,t:Vec<Vec<usize>>,tiles:Vec<Tile>,seed:i8,
    total:usize,training_rows:usize,
}
impl EndpointBank{
    /// Full finite declared coefficient family, tiled in the actual device
    /// width budget. All hypotheses start live; no held-out data supplied.
    pub fn new(f:Vec<Vec<usize>>,t:Vec<Vec<usize>>,seed:i8,tile_width:usize,
        candidate_budget:usize)->Result<Self,&'static str>{
        if !valid_basis(&f,2)||!valid_basis(&t,3)||!trit(seed)||
            !(1..=2048).contains(&tile_width){return Err("endpoint carrier");}
        let k=f.len().checked_add(t.len()).ok_or("basis overflow")?;
        let total=3usize.checked_pow(u32::try_from(k).map_err(|_|"basis overflow")?)
            .ok_or("candidate count overflow")?;
        if total>candidate_budget||total>1<<20||
            total.checked_mul(k).map_or(true,|n|n>1<<24){
            return Err("declared endpoint candidate budget");
        }
        let mut tiles=Vec::new();
        for start in (0..total).step_by(tile_width){
            let width=tile_width.min(total-start);
            let mut cols=vec![Vec::with_capacity(width);k];
            for id in start..start+width{
                for (col,v) in cols.iter_mut().zip(digits(id,k)){col.push(v);}
            }
            let coeff=cols.iter().map(|c|Field::from_trits(c)).collect::<Result<Vec<_>,_>>()?;
            let ports=Port{output:compile(width,2,&f,&coeff[..f.len()])?,
                history:compile(width,3,&t,&coeff[f.len()..])?};
            let live=field(width,1)?.as_words().iter().map(|p|p[0]).collect();
            tiles.push(Tile{start,width,ports,live});
        }
        Ok(Self{f,t,tiles,seed,total,training_rows:0})
    }
    pub fn total(&self)->usize{self.total}
    pub fn training_rows(&self)->usize{self.training_rows}
    pub fn survivors(&self)->usize{self.tiles.iter().flat_map(|t|&t.live).map(|m|m.count_ones() as usize).sum()}
    fn validate_word(word:&[i8])->Result<(),&'static str>{
        if word.is_empty()||word.len()>4096||word.iter().any(|&x|!trit(x)){Err("endpoint word scope")}else{Ok(())}
    }
    // F(x,h) then T(h,x,y), exactly the existing canonical port order.
    // This candidate-axis batch has fixed +1 orientation; routing is not learned.
    fn run(tile:&Tile,seed:i8,word:&[i8])->Result<Field,&'static str>{
        let mut h=field(tile.width,seed)?;
        let mut output=None;
        for &x in word{
            let x=field(tile.width,x)?;
            let y=tile.ports.output.run(&[&x,&h])?;
            h=tile.ports.history.run(&[&h,&x,&y])?;
            output=Some(y);
        }
        output.ok_or("empty word")
    }
    fn sector(p:[u32;2],value:i8)->u32{
        match value{-1=>p[0]^p[1],0=>!p[0],1=>p[1],_=>0}
    }
    /// Exact backward endpoint restriction. Empty intersection refuses
    /// atomically; there is no mutation of the retained bank on conflict.
    /// On success returns actual tile-steps (each invokes F and T).
    pub fn observe(&mut self,word:&[i8],target:i8)->Result<usize,&'static str>{
        Self::validate_word(word)?;
        if !trit(target){return Err("endpoint target");}
        let next_rows=self.training_rows.checked_add(1).ok_or("training row overflow")?;
        let mut pending=Vec::with_capacity(self.tiles.len());
        let mut work=0usize;
        let mut surviving=0usize;
        for tile in &self.tiles{
            let mut live=tile.live.clone();
            if live.iter().any(|&m|m!=0){
                let y=Self::run(tile,self.seed,word)?;
                work=work.checked_add(word.len()).ok_or("endpoint work overflow")?;
                for (m,&p) in live.iter_mut().zip(y.as_words()){*m &= Self::sector(p,target);}
            }
            surviving+=live.iter().map(|m|m.count_ones() as usize).sum::<usize>();
            pending.push(live);
        }
        if surviving==0{return Err("inconsistent endpoint training observation");}
        for (tile,live) in self.tiles.iter_mut().zip(pending){tile.live=live;}
        self.training_rows=next_rows;
        Ok(work)
    }
    /// Exact set of possible endpoint predictions; no arbitrary latent
    /// completion. Bit 0/1/2 means -1/0/+1 respectively.
    pub fn prediction_mask(&self,word:&[i8])->Result<u8,&'static str>{
        Self::validate_word(word)?;
        let mut result=0;
        for tile in &self.tiles{
            if tile.live.iter().all(|&m|m==0){continue;}
            let y=Self::run(tile,self.seed,word)?;
            for (&m,&p) in tile.live.iter().zip(y.as_words()){
                for value in -1..=1{if m & Self::sector(p,value)!=0{result|=1u8<<((value+1) as u32);}}
            }
        }
        Ok(result)
    }
    pub fn forced(&self,word:&[i8])->Result<i8,&'static str>{
        let m=self.prediction_mask(word)?;
        if m.count_ones()!=1{return Err("unidentified endpoint");}
        Ok(m.trailing_zeros() as i8-1)
    }
    pub fn live_ids(&self)->Vec<usize>{
        let mut out=Vec::new();
        for tile in &self.tiles{
            for j in 0..tile.width{if tile.live[j/32]&(1u32<<(j%32))!=0{out.push(tile.start+j);}}
        }
        out
    }
    /// A declared train-only sparse preference, not evidence of unique
    /// latent parameters. Return every minimum-support candidate.
    pub fn minimum_support_ids(&self)->Vec<usize>{
        let ids=self.live_ids();let k=self.f.len()+self.t.len();
        let weight=|id|digits(id,k).iter().filter(|&&x|x!=0).count();
        let best=ids.iter().map(|&id|weight(id)).min();
        ids.into_iter().filter(|&id|Some(weight(id))==best).collect()
    }
    pub fn coefficients(&self,id:usize)->Result<Vec<i8>,&'static str>{
        if !self.tiles.iter().any(|t|id>=t.start&&id<t.start+t.width&&
            t.live[(id-t.start)/32]&(1u32<<((id-t.start)%32))!=0){
            return Err("unadmitted endpoint hypothesis");
        }
        Ok(digits(id,self.f.len()+self.t.len()))
    }
    /// Compare two admitted recurrent operators on ALL finite nonempty input
    /// words, not merely on the training horizon. BFS over pairs of their
    /// original scalar histories (at most nine). None is an exact closed
    /// reachable-pair certificate; Some is a shortest separating word.
    /// This does not identify internal history gauges or wider architectures.
    pub fn separating_word(&self,left:usize,right:usize)->Result<Option<Vec<i8>>,&'static str>{
        let a=self.compile_member(left,1)?;
        let b=self.compile_member(right,1)?;
        let step=|p:&Port,h:i8,x:i8|->Result<(i8,i8),&'static str>{
            let h=field(1,h)?;let x=field(1,x)?;
            let y=p.output.run(&[&x,&h])?;
            let n=p.history.run(&[&h,&x,&y])?;
            Ok((y.trits()[0],n.trits()[0]))
        };
        let mut seen=BTreeSet::new();
        let mut queue=VecDeque::new();
        seen.insert((self.seed,self.seed));
        queue.push_back((self.seed,self.seed,Vec::<i8>::new()));
        while let Some((h,k,word))=queue.pop_front(){
            for x in -1..=1{
                let (y,n)=step(&a,h,x)?;let (z,m)=step(&b,k,x)?;
                let mut next=word.clone();next.push(x);
                if y!=z{return Ok(Some(next));}
                if seen.insert((n,m)){queue.push_back((n,m,next));}
            }
        }
        Ok(None)
    }
    /// Explicit representative choice, not automatic collapse of the bank.
    /// Broadcast learned local operator to a declared physical field width.
    pub fn compile_member(&self,id:usize,width:usize)->Result<Port,&'static str>{
        if !(1..=2048).contains(&width){return Err("native member width");}
        let c=self.coefficients(id)?.iter().map(|&v|field(width,v)).collect::<Result<Vec<_>,_>>()?;
        Ok(Port{output:compile(width,2,&self.f,&c[..self.f.len()])?,
            history:compile(width,3,&self.t,&c[self.f.len()..])?})
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    use crate::x369::{Decision,DevicePorts,execute_selected};
    fn nonlinear()->EndpointBank{
        EndpointBank::new(vec![vec![],vec![0],vec![1],vec![0,1]],
            vec![vec![],vec![0],vec![1],vec![2],vec![0,1]],0,2048,19683).unwrap()
    }
    #[test]
    fn endpoint_credit_no_latent_targets(){
        let mut b=nonlinear();assert_eq!(b.total(),19683);
        // Original typed modular task: same independently labelled 8/1 split.
        const LABEL:[i8;9]=[0,1,-1,1,-1,0,-1,0,1];
        for i in 0..8{b.observe(&[bal((i/3) as i8),bal((i%3) as i8)],LABEL[i]).unwrap();}
        assert_eq!(b.survivors(),162);assert_eq!(b.forced(&[-1,-1]).unwrap(),LABEL[8]);
        assert_eq!(b.prediction_mask(&[1,0,0]).unwrap(),7);
        let sparse=b.minimum_support_ids();
        assert_eq!(sparse.len(),4);
        assert!(sparse.iter().any(|&a|sparse.iter().any(|&c|
            b.separating_word(a,c).unwrap().is_some())));
        // Separate endpoint-only recurrence task. No intermediate h or y supplied.
        for (word,y) in [(&[0][..],0),(&[1][..],1),(&[-1][..],-1),
            (&[1,0,0][..],1),(&[0,1,0][..],1),(&[1,1,0][..],-1),
            (&[-1,0,1][..],0)]{b.observe(word,y).unwrap();}
        assert_eq!(b.survivors(),6);assert_eq!(b.minimum_support_ids().len(),2);
        assert_eq!(b.training_rows(),15);
        let before=b.live_ids();assert!(b.observe(&[1,0,0],0).is_err());
        assert_eq!(b.live_ids(),before);assert_eq!(b.training_rows(),15);
        for i in 0..before.len(){for j in i+1..before.len(){
            assert_eq!(b.separating_word(before[i],before[j]).unwrap(),None);
        }}
        for id in before{
            let p=b.compile_member(id,384).unwrap();
            assert!(DevicePorts::lower(384,&[p]).is_ok());
            let p=b.compile_member(id,33).unwrap();
            let mut h=vec![field(33,0).unwrap()];let mut target=0;
            let decision=Decision{ids:vec![0],signs:vec![1]};
            for x in [1,-1,1,1,0,-1]{
                target=bal(target+x);
                let r=execute_selected(&field(33,x).unwrap(),&h,std::slice::from_ref(&p),&decision).unwrap();
                assert_eq!(r.unweighted[0],field(33,target).unwrap());h=r.next_history;
            }
        }
    }
    #[test]
    fn budget_and_partial_tile(){
        assert!(EndpointBank::new(vec![vec![0]],vec![vec![2]],0,2,8).is_err());
        let mut b=EndpointBank::new(vec![vec![0]],vec![vec![2]],0,2,9).unwrap();
        assert_eq!(b.survivors(),9);b.observe(&[1],1).unwrap();
        assert_eq!(b.survivors(),3);assert_eq!(b.forced(&[-1]).unwrap(),-1);
        assert!(b.observe(&[],0).is_err());assert_eq!(b.survivors(),3);
    }
}
