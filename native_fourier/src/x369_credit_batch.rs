//! Exact batched credit for the admitted all-missing, two-transition
//! transported parallel-panel-v2 chart. No claim for longer contexts or
//! active PNF. Original owner addresses and per-trit loss are unchanged.
//! Integer histograms are evidence metadata, not neuronal values.
//! GPU computes the complete local tables; Rust checks their identity
//! against a reference and attaches them to the original CreditBank.
use crate::x369_junction_learning::{Budget,CreditBank};
use crate::x369_task::ParallelChart;
use std::collections::BTreeMap;

pub const MEMBERS:usize=2*19683;
pub const BINS:usize=36;
fn bal(x:i32)->i32{(x+1).rem_euclid(3)-1}
#[derive(Clone,Debug)]
pub struct BatchCredit{
    pub vocab:u32,pub width:usize,pub digits:usize,pub windows:usize,pub transitions:usize,
    pub counts:Vec<u32>,
}
impl BatchCredit{
    pub fn from_rows(vocab:u32,width:usize,rows:&[Vec<u32>])->Result<Self,&'static str>{
        let chart=ParallelChart::new(vocab,width)?;
        let d=chart.lexical_width;
        if rows.is_empty()||rows.len()>1_000_000||d>11||2*d>width{
            return Err("batch credit shape");
        }
        let mut counts=vec![0u32;d*BINS];let mut transitions=0;
        for row in rows{
            if !(2..=3).contains(&row.len())||row.iter().any(|&x|x>=vocab){
                return Err("batch requires one or two lexical transitions");
            }
            transitions+=row.len()-1;
            let mut x=row[0];let mut y=row[1];let mut z=*row.get(2).unwrap_or(&0);
            for i in 0..d{
                let a=(x%3) as usize;let b=(y%3) as usize;let c=(z%3) as usize;
                counts[i*BINS+3*a+b]+=1;
                if row.len()==3{counts[i*BINS+9+9*a+3*b+c]+=1;}
                x/=3;y/=3;z/=3;
            }
        }
        Ok(Self{vocab,width,digits:d,windows:rows.len(),transitions,counts})
    }
    /// Row order: orientation (-1,+1), then nine radix trits least
    /// significant first: a,b,t,u,A,B,U,e,f. No zero-route row.
    pub fn member(row:usize)->[i8;10]{
        let mut q=row%19683;let mut c=[0;10];c[0]=if row<19683{-1}else{1};
        for v in &mut c[1..]{*v=(q%3) as i8-1;q/=3;}c
    }
    pub fn loss(&self,digit:usize,row:usize)->u32{
        let c=Self::member(row).map(i32::from);
        let [r,a,b,t,u,aa,bb,uu,e,f]=c;
        let h=|x:i32|bal(r*u*a+u*b*x);
        let previous=|x:i32|bal(r*uu*aa+uu*bb*x);
        let out=|v:i32|bal(e+f*v);
        let k=digit*BINS;let mut loss=0;
        for x in 0..3{for y in 0..3{
            if out(h(x as i32-1))!=y as i32-1{loss+=self.counts[k+3*x+y];}
        }}
        for x in 0..3{for z in 0..3{for y in 0..3{
            if out(bal(t*previous(x as i32-1)+h(z as i32-1)))!=y as i32-1{
                loss+=self.counts[k+9+9*x+3*z+y];
            }
        }}}
        loss
    }
    pub fn reference(&self)->Vec<u32>{
        (0..self.digits).flat_map(|i|(0..MEMBERS).map(move |j|self.loss(i,j))).collect()
    }
    pub fn json(&self)->String{
        format!("{{\"schema\":\"x369.credit-batch.v1\",\"vocab\":{},\"width\":{},\"digits\":{},\"windows\":{},\"transitions\":{},\"counts\":{:?}}}",
            self.vocab,self.width,self.digits,self.windows,self.transitions,self.counts)
    }
    /// Exact original slot addresses for a,b,t,u,A,B,U,e,f and route.
    fn scope(&self,i:usize)->[usize;10]{
        let w=self.width;let n=i+self.digits;
        [6*w,4*i,4*i+1,4*w+2*i,4*w+2*i+1,4*n,4*n+1,4*w+2*n+1,
            6*w+1+2*i,6*w+2+2*i]
    }
    pub fn verified_bank(&self,losses:&[u32],b:Budget)->Result<CreditBank,&'static str>{
        if losses.len()!=self.digits*MEMBERS||losses.len()>b.cells||b.scope<10{
            return Err("batch table extent/budget");
        }
        // Exhaustive differential, not merely a selected-member check.
        // This is intentionally an acceptance path; no claim that host
        // reference time is GPU training throughput.
        for i in 0..self.digits{for j in 0..MEMBERS{
            if losses[i*MEMBERS+j]!=self.loss(i,j){return Err("GPU consumer loss table parity");}
        }}
        let chart=ParallelChart::new(self.vocab,self.width)?;
        let a=chart.transported_architecture(self.vocab)?;let shape=a.credit_shape()?;
        let w=self.width;let d=self.digits;
        if shape.blocks.len()!=2*w+1+d||
            shape.blocks[..w].iter().any(|b|b.basis!=vec![vec![],vec![0],vec![1],vec![0,1]])||
            shape.blocks[w..2*w].iter().any(|b|b.basis!=vec![vec![0],vec![1]])||
            shape.blocks[2*w].basis!=vec![Vec::<usize>::new()]||
            shape.blocks[2*w+1..].iter().any(|b|b.basis!=vec![vec![],vec![0]]){
            return Err("batch original coefficient layout changed");
        }
        let mut tables=Vec::new();
        for i in 0..d{
            let slots=self.scope(i);let mut order=(0..10).collect::<Vec<_>>();
            order.sort_by_key(|&j|slots[j]);
            let scope=order.iter().map(|&j|slots[j]).collect::<Vec<_>>();
            let mut rows=BTreeMap::new();
            for j in 0..MEMBERS{
                let c=Self::member(j);let key=order.iter().map(|&k|c[k]).collect();
                rows.insert(key,u64::from(losses[i*MEMBERS+j]));
            }
            tables.push((scope,rows));
        }
        CreditBank::from_verified_consumer_tables(&shape,shape.blocks.len(),self.windows,tables,b)
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    use crate::x369_task::{FieldEpisode,SupportAxis,SUPPORT_AXES};
    #[test]
    fn x369_batch_matches_original_every_member_scalar(){
        let chart=ParallelChart::new(3,66).unwrap();let a=chart.transported_architecture(3).unwrap();
        let shape=a.credit_shape().unwrap();
        let zero=[SupportAxis{present:false,positive:false,negative:false,authenticated:false};SUPPORT_AXES];
        let rows=vec![vec![0,2,1],vec![2,0]];
        let h=BatchCredit::from_rows(3,66,&rows).unwrap();
        let b=Budget{cells:10000000,work:1000000000,scope:24};
        let mut bank=CreditBank::new(&shape,shape.blocks.len()).unwrap();
        for row in &rows{
            let ep=FieldEpisode{initial:a.reset_history().unwrap(),steps:row.windows(2).map(|p|
                (chart.frame(&a,p[0],&zero).unwrap(),p[1])).collect()};
            let q=a.unroll_fields_with_penalty(&[ep],Some(1)).unwrap();
            bank.observe_consumers(&q.junction,q.learned_blocks,b).unwrap().unwrap();
        }
        let table=h.reference();let batch=h.verified_bank(&table,b).unwrap();
        assert_eq!(bank.optimum(b).unwrap().unwrap().optimum,batch.optimum(b).unwrap().unwrap().optimum);
        for j in 0..MEMBERS{
            let c=BatchCredit::member(j);
            let mut flat=vec![-1;6*66+3];
            for (slot,v) in h.scope(0).into_iter().zip(c){flat[slot]=v;}
            let mut pos=0;let coeff=shape.blocks.iter().map(|x|{
                let v=flat[pos..pos+x.basis.len()].to_vec();pos+=x.basis.len();v
            }).collect::<Vec<_>>();
            assert_eq!(bank.score_member(&coeff).unwrap(),Some(u64::from(table[j])));
            assert_eq!(batch.score_member(&coeff).unwrap(),Some(u64::from(table[j])));
        }
        let mut bad=table;bad[0]^=1;assert!(h.verified_bank(&bad,b).is_err());
    }
}
