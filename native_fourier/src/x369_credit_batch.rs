//! Exact batched credit for the admitted all-missing, two-transition
//! transported parallel-panel-v2 chart. No claim for longer contexts or
//! active PNF. Original owner addresses and per-trit loss are unchanged.
//! Integer histograms are evidence metadata, not neuronal values.
//! GPU computes the complete local tables; Rust checks their identity
//! against a reference and attaches them to the original CreditBank.
use crate::x369_junction_learning::{Budget,CreditBank,Score,Solution,Work};
use crate::x369_task::ParallelChart;
use std::collections::BTreeMap;

pub const MEMBERS:usize=2*19683;
pub const BINS:usize=36;
pub const CLASSES:usize=81;
/// Token quotient refined by both coefficients of the first history map.
pub const FUTURE_CLASSES:usize=423;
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
    pub fn from_pbin_range(vocab:u32,width:usize,rows:&[[u32;3]])->Result<Self,&'static str>{
        let chart=ParallelChart::new(vocab,width)?;
        let d=chart.lexical_width;
        if rows.is_empty()||rows.len()>1_000_000||d>11||2*d>width{
            return Err("batch credit shape");
        }
        let mut counts=vec![0u32;d*BINS];let mut transitions=0;
        for &[t0,t1,t2] in rows{
            let has_two=t2!=u32::MAX;
            if t0>=vocab||t1>=vocab||(has_two&&t2>=vocab){
                return Err("batch requires one or two lexical transitions");
            }
            transitions+=if has_two{2}else{1};
            let mut x=t0;let mut y=t1;let mut z=if has_two{t2}else{0};
            for i in 0..d{
                let a=(x%3) as usize;let b=(y%3) as usize;let c=(z%3) as usize;
                counts[i*BINS+3*a+b]+=1;
                if has_two{counts[i*BINS+9+9*a+3*b+c]+=1;}
                x/=3;y/=3;z/=3;
            }
        }
        Ok(Self{vocab,width,digits:d,windows:rows.len(),transitions,counts})
    }
    /// Restore the exact sufficient histogram of the admitted reset-two
    /// source. This is not source authentication: the caller must bind the
    /// checkpoint digest and independently replay the original train prefix.
    pub fn from_histogram(vocab:u32,width:usize,windows:usize,transitions:usize,counts:Vec<u32>)
        ->Result<Self,&'static str>{
        let chart=ParallelChart::new(vocab,width)?;
        let digits=chart.lexical_width;
        if windows==0||windows>1_400_000_000||transitions<windows||transitions>2*windows||
            digits>11||2*digits>width||counts.len()!=digits*BINS||
            counts.iter().any(|&x|x as usize>windows){
            return Err("compact credit histogram extent");
        }
        for row in counts.chunks_exact(BINS){
            let one=row[..9].iter().map(|&x|u64::from(x)).sum::<u64>();
            let two=row[9..].iter().map(|&x|u64::from(x)).sum::<u64>();
            if one!=windows as u64||two!=(transitions-windows) as u64{
                return Err("compact credit histogram mass");
            }
            // Every second-step observation belongs to a first-step row
            // with the same (x,z) seam. Global masses alone are insufficient.
            for x in 0..3{for z in 0..3{
                if row[9+9*x+3*z..12+9*x+3*z].iter().map(|&x|u64::from(x)).sum::<u64>()
                    >u64::from(row[3*x+z]){
                    return Err("compact credit histogram causal seam");
                }
            }}
        }
        Ok(Self{vocab,width,digits,windows,transitions,counts})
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
    /// Observable chart (E,V,J,K) with first output E+V*x and
    /// second J+K*x+V*z. Projection is many-to-one; the original
    /// member remains the witness, never an arbitrary inverse.
    pub fn class(row:usize)->usize{
        Self::observable_class(Self::member(row))
    }
    fn observable_class(c:[i8;10])->usize{
        let [r,a,b,t,u,aa,bb,uu,e,f]=c.map(i32::from);
        let E=bal(e+f*r*u*a);let V=bal(f*u*b);
        let J=bal(E+f*t*r*uu*aa);let K=bal(f*t*uu*bb);
        [E,V,J,K].into_iter().enumerate().map(|(i,x)|(x+1) as usize*3usize.pow(i as u32)).sum()
    }
    /// Pull actual selected original coefficients into the observable
    /// reset-window chart. The original member is not overwritten.
    pub fn member_classes(&self,coefficients:&[Vec<i8>])->Result<Vec<usize>,&'static str>{
        let w=self.width;let d=self.digits;
        if coefficients.len()!=2*w+1+d||
            coefficients[..w].iter().any(|c|c.len()!=4)||
            coefficients[w..2*w].iter().any(|c|c.len()!=2)||
            coefficients[2*w].len()!=1||
            coefficients[2*w+1..].iter().any(|c|c.len()!=2)||
            coefficients.iter().flatten().any(|t|!(-1..=1).contains(t)){
            return Err("observable member shape");
        }
        let values=coefficients.iter().flatten().copied().collect::<Vec<_>>();
        if values[6*w]==0{return Err("observable root route empty");}
        Ok((0..d).map(|i|Self::observable_class(self.scope(i).map(|j|values[j]))).collect())
    }
    /// Joint chart (E,V,J,K,H,G), where h(x)=H+G*x and V=f*G.
    /// The exact image is 81+324+18, with an explicit original
    /// preimage for either route sign. Addresses are not learned values.
    pub fn future_class(row:usize)->usize{
        let [r,a,b,t,u,aa,bb,uu,e,f]=Self::member(row).map(i32::from);
        let h=bal(r*u*a);let g=bal(u*b);
        let ee=bal(e+f*h);let v=bal(f*g);
        let j=bal(ee+f*t*r*uu*aa);let k=bal(f*t*uu*bb);
        let base=(ee+1+3*(j+1)+9*(k+1)+27*(h+1)) as usize;
        if g==0{base}
        else if v!=0{81+81*((g+1) as usize/2*2+(v+1) as usize/2)+base}
        else{405+9*((g+1) as usize/2)+(ee+1+3*(h+1)) as usize}
    }
    fn future_decode(q:usize)->[i32;6]{
        let (mut n,v,g)=if q<81{(q,0,0)}
            else if q<405{
                let block=(q-81)/81;
                ((q-81)%81,2*(block%2) as i32-1,2*(block/2) as i32-1)
            }else{
                let n=q-405;let e=(n%3) as i32-1;
                return [e,0,e,0,(n/3%3) as i32-1,2*(n/9) as i32-1];
            };
        let mut a=[0i32;4];for x in &mut a{*x=(n%3) as i32-1;n/=3;}
        let [e,j,k,h]=a;[e,v,j,k,h,g]
    }
    /// Unit-weight future demand for each lexical digit: first post-step
    /// history predicts the actual second input, only on two-step rows.
    /// The second histogram already carries both the later input and label.
    pub fn future_class_loss(&self,digit:usize,q:usize)->u32{
        let [e,v,j,k,h,g]=Self::future_decode(q);
        let old=(e+1+3*(v+1)+9*(j+1)+27*(k+1)) as usize;
        let base=digit*BINS+9;let mut loss=self.class_loss(digit,old);
        for x in 0..3{for z in 0..3{
            if bal(h+g*(x as i32-1))!=z as i32-1{
                for y in 0..3{loss+=self.counts[base+9*x+3*z+y];}
            }
        }}
        loss
    }
    pub fn future_reference(&self)->Vec<u32>{
        (0..self.digits).flat_map(|i|(0..FUTURE_CLASSES).map(move |q|self.future_class_loss(i,q))).collect()
    }
    pub fn verify_future(&self,losses:&[u32])->Result<(),&'static str>{
        if losses.len()!=self.digits*FUTURE_CLASSES{return Err("future quotient extent");}
        for i in 0..self.digits{for q in 0..FUTURE_CLASSES{
            if losses[i*FUTURE_CLASSES+q]!=self.future_class_loss(i,q){return Err("future quotient loss parity");}
        }}
        Ok(())
    }
    pub fn future_json(&self)->String{
        self.json().replace("x369.credit-batch.v2","x369.credit-future.v1")
    }
    pub fn class_loss(&self,digit:usize,mut q:usize)->u32{
        let mut c=[0i32;4];
        for x in &mut c{*x=(q%3) as i32-1;q/=3;}
        let [e,v,j,k]=c;let base=digit*BINS;let mut hits=0;
        for x in 0..3{
            let y=(bal(e+v*(x as i32-1))+1) as usize;
            hits+=self.counts[base+3*x+y];
            for z in 0..3{
                let y=(bal(j+k*(x as i32-1)+v*(z as i32-1))+1) as usize;
                hits+=self.counts[base+9+9*x+3*z+y];
            }
        }
        self.transitions as u32-hits
    }
    /// Loss tables are linear in disjoint source evidence. This is a
    /// bounded arithmetic primitive, not source provenance or an optimum
    /// certificate. Callers verify each range and the terminal prefix.
    pub fn add_verified_range(prior:&[u32],delta:&[u32],start:usize,windows:usize)->Result<Vec<u32>,&'static str>{
        if prior.is_empty()||prior.len()!=delta.len()||prior.len()%CLASSES!=0||
            windows==0||start.checked_add(windows).filter(|&n|n<=1_000_000).is_none(){
            return Err("credit range extent");
        }
        let a=(2*start) as u32;let b=(2*windows) as u32;
        prior.iter().zip(delta).map(|(&x,&y)|{
            if x>a||y>b{return Err("credit range loss bound");}
            x.checked_add(y).ok_or("credit range loss overflow")
        }).collect()
    }
    pub fn class_reference(&self)->Vec<u32>{
        (0..self.digits).flat_map(|i|(0..CLASSES).map(move |q|self.class_loss(i,q))).collect()
    }
    /// Check every returned observable loss, then pull back exactly.
    /// The independently tested class map is unchanged across digits.
    pub fn verify_classes(&self,losses:&[u32])->Result<(),&'static str>{
        if losses.len()!=self.digits*CLASSES{return Err("GPU quotient table extent");}
        for i in 0..self.digits{for q in 0..CLASSES{
            if losses[i*CLASSES+q]!=self.class_loss(i,q){return Err("GPU quotient loss parity");}
        }}
        Ok(())
    }
    /// Exact star contraction on the shared route. Each private digit
    /// fibre is disjoint once the root is fixed. Retain class multiplicity
    /// and an ORIGINAL member for every inhabited class and orientation.
    /// This is min-sum transport, not a probabilistic diffusion claim.
    pub fn quotient_optimum(&self,losses:&[u32],b:Budget)->Result<Solution,&'static str>{
        self.verify_classes(losses)?;
        self.optimum_on_fibres(losses,b,CLASSES,Self::class)
    }
    pub fn future_optimum(&self,losses:&[u32],b:Budget)->Result<Solution,&'static str>{
        self.verify_future(losses)?;
        self.optimum_on_fibres(losses,b,FUTURE_CLASSES,Self::future_class)
    }
    fn optimum_on_fibres(&self,losses:&[u32],b:Budget,classes:usize,class:fn(usize)->usize)
        ->Result<Solution,&'static str>{
        let chart=ParallelChart::new(self.vocab,self.width)?;
        let shape=chart.transported_architecture(self.vocab)?.credit_shape()?;
        let n:usize=shape.blocks.iter().map(|x|x.basis.len()).sum();
        // Conservative logical work charge: original chart classification,
        // class parity, two root messages, and original witness materialization.
        let ops=32*MEMBERS+(if classes==CLASSES{64}else{128})*self.digits*classes+4*n;
        let cells=4*classes+self.digits*classes+3*n;
        if ops>b.work||cells>b.cells||b.scope<10||n!=6*self.width+1+2*self.digits{
            return Err("quotient contraction budget/shape");
        }
        let mut fibres=vec![vec![(0u128,0usize);classes];2];
        for row in 0..MEMBERS{
            let entry=&mut fibres[row/19683][class(row)];
            if entry.0==0{entry.1=row;}
            entry.0+=1;
        }
        let mut best=None::<(u64,Option<u128>,Vec<i8>)>;
        for (route,fibre) in fibres.iter().enumerate(){
            let mut flat=vec![-1;n];let mut loss=0u64;let mut count=Some(1u128);
            for i in 0..self.digits{
                let row=&losses[i*classes..(i+1)*classes];
                let min=(0..classes).filter(|&q|fibre[q].0!=0).map(|q|row[q]).min().ok_or("empty route fibre")?;
                let mut chosen=None;let mut mult=0u128;
                for q in 0..classes{
                    if row[q]==min&&fibre[q].0!=0{
                        mult+=fibre[q].0;
                        if chosen.is_none(){chosen=Some(fibre[q].1);}
                    }
                }
                loss+=u64::from(min);count=count.and_then(|x|x.checked_mul(mult));
                for (slot,t) in self.scope(i).into_iter().zip(Self::member(chosen.ok_or("empty optimal fibre")?)){
                    flat[slot]=t;
                }
            }
            if flat[6*self.width]!=(if route==0{-1}else{1}){return Err("route witness mismatch");}
            let free=n.checked_sub(1+9*self.digits).ok_or("quotient private scope")?;
            count=count.zip(3u128.checked_pow(free as u32)).and_then(|(a,b)|a.checked_mul(b));
            match &mut best{
                None=>best=Some((loss,count,flat)),
                Some((old,m,values)) if loss<*old=>{*old=loss;*m=count;*values=flat;},
                Some((old,m,_)) if loss==*old=>{*m=m.zip(count).and_then(|(a,b)|a.checked_add(b));},
                _=>(),
            }
        }
        let (loss,count,flat)=best.ok_or("empty root")?;
        let mut pos=0;
        let coefficients=shape.blocks.iter().map(|x|{let c=flat[pos..pos+x.basis.len()].to_vec();pos+=x.basis.len();c}).collect();
        Ok(Solution{optimum:Score{loss,count},trace:Vec::new(),coefficients,
            work:Work{cells,operations:ops,peak_scope:10}})
    }
    pub fn quotient_bank(&self,losses:&[u32],b:Budget)->Result<CreditBank,&'static str>{
        self.verify_classes(losses)?;
        if self.digits*MEMBERS>b.cells{return Err("quotient expansion budget");}
        let classes=(0..MEMBERS).map(Self::class).collect::<Vec<_>>();
        let full=(0..self.digits).flat_map(|i|classes.iter().map(move |&q|losses[i*CLASSES+q])).collect::<Vec<_>>();
        self.bank_from_verified_losses(&full,b)
    }
    pub fn future_bank(&self,losses:&[u32],b:Budget)->Result<CreditBank,&'static str>{
        self.verify_future(losses)?;
        if self.digits*MEMBERS>b.cells{return Err("future quotient expansion budget");}
        let classes=(0..MEMBERS).map(Self::future_class).collect::<Vec<_>>();
        let full=(0..self.digits).flat_map(|i|classes.iter().map(move |&q|losses[i*FUTURE_CLASSES+q])).collect::<Vec<_>>();
        self.bank_from_verified_losses(&full,b)
    }
    pub fn reference(&self)->Vec<u32>{
        (0..self.digits).flat_map(|i|(0..MEMBERS).map(move |j|self.loss(i,j))).collect()
    }
    pub fn json(&self)->String{
        format!("{{\"schema\":\"x369.credit-batch.v2\",\"vocab\":{},\"width\":{},\"digits\":{},\"windows\":{},\"transitions\":{},\"counts\":{:?}}}",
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
        self.bank_from_verified_losses(losses,b)
    }
    fn bank_from_verified_losses(&self,losses:&[u32],b:Budget)->Result<CreditBank,&'static str>{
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
    fn compact_histogram_preserves_future_credit_and_refuses_impossible_seam(){
        let h=BatchCredit::from_rows(3,80,&[vec![0,1,2],vec![2,2]]).unwrap();
        let r=BatchCredit::from_histogram(h.vocab,h.width,h.windows,h.transitions,h.counts.clone()).unwrap();
        assert_eq!(h.future_reference(),r.future_reference());
        let mut bad=h.counts.clone();bad[9+3+2]=0;bad[9+9*2+3+2]=1;
        assert!(BatchCredit::from_histogram(h.vocab,h.width,h.windows,h.transitions,bad).is_err());
        let b=Budget{cells:1000000,work:100000000,scope:16};
        let loss=h.future_reference();
        let compact=r.future_optimum(&loss,b).unwrap();
        let expanded=h.future_bank(&loss,b).unwrap();
        assert_eq!(expanded.score_member(&compact.coefficients).unwrap(),Some(compact.optimum.loss));
        assert_eq!(expanded.optimum(b).unwrap().unwrap().optimum,compact.optimum);
    }
    #[test]
    fn joint_observer_is_exact_image_with_both_orientations(){
        let mut counts=[[0usize;FUTURE_CLASSES];2];
        for row in 0..MEMBERS{
            let q=BatchCredit::future_class(row);
            counts[row/19683][q]+=1;
            let [r,a,b,t,u,aa,bb,uu,e,f]=BatchCredit::member(row).map(i32::from);
            let [ce,cv,cj,ck,ch,cg]=BatchCredit::future_decode(q);
            for x in -1..=1{
                let h=bal(r*bal(u*bal(a+b*r*x)));
                let prev=bal(r*bal(uu*bal(aa+bb*r*x)));
                assert_eq!(h,bal(ch+cg*x));
                assert_eq!(bal(e+f*h),bal(ce+cv*x));
                for z in -1..=1{
                    let h2=bal(r*bal(t*r*prev+u*bal(a+b*r*z)));
                    assert_eq!(bal(e+f*h2),bal(cj+ck*x+cv*z));
                }
            }
        }
        assert_eq!(counts[0],counts[1]);
        assert!(counts[0].iter().all(|&n|n>0));
    }
    #[test]
    fn disjoint_gpu_class_credit_is_additive(){
        let rows=vec![vec![0,2047,1],vec![17,19],vec![33,2,7],vec![2047,0],vec![1,4,81]];
        let all=BatchCredit::from_rows(2048,384,&rows).unwrap();
        for cut in 1..rows.len(){
            let left=BatchCredit::from_rows(2048,384,&rows[..cut]).unwrap();
            let right=BatchCredit::from_rows(2048,384,&rows[cut..]).unwrap();
            let a=left.class_reference();let b=right.class_reference();
            assert_eq!(BatchCredit::add_verified_range(&a,&b,cut,rows.len()-cut).unwrap(),all.class_reference());
            let mut bad=b.clone();bad[0]=(2*(rows.len()-cut)+1) as u32;
            assert!(BatchCredit::add_verified_range(&a,&bad,cut,rows.len()-cut).is_err());
        }
        assert!(BatchCredit::add_verified_range(&[0;CLASSES],&[0;CLASSES],0,0).is_err());
        assert!(BatchCredit::add_verified_range(&[1;CLASSES],&[0;CLASSES],0,1).is_err());
        assert!(BatchCredit::add_verified_range(&[0;CLASSES],&[0;CLASSES],1_000_000,1).is_err());
    }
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
        let compact=h.class_reference();
        let compressed=h.quotient_bank(&compact,b).unwrap();
        let s=h.quotient_optimum(&compact,b).unwrap();
        let old=bank.optimum(b).unwrap().unwrap();
        assert_eq!(s.optimum,old.optimum);
        assert_eq!(compressed.score_member(&s.coefficients).unwrap(),Some(s.optimum.loss));
        for j in 0..MEMBERS{assert_eq!(table[j],compact[BatchCredit::class(j)]);}
        let mut counts=[[0usize;CLASSES];2];
        for j in 0..MEMBERS{counts[j/19683][BatchCredit::class(j)]+=1;}
        assert_eq!(counts[0],counts[1]);assert!(counts[0].iter().all(|&n|n>0));
        let mut bad=compact;bad[0]^=1;assert!(h.quotient_optimum(&bad,b).is_err());
        let mut bad=table;bad[0]^=1;assert!(h.verified_bank(&bad,b).is_err());
    }
}
