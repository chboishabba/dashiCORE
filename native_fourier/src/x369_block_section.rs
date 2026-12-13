//! Block refinement for the actual two-transition reset law.
//! This is a discrete constraint-completion consumer, NOT the continuous
//! recurrent generation law or a trained probabilistic diffusion model.
//! Original class J+K*x+V*z comes from the selected native member.
//! Keep all nine root pairs until every anchor is checked; noninjective
//! transports must not be inverted. Missing is None, not a neutral trit.
use std::collections::BTreeMap;
fn bal(v:i32)->i32{(v+1).rem_euclid(3)-1}
/// Original root identity is kept even if two choices have the same
/// continuation signature. A tight bit means the higher digits equal
/// the corresponding digits of vocab-1; a cleared bit is permanently paid.
#[derive(Clone,Copy,Debug)]
struct RootMove { root:usize, equal:u64, greater:u64 }
struct RankedFibre {
    factors:Vec<Vec<RootMove>>,
    memo:BTreeMap<(usize,u64),u64>,
    initial:u64,
    state_cap:usize,
}
fn charge(work:&mut usize,n:usize,max:usize)->Result<(),&'static str>{
    *work=work.checked_add(n).ok_or("block section work overflow")?;
    if *work>max{return Err("block section work budget");} Ok(())
}
impl RankedFibre{
    fn count(&mut self,at:usize,tight:u64,work:&mut usize,max:usize)->Result<u64,&'static str>{
        charge(work,1,max)?;
        if at==self.factors.len(){return Ok(1);}
        if let Some(&n)=self.memo.get(&(at,tight)){return Ok(n);}
        let mut n=0u64;
        // Copy each move before recursion; do not clone the factor list.
        for i in 0..self.factors[at].len(){
            charge(work,1,max)?;
            let m=self.factors[at][i];
            if tight&m.greater==0{
                n=n.checked_add(self.count(at+1,tight&m.equal,work,max)?)
                    .ok_or("block section count overflow")?;
            }
        }
        if self.memo.len()>=self.state_cap{return Err("block continuation state budget");}
        self.memo.insert((at,tight),n);Ok(n)
    }
    fn unrank(&mut self,mut rank:u64,work:&mut usize,max:usize)->Result<Vec<usize>,&'static str>{
        if rank>=self.count(0,self.initial,work,max)?{return Err("block rank outside fibre");}
        let mut tight=self.initial;let mut roots=Vec::new();
        for at in 0..self.factors.len(){
            let mut chosen=None;
            for i in 0..self.factors[at].len(){
                charge(work,1,max)?;
                let m=self.factors[at][i];
                if tight&m.greater!=0{continue;}
                let next=tight&m.equal;
                let n=self.count(at+1,next,work,max)?;
                if rank<n{chosen=Some(m);break;}rank-=n;
            }
            let m=chosen.ok_or("block rank reconstruction")?;
            roots.push(m.root);tight&=m.equal;
        }
        Ok(roots)
    }
    fn rank(&mut self,roots:&[usize],work:&mut usize,max:usize)->Result<u64,&'static str>{
        if roots.len()!=self.factors.len(){return Err("block rank root shape");}
        let mut tight=self.initial;let mut rank=0u64;
        for (at,&root) in roots.iter().enumerate(){
            let mut chosen=false;
            for i in 0..self.factors[at].len(){
                charge(work,1,max)?;
                let m=self.factors[at][i];
                if tight&m.greater!=0{continue;}
                if m.root==root{tight&=m.equal;chosen=true;break;}
                rank=rank.checked_add(self.count(at+1,tight&m.equal,work,max)?)
                    .ok_or("block rank overflow")?;
            }
            if !chosen{return Err("block root outside fibre");}
        }
        Ok(rank)
    }
}
#[derive(Clone,Debug)]
pub struct RankedCompletion{
    pub sections:Vec<Option<Vec<u32>>>,
    pub counts:Vec<u64>,
    pub continuation_states:usize,
    pub charged_work:usize,
    pub distinct_fibres:usize,
}
#[derive(Clone,Debug)]
pub struct BlockSection{
    pub vocab:u32,pub classes:Vec<usize>,pub anchors:Vec<Vec<Option<u32>>>,
    length:usize,
}
impl BlockSection{
    pub fn new(vocab:u32,classes:Vec<usize>,anchors:Vec<Vec<Option<u32>>>)
        ->Result<Self,&'static str>{
        let d=classes.len();
        if !(2..=65536).contains(&vocab)||d==0||d>11||
            3u32.pow((d-1) as u32)>=vocab||3u32.pow(d as u32)<vocab||
            classes.iter().any(|&q|q>=81)||anchors.is_empty()||anchors.len()>4096{
            return Err("block section carrier");
        }
        let length=anchors[0].len();
        if !(3..=64).contains(&length)||anchors.iter().any(|a|a.len()!=length||
            a.iter().flatten().any(|&x|x>=vocab)){
            return Err("block section anchors");
        }
        Ok(Self{vocab,classes,anchors,length})
    }
    /// Root pair index: low radix digit is x_0; next is x_1.
    fn trace(&self,digit:usize,root:usize)->Vec<u32>{
        let q=self.classes[digit];
        let v=(q/3%3) as i32-1;let j=(q/9%3) as i32-1;let k=(q/27%3) as i32-1;
        let mut out=vec![(root%3) as u32,(root/3) as u32];
        while out.len()<self.length{
            let n=out.len();
            let z=bal(j+k*(out[n-2] as i32-1)+v*(out[n-1] as i32-1));
            out.push((z+1) as u32);
        }
        out
    }
    pub fn reference_mask(&self,block:usize,digit:usize)->u32{
        let scale=3u32.pow(digit as u32);
        (0..9).filter(|&root|self.trace(digit,root).iter().zip(&self.anchors[block])
            .all(|(&v,a)|a.map_or(true,|x|x/scale%3==v))).fold(0,|m,r|m|(1<<r))
    }
    pub fn reference(&self)->Vec<u32>{
        (0..self.anchors.len()).flat_map(|b|(0..self.classes.len()).map(move |d|self.reference_mask(b,d))).collect()
    }
    pub fn json(&self)->String{
        // Zero is missing in this metadata encoding; token zero is 1.
        let data=self.classes.iter().map(|&q|q as u32).chain(self.anchors.iter().flatten()
            .map(|v|v.map_or(0,|x|x+1))).collect::<Vec<_>>();
        format!("{{\"schema\":\"x369.block-section.v1\",\"vocab\":{},\"digits\":{},\"blocks\":{},\"length\":{},\"data\":{:?}}}",
            self.vocab,self.classes.len(),self.anchors.len(),self.length,data)
    }
    /// Precompute the exact source-owned trajectories once per digit.
    fn chart(&self)->Vec<Vec<Vec<u32>>>{
        (0..self.classes.len()).map(|d|(0..9).map(|r|self.trace(d,r)).collect()).collect()
    }
    fn fibre(&self,chart:&[Vec<Vec<u32>>],masks:&[u32],work:&mut usize,max:usize)
        ->Result<RankedFibre,&'static str>{
        let mut factors=Vec::new();
        for d in (0..self.classes.len()).rev(){
            let bound=(self.vocab-1)/3u32.pow(d as u32)%3;
            let mut moves=Vec::new();
            for r in 0..9{
                charge(work,1,max)?;
                if masks[d]&(1<<r)==0{continue;}
                charge(work,self.length,max)?;
                let mut equal=0u64;let mut greater=0u64;
                for (i,&x) in chart[d][r].iter().enumerate(){
                    if x==bound{equal|=1u64<<i;}else if x>bound{greater|=1u64<<i;}
                }
                moves.push(RootMove{root:r,equal,greater});
            }
            factors.push(moves);
        }
        let initial=if self.length==64{u64::MAX}else{(1u64<<self.length)-1};
        Ok(RankedFibre{factors,memo:BTreeMap::new(),initial,state_cap:max})
    }
    /// Exact ranked pullback through the vocabulary predicate. Counts
    /// include every original root identity, not only distinct signatures.
    /// A refusal does not establish emptiness. No ambient inventory built.
    pub fn complete_ranked(&self,masks:&[u32],max_work:usize)
        ->Result<RankedCompletion,&'static str>{
        self.complete_ranked_limited(masks,max_work,max_work)
    }
    /// Use the caller's existing cell ceiling to bound the continuation
    /// memo; it is a logical state bound, not a physical byte estimate.
    pub fn complete_ranked_limited(&self,masks:&[u32],max_work:usize,max_states:usize)
        ->Result<RankedCompletion,&'static str>{
        let d=self.classes.len();
        if masks.len()!=self.anchors.len()*d||max_work==0||max_states==0{
            return Err("block section mask extent");
        }
        let mut work=0usize;
        charge(&mut work,d*9*self.length,max_work)?;
        let chart=self.chart();
        // Shared inverse images, not repeated traversal of each root.
        charge(&mut work,d*12*self.length,max_work)?;
        let mut support=vec![vec![[0u32;3];self.length];d];
        for i in 0..d{for r in 0..9{for (t,&v) in chart[i][r].iter().enumerate(){
            support[i][t][v as usize]|=1<<r;
        }}}
        let mut sections=Vec::new();let mut counts=Vec::new();let mut states=0;
        // Identical original root masks are literally the same pulled
        // fibre. Cache only after full parity, and validate all anchors.
        let mut cache=BTreeMap::<Vec<u32>,(u64,Option<Vec<u32>>)>::new();
        for (b,anchors) in self.anchors.iter().enumerate(){
            let key=&masks[b*d..(b+1)*d];
            for i in 0..d{
                charge(&mut work,self.length,max_work)?;
                let scale=3u32.pow(i as u32);
                let mut expected=511u32;
                for (t,a) in anchors.iter().enumerate(){
                    if let Some(x)=a{expected&=support[i][t][(x/scale%3) as usize];}
                }
                if key[i]!=expected{return Err("device root-mask parity");}
            }
            charge(&mut work,d+self.length,max_work)?;
            if let Some((n,row))=cache.get(key){
                if let Some(row)=row{
                    if row.iter().zip(anchors).any(|(&x,a)|a.map_or(false,|v|v!=x)){
                        return Err("cached section lost anchor");
                    }
                }
                counts.push(*n);sections.push(row.clone());continue;
            }
            let mut fibre=self.fibre(&chart,key,&mut work,max_work)?;
            fibre.state_cap=max_states;
            let n=fibre.count(0,fibre.initial,&mut work,max_work)?;
            counts.push(n);
            if n==0{sections.push(None);}
            else{
                let roots=fibre.unrank(0,&mut work,max_work)?;
                if fibre.rank(&roots,&mut work,max_work)?!=0{return Err("block rank roundtrip");}
                charge(&mut work,d*self.length,max_work)?;
                let mut out=vec![0;self.length];
                for (at,&r) in roots.iter().enumerate(){
                    let i=d-1-at;let scale=3u32.pow(i as u32);
                    for (x,&v) in out.iter_mut().zip(&chart[i][r]){*x+=scale*v;}
                }
                if out.iter().zip(anchors).any(|(&x,a)|x>=self.vocab||a.map_or(false,|v|v!=x)){
                    return Err("block section lost anchor or vocabulary");
                }
                sections.push(Some(out));
            }
            states+=fibre.memo.len();
            charge(&mut work,d+self.length,max_work)?;
            cache.insert(key.to_vec(),(n,sections.last().unwrap().clone()));
        }
        Ok(RankedCompletion{sections,counts,continuation_states:states,charged_work:work,distinct_fibres:cache.len()})
    }
    pub fn complete(&self,masks:&[u32],max_work:usize)
        ->Result<Vec<Option<Vec<u32>>>,&'static str>{
        Ok(self.complete_ranked(masks,max_work)?.sections)
    }

}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn x369_block_section_neutral_missing_noninjective_and_vocabulary(){
        // J=0, K=0, V=0: every subsequent trit is neutral. An
        // observed neutral is different from an absent anchor.
        let p=BlockSection::new(3,vec![40],vec![
            vec![None,None,Some(1),None],
            vec![None,None,Some(0),None],
            vec![Some(0),Some(2),None,None]]).unwrap();
        let m=p.reference();assert_eq!(m,vec![511,0,64]);
        let x=p.complete(&m,10000).unwrap();
        assert_eq!(x,vec![Some(vec![0,0,1,1]),None,Some(vec![0,2,1,1])]);
        assert!(p.complete(&[511,0,0],10000).is_err());
        // Two-digit 8-token vocabulary excludes 8. Each digit root
        // can match in isolation, but the resulting token is invalid.
        let q=BlockSection::new(8,vec![49,49],vec![vec![Some(0),Some(0),None]]).unwrap();
        assert_eq!(q.reference(),vec![1,1]);
        assert_eq!(q.complete(&q.reference(),10000).unwrap(),vec![None]);
    }
    #[test]fn x369_ranked_pullback_counts_and_original_root_roundtrip(){
        for vocab in [3,4,8,9,17,26,27]{
            let d=if vocab<=3{1}else if vocab<=9{2}else{3};
            let p=BlockSection::new(vocab,(0..d).map(|i|[40,49,65][i]).collect(),
                vec![vec![None;5]]).unwrap();
            let chart=p.chart();let masks=p.reference();let mut w=0;
            let mut f=p.fibre(&chart,&masks,&mut w,1_000_000).unwrap();
            let mut expected=Vec::new();
            for k in 0..9usize.pow(d as u32){
                let roots=(0..d).map(|i|k/9usize.pow((d-1-i) as u32)%9).collect::<Vec<_>>();
                let ok=(0..5).all(|t|roots.iter().enumerate().map(|(at,&r)|{
                    let i=d-1-at;chart[i][r][t]*3u32.pow(i as u32)
                }).sum::<u32>()<vocab);
                if ok{expected.push(roots);}
            }
            assert_eq!(f.count(0,f.initial,&mut w,1_000_000).unwrap(),expected.len() as u64);
            for (k,roots) in expected.iter().enumerate(){
                assert_eq!(f.unrank(k as u64,&mut w,1_000_000).unwrap(),*roots);
                assert_eq!(f.rank(roots,&mut w,1_000_000).unwrap(),k as u64);
            }
            let z=p.complete_ranked(&masks,1_000_000).unwrap();
            assert_eq!(z.counts,vec![expected.len() as u64]);
            assert!(p.complete_ranked(&masks,z.charged_work-1).is_err());
        }
        let p=BlockSection::new(2048,vec![40;7],vec![vec![None;64]]).unwrap();
        let z=p.complete_ranked(&p.reference(),1_000_000).unwrap();
        assert_eq!(z.counts,vec![2048u64*2048]);
        assert!(z.continuation_states<64);
        assert!(p.complete_ranked_limited(&p.reference(),1_000_000,1).is_err());
        let q=BlockSection::new(2048,vec![40;7],vec![vec![None;64];128]).unwrap();
        let y=q.complete_ranked(&q.reference(),1_000_000).unwrap();
        assert_eq!(y.distinct_fibres,1);
        assert_eq!(y.continuation_states,z.continuation_states);
        assert_eq!(y.counts,vec![2048u64*2048;128]);
    }

}
