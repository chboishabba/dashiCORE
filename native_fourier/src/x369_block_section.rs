//! Block refinement for the actual two-transition reset law.
//! This is a discrete constraint-completion consumer, NOT the continuous
//! recurrent generation law or a trained probabilistic diffusion model.
//! Original class J+K*x+V*z comes from the selected native member.
//! Keep all nine root pairs until every anchor is checked; noninjective
//! transports must not be inverted. Missing is None, not a neutral trit.
fn bal(v:i32)->i32{(v+1).rem_euclid(3)-1}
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
    /// Preserve the full local root masks, but never assume their product
    /// obeys the non-power-of-three vocabulary. Select a concrete global
    /// section by bounded exact gluing across digits; partial token sums
    /// are monotone, so invalid prefixes can be discarded without loss.
    /// Budget refusal is distinct from a proved empty section.
    pub fn complete(&self,masks:&[u32],max_work:usize)
        ->Result<Vec<Option<Vec<u32>>>,&'static str>{
        if masks.len()!=self.anchors.len()*self.classes.len()||max_work==0{
            return Err("block section mask extent");
        }
        if masks!=self.reference().as_slice(){return Err("device root-mask parity");}
        let mut work=0usize;let mut sections=Vec::new();let d=self.classes.len();
        for b in 0..self.anchors.len(){
            let mut candidates=Vec::new();
            // Most significant digits first: invalid vocabulary prefixes
            // are rejected at the earliest possible point.
            for i in (0..d).rev(){
                let scale=3u32.pow(i as u32);
                candidates.push((0..9).filter(|&r|masks[b*d+i]&(1<<r)!=0)
                    .map(|r|self.trace(i,r).into_iter().map(|t|t*scale).collect::<Vec<_>>())
                    .collect::<Vec<_>>());
            }
            fn choose(c:&[Vec<Vec<u32>>],at:usize,v:&mut [u32],vocab:u32,work:&mut usize,max:usize)
                ->Result<bool,&'static str>{
                if at==c.len(){return Ok(true);}
                for row in &c[at]{
                    *work=work.checked_add(row.len()).ok_or("block section work overflow")?;
                    if *work>max{return Err("block section work budget");}
                    if v.iter().zip(row).any(|(&x,&y)|x+y>=vocab){continue;}
                    for (x,y) in v.iter_mut().zip(row){*x+=*y;}
                    if choose(c,at+1,v,vocab,work,max)?{return Ok(true);}
                    for (x,y) in v.iter_mut().zip(row){*x-=*y;}
                }
                Ok(false)
            }
            let mut out=vec![0;self.length];
            if choose(&candidates,0,&mut out,self.vocab,&mut work,max_work)?{
                if out.iter().zip(&self.anchors[b]).any(|(&x,a)|a.map_or(false,|v|v!=x)){
                    return Err("block section lost anchor");
                }
                sections.push(Some(out));
            }else{sections.push(None);}
        }
        Ok(sections)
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
}
