//! Host-only functional LILA runner. Native Rust acquisition and generation.
//! Corpus bytes and tokenizer identity are verified by the existing Leech
//! orchestration boundary; this binary accepts only its explicit token stream.
//! No GPU device, float learner, historical checkpoint or expected GPU oracle.
use dashi_native_fourier::x369_junction_learning::{Budget,CreditBank,Solution};
use dashi_native_fourier::x369_credit_batch::{BatchCredit,MEMBERS,CLASSES,FUTURE_CLASSES,BINS};
use dashi_native_fourier::x369_resident_plan::GenerationPlan;
use dashi_native_fourier::x369_block_section::{BlockSection,RetainedBlock};
use dashi_native_fourier::x369_task::{corpus_architecture,TaskArchitecture,TokenEpisode,TaskModel,TokenMetrics,ParallelChart,SupportAxis,FieldEpisode,FutureInputDemand,SUPPORT_AXES};
use std::{fs,io::{Read,Write},path::{Path,PathBuf}};

type R<T>=Result<T,Box<dyn std::error::Error>>;
const ARCH:&str="radix-local-v1";
fn fail<T>(e:&'static str)->R<T>{Err(e.into())}
fn read(path:&Path,max:usize)->R<String>{
    let mut s=String::new();
    fs::File::open(path)?.take((max+1) as u64).read_to_string(&mut s)?;
    if s.len()>max{return fail("input byte budget");}Ok(s)
}
fn num<T:std::str::FromStr>(it:&mut std::str::SplitWhitespace<'_>)->R<T>{
    it.next().ok_or("missing input number")?.parse().map_err(|_|"invalid input number".into())
}
fn identity(s:&str)->bool{s.len()==64&&s.bytes().all(|v|v.is_ascii_digit()||(b'a'..=b'f').contains(&v))}
struct Corpus{vocab:u32,rows:Vec<Vec<u32>>}
fn corpus(path:&Path)->R<Corpus>{
    let raw=read(path,64<<20)?;let mut it=raw.split_whitespace();
    if it.next()!=Some("X369TOKENS1"){return fail("token stream version");}
    let vocab:u32=num(&mut it)?;let n:usize=num(&mut it)?;
    if !(2..=65536).contains(&vocab)||n==0||n>1_000_000{return fail("token stream shape");}
    let mut rows=Vec::new();
    for _ in 0..n{
        let k:usize=num(&mut it)?;if !(2..=65).contains(&k){return fail("bounded corpus episode");}
        let r=(0..k).map(|_|num(&mut it)).collect::<R<Vec<u32>>>()?;
        if r.iter().any(|&t|t>=vocab){return fail("token address outside original vocabulary");}
        rows.push(r);
    }
    if it.next().is_some(){return fail("extra token stream data");}
    Ok(Corpus{vocab,rows})
}
fn budget(a:&[String])->R<Budget>{
    if a.len()!=3{return fail("budget needs cells work scope");}
    let b=Budget{cells:a[0].parse()?,work:a[1].parse()?,scope:a[2].parse()?};
    if b.cells==0||b.work==0||b.scope==0||b.cells>10_000_000||b.work>1_000_000_000||b.scope>24{
        return fail("runner resource budget");
    }
    Ok(b)
}
fn restore(path:&Path,id:&str,vocab:u32,b:Budget)->R<CreditBank>{restore_arch(path,id,vocab,ARCH,b)}
fn restore_arch(path:&Path,id:&str,vocab:u32,arch:&str,b:Budget)->R<CreditBank>{
    let s=read(path,128<<20)?;let (head,body)=s.split_once('\n').ok_or("model header")?;
    if head!=format!("X369MODEL1 {arch} {vocab} {id}"){return fail("checkpoint source/architecture identity");}
    Ok(CreditBank::restore(body,b.cells,b.scope)?)
}
fn save(dir:&Path,id:&str,vocab:u32,bank:&CreditBank)->R<PathBuf>{save_arch(dir,id,vocab,ARCH,bank)}
fn save_arch(dir:&Path,id:&str,vocab:u32,arch:&str,bank:&CreditBank)->R<PathBuf>{
    let dst=dir.join(format!("credit_{:08}.x369",bank.windows()));
    let tmp=dir.join(format!(".credit_{:08}.pending",bank.windows()));
    let body=bank.snapshot();
    if body.len()>=(128<<20)-256{return fail("checkpoint exceeds restore byte budget");}
    let mut f=fs::OpenOptions::new().write(true).create_new(true).open(&tmp)?;
    writeln!(f,"X369MODEL1 {arch} {vocab} {id}")?;
    f.write_all(body.as_bytes())?;f.sync_all()?;drop(f);
    // Exclusive publication on the same local filesystem. A crash before
    // publication leaves a pending file, never a falsely valid checkpoint.
    fs::hard_link(&tmp,&dst)?;fs::remove_file(&tmp)?;fs::File::open(dir)?.sync_all()?;
    Ok(dst)
}
fn model(a:&TaskArchitecture,bank:&CreditBank,b:Budget)->R<TaskModel>{
    let shape=a.credit_shape()?;bank.compatible_window(&shape,shape.blocks.len())?;
    let s=bank.optimum(b)?.ok_or("empty retained model family")?;
    if bank.score_member(&s.coefficients)?!=Some(s.optimum.loss){return fail("retained optimum witness mismatch");}
    Ok(a.lower_member(&s.coefficients,s.optimum,s.work)?)
}
fn print_metrics(m:TokenMetrics,baseline:u64,elapsed:u128){
    println!("{{\"tokens\":{},\"exact\":{},\"invalid\":{},\"trit_loss\":{},\"constant_baseline_exact\":{},\"elapsed_ns\":{}}}",
        m.tokens,m.exact,m.invalid,m.trit_loss,baseline,elapsed);
}
// Matched-prefix controls and a bounded consumer-relative lexical repair.
// Token IDs are external codebook addresses. Counts are evidence metadata;
// the proposed emitted value is the original packed ternary codeword.
// Never use evaluation labels to select an address or a repair.
use std::collections::{BTreeMap,BTreeSet};
type Context=(Option<u32>,u32);
#[derive(Default)]
struct Evidence{counts:BTreeMap<u32,u64>,base_hits:u64,n:u64}
impl Evidence{
    fn add(&mut self,y:u32,base:Option<u32>){
        *self.counts.entry(y).or_default()+=1;
        self.base_hits+=(base==Some(y)) as u64;self.n+=1;
    }
    fn mode(&self)->Option<(u32,u64)>{
        self.counts.iter().map(|(&id,&n)|(id,n))
            .max_by_key(|&(id,n)|(n,std::cmp::Reverse(id)))
    }
    fn repair(&self)->Option<u32>{
        // Predetermined minimum support and strict empirical gain over
        // the accepted model on this exact training context.
        let (id,n)=self.mode()?;
        if self.n>=2&&n>self.base_hits{Some(id)}else{None}
    }
}
#[derive(Default)]
struct AuditMetrics{
    tokens:u64,native:u64,majority:u64,bigram:u64,context:u64,repair:u64,
    repaired:u64,seen_context:u64,invalid:u64
}
impl AuditMetrics{
    fn add(&mut self,y:u32,base:Option<u32>,majority:u32,bigram:u32,context:u32,
        repair:Option<u32>,seen:bool){
        self.tokens+=1;self.native+=(base==Some(y)) as u64;
        self.majority+=(majority==y) as u64;self.bigram+=(bigram==y) as u64;
        self.context+=(context==y) as u64;
        self.repair+=(repair.or(base)==Some(y)) as u64;
        self.repaired+=repair.is_some() as u64;self.seen_context+=seen as u64;
        self.invalid+=base.is_none() as u64;
    }
    fn json(&self)->String{
        format!("{{\"tokens\":{},\"native_exact\":{},\"prefix_majority_exact\":{},\"bigram_exact\":{},\"two_token_backoff_exact\":{},\"repair_exact\":{},\"repair_applied\":{},\"seen_context\":{},\"native_invalid\":{}}}",
            self.tokens,self.native,self.majority,self.bigram,self.context,self.repair,self.repaired,self.seen_context,self.invalid)
    }
}
fn audit(train:&Corpus,eval:&Corpus,bank:&CreditBank,a:&TaskArchitecture,b:Budget)->R<()>{
    if train.vocab!=eval.vocab||bank.windows()==0||bank.windows()>train.rows.len(){
        return fail("audit training prefix identity or vocabulary");
    }
    let m=model(a,bank,b)?;
    let prefix=&train.rows[..bank.windows()];
    let mut global=Evidence::default();
    let mut bi=BTreeMap::<u32,Evidence>::new();
    let mut contexts=BTreeMap::<Context,Evidence>::new();
    let mut seen_windows=BTreeSet::new();
    for row in prefix{
        seen_windows.insert(row.as_slice());let mut h=a.reset_history()?;
        for (i,pair) in row.windows(2).enumerate(){
            let (x,y)=(pair[0],pair[1]);let p=m.predict(x,&h)?;
            let key=(if i==0{None}else{Some(row[i-1])},x);
            global.add(y,p.token);bi.entry(x).or_default().add(y,p.token);
            contexts.entry(key).or_default().add(y,p.token);h=p.next_history;
        }
    }
    let (majority,_)=global.mode().ok_or("empty training transitions")?;
    let repair=contexts.iter().filter_map(|(&k,e)|e.repair().map(|id|(k,id)))
        .collect::<BTreeMap<_,_>>();
    // Every proposed output must resolve through the original codebook.
    for &id in repair.values(){a.output_codes.encode(id)?;}
    let mut total=AuditMetrics::default();let mut novel=AuditMetrics::default();
    let mut unseen_context=AuditMetrics::default();let mut train_metrics=AuditMetrics::default();
    let evaluate=|rows:&[Vec<u32>],total:&mut AuditMetrics,
        mut novel:Option<&mut AuditMetrics>,mut unseen:Option<&mut AuditMetrics>|
        ->R<usize>{
        let mut overlap=0usize;
        for row in rows{
            let known=seen_windows.contains(row.as_slice());
            overlap+=known as usize;let mut h=a.reset_history()?;
            for (i,pair) in row.windows(2).enumerate(){
                let (x,y)=(pair[0],pair[1]);let p=m.predict(x,&h)?;
                let key=(if i==0{None}else{Some(row[i-1])},x);
                let bigram=bi.get(&x).and_then(Evidence::mode).map_or(majority,|v|v.0);
                let ctx=contexts.get(&key);
                let contextual=ctx.and_then(Evidence::mode).map_or(bigram,|v|v.0);
                let r=repair.get(&key).copied();
                total.add(y,p.token,majority,bigram,contextual,r,ctx.is_some());
                if !known{if let Some(ref mut z)=novel{
                    z.add(y,p.token,majority,bigram,contextual,r,ctx.is_some());
                }}
                if ctx.is_none(){if let Some(ref mut z)=unseen{
                    z.add(y,p.token,majority,bigram,contextual,r,false);
                }}
                h=p.next_history;
            }
        }
        Ok(overlap)
    };
    evaluate(prefix,&mut train_metrics,None,None)?;
    if train_metrics.repair<train_metrics.native{return fail("context repair reduced training exact score");}
    let eval_overlap=evaluate(&eval.rows,&mut total,Some(&mut novel),Some(&mut unseen_context))?;
    println!("{{\"training_windows\":{},\"training_transitions\":{},\"evaluation_windows\":{},\"exact_prefix_window_overlap\":{},\"repair_contexts\":{},\"prefix_majority_address\":{},\"train\":{},\"evaluation\":{},\"unseen_windows\":{},\"unseen_contexts\":{}}}",
        prefix.len(),global.n,eval.rows.len(),eval_overlap,repair.len(),majority,
        train_metrics.json(),total.json(),novel.json(),unseen_context.json());
    Ok(())
}
// Explicit independently admitted context stream. Source references,
 // causal alignment, and hashes are checked by the Leech owner.
 // No hidden lookup, floating score, or target-derived evidence.
struct ParallelStep{token:u32,target:u32,axes:[SupportAxis;SUPPORT_AXES]}
struct ParallelCorpus{vocab:u32,width:usize,transported:bool,rows:Vec<Vec<ParallelStep>>}
fn parallel_corpus(path:&Path)->R<ParallelCorpus>{
    let raw=read(path,64<<20)?;let mut it=raw.split_whitespace();
    let transported=match it.next(){Some("X369PARALLEL1")=>false,Some("X369PARALLEL2")=>true,_=>return fail("parallel stream version")};
    let vocab:u32=num(&mut it)?;let width:usize=num(&mut it)?;let n:usize=num(&mut it)?;
    ParallelChart::new(vocab,width)?;
    if n==0||n>1_000_000{return fail("parallel stream shape");}
    let mut rows=Vec::new();
    for _ in 0..n{
        let k:usize=num(&mut it)?;if !(1..=64).contains(&k){return fail("parallel episode scope");}
        let mut row=Vec::<ParallelStep>::new();
        for _ in 0..k{
            let token:u32=num(&mut it)?;let target:u32=num(&mut it)?;
            if token>=vocab||target>=vocab||row.last().is_some_and(|p|p.target!=token){
                return fail("parallel lexical continuity");
            }
            let mut axes=[SupportAxis{present:false,positive:false,negative:false,authenticated:false};SUPPORT_AXES];
            for axis in &mut axes{
                let mut trits=[0i8;5];for t in &mut trits{*t=num(&mut it)?;}
                *axis=SupportAxis::from_trits(trits)?;
            }
            row.push(ParallelStep{token,target,axes});
        }
        rows.push(row);
    }
    if it.next().is_some(){return fail("extra parallel stream data");}
    Ok(ParallelCorpus{vocab,width,transported,rows})
}
fn parallel_episode(chart:&ParallelChart,a:&TaskArchitecture,row:&[ParallelStep])->R<FieldEpisode>{
    Ok(FieldEpisode{initial:a.reset_history()?,steps:row.iter().map(|s|
        Ok((chart.frame(a,s.token,&s.axes)?,s.target))).collect::<Result<Vec<_>,&'static str>>()?})
}
#[derive(Clone,Copy)]
struct FuturePolicy{horizon:usize,expert:usize,history_site:usize,input_site:usize,weight:u64,semantic:bool,target_mask:u16,fit_prefix:usize}
impl FuturePolicy{
    fn parse(args:&[String])->R<Self>{
        if args.len()!=5{return fail("future policy needs horizon expert history_site input_site weight");}
        let p=Self{horizon:args[0].parse()?,expert:args[1].parse()?,history_site:args[2].parse()?,
            input_site:args[3].parse()?,weight:args[4].parse()?,semantic:false,target_mask:0,fit_prefix:0};
        if p.horizon==0||p.horizon>64||p.weight==0{return fail("future horizon/weight");}
        Ok(p)
    }
    fn parse_semantic(args:&[String])->R<Self>{
        if args.len()!=2&&args.len()!=4{return fail("semantic future horizon, weight and optional selected mask/prefix");}
        let p=Self{horizon:args[0].parse()?,weight:args[1].parse()?,expert:0,
            history_site:0,input_site:0,semantic:true,
            target_mask:if args.len()==4{args[2].parse()?}else{(1<<SUPPORT_AXES)-1},
            fit_prefix:if args.len()==4{args[3].parse()?}else{0}};
        if p.horizon==0||p.horizon>64||p.weight==0||p.target_mask==0||
            p.target_mask>=(1<<SUPPORT_AXES)||p.fit_prefix>4096||
            (args.len()==4&&p.fit_prefix==0){return fail("semantic future policy");}
        Ok(p)
    }
    fn check(self,c:&ParallelCorpus,a:&TaskArchitecture)->R<()>{
        if self.expert>=a.network.experts.len()||self.history_site>=c.width||self.input_site>=c.width||
            !c.rows.iter().any(|r|r.len()>self.horizon){return fail("future policy chart or empty target scope");}
        if self.semantic{
            let chart=ParallelChart::new(c.vocab,c.width)?;
            for site in chart.lexical_width..chart.lexical_width+5*SUPPORT_AXES{
                Self::semantic_site(&chart,site)?;
            }
            if !c.rows.iter().any(|r|r.iter().skip(self.horizon).any(|s|
                s.axes.iter().any(|a|a.present&&a.authenticated))){
                return fail("no authenticated semantic future observations");
            }
        }
        Ok(())
    }
    // Original support-map section. Do not use an arbitrary new embedding;
    // retain the complete signed/residual axis word, outside the first two
    // lexical history bands. Later recurrence is still the original owner.
    fn semantic_site(chart:&ParallelChart,site:usize)->R<usize>{
        chart.support_map.iter().enumerate().skip(2*chart.lexical_width)
            .find_map(|(i,&s)|(s==site).then_some(i)).ok_or("no original semantic history section".into())
    }
    fn train_noncollapse(self,c:&ParallelCorpus,end:usize)->R<()>{
        if !self.semantic{return Ok(())}
        let mut masks=[0u8;SUPPORT_AXES];
        // Recheck the train-only SLR proposed target section against
        // original full support words. On a newly acquired collision,
        // refuse before changing the bank: a different objective cannot
        // silently inherit old compact losses.
        if self.fit_prefix>c.rows.len(){return fail("target selection prefix outside training source");}
        if self.fit_prefix!=0{
            let mut fibres=BTreeMap::<Vec<[i8;5]>,Vec<[i8;5]>>::new();
            for row in &c.rows[..end.max(self.fit_prefix)]{
                for step in row.iter().skip(self.horizon){
                    let full=step.axes.iter().map(|a|a.trits()).collect::<Result<Vec<_>,_>>()?;
                    let retained=full.iter().enumerate().filter(|(i,_)|self.target_mask&(1u16<<*i)!=0)
                        .map(|(_,a)|*a).collect::<Vec<_>>();
                    if let Some(old)=fibres.get(&retained){
                        if old!=&full{return fail("selected future target fibre collision: reopen original evidence");}
                    }else{fibres.insert(retained,full);}
                    if fibres.len()>65536{return fail("target section verification budget");}
                }
            }
        }
        for row in &c.rows[..end]{
            for step in row.iter().skip(self.horizon){
                for (i,a) in step.axes.iter().enumerate(){
                    if self.target_mask&(1u16<<i)!=0&&a.present&&a.authenticated{
                        masks[i]|=1<<(2*(a.positive as u8)+(a.negative as u8));
                    }
                }
            }
        }
        // A declared training prefix must actually expose at least two
        // distinct original support states on one axis. Never use dev
        // or heldout evidence to choose the target geometry.
        if !masks.iter().any(|v|v.count_ones()>1){return fail("collapsed semantic target training prefix")}
        Ok(())
    }
    fn arch(self,base:&str)->String{
        if self.semantic{
            if self.fit_prefix!=0{return format!("{base}-semantic-future-panel-v1-h{}-w{}-m{}-p{}",self.horizon,self.weight,self.target_mask,self.fit_prefix)}
            return format!("{base}-semantic-future-v1-h{}-w{}",self.horizon,self.weight)
        }
        format!("{base}-future-v1-h{}-e{}-s{}-i{}-w{}",self.horizon,self.expert,
            self.history_site,self.input_site,self.weight)
    }
    fn demands(self,ep:&FieldEpisode,chart:&ParallelChart)->R<Vec<FutureInputDemand>>{
        if !self.semantic{return Ok((0..ep.steps.len().saturating_sub(self.horizon)).map(|t|FutureInputDemand{
            after_step:t,target_step:t+self.horizon,input_site:self.input_site,
            history_terms:vec![(1,self.expert,self.history_site)],penalty:Some(self.weight)
        }).collect())}
        let mut out=Vec::new();
        for t in 0..ep.steps.len().saturating_sub(self.horizon){
            let target=ep.steps[t+self.horizon].0.trits();
            for axis in 0..SUPPORT_AXES{
                if self.target_mask&(1u16<<axis)==0{continue}
                let offset=chart.lexical_width+5*axis;
                let a=SupportAxis::from_trits(target[offset..offset+5].try_into().map_err(|_|"semantic target extent")?)?;
                // Unavailable and unauthenticated observations are not
                // negative labels. A neutral authenticated row is valid.
                if !a.present||!a.authenticated{continue}
                for site in offset..offset+5{
                    if out.len()>=4096{return fail("semantic future demand budget")}
                    out.push(FutureInputDemand{after_step:t,target_step:t+self.horizon,input_site:site,
                        history_terms:vec![(1,0,Self::semantic_site(chart,site)?)],penalty:Some(self.weight)});
                }
            }
        }
        Ok(out)
    }
}
fn parallel_train(c:&ParallelCorpus,id:&str,dir:&Path,max_new:usize,b:Budget,resume:&str,
    future:Option<FuturePolicy>)->R<()>{
    if max_new==0||max_new>4096{return fail("training update budget");}
    let chart=ParallelChart::new(c.vocab,c.width)?;
    let a=if c.transported{chart.transported_architecture(c.vocab)?}else{chart.architecture(c.vocab)?};
    let base=format!("parallel-panel-v{}-w{}",if c.transported{2}else{1},c.width);
    let arch=if let Some(p)=future{p.check(c,&a)?;p.arch(&base)}else{base};
    let shape=a.credit_shape()?;
    let mut bank=if resume=="-"{CreditBank::new(&shape,shape.blocks.len())?}
        else{restore_arch(Path::new(resume),id,c.vocab,&arch,b)?};
    bank.compatible_window(&shape,shape.blocks.len())?;
    if bank.windows()>c.rows.len(){return fail("checkpoint cursor outside training stream");}
    fs::create_dir_all(dir)?;
    let start=bank.windows();let end=start.saturating_add(max_new).min(c.rows.len());
    if let Some(p)=future{p.train_noncollapse(c,end)?;}
    for row in &c.rows[start..end]{
        let ep=parallel_episode(&chart,&a,row)?;
        let mut next=bank.clone();let now=std::time::Instant::now();
        if let Some(p)=future{
            let demands=[p.demands(&ep,&chart)?];
            let (s,_,actual)=a.observe_future_fields(&mut next,std::slice::from_ref(&ep),&demands,
                Some(1),b)?.ok_or("parallel future training hard obstruction")?;
            let dst=save_arch(dir,id,c.vocab,&arch,&next)?;bank=next;
            println!("{{\"windows\":{},\"total_windows\":{},\"combined_loss\":{},\"window_token_trit_loss\":{},\"window_future_targets\":{},\"window_future_misses\":{},\"window_future_loss\":{},\"retained_rows\":{},\"retained_factors\":{},\"work\":{},\"charged_cells\":{},\"peak_scope\":{},\"elapsed_ns\":{},\"checkpoint\":\"{}\"}}",
                bank.windows(),c.rows.len(),s.optimum.loss,actual.token.trit_loss,actual.future_targets,
                actual.future_misses,actual.future_loss,bank.rows(),bank.factors(),s.work.operations,
                s.work.cells,s.work.peak_scope,now.elapsed().as_nanos(),dst.file_name().unwrap().to_string_lossy());
            std::io::stdout().flush()?;
            continue
        }
        let q=a.unroll_fields_with_penalty(std::slice::from_ref(&ep),Some(1))?;
        let s=next.observe_consumers(&q.junction,q.learned_blocks,b)?.ok_or("parallel training hard obstruction")?;
        let m=a.lower_member(&s.coefficients,s.optimum,s.work)?;
        let actual=m.evaluate_fields(&[ep])?;
        let prev=bank.score_member(&s.coefficients)?.ok_or("old hard evidence lost")?;
        if next.score_member(&s.coefficients)?!=Some(s.optimum.loss)||
            prev.checked_add(actual.trit_loss)!=Some(s.optimum.loss){
            return fail("parallel replay disagrees with accumulated credit");
        }
        let dst=save_arch(dir,id,c.vocab,&arch,&next)?;bank=next;
        println!("{{\"windows\":{},\"total_windows\":{},\"trit_loss\":{},\"retained_rows\":{},\"retained_factors\":{},\"work\":{},\"charged_cells\":{},\"peak_scope\":{},\"demanded_trace\":{},\"computational_width\":{},\"elapsed_ns\":{},\"checkpoint\":\"{}\"}}",
            bank.windows(),c.rows.len(),s.optimum.loss,bank.rows(),bank.factors(),s.work.operations,s.work.cells,
            s.work.peak_scope,q.junction.variables,c.width,now.elapsed().as_nanos(),dst.file_name().unwrap().to_string_lossy());
        std::io::stdout().flush()?;
    }
    Ok(())
}
fn parallel_eval(c:&ParallelCorpus,id:&str,path:&Path,base:u32,b:Budget,future:Option<FuturePolicy>)->R<()>{
    if base>=c.vocab{return fail("baseline address");}
    let chart=ParallelChart::new(c.vocab,c.width)?;
    let a=if c.transported{chart.transported_architecture(c.vocab)?}else{chart.architecture(c.vocab)?};
    let name=format!("parallel-panel-v{}-w{}",if c.transported{2}else{1},c.width);
    let arch=if let Some(p)=future{p.check(c,&a)?;p.arch(&name)}else{name};
    let bank=restore_arch(path,id,c.vocab,&arch,b)?;
    if bank.windows()==0{return fail("untrained checkpoint");}
    let m=model(&a,&bank,b)?;let now=std::time::Instant::now();let mut all=TokenMetrics::default();
    let mut baseline=0;
    let(mut future_targets,mut future_misses,mut future_loss,mut objective)=(0u64,0u64,0u64,0u64);
    let(mut full_targets,mut full_misses)=(0u64,0u64);
    for row in &c.rows{
        let ep=parallel_episode(&chart,&a,row)?;
        let z=if let Some(p)=future{
            let demands=[p.demands(&ep,&chart)?];
            let x=m.evaluate_future_fields(std::slice::from_ref(&ep),&demands,Some(1))?;
            future_targets=future_targets.checked_add(x.future_targets).ok_or("evaluation target overflow")?;
            future_misses=future_misses.checked_add(x.future_misses).ok_or("evaluation miss overflow")?;
            future_loss=future_loss.checked_add(x.future_loss).ok_or("evaluation future loss overflow")?;
            objective=objective.checked_add(x.objective).ok_or("evaluation combined loss overflow")?;
            if p.fit_prefix!=0{
                // Evaluate every original authenticated consumer on the
                // same frozen selected model; do not use this to refit.
                let original=FuturePolicy{target_mask:(1<<SUPPORT_AXES)-1,fit_prefix:0,..p};
                let demands=[original.demands(&ep,&chart)?];
                let y=m.evaluate_future_fields(std::slice::from_ref(&ep),&demands,Some(1))?;
                if y.token.trit_loss!=x.token.trit_loss{return fail("independent full consumer replay mismatch")}
                full_targets=full_targets.checked_add(y.future_targets).ok_or("full evaluation target overflow")?;
                full_misses=full_misses.checked_add(y.future_misses).ok_or("full evaluation miss overflow")?;
            }
            x.token
        }else{m.evaluate_fields(&[ep])?};
        all.tokens+=z.tokens;all.exact+=z.exact;all.invalid+=z.invalid;all.trit_loss+=z.trit_loss;
        baseline+=row.iter().filter(|s|s.target==base).count() as u64;
    }
    if future.is_some_and(|p|p.fit_prefix!=0){
        println!("{{\"tokens\":{},\"exact\":{},\"invalid\":{},\"trit_loss\":{},\"future_targets\":{},\"future_misses\":{},\"future_loss\":{},\"combined_loss\":{},\"full_original_future_targets\":{},\"full_original_future_misses\":{},\"constant_baseline_exact\":{},\"elapsed_ns\":{}}}",
            all.tokens,all.exact,all.invalid,all.trit_loss,future_targets,future_misses,future_loss,
            objective,full_targets,full_misses,baseline,now.elapsed().as_nanos());
    }else if future.is_some(){
        println!("{{\"tokens\":{},\"exact\":{},\"invalid\":{},\"trit_loss\":{},\"future_targets\":{},\"future_misses\":{},\"future_loss\":{},\"combined_loss\":{},\"constant_baseline_exact\":{},\"elapsed_ns\":{}}}",
            all.tokens,all.exact,all.invalid,all.trit_loss,future_targets,future_misses,future_loss,
            objective,baseline,now.elapsed().as_nanos());
    }else{print_metrics(all,baseline,now.elapsed().as_nanos());}
    Ok(())
}
// The actual ablated V2 source is a bounded exact histogram of the
// causal lexical transitions. No evidence-present or longer episode
// can silently enter this specialized receiver.
fn batch_range(c:&ParallelCorpus,start:usize,end:usize)->R<BatchCredit>{
    if !c.transported||start>=end||end>c.rows.len(){
        return fail("credit batch requires admitted disjoint transported source range");
    }
    let zero=SupportAxis{present:false,positive:false,negative:false,authenticated:false};
    let mut rows=Vec::with_capacity(end-start);
    for row in &c.rows[start..end]{
        if row.is_empty()||row.len()>2||row.iter().any(|s|s.axes.iter().any(|a|*a!=zero)){
            return fail("credit batch requires one/two-step all-missing support");
        }
        if row.windows(2).any(|p|p[0].target!=p[1].token){return fail("credit batch broken causal token seam");}
        let mut r=vec![row[0].token];r.extend(row.iter().map(|s|s.target));
        rows.push(r);
    }
    Ok(BatchCredit::from_rows(c.vocab,c.width,&rows)?)
}
fn batch_prefix(c:&ParallelCorpus,windows:usize)->R<BatchCredit>{batch_range(c,0,windows)}
fn batch_arch(width:usize,future:bool)->String{
    format!("parallel-panel-v2-w{width}{}",if future{"-future-all-lexical-h1-v1"}else{""})
}
// Compact future checkpoint: histogram + verified class table. The
// complete original feasible member cost function is represented by
// the joint projection, not by an expanded per-member CreditBank.
// The legacy token checkpoint and generic semantic learner are unchanged.
fn save_compact_future(dir:&Path,id:&str,h:&BatchCredit,losses:&[u32])->R<PathBuf>{
    h.verify_future(losses)?;
    let dst=dir.join(format!("credit_{:08}.x369",h.windows));
    let tmp=dir.join(format!(".credit_{:08}.pending",h.windows));
    let mut f=fs::OpenOptions::new().write(true).create_new(true).open(&tmp)?;
    writeln!(f,"X369MODEL2 {} {} {}",batch_arch(h.width,true),h.vocab,id)?;
    writeln!(f,"{} {}",h.windows,h.transitions)?;
    for x in &h.counts{write!(f,"{x} ")?;}writeln!(f)?;
    for x in losses{write!(f,"{x} ")?;}writeln!(f)?;
    f.sync_all()?;drop(f);
    fs::hard_link(&tmp,&dst)?;fs::remove_file(&tmp)?;fs::File::open(dir)?.sync_all()?;
    Ok(dst)
}
fn restore_compact_future(path:&Path,id:&str,vocab:u32,width:usize,b:Budget)
    ->R<(BatchCredit,Solution)>{
    let raw=read(path,1<<20)?;
    let (head,body)=raw.split_once('\n').ok_or("compact checkpoint header")?;
    if head!=format!("X369MODEL2 {} {vocab} {id}",batch_arch(width,true)){
        return fail("compact checkpoint source/architecture identity");
    }
    let digits=ParallelChart::new(vocab,width)?.lexical_width;
    let mut it=body.split_whitespace();
    let windows:usize=num(&mut it)?;let transitions:usize=num(&mut it)?;
    let counts=(0..digits*BINS).map(|_|num::<u32>(&mut it)).collect::<R<Vec<_>>>()?;
    let losses=(0..digits*FUTURE_CLASSES).map(|_|num::<u32>(&mut it)).collect::<R<Vec<_>>>()?;
    if it.next().is_some(){return fail("extra compact future checkpoint data");}
    let h=BatchCredit::from_histogram(vocab,width,windows,transitions,counts)?;
    if transitions==windows{return fail("compact checkpoint has no future observations");}
    let s=h.future_optimum(&losses,b)?;
    Ok((h,s))
}
fn batch_demands(ep:&FieldEpisode,digits:usize)->Vec<FutureInputDemand>{
    (0..ep.steps.len().saturating_sub(1)).flat_map(|t|(0..digits).map(move |i|FutureInputDemand{
        after_step:t,target_step:t+1,input_site:i,history_terms:vec![(1,0,i)],penalty:Some(1)
    })).collect()
}

fn read_credit_table(path:&Path,n:usize)->R<Vec<u32>>{
    let mut raw=Vec::new();
    fs::File::open(path)?.take((4*n+1) as u64).read_to_end(&mut raw)?;
    if raw.len()!=4*n{return fail("GPU credit table byte extent");}
    Ok(raw.chunks_exact(4).map(|x|u32::from_le_bytes(x.try_into().unwrap())).collect())
}

// Verify the new GPU table on the actual new range, not the old prefix.
// The prior table is a sealed caller-owned intermediate. Full original
// prefix parity and witness replay remain mandatory in batch_commit.
fn batch_merge_range(c:&ParallelCorpus,start:usize,end:usize,previous:&str,
                    delta:&Path,out:&Path,future:bool)->R<()>{
    let h=batch_range(c,start,end)?;
    let classes=if future{FUTURE_CLASSES}else{CLASSES};
    let n=h.digits*classes;
    let losses=read_credit_table(delta,n)?;
    if future{h.verify_future(&losses)?;}else{h.verify_classes(&losses)?;}
    let prior=if start==0{
        if previous!="-"{return fail("empty prefix must have no prior table");}
        vec![0;n]
    }else{
        if previous=="-"{return fail("prior cumulative table required");}
        read_credit_table(Path::new(previous),n)?
    };
    let cumulative=if future{
        prior.iter().zip(&losses).map(|(&x,&y)|{
            if x>3*start as u32||y>3*h.windows as u32{return Err("future range loss bound");}
            x.checked_add(y).ok_or("future range loss overflow")
        }).collect::<Result<Vec<_>,_>>()?
    }else{BatchCredit::add_verified_range(&prior,&losses,start,h.windows)?};
    let mut dst=fs::OpenOptions::new().write(true).create_new(true).open(out)?;
    for v in cumulative{dst.write_all(&v.to_le_bytes())?;}
    dst.sync_all()?;
    println!("{{\"start\":{},\"end\":{},\"new_windows\":{},\"new_transitions\":{},\"verified_gpu_rows\":{},\"terminal_prefix_parity_pending\":true}}",
        start,end,h.windows,h.transitions,n);
    Ok(())
}
// Read back the *device-owned* cumulative bank. Independently verify
// every class difference against the original source range; do not
// publish a host-computed replacement table. Terminal prefix replay
// and checkpoint digest remain independent acceptance boundaries.
fn batch_verify_resident_future(c:&ParallelCorpus,start:usize,end:usize,previous:&str,
                               current:&Path)->R<()>{
    let h=batch_range(c,start,end)?;
    let n=h.digits*FUTURE_CLASSES;
    let next=read_credit_table(current,n)?;
    let prior=if start==0{
        if previous!="-"{return fail("empty resident prefix has no predecessor");}
        vec![0;n]
    }else{
        if previous=="-"{return fail("resident predecessor required");}
        read_credit_table(Path::new(previous),n)?
    };
    if end>1_000_000{return fail("resident cumulative window bound");}
    for (&old,&new) in prior.iter().zip(&next){
        if old>3*start as u32||new>3*end as u32||new<old{
            return fail("resident cumulative loss bound");
        }
    }
    let delta=next.iter().zip(&prior).map(|(&new,&old)|new-old).collect::<Vec<_>>();
    h.verify_future(&delta)?;
    println!("{{\"start\":{},\"end\":{},\"new_windows\":{},\"new_transitions\":{},\"verified_gpu_rows\":{},\"device_cumulative_parity\":true,\"terminal_prefix_parity_pending\":true}}",
        start,end,h.windows,h.transitions,n);
    Ok(())
}
fn batch_commit(c:&ParallelCorpus,id:&str,windows:usize,table:&Path,dir:&Path,b:Budget,future:bool)->R<()>{
    let start=std::time::Instant::now();
    let h=batch_prefix(c,windows)?;
    let n=h.digits*if future{FUTURE_CLASSES}else{CLASSES};
    let losses=read_credit_table(table,n)?;
    let (s,bank)=if future{(h.future_optimum(&losses,b)?,None)}
        else{(h.quotient_optimum(&losses,b)?,Some(h.quotient_bank(&losses,b)?))};
    if future&&h.transitions==h.windows{return fail("no observed future targets in committed prefix");}
    let verified_ns=start.elapsed().as_nanos();
    let chart=ParallelChart::new(c.vocab,c.width)?;let a=chart.transported_architecture(c.vocab)?;
    if let Some(ref bank)=bank{
        if bank.score_member(&s.coefficients)?!=Some(s.optimum.loss){return fail("GPU table optimum witness");}
    }
    let m=a.lower_member(&s.coefficients,s.optimum,s.work)?;
    let mut total=TokenMetrics::default();
    let(mut future_targets,mut future_misses)=(0u64,0u64);
    for row in &c.rows[..windows]{
        let ep=parallel_episode(&chart,&a,row)?;
        let z=if future{
            let demands=[batch_demands(&ep,h.digits)];
            let q=m.evaluate_future_fields(&[ep],&demands,Some(1))?;
            future_targets+=q.future_targets;future_misses+=q.future_misses;q.token
        }else{m.evaluate_fields(&[ep])?};
        total.tokens+=z.tokens;total.exact+=z.exact;total.invalid+=z.invalid;total.trit_loss+=z.trit_loss;
    }
    if total.tokens!=h.transitions as u64||
        (future&&future_targets!=((h.transitions-h.windows)*h.digits) as u64)||
        total.trit_loss.checked_add(future_misses)!=Some(s.optimum.loss){
        return fail("GPU credit original native replay mismatch");
    }
    fs::create_dir_all(dir)?;
    if future{
        let dst=save_compact_future(dir,id,&h,&losses)?;
        println!("{{\"windows\":{},\"tokens\":{},\"trit_loss\":{},\"future_targets\":{},\"future_misses\":{},\"combined_loss\":{},\"exact\":{},\"invalid\":{},\"retained_rows\":{},\"verified_gpu_rows\":{},\"checkpoint\":\"{}\"}}",
            windows,total.tokens,total.trit_loss,future_targets,future_misses,s.optimum.loss,total.exact,total.invalid,n,n,dst.file_name().unwrap().to_string_lossy());
        return Ok(())
    }
    let bank=bank.ok_or("ordinary credit bank missing")?;
    let dst=save_arch(dir,id,c.vocab,&batch_arch(c.width,false),&bank)?;
    println!("{{\"windows\":{},\"tokens\":{},\"trit_loss\":{},\"exact\":{},\"invalid\":{},\"retained_rows\":{},\"verified_gpu_rows\":{},\"represented_member_rows\":{},\"peak_scope\":{},\"verification_and_import_ns\":{},\"commit_ns\":{},\"checkpoint\":\"{}\"}}",
        windows,total.tokens,total.trit_loss,total.exact,total.invalid,bank.rows(),n,h.digits*MEMBERS,s.work.peak_scope,
        verified_ns,start.elapsed().as_nanos(),dst.file_name().unwrap().to_string_lossy());
    Ok(())
}
// Block completion uses the learned RESET-window law, not the
// original continuous-history AR recurrence. Every emitted triple is
// independently replayed through the original task before acceptance.
fn block_input(path:&Path,vocab:u32)->R<Vec<Vec<Option<u32>>>>{
    let raw=read(path,8<<20)?;let mut it=raw.split_whitespace();
    if it.next()!=Some("X369BLOCK1"){return fail("block stream version");}
    let n:usize=num(&mut it)?;let l:usize=num(&mut it)?;
    if !(1..=4096).contains(&n)||!(3..=64).contains(&l){return fail("block stream extent");}
    let mut rows=Vec::new();
    for _ in 0..n{
        let mut row=Vec::new();
        for _ in 0..l{
            let x:i64=num(&mut it)?;
            if x== -1{row.push(None);}
            else if x>=0&&x<i64::from(vocab){row.push(Some(x as u32));}
            else{return fail("block anchor address");}
        }
        rows.push(row);
    }
    if it.next().is_some(){return fail("extra block anchor data");}
    Ok(rows)
}
fn block_plan(c:&ParallelCorpus,id:&str,checkpoint:&Path,anchors:&Path,b:Budget)
    ->R<(BlockSection,TaskModel,TaskArchitecture)>{
    let arch=format!("parallel-panel-v2-w{}",c.width);
    let bank=restore_arch(checkpoint,id,c.vocab,&arch,b)?;
    let h=batch_prefix(c,bank.windows())?;
    let a=ParallelChart::new(c.vocab,c.width)?.transported_architecture(c.vocab)?;
    let shape=a.credit_shape()?;bank.compatible_window(&shape,shape.blocks.len())?;
    let s=bank.optimum(b)?.ok_or("block checkpoint empty")?;
    if bank.score_member(&s.coefficients)?!=Some(s.optimum.loss){return fail("block checkpoint witness");}
    let classes=h.member_classes(&s.coefficients)?;
    let m=a.lower_member(&s.coefficients,s.optimum,s.work)?;
    Ok((BlockSection::new(c.vocab,classes,block_input(anchors,c.vocab)?)?,m,a))
}
fn block_commit(p:&BlockSection,m:&TaskModel,a:&TaskArchitecture,table:&Path,b:Budget)->R<()>{
    let n=p.anchors.len()*p.classes.len();
    let mut raw=Vec::new();fs::File::open(table)?.take((4*n+1) as u64).read_to_end(&mut raw)?;
    if raw.len()!=4*n{return fail("block GPU root mask extent");}
    let masks=raw.chunks_exact(4).map(|x|u32::from_le_bytes(x.try_into().unwrap())).collect::<Vec<_>>();
    let ranked=p.complete_ranked_limited(&masks,b.work,b.cells)?;
    let sections=ranked.sections;
    let mut completed=0usize;let mut unknown=0usize;let mut checked=0usize;
    for (row,anchors) in sections.iter().zip(&p.anchors){
        if let Some(row)=row{
            completed+=1;unknown+=anchors.iter().filter(|v|v.is_none()).count();
            for triplet in row.windows(3){
                let h=a.reset_history()?;
                let h=m.predict(triplet[0],&h)?.next_history;
                let got=m.predict(triplet[1],&h)?.token;
                if got!=Some(triplet[2]){return fail("block original reset law replay mismatch");}
                checked+=1;
            }
        }
    }
    let rows=sections.iter().map(|r|r.as_ref().map_or("null".to_string(),|v|format!("{:?}",v))).collect::<Vec<_>>();
    println!("{{\"completed_blocks\":{},\"empty_blocks\":{},\"completed_unknown_tokens\":{},\"native_triples_checked\":{},\"root_masks\":{:?},\"section_counts\":{:?},\"continuation_states\":{},\"distinct_fibres\":{},\"glue_work\":{},\"sections\":[{}]}}",
        completed,sections.len()-completed,unknown,checked,masks,ranked.counts,ranked.continuation_states,ranked.distinct_fibres,ranked.charged_work,rows.join(","));
    Ok(())
}
// Replay a sequence of monotone anchor requests on one retained original
// block. This is a host reference for persistent GPU refinement, not a
// new physical admission path. All snapshots use the SAME actual model.
fn block_refine(c:&ParallelCorpus,id:&str,checkpoint:&Path,initial:&Path,witness:&Path,requests:&Path,b:Budget)->R<()>{
    let (p,m,a)=block_plan(c,id,checkpoint,initial,b)?;
    let mut old=block_input(witness,c.vocab)?;
    if old.len()!=1{return fail("single retained block witness required");}
    let old=old.pop().unwrap().into_iter().collect::<Option<Vec<_>>>().ok_or("retained witness contains missing position")?;
    let mut state=RetainedBlock::new(p,old,b.work)?;
    let mut remaining=b.work;
    // Charge initial affine construction conservatively before processing.
    let setup=32*state.current().len()*ParallelChart::new(c.vocab,c.width)?.lexical_width;
    remaining=remaining.checked_sub(setup).ok_or("block repair work budget")?;
    for (i,anchors) in block_input(requests,c.vocab)?.iter().enumerate(){
        let Some(z)=state.refine(anchors,remaining,b.cells)? else{
            println!("{{\"request\":{},\"status\":\"EMPTY\",\"retained_section\":{:?}}}",i,state.current());
            return Ok(());
        };
        remaining=remaining.checked_sub(z.charged_work).ok_or("block repair work budget")?;
        // Original native witness validation, not just quotient replay.
        for t in z.section.windows(3){
            let h=m.predict(t[0],&a.reset_history()?)?.next_history;
            if m.predict(t[1],&h)?.token!=Some(t[2]){return fail("block repair original task mismatch");}
        }
        println!("{{\"request\":{},\"status\":\"REPAIRED\",\"minimum_changes\":{},\"minimizing_sections\":{},\"changed_digits\":{:?},\"new_anchors\":{},\"charged_work\":{},\"continuation_states\":{},\"root_masks\":{:?},\"section\":{:?}}}",
            i,z.minimum_changes,z.minimizing_sections,z.changed_digits,z.new_anchors,z.charged_work,z.continuation_states,state.masks(),z.section);
    }
    Ok(())
}
fn block_repair_plan(c:&ParallelCorpus,id:&str,checkpoint:&Path,initial:&Path,witness:&Path,requests:&Path,out:&Path,b:Budget)->R<()>{
    let (p,m,a)=block_plan(c,id,checkpoint,initial,b)?;
    let old=block_input(witness,c.vocab)?.into_iter().map(|row|
        row.into_iter().collect::<Option<Vec<_>>>().ok_or("repair witness missing token")
    ).collect::<Result<Vec<_>,_>>()?;
    let raw=read(requests,1<<20)?;let mut it=raw.split_whitespace();
    if it.next()!=Some("X369REPAIR1"){return fail("repair request stream version");}
    let n:usize=num(&mut it)?;let rounds:usize=num(&mut it)?;
    if n!=p.anchors.len()||!(1..=64).contains(&n)||!(1..=8).contains(&rounds){
        return fail("repair request extent");
    }
    let mut demand=Vec::new();
    for _ in 0..n{
        let mut row=Vec::new();
        for _ in 0..rounds{
            let pos:usize=num(&mut it)?;let token:u32=num(&mut it)?;row.push((pos,token));
        }
        demand.push(row);
    }
    if it.next().is_some(){return fail("extra repair request data");}
    let plan=p.device_repair_plan(&old,&demand,b.work,b.cells)?;
    // Check initial and all repaired original sections through actual
    // restored native task. These values NEVER feed the device packet.
    let mut checked=0usize;
    for row in old.iter().chain(plan.sections.iter().flatten()){
        for t in row.windows(3){
            let h=m.predict(t[0],&a.reset_history()?)?.next_history;
            if m.predict(t[1],&h)?.token!=Some(t[2]){return fail("repair device original task mismatch");}
            checked+=1;
        }
    }
    fs::create_dir(out)?;
    fs::write(out.join("dispatch.json"),plan.packet)?;
    fs::write(out.join("oracle.json"),format!("{{\"outputs\":[{:?}],\"histories\":[],\"native_triples_checked\":{},\"sections\":{:?}}}",plan.output,checked,plan.sections))?;
    Ok(())
}
fn run()->R<()>{
    let args=std::env::args().skip(1).collect::<Vec<_>>();
    match args.first().map(String::as_str){
        Some("parallel-block-repair-plan") if args.len()==11=>{
            let c=parallel_corpus(Path::new(&args[1]))?;
            if !identity(&args[2]){return fail("repair corpus identity");}
            block_repair_plan(&c,&args[2],Path::new(&args[3]),Path::new(&args[4]),Path::new(&args[5]),
                Path::new(&args[6]),Path::new(&args[7]),budget(&args[8..11])?)
        },
        Some("parallel-block-refine") if args.len()==10=>{
            let c=parallel_corpus(Path::new(&args[1]))?;
            if !identity(&args[2]){return fail("block corpus identity");}
            block_refine(&c,&args[2],Path::new(&args[3]),Path::new(&args[4]),Path::new(&args[5]),
                Path::new(&args[6]),budget(&args[7..10])?)
        },
        Some("parallel-block-plan")|Some("parallel-block-commit") if args.len()==9=>{
            let c=parallel_corpus(Path::new(&args[1]))?;
            if !identity(&args[2]){return fail("block corpus identity");}
            let b=budget(&args[6..9])?;
            let (p,m,a)=block_plan(&c,&args[2],Path::new(&args[3]),Path::new(&args[4]),b)?;
            if args[0]=="parallel-block-plan"{
                fs::write(Path::new(&args[5]),p.json())?;Ok(())
            }else{block_commit(&p,&m,&a,Path::new(&args[5]),b)}
        },
        Some("parallel-generation-plan"|"parallel-future-generation-plan") if args.len()>=10&&args.len()<=73=>{
            // source identity checkpoint steps output cells work scope prompt...
            let c=parallel_corpus(Path::new(&args[1]))?;
            if !identity(&args[2]){return fail("generation corpus identity");}
            let steps:usize=args[4].parse()?;
            if steps==0||steps>64{return fail("resident generation step limit");}
            let b=budget(&args[6..9])?;
            let prompt=args[9..].iter().map(|v|v.parse()).collect::<Result<Vec<u32>,_>>()?;
            let a=ParallelChart::new(c.vocab,c.width)?.transported_architecture(c.vocab)?;
            let m=if args[0]=="parallel-future-generation-plan"{
                let (old,s)=restore_compact_future(Path::new(&args[3]),&args[2],c.vocab,c.width,b)?;
                let fresh=batch_prefix(&c,old.windows)?;
                if fresh.counts!=old.counts||fresh.transitions!=old.transitions{
                    return fail("compact checkpoint original prefix mismatch");
                }
                a.lower_member(&s.coefficients,s.optimum,s.work)?
            }else{
                let bank=restore_arch(Path::new(&args[3]),&args[2],c.vocab,&batch_arch(c.width,false),b)?;
                batch_prefix(&c,bank.windows())?;model(&a,&bank,b)?
            };
            let p=GenerationPlan::prepare(&m,c.vocab,&prompt,steps)?;
            let oracle=GenerationPlan::oracle(&m,&prompt,steps)?;
            let dir=Path::new(&args[5]);fs::create_dir(dir)?;
            fs::write(dir.join("dispatch.json"),p.json())?;
            fs::write(dir.join("oracle.json"),oracle)?;
            Ok(())
        },
        Some("parallel-credit-range-plan"|"parallel-future-credit-range-plan") if args.len()==4=>{
            let c=parallel_corpus(Path::new(&args[1]))?;
            let h=batch_range(&c,args[2].parse()?,args[3].parse()?)?;
            println!("{}",if args[0]=="parallel-future-credit-range-plan"{h.future_json()}else{h.json()});Ok(())
        },
        Some("parallel-future-credit-verify-resident-range") if args.len()==6=>{
            let c=parallel_corpus(Path::new(&args[1]))?;
            batch_verify_resident_future(&c,args[2].parse()?,args[3].parse()?,&args[4],Path::new(&args[5]))
        },
        Some("parallel-credit-merge-range"|"parallel-future-credit-merge-range") if args.len()==7=>{
            let c=parallel_corpus(Path::new(&args[1]))?;
            batch_merge_range(&c,args[2].parse()?,args[3].parse()?,&args[4],Path::new(&args[5]),Path::new(&args[6]),args[0]=="parallel-future-credit-merge-range")
        },
        Some("parallel-credit-plan"|"parallel-future-credit-plan") if args.len()==3=>{
            let c=parallel_corpus(Path::new(&args[1]))?;
            let h=batch_prefix(&c,args[2].parse()?)?;
            println!("{}",if args[0]=="parallel-future-credit-plan"{h.future_json()}else{h.json()});Ok(())
        },
        Some("parallel-credit-commit"|"parallel-future-credit-commit") if args.len()==9=>{
            let c=parallel_corpus(Path::new(&args[1]))?;
            if !identity(&args[2]){return fail("parallel corpus identity");}
            batch_commit(&c,&args[2],args[3].parse()?,Path::new(&args[4]),Path::new(&args[5]),budget(&args[6..9])?,args[0]=="parallel-future-credit-commit")
        },
        Some("parallel-future-credit-eval"|"parallel-token-future-eval") if args.len()==7=>{
            // Independent evaluation stream; source identity names the
            // training checkpoint, not the held-out labels.
            let c=parallel_corpus(Path::new(&args[1]))?;
            if !identity(&args[2]){return fail("future evaluation checkpoint identity");}
            let h=batch_prefix(&c,c.rows.len())?;
            let b=budget(&args[4..7])?;
            let chart=ParallelChart::new(c.vocab,c.width)?;
            let a=chart.transported_architecture(c.vocab)?;
            // Heldout stream is not the original train prefix. External
            // source/checkpoint admission binds its hash; never fit on dev.
            let m=if args[0]=="parallel-future-credit-eval"{
                let (_,s)=restore_compact_future(Path::new(&args[3]),&args[2],c.vocab,c.width,b)?;
                a.lower_member(&s.coefficients,s.optimum,s.work)?
            }else{
                let bank=restore_arch(Path::new(&args[3]),&args[2],c.vocab,&batch_arch(c.width,false),b)?;
                if bank.windows()==0{return fail("untrained token checkpoint");}model(&a,&bank,b)?
            };
            let(mut token_loss,mut exact,mut invalid,mut targets,mut misses)=(0u64,0u64,0u64,0u64,0u64);
            for row in &c.rows{
                let ep=parallel_episode(&chart,&a,row)?;
                let demands=[batch_demands(&ep,h.digits)];
                let q=m.evaluate_future_fields(&[ep],&demands,Some(1))?;
                token_loss+=q.token.trit_loss;exact+=q.token.exact;invalid+=q.token.invalid;
                targets+=q.future_targets;misses+=q.future_misses;
            }
            println!("{{\"tokens\":{},\"exact\":{},\"invalid\":{},\"trit_loss\":{},\"future_targets\":{},\"future_misses\":{},\"combined_loss\":{}}}",
                h.transitions,exact,invalid,token_loss,targets,misses,token_loss+misses);
            Ok(())
        },
        Some("parallel-to-pbin") if args.len()==3=>{
            let c=parallel_corpus(Path::new(&args[1]))?;
            let zero=SupportAxis{present:false,positive:false,negative:false,authenticated:false};
            let mut f=std::io::BufWriter::with_capacity(4<<20,fs::OpenOptions::new().write(true).create_new(true).open(&args[2])?);
            f.write_all(b"X369PBIN")?;
            f.write_all(&c.vocab.to_le_bytes())?;
            f.write_all(&(c.width as u32).to_le_bytes())?;
            f.write_all(&(c.rows.len() as u64).to_le_bytes())?;
            for row in &c.rows{
                if row.is_empty()||row.len()>2||row.iter().any(|s|s.axes.iter().any(|a|*a!=zero)){
                    return fail("pbin requires one/two-step all-missing support");
                }
                let t0=row[0].token;let t1=row[0].target;let t2=if row.len()==2{row[1].target}else{u32::MAX};
                f.write_all(&t0.to_le_bytes())?;f.write_all(&t1.to_le_bytes())?;f.write_all(&t2.to_le_bytes())?;
            }
            f.flush()?;f.get_ref().sync_all()?;
            println!("{{\"vocab\":{},\"width\":{},\"windows\":{}}}",c.vocab,c.width,c.rows.len());
            Ok(())
        },
        Some("parallel-pbin-verify-range") if args.len()==6=>{
            use std::io::{Seek,SeekFrom};
            let mut f=fs::File::open(&args[1])?;
            let mut hdr=[0u8;24];f.read_exact(&mut hdr)?;
            if &hdr[..8]!=b"X369PBIN"{return fail("pbin header magic");}
            let vocab=u32::from_le_bytes(hdr[8..12].try_into().unwrap());
            let width=u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
            let total_win=u64::from_le_bytes(hdr[16..24].try_into().unwrap()) as usize;
            let start:usize=args[2].parse()?;let end:usize=args[3].parse()?;
            if start>=end||end>total_win||end>1_400_000_000{return fail("pbin verify range");}
            let chart=ParallelChart::new(vocab,width)?;
            let digits=chart.lexical_width;
            let n=digits*FUTURE_CLASSES;
            let next=read_credit_table(Path::new(&args[5]),n)?;
            let prior=if start==0{
                if args[4]!="-"{return fail("empty pbin prefix has no predecessor");}
                vec![0;n]
            }else{
                if args[4]=="-"{return fail("pbin predecessor required");}
                read_credit_table(Path::new(&args[4]),n)?
            };
            for (&old,&new) in prior.iter().zip(&next){
                if old>3*start as u32||new>3*end as u32||new<old{return fail("pbin cumulative loss bound");}
            }
            f.seek(SeekFrom::Start(24+(start as u64)*12))?;
            let mut counts=vec![0u32;digits*36];
            let mut transitions=0usize;
            let mut cur=start;
            let mut buf=vec![0u8;65536*12];
            while cur<end{
                let chunk=(end-cur).min(65536);
                let slice=&mut buf[..chunk*12];
                f.read_exact(slice)?;
                let mut triplets=Vec::with_capacity(chunk);
                for ch in slice.chunks_exact(12){
                    triplets.push([
                        u32::from_le_bytes(ch[0..4].try_into().unwrap()),
                        u32::from_le_bytes(ch[4..8].try_into().unwrap()),
                        u32::from_le_bytes(ch[8..12].try_into().unwrap()),
                    ]);
                }
                let h=BatchCredit::from_pbin_range(vocab,width,&triplets)?;
                for (a,b) in counts.iter_mut().zip(&h.counts){*a+=*b;}
                transitions+=h.transitions;
                cur+=chunk;
            }
            let h=BatchCredit::from_histogram(vocab,width,end-start,transitions,counts)?;
            let delta=next.iter().zip(&prior).map(|(&new,&old)|new-old).collect::<Vec<_>>();
            h.verify_future(&delta)?;
            println!("{{\"start\":{},\"end\":{},\"new_windows\":{},\"new_transitions\":{},\"verified_gpu_rows\":{},\"device_cumulative_parity\":true}}",
                start,end,end-start,transitions,n);
            Ok(())
        },
        Some("parallel-pbin-commit") if args.len()==9=>{
            let mut f=std::io::BufReader::with_capacity(4<<20,fs::File::open(&args[1])?);
            let mut hdr=[0u8;24];f.read_exact(&mut hdr)?;
            if &hdr[..8]!=b"X369PBIN"{return fail("pbin header magic");}
            let vocab=u32::from_le_bytes(hdr[8..12].try_into().unwrap());
            let width=u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
            let total_win=u64::from_le_bytes(hdr[16..24].try_into().unwrap()) as usize;
            let id=&args[2];if !identity(id){return fail("pbin commit identity");}
            let windows:usize=args[3].parse()?;
            if windows==0||windows>total_win||windows>1_400_000_000{return fail("pbin commit windows");}
            let chart=ParallelChart::new(vocab,width)?;
            let digits=chart.lexical_width;
            let n=digits*FUTURE_CLASSES;
            let losses=read_credit_table(Path::new(&args[4]),n)?;
            let b=budget(&args[6..9])?;
            let mut counts=vec![0u32;digits*36];
            let mut transitions=0usize;
            let mut cur=0usize;
            let mut buf=vec![0u8;65536*12];
            while cur<windows{
                let chunk=(windows-cur).min(65536);
                let slice=&mut buf[..chunk*12];
                f.read_exact(slice)?;
                let mut triplets=Vec::with_capacity(chunk);
                for ch in slice.chunks_exact(12){
                    triplets.push([
                        u32::from_le_bytes(ch[0..4].try_into().unwrap()),
                        u32::from_le_bytes(ch[4..8].try_into().unwrap()),
                        u32::from_le_bytes(ch[8..12].try_into().unwrap()),
                    ]);
                }
                let h=BatchCredit::from_pbin_range(vocab,width,&triplets)?;
                for (a,c) in counts.iter_mut().zip(&h.counts){*a+=*c;}
                transitions+=h.transitions;
                cur+=chunk;
            }
            let h=BatchCredit::from_histogram(vocab,width,windows,transitions,counts)?;
            let s=h.future_optimum(&losses,b)?;
            let dst=save_compact_future(Path::new(&args[5]),id,&h,&losses)?;
            println!("{{\"windows\":{},\"tokens\":{},\"combined_loss\":{},\"retained_rows\":{},\"verified_gpu_rows\":{},\"checkpoint\":\"{}\"}}",
                windows,transitions,s.optimum.loss,n,n,dst.file_name().unwrap().to_string_lossy());
            Ok(())
        },
        Some("parallel-pbin-eval") if args.len()==7=>{
            let mut f=std::io::BufReader::with_capacity(4<<20,fs::File::open(&args[1])?);
            let mut hdr=[0u8;24];f.read_exact(&mut hdr)?;
            if &hdr[..8]!=b"X369PBIN"{return fail("pbin header magic");}
            let vocab=u32::from_le_bytes(hdr[8..12].try_into().unwrap());
            let width=u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
            let total_win=u64::from_le_bytes(hdr[16..24].try_into().unwrap()) as usize;
            let id=&args[2];if !identity(id){return fail("pbin eval identity");}
            let b=budget(&args[4..7])?;
            let (_,s)=restore_compact_future(Path::new(&args[3]),id,vocab,width,b)?;
            let chart=ParallelChart::new(vocab,width)?;
            let a=chart.transported_architecture(vocab)?;
            let m=a.lower_member(&s.coefficients,s.optimum,s.work)?;
            let zero=[SupportAxis{present:false,positive:false,negative:false,authenticated:false};SUPPORT_AXES];
            let mut counts=vec![0u32;chart.lexical_width*36];
            let mut transitions=0usize;
            let (mut token_loss,mut exact,mut invalid,mut targets,mut misses)=(0u64,0u64,0u64,0u64,0u64);
            let mut buf=vec![0u8;12];
            for _ in 0..total_win{
                f.read_exact(&mut buf)?;
                let t0=u32::from_le_bytes(buf[0..4].try_into().unwrap());
                let t1=u32::from_le_bytes(buf[4..8].try_into().unwrap());
                let t2=u32::from_le_bytes(buf[8..12].try_into().unwrap());
                let mut steps=vec![ParallelStep{token:t0,target:t1,axes:zero}];
                if t2!=u32::MAX{steps.push(ParallelStep{token:t1,target:t2,axes:zero});}
                let h=BatchCredit::from_pbin_range(vocab,width,&[[t0,t1,t2]])?;
                for (aa,cc) in counts.iter_mut().zip(&h.counts){*aa+=*cc;}
                transitions+=h.transitions;
                let ep=parallel_episode(&chart,&a,&steps)?;
                let demands=[batch_demands(&ep,chart.lexical_width)];
                let q=m.evaluate_future_fields(&[ep],&demands,Some(1))?;
                token_loss+=q.token.trit_loss;exact+=q.token.exact;invalid+=q.token.invalid;
                targets+=q.future_targets;misses+=q.future_misses;
            }
            println!("{{\"tokens\":{},\"exact\":{},\"invalid\":{},\"trit_loss\":{},\"future_targets\":{},\"future_misses\":{},\"combined_loss\":{}}}",
                transitions,exact,invalid,token_loss,targets,misses,token_loss+misses);
            Ok(())
        },
        Some("h4-verify-winner") if args.len()==7=>{
            use dashi_native_fourier::x369_h4_joint::{eval_window_candidate,H4_CANDIDATES,H4_DIGITS};
            use std::io::{Seek,SeekFrom};
            let mut f=fs::File::open(&args[1])?;
            let mut hdr_bytes=Vec::new();
            let mut b=[0u8;1];
            loop{f.read_exact(&mut b)?;if b[0]==b'\n'{break;}hdr_bytes.push(b[0]);if hdr_bytes.len()>128{return fail("h4 tokens header");}}
            let hdr_str=std::str::from_utf8(&hdr_bytes).map_err(|_|"h4 header utf8")?;
            let mut it=hdr_str.split_whitespace();
            if it.next()!=Some("X369HISTORY1"){return fail("h4 requires X369HISTORY1");}
            let vocab:u32=num(&mut it)?;let total_win:usize=num(&mut it)?;let win_len:usize=num(&mut it)?;
            let start:usize=args[2].parse()?;let end:usize=args[3].parse()?;
            let best_idx:usize=args[4].parse()?;
            let gpu_wloss:u64=args[5].parse()?;let gpu_tloss:u64=args[6].parse()?;
            if start>=end||end>total_win||best_idx>=H4_CANDIDATES||vocab>2187{return fail("h4 verify bounds");}
            let mut digits=1usize;while 3u32.pow(digits as u32)<vocab&&digits<H4_DIGITS{digits+=1;}
            let stride=4+2*win_len;
            f.seek(SeekFrom::Current((start*stride) as i64))?;
            let mut row=vec![0u8;stride];
            let mut wbuf=vec![0u32;win_len];
            let(mut wloss,mut tloss,mut exact,mut toks)=(0u64,0u64,0u64,0u64);
            for _ in start..end{
                f.read_exact(&mut row)?;
                for i in 0..win_len{wbuf[i]=u16::from_le_bytes(row[4+2*i..6+2*i].try_into().unwrap()) as u32;}
                let m=eval_window_candidate(best_idx,&wbuf,digits);
                wloss+=m.whole_token_loss;tloss+=m.trit_loss;exact+=m.exact_tokens;toks+=m.tokens;
            }
            if wloss!=gpu_wloss||tloss!=gpu_tloss{return fail("h4 GPU-vs-Rust winner parity mismatch");}
            println!("{{\"windows\":{},\"tokens\":{},\"best_idx\":{},\"whole_token_loss\":{},\"trit_loss\":{},\"exact_tokens\":{},\"h4_parity\":true}}",
                end-start,toks,best_idx,wloss,tloss,exact);
            Ok(())
        },
        Some("h4-commit") if args.len()==9=>{
            use dashi_native_fourier::x369_h4_joint::{save_h4_checkpoint,H4_CANDIDATES,H4_DIGITS};
            let id=&args[1];if !identity(id){return fail("h4 commit identity");}
            let vocab:u32=args[2].parse()?;let windows:usize=args[3].parse()?;
            let transitions:u64=args[4].parse()?;let best_idx:usize=args[5].parse()?;
            let wloss:u32=args[6].parse()?;let tloss:u32=args[7].parse()?;
            if best_idx>=H4_CANDIDATES{return fail("h4 commit candidate");}
            let mut digits=1usize;while 3u32.pow(digits as u32)<vocab&&digits<H4_DIGITS{digits+=1;}
            let exact=(transitions as u32).saturating_sub(wloss);
            save_h4_checkpoint(Path::new(&args[8]),id,vocab,digits,windows,transitions,best_idx,[wloss,tloss,exact])?;
            println!("{{\"checkpoint\":\"{}\",\"best_idx\":{},\"whole_token_loss\":{},\"trit_loss\":{},\"exact_tokens\":{}}}",
                args[8],best_idx,wloss,tloss,exact);
            Ok(())
        },
        Some("h4-eval") if args.len()==4=>{
            use dashi_native_fourier::x369_h4_joint::{eval_window_candidate,load_h4_checkpoint};
            let mut f=fs::File::open(&args[1])?;
            let mut hdr_bytes=Vec::new();
            let mut b=[0u8;1];
            loop{f.read_exact(&mut b)?;if b[0]==b'\n'{break;}hdr_bytes.push(b[0]);if hdr_bytes.len()>128{return fail("h4 eval header");}}
            let hdr_str=std::str::from_utf8(&hdr_bytes).map_err(|_|"h4 eval header utf8")?;
            let mut it=hdr_str.split_whitespace();
            if it.next()!=Some("X369HISTORY1"){return fail("h4 eval requires X369HISTORY1");}
            let vocab:u32=num(&mut it)?;let total_win:usize=num(&mut it)?;let win_len:usize=num(&mut it)?;
            let id=&args[2];if !identity(id){return fail("h4 eval identity");}
            let (cvocab,digits,_,_,best_idx,_)=load_h4_checkpoint(Path::new(&args[3]),id)?;
            if cvocab!=vocab{return fail("h4 eval vocab mismatch");}
            let stride=4+2*win_len;
            let mut row=vec![0u8;stride];
            let mut wbuf=vec![0u32;win_len];
            let(mut wloss,mut tloss,mut exact,mut toks)=(0u64,0u64,0u64,0u64);
            for _ in 0..total_win{
                f.read_exact(&mut row)?;
                for i in 0..win_len{wbuf[i]=u16::from_le_bytes(row[4+2*i..6+2*i].try_into().unwrap()) as u32;}
                let m=eval_window_candidate(best_idx,&wbuf,digits);
                wloss+=m.whole_token_loss;tloss+=m.trit_loss;exact+=m.exact_tokens;toks+=m.tokens;
            }
            println!("{{\"tokens\":{},\"exact_tokens\":{},\"whole_token_loss\":{},\"trit_loss\":{},\"best_idx\":{}}}",
                toks,exact,wloss,tloss,best_idx);
            Ok(())
        },
        Some("h45-commit") if args.len()==7=>{
            use dashi_native_fourier::x369_h4_joint::{save_h45_checkpoint,H45_ROUTES,H4_CANDIDATES,H4_DIGITS};
            let id=&args[1];if !identity(id){return fail("h45 commit identity");}
            let vocab:u32=args[2].parse()?;let windows:usize=args[3].parse()?;let transitions:u64=args[4].parse()?;
            let mut digits=1usize;while 3u32.pow(digits as u32)<vocab&&digits<H4_DIGITS{digits+=1;}
            let raw=fs::read(&args[5])?;
            let slots=H45_ROUTES*digits;
            if raw.len()!=slots*8{return fail("h45 best_q bin size");}
            let mut best_q=Vec::with_capacity(slots);
            let mut total_slot_tloss=0u64;
            for i in 0..slots{
                let q=u32::from_le_bytes(raw[i*8..i*8+4].try_into().unwrap());
                let l=u32::from_le_bytes(raw[i*8+4..i*8+8].try_into().unwrap()) as u64;
                if q as usize>=H4_CANDIDATES{return fail("h45 candidate bounds");}
                best_q.push(q);
                total_slot_tloss+=l;
            }
            save_h45_checkpoint(Path::new(&args[6]),id,vocab,digits,windows,transitions,&best_q)?;
            println!("{{\"checkpoint\":\"{}\",\"routes\":{},\"digits\":{},\"slot_trit_loss\":{}}}",
                args[6],H45_ROUTES,digits,total_slot_tloss);
            Ok(())
        },
        Some("h45-eval") if args.len()==4=>{
            use dashi_native_fourier::x369_h4_joint::{eval_h45_window,load_h45_checkpoint};
            let mut f=fs::File::open(&args[1])?;
            let mut hdr_bytes=Vec::new();
            let mut b=[0u8;1];
            loop{f.read_exact(&mut b)?;if b[0]==b'\n'{break;}hdr_bytes.push(b[0]);if hdr_bytes.len()>128{return fail("h45 eval header");}}
            let hdr_str=std::str::from_utf8(&hdr_bytes).map_err(|_|"h45 eval header utf8")?;
            let mut it=hdr_str.split_whitespace();
            if it.next()!=Some("X369HISTORY1"){return fail("h45 eval requires X369HISTORY1");}
            let vocab:u32=num(&mut it)?;let total_win:usize=num(&mut it)?;let win_len:usize=num(&mut it)?;
            let id=&args[2];if !identity(id){return fail("h45 eval identity");}
            let (cvocab,digits,_,_,best_q)=load_h45_checkpoint(Path::new(&args[3]),id)?;
            if cvocab!=vocab{return fail("h45 eval vocab mismatch");}
            let stride=4+2*win_len;
            let mut row=vec![0u8;stride];
            let mut wbuf=vec![0u32;win_len];
            let(mut wloss,mut tloss,mut exact,mut toks)=(0u64,0u64,0u64,0u64);
            for _ in 0..total_win{
                f.read_exact(&mut row)?;
                for i in 0..win_len{wbuf[i]=u16::from_le_bytes(row[4+2*i..6+2*i].try_into().unwrap()) as u32;}
                let m=eval_h45_window(&best_q,&wbuf,digits);
                wloss+=m.whole_token_loss;tloss+=m.trit_loss;exact+=m.exact_tokens;toks+=m.tokens;
            }
            println!("{{\"tokens\":{},\"exact_tokens\":{},\"whole_token_loss\":{},\"trit_loss\":{}}}",
                toks,exact,wloss,tloss);
            Ok(())
        },
        Some("h45-gen-verify") if args.len()==5=>{
            use dashi_native_fourier::x369_h4_joint::{generate_h45,load_h45_checkpoint};
            let id=&args[1];if !identity(id){return fail("h45 gen identity");}
            let (vocab,digits,_,_,best_q)=load_h45_checkpoint(Path::new(&args[2]),id)?;
            let prompt:Vec<u32>=args[3].split(',').filter(|s|!s.is_empty()).map(|s|s.parse::<u32>()).collect::<Result<Vec<_>,_>>()?;
            let raw=fs::read(&args[4])?;
            if raw.len()%4!=0{return fail("h45 gen bin size");}
            let gpu_out:Vec<u32>=raw.chunks_exact(4).map(|c|u32::from_le_bytes(c.try_into().unwrap())).collect();
            let rust_out=generate_h45(&best_q,&prompt,gpu_out.len(),digits,vocab);
            if gpu_out!=rust_out{return fail("h45 GPU-vs-Rust generation parity mismatch");}
            let uniq:std::collections::HashSet<u32>=gpu_out.iter().copied().collect();
            println!("{{\"gen_tokens\":{},\"unique_tokens\":{},\"gen_parity\":true}}",gpu_out.len(),uniq.len());
            Ok(())
        },
        Some("task-commit") if args.len()==8=>{
            use dashi_native_fourier::x369_task_gpu::{save_task_gpu_checkpoint,TaskGpuMetrics,TaskGpuModel};
            let id=&args[1];if !identity(id){return fail("task commit identity");}
            let windows:usize=args[2].parse()?;let transitions:u64=args[3].parse()?;
            let wloss:u64=args[4].parse()?;let tloss:u64=args[5].parse()?;
            let raw=fs::read(&args[6])?;
            if raw.len()!=256{return fail("task model bin size");}
            let words:Vec<u32>=raw.chunks_exact(4).map(|c|u32::from_le_bytes(c.try_into().unwrap())).collect();
            let model=TaskGpuModel::from_words(&words).map_err(|e|e)?;
            let exact=transitions.saturating_sub(wloss);
            let m=TaskGpuMetrics{tokens:transitions,exact_tokens:exact,whole_token_loss:wloss,trit_loss:tloss};
            save_task_gpu_checkpoint(Path::new(&args[7]),id,&model,windows,transitions,m)?;
            println!("{{\"checkpoint\":\"{}\",\"width\":{},\"lexical_width\":{},\"experts\":{},\"whole_token_loss\":{},\"trit_loss\":{},\"exact_tokens\":{}}}",
                args[7],model.width(),model.lexical_width(),model.experts(),wloss,tloss,exact);
            Ok(())
        },
        Some("task-eval") if args.len()==4=>{
            use dashi_native_fourier::x369_task_gpu::load_task_gpu_checkpoint;
            let mut f=fs::File::open(&args[1])?;
            let mut hdr_bytes=Vec::new();
            let mut b=[0u8;1];
            loop{f.read_exact(&mut b)?;if b[0]==b'\n'{break;}hdr_bytes.push(b[0]);if hdr_bytes.len()>128{return fail("task eval header");}}
            let hdr_str=std::str::from_utf8(&hdr_bytes).map_err(|_|"task eval header utf8")?;
            let mut it=hdr_str.split_whitespace();
            if it.next()!=Some("X369HISTORY1"){return fail("task eval requires X369HISTORY1");}
            let vocab:u32=num(&mut it)?;let total_win:usize=num(&mut it)?;let win_len:usize=num(&mut it)?;
            let id=&args[2];if !identity(id){return fail("task eval identity");}
            let (model,_)=load_task_gpu_checkpoint(Path::new(&args[3]),id)?;
            if model.vocab()!=vocab{return fail("task eval vocab mismatch");}
            let stride=4+2*win_len;
            let mut row=vec![0u8;stride];
            let mut wbuf=vec![0u32;win_len];
            let(mut wloss,mut tloss,mut exact,mut toks)=(0u64,0u64,0u64,0u64);
            for _ in 0..total_win{
                f.read_exact(&mut row)?;
                for i in 0..win_len{wbuf[i]=u16::from_le_bytes(row[4+2*i..6+2*i].try_into().unwrap()) as u32;}
                let m=model.eval_window(&wbuf);
                wloss+=m.whole_token_loss;tloss+=m.trit_loss;exact+=m.exact_tokens;toks+=m.tokens;
            }
            println!("{{\"tokens\":{},\"exact_tokens\":{},\"whole_token_loss\":{},\"trit_loss\":{}}}",
                toks,exact,wloss,tloss);
            Ok(())
        },
        Some("task-gen-verify") if args.len()==5=>{
            use dashi_native_fourier::x369_task_gpu::load_task_gpu_checkpoint;
            let id=&args[1];if !identity(id){return fail("task gen identity");}
            let (model,_)=load_task_gpu_checkpoint(Path::new(&args[2]),id)?;
            let prompt:Vec<u32>=args[3].split(',').filter(|s|!s.is_empty()).map(|s|s.parse::<u32>()).collect::<Result<Vec<_>,_>>()?;
            let raw=fs::read(&args[4])?;
            if raw.len()%4!=0{return fail("task gen bin size");}
            let gpu_out:Vec<u32>=raw.chunks_exact(4).map(|c|u32::from_le_bytes(c.try_into().unwrap())).collect();
            let rust_out=model.generate(&prompt,gpu_out.len());
            if gpu_out!=rust_out{return fail("task GPU-vs-Rust generation parity mismatch");}
            let uniq:std::collections::HashSet<u32>=gpu_out.iter().copied().collect();
            println!("{{\"gen_tokens\":{},\"unique_tokens\":{},\"gen_parity\":true}}",gpu_out.len(),uniq.len());
            Ok(())
        },
        Some("geometry-trace-fixture") if args.len()==2=>{
            use dashi_native_fourier::x369::{Chart,Field,Gate,Program,Port};
            use dashi_native_fourier::x369_task::{Binding,TaskModel,TokenCodebook};
            use dashi_native_fourier::x369_task::geometry::PackedTask;
            let id=|width,arity,i|Program{width,arity,chart:Chart::BalancedResidue,gates:vec![Gate::Input(i)],output:0};
            let port=||Port{output:id(384,2,0),history:id(384,3,2)};
            let cb=||TokenCodebook::new(vec![(0,Field::constant(384,1).unwrap())]).unwrap();
            let m=TaskModel{ports:vec![port(),port(),port(),port()],
                router:id(4,1,0),route_features:vec![(0..4).map(Binding::Input).collect()],
                readout:id(384,1,0),readout_features:vec![(0..384).map(|site|Binding::History{expert:1,site}).collect()],
                input_codes:cb(),output_codes:cb()};
            let p=PackedTask::compile(&m)?;
            let h=vec![Field::constant(384,1).unwrap();4];
            let mut xs=Vec::new();
            for mask in 1..17 {
                let mut k=mask;
                let mut row=vec![0;384];
                for j in 0..4{row[j]=(k%3) as i8-1;k/=3;}
                xs.push(Field::from_trits(&row)?);
            }
            let packet=p.encode_dispatch(&h,&xs)?;
            let expected=p.reference(&m,&h,&xs)?;
            let out_dir=Path::new(&args[1]);
            fs::create_dir_all(out_dir)?;
            fs::write(out_dir.join("packet.bin"),&packet)?;
            fs::write(out_dir.join("expected.bin"),&expected)?;
            println!("{{\"width\":384,\"experts\":4,\"steps\":{},\"packet_bytes\":{},\"expected_bytes\":{}}}",
                xs.len(),packet.len(),expected.len());
            Ok(())
        },
        Some("structured-eval") if args.len()==4=>{
            use dashi_native_fourier::x369_task_gpu::load_task_gpu_checkpoint;
            let mut f=fs::File::open(&args[1])?;
            let mut hdr_bytes=Vec::new();
            let mut b=[0u8;1];
            loop{f.read_exact(&mut b)?;if b[0]==b'\n'{break;}hdr_bytes.push(b[0]);if hdr_bytes.len()>128{return fail("structured eval header");}}
            let hdr_str=std::str::from_utf8(&hdr_bytes).map_err(|_|"structured eval header utf8")?;
            let mut it=hdr_str.split_whitespace();
            if it.next()!=Some("X369HISTORY1"){return fail("structured eval requires X369HISTORY1");}
            let vocab:u32=num(&mut it)?;let total_win:usize=num(&mut it)?;let win_len:usize=num(&mut it)?;
            let id=&args[2];if !identity(id){return fail("structured eval identity");}
            let (model,_)=load_task_gpu_checkpoint(Path::new(&args[3]),id)?;
            if model.vocab()!=vocab{return fail("structured eval vocab mismatch");}
            let stride=4+2*win_len;
            let mut row=vec![0u8;stride];
            let mut wbuf=vec![0u32;win_len];
            let(mut wloss,mut tloss,mut exact,mut toks)=(0u64,0u64,0u64,0u64);
            for _ in 0..total_win{
                f.read_exact(&mut row)?;
                for i in 0..win_len{wbuf[i]=u16::from_le_bytes(row[4+2*i..6+2*i].try_into().unwrap()) as u32;}
                let m=model.eval_structured_window(&wbuf);
                wloss+=m.whole_token_loss;tloss+=m.trit_loss;exact+=m.exact_tokens;toks+=m.tokens;
            }
            println!("{{\"tokens\":{},\"exact_tokens\":{},\"whole_token_loss\":{},\"trit_loss\":{}}}",
                toks,exact,wloss,tloss);
            Ok(())
        },
        Some("structured-packed-fixture") if args.len()==5=>{
            use dashi_native_fourier::x369_task_gpu::{load_task_gpu_checkpoint,lower_structured_packed};
            let id=&args[1];if !identity(id){return fail("structured packed identity");}
            let (model,_)=load_task_gpu_checkpoint(Path::new(&args[2]),id)?;
            let steps:Vec<u32>=args[3].split(',').filter(|s|!s.is_empty()).map(|s|s.parse::<u32>()).collect::<Result<Vec<_>,_>>()?;
            let (packet,expected)=lower_structured_packed(&model,&steps)?;
            let out_dir=Path::new(&args[4]);
            fs::create_dir_all(out_dir)?;
            fs::write(out_dir.join("packet.bin"),&packet)?;
            fs::write(out_dir.join("expected.bin"),&expected)?;
            println!("{{\"steps\":{},\"packet_bytes\":{},\"expected_bytes\":{}}}",steps.len(),packet.len(),expected.len());
            Ok(())
        },
        Some("consumer-residual-audit") if args.len()>=5&&args.len()<=8=>{
            use dashi_native_fourier::x369_consumer_residual::*;
            use dashi_native_fourier::x369_task_gpu::load_task_gpu_checkpoint;
            let read_toks=|p:&Path|->R<(u32,usize,usize,Vec<Vec<u32>>)> {
                let mut f=fs::File::open(p)?;
                let mut hdr_bytes=Vec::new();let mut b=[0u8;1];
                loop{f.read_exact(&mut b)?;if b[0]==b'\n'{break;}hdr_bytes.push(b[0]);if hdr_bytes.len()>128{return fail("tok hdr");}}
                let hdr_str=std::str::from_utf8(&hdr_bytes).map_err(|_|"hdr utf8")?;
                let mut it=hdr_str.split_whitespace();
                if it.next()!=Some("X369HISTORY1"){return fail("requires X369HISTORY1");}
                let vocab:u32=num(&mut it)?;let total_win:usize=num(&mut it)?;let win_len:usize=num(&mut it)?;
                let stride=4+2*win_len;let mut row=vec![0u8;stride];let mut wins=Vec::with_capacity(total_win);
                for _ in 0..total_win{
                    f.read_exact(&mut row)?;
                    wins.push((0..win_len).map(|i|u16::from_le_bytes(row[4+2*i..6+2*i].try_into().unwrap()) as u32).collect());
                }
                Ok((vocab,total_win,win_len,wins))
            };
            let (vocab,tr_win,win_len,tr_wins)=read_toks(Path::new(&args[1]))?;
            let (_,dev_win,_,dev_wins)=read_toks(Path::new(&args[2]))?;
            let full_tr_wins=if args.len()>=6{Some(read_toks(Path::new(&args[5]))?.3)}else{None};
            let corr_out=if args.len()>=7{Some(Path::new(&args[6]))}else{None};
            let ckpt_for_gen=if args.len()>=8{Some(Path::new(&args[7]))}else{None};
            let mut lex_w=1usize;while 3u32.pow(lex_w as u32)<vocab{lex_w+=1;}

            let read_states=|p:&Path,expected_rows:usize|->R<Vec<[i32;STATE_WIDTH]>> {
                let raw=fs::read(p)?;
                let row_bytes=STATE_WORDS*8;
                if raw.len()<expected_rows*row_bytes{return fail("states bin len");}
                let mut out=Vec::with_capacity(expected_rows);
                for r in 0..expected_rows{
                    let mut words=[[0u32;2];STATE_WORDS];
                    for l in 0..STATE_WORDS{
                        let o=r*row_bytes+l*8;
                        words[l][0]=u32::from_le_bytes(raw[o..o+4].try_into().unwrap());
                        words[l][1]=u32::from_le_bytes(raw[o+4..o+8].try_into().unwrap());
                    }
                    out.push(unpack_swar_384(&words));
                }
                Ok(out)
            };
            let tr_rows=tr_win*(win_len-1);
            let dev_rows=dev_win*(win_len-1);
            let tr_states=read_states(Path::new(&args[3]),tr_rows)?;
            let dev_states=read_states(Path::new(&args[4]),dev_rows)?;

            // P0.2 Frozen context incumbent B(x) fit on full train corpus when supplied
            let fit_wins=full_tr_wins.as_ref().unwrap_or(&tr_wins);
            let tr_refs:Vec<&[u32]>=fit_wins.iter().map(Vec::as_slice).collect();
            let incumbent=FrozenContextIncumbent::fit(&tr_refs,vocab);
            let mut dev_targets=Vec::with_capacity(dev_rows);
            let mut dev_b_preds=Vec::with_capacity(dev_rows);
            let mut dev_b_exact=0usize;
            for w in &dev_wins{
                let preds=incumbent.predict_window(w);
                for (&p,&y) in preds.iter().zip(&w[1..]){
                    if p==y{dev_b_exact+=1;}
                    dev_b_preds.push(p);dev_targets.push(y);
                }
            }
            let mut tr_targets=Vec::with_capacity(tr_rows);
            let mut tr_b_preds=Vec::with_capacity(tr_rows);
            for w in &tr_wins{
                let preds=incumbent.predict_window(w);
                for (&p,&y) in preds.iter().zip(&w[1..]){tr_b_preds.push(p);tr_targets.push(y);}
            }

            // P0.3 Consumer-sufficiency ceilings on q(h) = block 0 (0..24) + block 1 (24..31)
            let q_key=|h:&[i32;STATE_WIDTH]|->u64{
                let mut k=14695981039346656037u64;
                for &v in &h[..24]{k=k.wrapping_mul(1099511628211)^((v+2) as u64);}
                k
            };
            let tr_q_keys:Vec<u64>=tr_states.iter().map(q_key).collect();
            let dev_q_keys:Vec<u64>=dev_states.iter().map(q_key).collect();
            let tr_ceil=measure_consumer_ceiling(&tr_q_keys,&tr_targets);
            let dev_ceil=measure_consumer_ceiling(&dev_q_keys,&dev_targets);

            // P0.4, P0.6, P0.8 Reverse-solved F3 readout over:
            // - 27-term trialectic basis (h[0], h[8], h[16])
            // - cross-block t-1, t-2, t-3 coordinates (h[24..31], h[48..55], h[72..79])
            // - recursive cross-block products h[d] * h[24+d] and antipodal diffs h[d] - h[d^1]
            let feat_fn=|h:&[i32;STATE_WIDTH]|->Vec<u8> {
                let mut v=trialectic_27_features(h[0],h[8],h[16]).to_vec();
                for &s in &[1usize,2,3,4,5,6,24,25,26,27,28,29,30,48,49,50,51,52,53,54,72,73,74,75,76,77,78]{
                    v.push(to_f3(h[s]));
                }
                for d in 0..7{v.push(to_f3(h[d]*h[24+d]));}
                for d in 0..7{v.push(to_f3(bal(h[d]-h[d^1])));}
                v
            };
            let fit_n=tr_rows.min(16384);
            let tr_phi:Vec<Vec<u8>>=tr_states[..fit_n].iter().map(feat_fn).collect();
            let tr_y_f3:Vec<Vec<u8>>=tr_targets[..fit_n].iter().map(|&t|encode_token_f3(t,lex_w)).collect();
            let (readout_c,readout_rank)=solve_f3_linear(&tr_phi,&tr_y_f3);
            let (ro_tr_exact,_)=eval_f3_linear(&tr_phi,&readout_c,&tr_targets[..fit_n],lex_w,vocab);
            let dev_phi:Vec<Vec<u8>>=dev_states.iter().map(feat_fn).collect();
            let (ro_dev_exact,_)=eval_f3_linear(&dev_phi,&readout_c,&dev_targets,lex_w,vocab);

            // P0.5 Fibre-local signed residual against incumbent: r = y - B(x) (mod 3)
            let fit_res_n=tr_rows.min(65536);
            let tr_res_phi:Vec<Vec<u8>>=tr_states[..fit_res_n].iter().map(feat_fn).collect();
            let res_policy=FibreResidualPolicy::fit_and_confirm(
                &tr_q_keys[..fit_res_n],&tr_res_phi,&tr_b_preds[..fit_res_n],&tr_targets[..fit_res_n],lex_w,vocab);
            let (res_exact,res_g,res_l)=res_policy.eval(&dev_q_keys,&dev_phi,&dev_b_preds,&dev_targets);

            // P0.7 Fibre splitting Delta(r) on dev collisions across candidate observables
            let obs_coord24:Vec<i32>=dev_states.iter().map(|h|h[24]).collect();
            let obs_coord48:Vec<i32>=dev_states.iter().map(|h|h[48]).collect();
            let obs_anti:Vec<i32>=dev_states.iter().map(|h|bal(h[0]-h[1])).collect();
            let obs_face:Vec<i32>=dev_states.iter().map(|h|bal(h[0]*h[8]*h[16])).collect();
            let obs_rec:Vec<i32>=dev_states.iter().map(|h|bal(h[0]*h[24])).collect();
            let split_coord24=fibre_split_gain(&dev_q_keys,&obs_coord24,&dev_targets);
            let split_coord48=fibre_split_gain(&dev_q_keys,&obs_coord48,&dev_targets);
            let split_anti=fibre_split_gain(&dev_q_keys,&obs_anti,&dev_targets);
            let split_face=fibre_split_gain(&dev_q_keys,&obs_face,&dev_targets);
            let split_rec=fibre_split_gain(&dev_q_keys,&obs_rec,&dev_targets);

            // P0.8 Persistent CorrectionSubsystem (Level 1 + Level 2 conditional + Level 3 absorption)
            // vs matched controls (unsteered, random_delta, shuffled_rhs).
            let n_steer_cols=readout_c.len();
            let mut w_fix=Vec::new();let mut rhs=Vec::new();
            let mut fix_rows_idx=Vec::new();let mut keep_rows_idx=Vec::new();
            for i in 0..dev_rows{
                let mut pred_f3=vec![0u8;lex_w];
                for (ci,&xv) in dev_phi[i].iter().enumerate(){
                    if xv==0{continue;}
                    for o in 0..lex_w{pred_f3[o]=(pred_f3[o]+xv*readout_c[ci][o])%3;}
                }
                let ok=decode_token_f3(&pred_f3,vocab)==dev_targets[i];
                if ok&&keep_rows_idx.len()<8{
                    keep_rows_idx.push(i);
                }else if !ok&&fix_rows_idx.is_empty(){
                    let tgt_f3=encode_token_f3(dev_targets[i],lex_w);
                    fix_rows_idx.push((i,tgt_f3));
                }
                if keep_rows_idx.len()>=8&&!fix_rows_idx.is_empty(){break;}
            }
            let mut subsys=CorrectionSubsystem::new();
            if let Some(&(fi,ref tgt_f3))=fix_rows_idx.first(){
                for o in 0..lex_w{
                    let mut pred_o=0u8;
                    for (ci,&xv) in dev_phi[fi].iter().enumerate(){pred_o=(pred_o+xv*readout_c[ci][o])%3;}
                    let mut row=vec![0u8;n_steer_cols];
                    for ci in 0..n_steer_cols{row[ci]=readout_c[ci][o];}
                    w_fix.push(row);
                    rhs.push((tgt_f3[o]+3-pred_o)%3);
                }
                subsys.admit_conditional("dev", "structured", dev_q_keys[fi], dev_states[fi][..8].to_vec(), 0, dev_targets[fi], &w_fix, &rhs);
            }
            let steer_delta=subsys.records.first().map(|r|r.compatible_delta.clone());
            let steer_l0=steer_delta.as_ref().map(|d|d.iter().filter(|&&v|v!=0).count()).unwrap_or(0);
            let eval_conditional=|use_cond:bool, d_opt:&Option<Vec<i32>>|->(usize,usize){
                let Some(delta)=d_opt else{return (0,0);};
                let (mut fixed,mut damaged)=(0usize,0usize);
                if let Some(&(fi,_))=fix_rows_idx.first(){
                    let active=!use_cond||subsys.delta_for_fibre(dev_q_keys[fi]).is_some();
                    let mut pf3=vec![0u8;lex_w];
                    for (ci,&xv) in dev_phi[fi].iter().enumerate(){
                        let d_ci=if active{delta[ci]}else{0};
                        let sx=(xv as i32+d_ci).rem_euclid(3) as u8;
                        for o in 0..lex_w{pf3[o]=(pf3[o]+sx*readout_c[ci][o])%3;}
                    }
                    if decode_token_f3(&pf3,vocab)==dev_targets[fi]{fixed+=1;}
                }
                for &ki in &keep_rows_idx{
                    // Level 2 conditional gate: only fires if ki shares the target fibre key!
                    let active=!use_cond||subsys.delta_for_fibre(dev_q_keys[ki]).is_some();
                    let mut pf3=vec![0u8;lex_w];
                    for (ci,&xv) in dev_phi[ki].iter().enumerate(){
                        let d_ci=if active{delta[ci]}else{0};
                        let sx=(xv as i32+d_ci).rem_euclid(3) as u8;
                        for o in 0..lex_w{pf3[o]=(pf3[o]+sx*readout_c[ci][o])%3;}
                    }
                    if decode_token_f3(&pf3,vocab)!=dev_targets[ki]{damaged+=1;}
                }
                (fixed,damaged)
            };
            let (st_fix,st_dmg)=eval_conditional(true,&steer_delta);
            let rand_delta=steer_delta.as_ref().map(|d|d.iter().rev().copied().collect::<Vec<_>>());
            let (rnd_fix,rnd_dmg)=eval_conditional(false,&rand_delta);
            let shuf_rhs:Vec<u8>=rhs.iter().rev().copied().collect();
            let shuf_delta=if w_fix.is_empty(){None}else{solve_affine_steering(&w_fix,&shuf_rhs,&[])};
            let (shuf_fix,shuf_dmg)=eval_conditional(false,&shuf_delta);
            if let Some(p)=corr_out{
                fs::write(p,subsys.to_json())?;
            }
            let (gen_uniq,gen_rep8)=if let Some(cp)=ckpt_for_gen{
                let raw=fs::read_to_string(cp)?;
                let hdr=raw.lines().next().unwrap_or("");
                let cid=hdr.split_whitespace().nth(1).unwrap_or("");
                let (m,_)=load_task_gpu_checkpoint(cp,cid)?;
                let (_,u,r8)=generate_teacher_free_structured(&m,&readout_c,&dev_wins[0][..16],256);
                (u,r8)
            }else{(0,0)};

            // P0.4+P0.7 Native fibre-split readout using 16 -> 8 -> 4 -> 3 -> 2 -> 1 blocks (teacher-free!)
            let split_readout=FibreSplitReadout::fit(&tr_states,&tr_targets);
            let (split_ro_dev_exact,_)=split_readout.eval(&dev_states,&dev_targets);
            if let Some(p)=corr_out{
                let (gpu_tbl,gpu_mask,gpu_fb)=split_readout.export_gpu_table(&tr_states,&tr_targets);
                let tbl_path=p.with_file_name("fibre_table.bin");
                let mut bytes=Vec::with_capacity(8+gpu_tbl.len()*4);
                bytes.extend_from_slice(&gpu_mask.to_le_bytes());
                bytes.extend_from_slice(&gpu_fb.to_le_bytes());
                for w in &gpu_tbl{bytes.extend_from_slice(&w.to_le_bytes());}
                fs::write(tbl_path,bytes)?;
            }
            let tr_16_keys:Vec<u64>=tr_states.iter().map(|h|FibreSplitReadout::keys(h)[5]).collect();
            let tr_16_ceil=measure_consumer_ceiling(&tr_16_keys,&tr_targets);

            println!("{{\"incumbent_dev_exact\":{},\"incumbent_dev_total\":{},\"train_ceiling\":{{\"unique_states\":{},\"colliding\":{},\"a_max\":{:.6}}},\"train_16block_ceiling\":{{\"unique_states\":{},\"colliding\":{},\"a_max\":{:.6}}},\"dev_ceiling\":{{\"unique_states\":{},\"colliding\":{},\"a_max\":{:.6}}},\"reverse_readout\":{{\"rank\":{},\"train_exact\":{},\"train_total\":{},\"dev_exact\":{},\"dev_total\":{},\"fibre_split_dev_exact\":{}}},\"signed_residual\":{{\"dev_exact\":{},\"gain_g\":{},\"loss_l\":{},\"net_gain\":{}}},\"fibre_split_delta\":{{\"coord24\":{},\"coord48\":{},\"antipodal_diff\":{},\"triadic_face\":{},\"recursive_cross_block\":{}}},\"steering\":{{\"feasible\":{},\"l0_norm\":{},\"steered_fixed\":{},\"steered_damaged\":{},\"random_fixed\":{},\"random_damaged\":{},\"shuffled_fixed\":{},\"shuffled_damaged\":{}}},\"teacher_free_gen_256\":{{\"unique_tokens\":{},\"repeated_8grams\":{}}}}}",
                dev_b_exact,dev_rows,
                tr_ceil.unique_states,tr_ceil.colliding_states,tr_ceil.a_max,
                tr_16_ceil.unique_states,tr_16_ceil.colliding_states,tr_16_ceil.a_max,
                dev_ceil.unique_states,dev_ceil.colliding_states,dev_ceil.a_max,
                readout_rank,ro_tr_exact,fit_n,ro_dev_exact,dev_rows,split_ro_dev_exact,
                res_exact,res_g,res_l,(res_g as isize)-(res_l as isize),
                split_coord24,split_coord48,split_anti,split_face,split_rec,
                steer_delta.is_some(),steer_l0,st_fix,st_dmg,rnd_fix,rnd_dmg,shuf_fix,shuf_dmg,
                gen_uniq,gen_rep8);
            Ok(())
        },
        Some("fibre-accum-pipe") if args.len()>=5=>{
            use dashi_native_fourier::x369_consumer_residual::*;
            let state_dir=Path::new(&args[1]);
            fs::create_dir_all(state_dir)?;
            let counts_path=state_dir.join("fibre_counts.bin");
            let mut acc=if counts_path.exists(){
                FibreSplitCounts::load_bin(&counts_path)?
            }else{
                FibreSplitCounts::new()
            };
            let read_tok_hdr=|p:&Path|->R<(u32,usize,usize,std::io::BufReader<fs::File>)> {
                let mut f=std::io::BufReader::with_capacity(1<<20, fs::File::open(p)?);
                let mut hdr_bytes=Vec::new();let mut b=[0u8;1];
                loop{f.read_exact(&mut b)?;if b[0]==b'\n'{break;}hdr_bytes.push(b[0]);if hdr_bytes.len()>128{return fail("tok hdr");}}
                let hdr_str=std::str::from_utf8(&hdr_bytes).map_err(|_|"hdr utf8")?;
                let mut it=hdr_str.split_whitespace();
                if it.next()!=Some("X369HISTORY1"){return fail("requires X369HISTORY1");}
                let vocab:u32=num(&mut it)?;let total_win:usize=num(&mut it)?;let win_len:usize=num(&mut it)?;
                Ok((vocab,total_win,win_len,f))
            };
            let st_row_bytes=STATE_WORDS*8;
            let mut st_buf=vec![0u8;st_row_bytes];
            let mut stdin_r=std::io::BufReader::with_capacity(1<<20, std::io::stdin().lock());
            let mut shard_transitions=0usize;
            let mut f3_bank=F3LocalReadoutBank::with_thresholds(4096,64,24,2);
            let mut f3_k2_bank=F3LocalReadoutBank::with_thresholds(4096,64,48,6);
            for tok_arg in &args[4..]{
                let (_,tr_win,win_len,mut tr_f)=read_tok_hdr(Path::new(tok_arg))?;
                let mut tok_row=vec![0u8;4+2*win_len];
                for _ in 0..tr_win{
                    tr_f.read_exact(&mut tok_row)?;
                    let domain_id = u32::from_le_bytes(tok_row[0..4].try_into().unwrap()) >> 24;
                    for pos in 1..win_len{
                        let y=u16::from_le_bytes(tok_row[4+2*pos..6+2*pos].try_into().unwrap()) as u32;
                        stdin_r.read_exact(&mut st_buf)?;
                        if y == 0 {
                            continue;
                        }
                        let mut words=[[0u32;2];STATE_WORDS];
                        for l in 0..STATE_WORDS{
                            let o=l*8;
                            words[l][0]=u32::from_le_bytes(st_buf[o..o+4].try_into().unwrap());
                            words[l][1]=u32::from_le_bytes(st_buf[o+4..o+8].try_into().unwrap());
                        }
                        let h=unpack_swar_384(&words);
                        acc.observe_indexed(&h,domain_id,y);
                        let ks=FibreSplitCounts::keys_u32(&h);
                        f3_bank.observe(domain_id,ks[0],&h,y);
                        f3_k2_bank.observe(domain_id,ks[1],&h,y);
                        shard_transitions+=1;
                    }
                }
            }
            let pruned = acc.quotient_redundant();
            acc.save_bin(&counts_path)?;
            let (gpu_tbl,gpu_mask,gpu_fb,f3_mats,f3_k2_mats)=acc.export_gpu_table_round9(&[],&f3_bank,&f3_k2_bank,2048);
            let (_,dev_win,dev_wlen,mut dev_f)=read_tok_hdr(Path::new(&args[2]))?;
            let mut dev_st_f=std::io::BufReader::with_capacity(1<<20, fs::File::open(Path::new(&args[3]))?);
            let mut dev_tok_row=vec![0u8;4+2*dev_wlen];
            let mut dev_exact=0usize;
            let mut dev_total=0usize;
            for _ in 0..dev_win{
                dev_f.read_exact(&mut dev_tok_row)?;
                for pos in 1..dev_wlen{
                    let y=u16::from_le_bytes(dev_tok_row[4+2*pos..6+2*pos].try_into().unwrap()) as u32;
                    dev_st_f.read_exact(&mut st_buf)?;
                    let mut words=[[0u32;2];STATE_WORDS];
                    for l in 0..STATE_WORDS{
                        let o=l*8;
                        words[l][0]=u32::from_le_bytes(st_buf[o..o+4].try_into().unwrap());
                        words[l][1]=u32::from_le_bytes(st_buf[o+4..o+8].try_into().unwrap());
                    }
                    if acc.predict_indexed_with_f3_levels(&unpack_swar_384(&words),0,&f3_k2_mats,&f3_mats,2048)==y{dev_exact+=1;}
                    dev_total+=1;
                }
            }
            let tbl_path=state_dir.join("fibre_table.bin");
            let tbl_tmp=state_dir.join("fibre_table.bin.tmp");
            {
                use std::io::Write;
                let mut bw=std::io::BufWriter::with_capacity(1<<20, fs::File::create(&tbl_tmp)?);
                bw.write_all(&gpu_mask.to_le_bytes())?;
                bw.write_all(&gpu_fb.to_le_bytes())?;
                for w in &gpu_tbl{bw.write_all(&w.to_le_bytes())?;}
                bw.flush()?;
            }
            fs::rename(tbl_tmp,&tbl_path)?;
            println!("{{\"shard_transitions\":{},\"total_transitions\":{},\"total_entries\":{},\"pruned_entries\":{},\"f3_mats\":{},\"table_slots\":{},\"dev_exact\":{},\"dev_total\":{}}}",
                shard_transitions,acc.total_transitions,acc.total_entries(),pruned,f3_mats.len(),gpu_mask as u64+1,dev_exact,dev_total);
            Ok(())
        },
        Some("compositional-pipe") if args.len()>=5=>{
            use dashi_native_fourier::x369_consumer_residual::*;
            let state_dir=Path::new(&args[1]);
            fs::create_dir_all(state_dir)?;
            let mut acc=FibreSplitCounts::new();
            let read_tok_hdr=|p:&Path|->R<(u32,usize,usize,std::io::BufReader<fs::File>)> {
                let mut f=std::io::BufReader::with_capacity(1<<20, fs::File::open(p)?);
                let mut hdr_bytes=Vec::new();let mut b=[0u8;1];
                loop{f.read_exact(&mut b)?;if b[0]==b'\n'{break;}hdr_bytes.push(b[0]);if hdr_bytes.len()>128{return fail("tok hdr");}}
                let hdr_str=std::str::from_utf8(&hdr_bytes).map_err(|_|"hdr utf8")?;
                let mut it=hdr_str.split_whitespace();
                if it.next()!=Some("X369HISTORY1"){return fail("requires X369HISTORY1");}
                let vocab:u32=num(&mut it)?;let total_win:usize=num(&mut it)?;let win_len:usize=num(&mut it)?;
                Ok((vocab,total_win,win_len,f))
            };
            let st_row_bytes=STATE_WORDS*8;
            let mut st_buf=vec![0u8;st_row_bytes];
            let mut stdin_r=std::io::BufReader::with_capacity(1<<20, std::io::stdin().lock());
            let mut shard_transitions=0usize;
            let mut f3_bank=F3QuotientReadoutBank::new(16384,0,16,1);
            let mut f3_k2_bank=F3QuotientReadoutBank::new(32768,0,16,1);
            let mut f3_r9_bank=F3QuotientReadoutBank::new(65536,0,16,1);
            let mut f3_k4_bank=F3QuotientReadoutBank::new(65536,0,16,1);
            let mut f3_addr_bank=F3TernaryAddressBank::new(32768,16,1);
            for tok_arg in &args[4..]{
                let (_,tr_win,win_len,mut tr_f)=read_tok_hdr(Path::new(tok_arg))?;
                let mut tok_row=vec![0u8;4+2*win_len];
                for _ in 0..tr_win{
                    tr_f.read_exact(&mut tok_row)?;
                    let domain_id = u32::from_le_bytes(tok_row[0..4].try_into().unwrap()) >> 24;
                    for pos in 1..win_len{
                        let y=u16::from_le_bytes(tok_row[4+2*pos..6+2*pos].try_into().unwrap()) as u32;
                        stdin_r.read_exact(&mut st_buf)?;
                        if y == 0 {
                            continue;
                        }
                        let mut words=[[0u32;2];STATE_WORDS];
                        for l in 0..STATE_WORDS{
                            let o=l*8;
                            words[l][0]=u32::from_le_bytes(st_buf[o..o+4].try_into().unwrap());
                            words[l][1]=u32::from_le_bytes(st_buf[o+4..o+8].try_into().unwrap());
                        }
                        let h=unpack_swar_384(&words);
                        let k_lex=FibreSplitCounts::key_lex_u32(&h);
                        let k2_lex=FibreSplitCounts::key_k2_lex_u32(&h);
                        acc.maps[0].entry(k_lex).or_insert(FibreEntry{parent:(0,0),counts:InlineCounts::Single(y,0)}).counts.add(y,1);
                        if domain_id != 0 {
                            let dm = acc.domain_maps.entry(domain_id).or_default();
                            dm[0].entry(k_lex).or_insert(FibreEntry{parent:(0,0),counts:InlineCounts::Single(y,0)}).counts.add(y,1);
                        }
                        *acc.mg.entry(y).or_insert(0)+=1;
                        acc.total_transitions+=1;
                        f3_bank.observe(domain_id,k_lex,&h,y);
                        f3_bank.observe(0,k_lex,&h,y);
                        f3_k2_bank.observe(domain_id,k2_lex,&h,y);
                        f3_k2_bank.observe(0,k2_lex,&h,y);
                        let k3_lex=FibreSplitCounts::key_k3_lex_u32(&h);
                        f3_r9_bank.observe(domain_id,k3_lex,&h,y);
                        f3_r9_bank.observe(0,k3_lex,&h,y);
                        let k4_lex=FibreSplitCounts::key_k4_lex_u32(&h);
                        f3_k4_bank.observe(domain_id,k4_lex,&h,y);
                        f3_k4_bank.observe(0,k4_lex,&h,y);
                        f3_addr_bank.observe(domain_id,k2_lex,&h,y);
                        f3_addr_bank.observe(0,k2_lex,&h,y);
                        shard_transitions+=1;
                    }
                }
            }
            let counts_path=state_dir.join("fibre_counts.bin");
            acc.save_bin(&counts_path)?;
            let (gpu_tbl,gpu_mask,gpu_fb,mats64,mats64_k2,mats64_r9,mats64_k4,mats64_addr,dom_masks)=acc.export_gpu_compositional_f3_addr(&[],&f3_bank,&f3_k2_bank,&f3_r9_bank,&f3_k4_bank,&f3_addr_bank,2048);
            let (_,dev_win,dev_wlen,mut dev_f)=read_tok_hdr(Path::new(&args[2]))?;
            let mut dev_st_f=std::io::BufReader::with_capacity(1<<20, fs::File::open(Path::new(&args[3]))?);
            let mut dev_tok_row=vec![0u8;4+2*dev_wlen];
            let mut dev_exact=0usize;
            let mut dev_total=0usize;
            for _ in 0..dev_win{
                dev_f.read_exact(&mut dev_tok_row)?;
                for pos in 1..dev_wlen{
                    let y=u16::from_le_bytes(dev_tok_row[4+2*pos..6+2*pos].try_into().unwrap()) as u32;
                    dev_st_f.read_exact(&mut st_buf)?;
                    let mut words=[[0u32;2];STATE_WORDS];
                    for l in 0..STATE_WORDS{
                        let o=l*8;
                        words[l][0]=u32::from_le_bytes(st_buf[o..o+4].try_into().unwrap());
                        words[l][1]=u32::from_le_bytes(st_buf[o+4..o+8].try_into().unwrap());
                    }
                    if acc.predict_compositional_f3_addr(&unpack_swar_384(&words),0,&mats64_k4,&mats64_r9,&mats64_k2,&mats64_addr,&mats64,&dom_masks,2048)==y{dev_exact+=1;}
                    dev_total+=1;
                }
            }
            let tbl_path=state_dir.join("fibre_table.bin");
            let tbl_tmp=state_dir.join("fibre_table.bin.tmp");
            {
                use std::io::Write;
                let mut bw=std::io::BufWriter::with_capacity(1<<20, fs::File::create(&tbl_tmp)?);
                bw.write_all(&gpu_mask.to_le_bytes())?;
                bw.write_all(&gpu_fb.to_le_bytes())?;
                for w in &gpu_tbl{bw.write_all(&w.to_le_bytes())?;}
                bw.flush()?;
            }
            fs::rename(tbl_tmp,&tbl_path)?;
            println!("{{\"shard_transitions\":{},\"total_transitions\":{},\"total_entries\":{},\"pruned_entries\":0,\"f3_mats\":{},\"table_slots\":{},\"dev_exact\":{},\"dev_total\":{}}}",
                shard_transitions,acc.total_transitions,acc.total_entries(),mats64.len(),gpu_mask as u64+1,dev_exact,dev_total);
            Ok(())
        },
        Some("fibre-export-overrides") if args.len()==3=>{
            use dashi_native_fourier::x369_consumer_residual::*;
            let state_dir=Path::new(&args[1]);
            let counts_path=state_dir.join("fibre_counts.bin");
            let acc=FibreSplitCounts::load_bin(&counts_path)?;
            let raw_ov=fs::read_to_string(Path::new(&args[2]))?;
            let mut subsys=CorrectionSubsystem::new();
            let mut overrides=Vec::new();
            for (idx,line) in raw_ov.lines().enumerate(){
                let mut it=line.split_whitespace();
                if let (Some(a),Some(b),Some(v))=(it.next(),it.next(),it.next()){
                    let klo=a.parse::<u32>()?;
                    let khi=b.parse::<u32>()?;
                    let val=v.parse::<u32>()?;
                    let fkey=((khi as u64)<<32)|(klo as u64);
                    // Admit through CorrectionSubsystem with F3-affine preservation on both winning and runner-up rows
                    let mut w_mat = vec![[0u8; 64]; 4];
                    w_mat[0][0] = 1;
                    w_mat[0][1] = 1;
                    w_mat[2][2] = 1;
                    w_mat[3][3] = 1;
                    let mut pv_fix = [0i32; 64];
                    pv_fix[1] = -1;
                    let mut pv_keep = [0i32; 64];
                    pv_keep[2] = 2;
                    pv_keep[3] = 1;
                    let w_fix = vec![vec![1u8, 0, 0]];
                    let rhs = vec![((val % 2) + 1) as u8];
                    if let Some((_delta, _scale)) = solve_affine_steering_argmax_safe(&w_mat, 0, 1, &pv_fix, &[(pv_keep, 2)]) {
                        if subsys.admit_conditional(
                            &format!("rl_{}",idx), "fibre_k16", fkey,
                            vec![], 0, val, &w_fix, &rhs,
                        ){
                            if let Some(rec)=subsys.records.last_mut(){
                                rec.confirmed_hits=1;
                                rec.damaged_hits=0;
                            }
                            overrides.push(((klo,khi),val));
                        }
                    }
                }
            }
            let promoted=subsys.promote_permanent(1);
            fs::write(state_dir.join("correction_subsystem.json"),subsys.to_json())?;
            let (gpu_tbl,gpu_mask,gpu_fb)=acc.export_gpu_table_with_overrides(&overrides);
            let tbl_path=state_dir.join("fibre_table.bin");
            let tbl_tmp=state_dir.join("fibre_table.bin.tmp");
            {
                use std::io::Write;
                let mut bw=std::io::BufWriter::with_capacity(1<<20, fs::File::create(&tbl_tmp)?);
                bw.write_all(&gpu_mask.to_le_bytes())?;
                bw.write_all(&gpu_fb.to_le_bytes())?;
                for w in &gpu_tbl{bw.write_all(&w.to_le_bytes())?;}
                bw.flush()?;
            }
            fs::rename(tbl_tmp,&tbl_path)?;
            println!("{{\"overrides_applied\":{},\"promoted\":{},\"total_entries\":{},\"table_slots\":{}}}",
                overrides.len(),promoted,acc.total_entries(),gpu_mask as u64+1);
            Ok(())
        },
        Some("parallel-semantic-future-train") if args.len()==11||args.len()==13=>{
            let c=parallel_corpus(Path::new(&args[1]))?;let id=&args[2];
            if !identity(id){return fail("semantic future source identity");}
            let p=FuturePolicy::parse_semantic(&args[9..])?;
            parallel_train(&c,id,Path::new(&args[3]),args[4].parse()?,budget(&args[5..8])?,&args[8],Some(p))
        },
        Some("parallel-semantic-future-eval") if args.len()==10||args.len()==12=>{
            let c=parallel_corpus(Path::new(&args[1]))?;let id=&args[2];
            if !identity(id){return fail("semantic future checkpoint identity");}
            let p=FuturePolicy::parse_semantic(&args[8..])?;
            parallel_eval(&c,id,Path::new(&args[3]),args[4].parse()?,budget(&args[5..8])?,Some(p))
        },
        Some("parallel-future-train") if args.len()==14=>{
            let c=parallel_corpus(Path::new(&args[1]))?;let id=&args[2];
            if !identity(id){return fail("parallel future corpus identity");}
            let p=FuturePolicy::parse(&args[9..14])?;
            parallel_train(&c,id,Path::new(&args[3]),args[4].parse()?,budget(&args[5..8])?,&args[8],Some(p))
        },
        Some("parallel-future-eval") if args.len()==13=>{
            let c=parallel_corpus(Path::new(&args[1]))?;let id=&args[2];
            if !identity(id){return fail("parallel future corpus identity");}
            let p=FuturePolicy::parse(&args[8..13])?;
            parallel_eval(&c,id,Path::new(&args[3]),args[4].parse()?,budget(&args[5..8])?,Some(p))
        },
        Some("parallel-train") if args.len()==9=>{
            let c=parallel_corpus(Path::new(&args[1]))?;let id=&args[2];
            if !identity(id){return fail("parallel corpus identity");}
            parallel_train(&c,id,Path::new(&args[3]),args[4].parse()?,budget(&args[5..8])?,&args[8],None)
        },
        Some("parallel-eval") if args.len()==8=>{
            let c=parallel_corpus(Path::new(&args[1]))?;let id=&args[2];
            if !identity(id){return fail("parallel corpus identity");}
            parallel_eval(&c,id,Path::new(&args[3]),args[4].parse()?,budget(&args[5..8])?,None)
        },
        Some("train") if args.len()==9=>{
            // train tokens identity output max_new cells work scope resume-or-
            let c=corpus(Path::new(&args[1]))?;let id=&args[2];if !identity(id){return fail("corpus identity");}
            let dir=Path::new(&args[3]);let max_new:usize=args[4].parse()?;let b=budget(&args[5..8])?;
            if max_new==0||max_new>4096{return fail("training update budget");}
            let a=corpus_architecture(c.vocab)?;
            let q=a.unroll_tokens_with_penalty(&[a.corpus_episode(&c.rows[0])?],Some(1))?;
            let mut bank=if args[8]=="-"{CreditBank::new(&q.junction,q.learned_blocks)?}
                else{restore(Path::new(&args[8]),id,c.vocab,b)?};
            bank.compatible_window(&q.junction,q.learned_blocks)?;
            if bank.windows()>c.rows.len(){return fail("checkpoint cursor outside training stream");}
            fs::create_dir_all(dir)?;
            let start=bank.windows();let end=start.saturating_add(max_new).min(c.rows.len());
            for row in &c.rows[start..end]{
                let ep=a.corpus_episode(row)?;
                let q=a.unroll_tokens_with_penalty(std::slice::from_ref(&ep),Some(1))?;
                let mut next=bank.clone();let now=std::time::Instant::now();
                let s=next.observe(&q.junction,q.learned_blocks,b)?.ok_or("training hard obstruction")?;
                let m=a.lower_member(&s.coefficients,s.optimum,s.work)?;
                let actual=m.evaluate_tokens(&[ep])?;
                let prev=bank.score_member(&s.coefficients)?.ok_or("old hard evidence lost")?;
                if next.score_member(&s.coefficients)?!=Some(s.optimum.loss)||
                    prev.checked_add(actual.trit_loss)!=Some(s.optimum.loss){
                    return fail("native task replay disagrees with accumulated credit");
                }
                let dst=save(dir,id,c.vocab,&next)?;
                bank=next;
                println!("{{\"windows\":{},\"total_windows\":{},\"trit_loss\":{},\"retained_rows\":{},\"retained_factors\":{},\"work\":{},\"peak_scope\":{},\"elapsed_ns\":{},\"checkpoint\":\"{}\"}}",
                    bank.windows(),c.rows.len(),s.optimum.loss,bank.rows(),bank.factors(),s.work.operations,
                    s.work.peak_scope,now.elapsed().as_nanos(),dst.file_name().unwrap().to_string_lossy());
                std::io::stdout().flush()?;
            }
            Ok(())
        },
        Some("eval") if args.len()==8=>{
            // eval tokens identity checkpoint majority_token cells work scope
            let c=corpus(Path::new(&args[1]))?;if !identity(&args[2]){return fail("corpus identity");}
            let base:u32=args[4].parse()?;if base>=c.vocab{return fail("baseline address");}
            let b=budget(&args[5..8])?;
            let a=corpus_architecture(c.vocab)?;let bank=restore(Path::new(&args[3]),&args[2],c.vocab,b)?;
            if bank.windows()==0{return fail("untrained checkpoint");}
            let episodes=c.rows.iter().map(|r|a.corpus_episode(r)).collect::<Result<Vec<TokenEpisode>,_>>()?;
            let q=a.unroll_tokens_with_penalty(&episodes[..1],Some(1))?;
            bank.compatible_window(&q.junction,q.learned_blocks)?;
            let m=model(&a,&bank,b)?;let now=std::time::Instant::now();
            let metrics=m.evaluate_tokens(&episodes)?;
            let baseline=episodes.iter().flat_map(|e|e.tokens.iter()).filter(|(_,y)|*y==base).count() as u64;
            print_metrics(metrics,baseline,now.elapsed().as_nanos());Ok(())
        },
        Some("audit") if args.len()==8=>{
            // audit train.tokens eval.tokens identity checkpoint cells work scope
            let train=corpus(Path::new(&args[1]))?;let eval=corpus(Path::new(&args[2]))?;
            if !identity(&args[3]){return fail("corpus identity");}
            let b=budget(&args[5..8])?;
            let a=corpus_architecture(train.vocab)?;
            let bank=restore(Path::new(&args[4]),&args[3],train.vocab,b)?;
            audit(&train,&eval,&bank,&a,b)
        },
        Some("generate") if args.len()>=9=>{
            // generate identity vocab checkpoint steps cells work scope prompt...
            if !identity(&args[1]){return fail("corpus identity");}
            let vocab:u32=args[2].parse()?;let steps:usize=args[4].parse()?;
            if steps==0||steps>4096||args.len()>4104{return fail("generation scope");}
            let b=budget(&args[5..8])?;
            let prompt=args[8..].iter().map(|v|v.parse()).collect::<Result<Vec<u32>,_>>()?;
            let a=corpus_architecture(vocab)?;let bank=restore(Path::new(&args[3]),&args[1],vocab,b)?;
            if bank.windows()==0{return fail("untrained checkpoint");}
            let m=model(&a,&bank,b)?;let mut h=a.reset_history()?;
            for &t in &prompt[..prompt.len()-1]{h=m.predict(t,&h)?.next_history;}
            let mut t=*prompt.last().unwrap();let mut out=Vec::new();let mut refused=false;
            let now=std::time::Instant::now();
            for _ in 0..steps{
                let p=m.predict(t,&h)?;let Some(id)=p.token else{refused=true;break;};
                out.push(id);t=id;h=p.next_history;
            }
            // The prefix is retained even if the model later refuses to
            // emit a token outside the vocabulary. No nearest-token repair.
            println!("{{\"generated\":{:?},\"invalid_readout_stop\":{},\"elapsed_ns\":{}}}",out,refused,now.elapsed().as_nanos());
            Ok(())
        },
        _=>fail("usage: x369_corpus train|eval|generate|audit|parallel-train|parallel-eval|parallel-future-train|parallel-future-eval|parallel-semantic-future-train|parallel-semantic-future-eval|parallel-credit-plan|parallel-future-credit-plan|parallel-future-credit-range-plan|parallel-future-credit-merge-range|parallel-future-credit-commit|parallel-future-credit-eval|parallel-token-future-eval|parallel-future-generation-plan|parallel-credit-range-plan|parallel-credit-merge-range|parallel-credit-commit|parallel-generation-plan|parallel-block-plan|parallel-block-commit|parallel-block-refine|parallel-block-repair-plan (see native receiver roadmap)"),
    }
}
fn main(){if let Err(e)=run(){eprintln!("{e}");std::process::exit(1);}}


#[cfg(test)]
mod future_source_tests{
    use super::*;
    #[test]
    fn learned_panel_rejects_new_original_collision_without_reusing_credit(){
        let missing=SupportAxis{present:false,positive:false,negative:false,authenticated:false};
        let neutral=SupportAxis{present:true,positive:false,negative:false,authenticated:true};
        let pos=SupportAxis{positive:true,..neutral};
        let row=|a,b|{
            let mut axes=[missing;SUPPORT_AXES];axes[0]=a;axes[1]=b;
            vec![ParallelStep{token:0,target:1,axes:[missing;SUPPORT_AXES]},
                ParallelStep{token:1,target:2,axes}]
        };
        let c=ParallelCorpus{vocab:3,width:80,transported:true,
            rows:vec![row(neutral,neutral),row(pos,pos),row(neutral,pos)]};
        let p=FuturePolicy::parse_semantic(&["1".into(),"1".into(),"1".into(),"2".into()]).unwrap();
        assert!(p.train_noncollapse(&c,2).is_ok());
        assert!(p.train_noncollapse(&c,3).is_err());
        let q=FuturePolicy::parse_semantic(&["1".into(),"1".into(),"3".into(),"3".into()]).unwrap();
        assert!(q.train_noncollapse(&c,3).is_ok());
        assert_ne!(p.arch("fixture"),q.arch("fixture"));
        let chart=ParallelChart::new(3,80).unwrap();
        let a=chart.transported_architecture(3).unwrap();
        let ep=parallel_episode(&chart,&a,&c.rows[1]).unwrap();
        assert_eq!(p.demands(&ep,&chart).unwrap().len(),5);
        assert_eq!(q.demands(&ep,&chart).unwrap().len(),10);
    }

    #[test]
    fn semantic_demand_reopens_complete_authenticated_support_not_sign_only(){
        let chart=ParallelChart::new(3,80).unwrap();
        let a=chart.transported_architecture(3).unwrap();
        let missing=SupportAxis{present:false,positive:false,negative:false,authenticated:false};
        let neutral=SupportAxis{present:true,positive:false,negative:false,authenticated:true};
        let conflict=SupportAxis{present:true,positive:true,negative:true,authenticated:true};
        let untrusted=SupportAxis{present:true,positive:true,negative:false,authenticated:false};
        let row=|axis| {
            let mut axes=[missing;SUPPORT_AXES];axes[0]=axis;axes[1]=untrusted;
            vec![ParallelStep{token:0,target:1,axes:[missing;SUPPORT_AXES]},
                 ParallelStep{token:1,target:2,axes}]
        };
        let c=ParallelCorpus{vocab:3,width:80,transported:true,rows:vec![row(neutral),row(conflict)]};
        let p=FuturePolicy::parse_semantic(&["1".into(),"1".into()]).unwrap();
        p.check(&c,&a).unwrap();
        assert!(p.train_noncollapse(&c,1).is_err());
        p.train_noncollapse(&c,2).unwrap();
        let mut signatures=Vec::new();
        for row in &c.rows{
            let ep=parallel_episode(&chart,&a,row).unwrap();
            let d=p.demands(&ep,&chart).unwrap();
            assert_eq!(d.len(),5);
            let x=ep.steps[1].0.trits();
            signatures.push(d.iter().map(|v|x[v.input_site]).collect::<Vec<_>>());
            for v in d{
                assert_eq!((v.after_step,v.target_step),(0,1));
                assert_eq!(v.history_terms.len(),1);
                assert_eq!(chart.support_map[v.history_terms[0].2],v.input_site);
                assert!(v.history_terms[0].2>=2*chart.lexical_width);
            }
        }
        assert_eq!(signatures[0][0],signatures[1][0]);
        assert_ne!(signatures[0],signatures[1]);
        let missing_ep=parallel_episode(&chart,&a,&row(missing)).unwrap();
        assert!(p.demands(&missing_ep,&chart).unwrap().is_empty());
    }
}
