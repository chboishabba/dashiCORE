//! Host-only functional LILA runner. Native Rust acquisition and generation.
//! Corpus bytes and tokenizer identity are verified by the existing Leech
//! orchestration boundary; this binary accepts only its explicit token stream.
//! No GPU device, float learner, historical checkpoint or expected GPU oracle.
use dashi_native_fourier::x369_junction_learning::{Budget,CreditBank};
use dashi_native_fourier::x369_credit_batch::{BatchCredit,MEMBERS,CLASSES};
use dashi_native_fourier::x369_resident_plan::GenerationPlan;
use dashi_native_fourier::x369_block_section::{BlockSection,RetainedBlock};
use dashi_native_fourier::x369_task::{corpus_architecture,TaskArchitecture,TokenEpisode,TaskModel,TokenMetrics,ParallelChart,SupportAxis,FieldEpisode,SUPPORT_AXES};
use std::{fs,io::{BufRead,Read,Write},path::{Path,PathBuf}};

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
fn parallel_train(c:&ParallelCorpus,id:&str,dir:&Path,max_new:usize,b:Budget,resume:&str)->R<()>{
    if max_new==0||max_new>4096{return fail("training update budget");}
    let chart=ParallelChart::new(c.vocab,c.width)?;
    let a=if c.transported{chart.transported_architecture(c.vocab)?}else{chart.architecture(c.vocab)?};
    let arch=format!("parallel-panel-v{}-w{}",if c.transported{2}else{1},c.width);
    let shape=a.credit_shape()?;
    let mut bank=if resume=="-"{CreditBank::new(&shape,shape.blocks.len())?}
        else{restore_arch(Path::new(resume),id,c.vocab,&arch,b)?};
    bank.compatible_window(&shape,shape.blocks.len())?;
    if bank.windows()>c.rows.len(){return fail("checkpoint cursor outside training stream");}
    fs::create_dir_all(dir)?;
    let start=bank.windows();let end=start.saturating_add(max_new).min(c.rows.len());
    for row in &c.rows[start..end]{
        let ep=parallel_episode(&chart,&a,row)?;
        let q=a.unroll_fields_with_penalty(std::slice::from_ref(&ep),Some(1))?;
        let mut next=bank.clone();let now=std::time::Instant::now();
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
fn parallel_eval(c:&ParallelCorpus,id:&str,path:&Path,base:u32,b:Budget)->R<()>{
    if base>=c.vocab{return fail("baseline address");}
    let chart=ParallelChart::new(c.vocab,c.width)?;
    let a=if c.transported{chart.transported_architecture(c.vocab)?}else{chart.architecture(c.vocab)?};
    let arch=format!("parallel-panel-v{}-w{}",if c.transported{2}else{1},c.width);
    let bank=restore_arch(path,id,c.vocab,&arch,b)?;
    if bank.windows()==0{return fail("untrained checkpoint");}
    let m=model(&a,&bank,b)?;let now=std::time::Instant::now();let mut all=TokenMetrics::default();
    let mut baseline=0;
    for row in &c.rows{
        let ep=parallel_episode(&chart,&a,row)?;
        let z=m.evaluate_fields(&[ep])?;
        all.tokens+=z.tokens;all.exact+=z.exact;all.invalid+=z.invalid;all.trit_loss+=z.trit_loss;
        baseline+=row.iter().filter(|s|s.target==base).count() as u64;
    }
    print_metrics(all,baseline,now.elapsed().as_nanos());Ok(())
}
// Matched-prefix quality comparison on the exact admitted all-missing
// V2 input domain. Reuse the older contextual audit only after proving
// the source frame is the actual lexical frame (zero support).
fn parallel_audit_lexical(c:&ParallelCorpus,limit:usize)->R<Corpus>{
    if !c.transported||limit==0||limit>c.rows.len(){return fail("parallel audit scope");}
    let zero=SupportAxis{present:false,positive:false,negative:false,authenticated:false};
    let mut rows=Vec::with_capacity(limit);
    for row in &c.rows[..limit]{
        if row.is_empty()||row.len()>2||row.iter().any(|s|s.axes.iter().any(|a|*a!=zero)){
            return fail("parallel audit requires all-missing V2 reset episodes");
        }
        let mut r=vec![row[0].token];r.extend(row.iter().map(|s|s.target));rows.push(r);
    }
    Ok(Corpus{vocab:c.vocab,rows})
}

fn parallel_quality(train:&ParallelCorpus,eval:&ParallelCorpus,id:&str,path:&Path,b:Budget)->R<()>{
    if train.vocab!=eval.vocab||train.width!=eval.width||!train.transported||!eval.transported{
        return fail("parallel quality source chart identity");
    }
    let chart=ParallelChart::new(train.vocab,train.width)?;
    let a=chart.transported_architecture(train.vocab)?;
    let bank=restore_arch(path,id,train.vocab,&format!("parallel-panel-v2-w{}",train.width),b)?;
    let prefix=parallel_audit_lexical(train,bank.windows())?;
    let development=parallel_audit_lexical(eval,eval.rows.len())?;
    let zero=[SupportAxis{present:false,positive:false,negative:false,authenticated:false};SUPPORT_AXES];
    // Check actual input-code/frame correspondence on the entire original
    // vocabulary, not merely on the observed subset.
    for token in 0..train.vocab{
        if chart.frame(&a,token,&zero)?!=a.input_codes.encode(token)?{
            return fail("parallel audit lexical frame differs from source");
        }
    }
    // Existing contextual comparison; no evaluated label chooses a token.
    audit(&prefix,&development,&bank,&a,b)?;

    let m=model(&a,&bank,b)?;
    let mut digit_misses=vec![0u64;chart.lexical_width];
    let mut position_tokens=[0u64;2];let mut position_exact=[0u64;2];let mut position_invalid=[0u64;2];
    let mut teacher_total=TokenMetrics::default();
    for row in &eval.rows{
        let mut h=a.reset_history()?;
        for (i,step) in row.iter().enumerate(){
            let x=chart.frame(&a,step.token,&step.axes)?;
            let p=m.predict_field(&x,&h)?;
            let y=m.output_codes.encode(step.target)?;
            position_tokens[i]+=1;
            position_exact[i]+=(p.token==Some(step.target)) as u64;
            position_invalid[i]+=p.token.is_none() as u64;
            teacher_total.tokens+=1;teacher_total.exact+=(p.token==Some(step.target)) as u64;
            teacher_total.invalid+=p.token.is_none() as u64;
            for (j,(u,v)) in p.readout.trits().iter().zip(y.trits()).enumerate(){
                let miss=(*u!=v) as u64;digit_misses[j]+=miss;teacher_total.trit_loss+=miss;
            }
            h=p.next_history;
        }
    }
    // Bounded deterministic development prompt sample. The labels are
    // never used for autoregressive feedback or token repair.
    let mut prompts=BTreeSet::new();
    let mut lengths=Vec::new();let mut invalid_after=vec![0u64;33];
    let mut first_invalid_example=None;
    for row in &eval.rows{
        if prompts.len()==64{break;}
        let seed=row[0].token;
        if !prompts.insert(seed){continue;}
        let mut token=seed;let mut h=a.reset_history()?;let mut n=0usize;
        for _ in 0..32{
            let p=m.predict(token,&h)?;
            if let Some(next)=p.token{token=next;h=p.next_history;n+=1;}
            else{
                invalid_after[n]+=1;
                if first_invalid_example.is_none(){
                    first_invalid_example=Some((seed,n,p.readout.trits()));
                }
                break;
            }
        }
        lengths.push(n);
    }
    let complete=lengths.iter().filter(|&&n|n==32).count();
    let example=first_invalid_example.map_or("null".to_owned(),|(seed,n,trits)|
        format!("{{\"prompt\":{},\"valid_tokens\":{},\"readout_trits\":{:?}}}",seed,n,trits));
    println!("{{\"schema\":\"x369.parallel-quality.v1\",\"teacher_tokens\":{},\"teacher_exact\":{},\"teacher_invalid\":{},\"teacher_trit_loss\":{},\"digit_misses\":{:?},\"position_tokens\":{:?},\"position_exact\":{:?},\"position_invalid\":{:?},\"prompt_count\":{},\"horizon\":32,\"completed\":{},\"valid_lengths\":{:?},\"invalid_after\":{:?},\"first_invalid_example\":{}}}",
        teacher_total.tokens,teacher_total.exact,teacher_total.invalid,teacher_total.trit_loss,digit_misses,
        position_tokens,position_exact,position_invalid,lengths.len(),complete,lengths,invalid_after,example);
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
        let mut r=vec![row[0].token];r.extend(row.iter().map(|s|s.target));
        rows.push(r);
    }
    Ok(BatchCredit::from_rows(c.vocab,c.width,&rows)?)
}
fn batch_prefix(c:&ParallelCorpus,windows:usize)->R<BatchCredit>{batch_range(c,0,windows)}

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
                    delta:&Path,out:&Path)->R<()>{
    let h=batch_range(c,start,end)?;
    let n=h.digits*CLASSES;
    let losses=read_credit_table(delta,n)?;
    h.verify_classes(&losses)?;
    let prior=if start==0{
        if previous!="-"{return fail("empty prefix must have no prior table");}
        vec![0;n]
    }else{
        if previous=="-"{return fail("prior cumulative table required");}
        read_credit_table(Path::new(previous),n)?
    };
    let cumulative=BatchCredit::add_verified_range(&prior,&losses,start,h.windows)?;
    let mut dst=fs::OpenOptions::new().write(true).create_new(true).open(out)?;
    for v in cumulative{dst.write_all(&v.to_le_bytes())?;}
    dst.sync_all()?;
    println!("{{\"start\":{},\"end\":{},\"new_windows\":{},\"new_transitions\":{},\"verified_gpu_rows\":{},\"terminal_prefix_parity_pending\":true}}",
        start,end,h.windows,h.transitions,n);
    Ok(())
}
// Host-only session: reuse the exact parsed source and original range
// owners. No GPU, new objective, or change to terminal checkpoint replay.
// Parent binds source bytes before/after and each cumulative artifact.
fn batch_session(c:&ParallelCorpus,root:&Path,start:usize,cap:usize,previous:&str)->R<()>{
    if !c.transported||start>=cap||cap>c.rows.len()||!root.is_dir()||
        (start==0)!=(previous=="-"){return fail("credit session scope");}
    let mut cursor=start;
    let mut prior=previous.to_owned();
    let mut pending=None;
    let stdin=std::io::stdin();
    let mut input=stdin.lock();
    println!("{{\"schema\":\"x369.credit-session.v1\",\"start\":{},\"cap\":{}}}",start,cap);
    std::io::stdout().flush()?;
    loop{
        let mut line=String::new();
        // Bound input even on an unterminated command.
        let n=(&mut input).take(65).read_line(&mut line)?;
        if n==0||n>64||!line.ends_with('\n'){return fail("credit session command extent");}
        match line.trim_end_matches('\n'){
            "plan" if pending.is_none()&&cursor<cap=>{
                let end=(cursor+256).min(cap);
                println!("{}",batch_range(c,cursor,end)?.json());
                pending=Some(end);
            },
            "merge" if pending.is_some()=>{
                let end=pending.ok_or("credit session pending range")?;
                let sub=root.join(format!("{:08}-{:08}",cursor,end));
                let merged=sub.join("cumulative.u32");
                batch_merge_range(c,cursor,end,&prior,&sub.join("delta.u32"),&merged)?;
                prior=merged.to_str().ok_or("credit session path encoding")?.to_owned();
                cursor=end;pending=None;
            },
            "finish" if pending.is_none()=>{
                println!("{{\"schema\":\"x369.credit-session-finished.v1\",\"cursor\":{}}}",cursor);
                std::io::stdout().flush()?;
                return Ok(());
            },
            _=>return fail("credit session command/order"),
        }
        std::io::stdout().flush()?;
    }
}
fn batch_commit(c:&ParallelCorpus,id:&str,windows:usize,table:&Path,dir:&Path,b:Budget)->R<()>{
    let start=std::time::Instant::now();
    let h=batch_prefix(c,windows)?;
    let n=h.digits*CLASSES;
    let losses=read_credit_table(table,n)?;
    let s=h.quotient_optimum(&losses,b)?;
    let bank=h.quotient_bank(&losses,b)?;
    let verified_ns=start.elapsed().as_nanos();
    let chart=ParallelChart::new(c.vocab,c.width)?;let a=chart.transported_architecture(c.vocab)?;
    if bank.score_member(&s.coefficients)?!=Some(s.optimum.loss){return fail("GPU table optimum witness");}
    let m=a.lower_member(&s.coefficients,s.optimum,s.work)?;
    let mut total=TokenMetrics::default();
    for row in &c.rows[..windows]{
        let ep=parallel_episode(&chart,&a,row)?;let z=m.evaluate_fields(&[ep])?;
        total.tokens+=z.tokens;total.exact+=z.exact;total.invalid+=z.invalid;total.trit_loss+=z.trit_loss;
    }
    if total.tokens!=h.transitions as u64||total.trit_loss!=s.optimum.loss{
        return fail("GPU credit original native replay mismatch");
    }
    fs::create_dir_all(dir)?;
    let arch=format!("parallel-panel-v2-w{}",c.width);
    let dst=save_arch(dir,id,c.vocab,&arch,&bank)?;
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
        Some("parallel-generation-plan") if args.len()>=10&&args.len()<=73=>{
            // source identity checkpoint steps output cells work scope prompt...
            let c=parallel_corpus(Path::new(&args[1]))?;
            if !identity(&args[2]){return fail("generation corpus identity");}
            let steps:usize=args[4].parse()?;
            if steps==0||steps>64{return fail("resident generation step limit");}
            let b=budget(&args[6..9])?;
            let prompt=args[9..].iter().map(|v|v.parse()).collect::<Result<Vec<u32>,_>>()?;
            let arch=format!("parallel-panel-v2-w{}",c.width);
            let bank=restore_arch(Path::new(&args[3]),&args[2],c.vocab,&arch,b)?;
            batch_prefix(&c,bank.windows())?;
            let a=ParallelChart::new(c.vocab,c.width)?.transported_architecture(c.vocab)?;
            let m=model(&a,&bank,b)?;
            let p=GenerationPlan::prepare(&m,c.vocab,&prompt,steps)?;
            let oracle=GenerationPlan::oracle(&m,&prompt,steps)?;
            let dir=Path::new(&args[5]);fs::create_dir(dir)?;
            fs::write(dir.join("dispatch.json"),p.json())?;
            fs::write(dir.join("oracle.json"),oracle)?;
            Ok(())
        },
        Some("parallel-credit-session") if args.len()==6=>{
            let c=parallel_corpus(Path::new(&args[1]))?;
            batch_session(&c,Path::new(&args[2]),args[3].parse()?,args[4].parse()?,&args[5])
        },
        Some("parallel-credit-range-plan") if args.len()==4=>{
            let c=parallel_corpus(Path::new(&args[1]))?;
            println!("{}",batch_range(&c,args[2].parse()?,args[3].parse()?)?.json());Ok(())
        },
        Some("parallel-credit-merge-range") if args.len()==7=>{
            let c=parallel_corpus(Path::new(&args[1]))?;
            batch_merge_range(&c,args[2].parse()?,args[3].parse()?,&args[4],Path::new(&args[5]),Path::new(&args[6]))
        },
        Some("parallel-credit-plan") if args.len()==3=>{
            let c=parallel_corpus(Path::new(&args[1]))?;
            println!("{}",batch_prefix(&c,args[2].parse()?)?.json());Ok(())
        },
        Some("parallel-credit-commit") if args.len()==9=>{
            let c=parallel_corpus(Path::new(&args[1]))?;
            if !identity(&args[2]){return fail("parallel corpus identity");}
            batch_commit(&c,&args[2],args[3].parse()?,Path::new(&args[4]),Path::new(&args[5]),budget(&args[6..9])?)
        },
        Some("parallel-train") if args.len()==9=>{
            let c=parallel_corpus(Path::new(&args[1]))?;let id=&args[2];
            if !identity(id){return fail("parallel corpus identity");}
            parallel_train(&c,id,Path::new(&args[3]),args[4].parse()?,budget(&args[5..8])?,&args[8])
        },
        Some("parallel-quality") if args.len()==8=>{
            let train=parallel_corpus(Path::new(&args[1]))?;
            let eval=parallel_corpus(Path::new(&args[2]))?;
            if !identity(&args[3]){return fail("parallel quality corpus identity");}
            parallel_quality(&train,&eval,&args[3],Path::new(&args[4]),budget(&args[5..8])?)
        },
        Some("parallel-eval") if args.len()==8=>{
            let c=parallel_corpus(Path::new(&args[1]))?;let id=&args[2];
            if !identity(id){return fail("parallel corpus identity");}
            parallel_eval(&c,id,Path::new(&args[3]),args[4].parse()?,budget(&args[5..8])?)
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
        _=>fail("usage: x369_corpus train|eval|generate|audit|parallel-train|parallel-eval|parallel-quality|parallel-credit-plan|parallel-credit-session|parallel-credit-range-plan|parallel-credit-merge-range|parallel-credit-commit|parallel-generation-plan|parallel-block-plan|parallel-block-commit|parallel-block-refine|parallel-block-repair-plan (see native receiver roadmap)"),
    }
}
fn main(){if let Err(e)=run(){eprintln!("{e}");std::process::exit(1);}}
