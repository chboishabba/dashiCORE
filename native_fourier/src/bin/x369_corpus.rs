//! Host-only functional LILA runner. Native Rust acquisition and generation.
//! Corpus bytes and tokenizer identity are verified by the existing Leech
//! orchestration boundary; this binary accepts only its explicit token stream.
//! No GPU device, float learner, historical checkpoint or expected GPU oracle.
use dashi_native_fourier::x369_junction_learning::{Budget,CreditBank,Solution};
use dashi_native_fourier::x369_credit_batch::{BatchCredit,MEMBERS,CLASSES,reset_admissible,reset_predict,reset_output_max};
use dashi_native_fourier::x369_resident_plan::GenerationPlan;
use dashi_native_fourier::x369_block_section::{BlockSection,RetainedBlock};
use dashi_native_fourier::x369_task::{corpus_architecture,TaskArchitecture,TokenEpisode,TaskModel,TokenMetrics,ParallelChart,SupportAxis,FieldEpisode,SUPPORT_AXES};
use std::{collections::HashMap,fs,io::{Read,Write},path::{Path,PathBuf}};

type R<T>=Result<T,Box<dyn std::error::Error>>;
const ARCH:&str="radix-local-v1";
const DISCOVERY_TABLE_BYTES:usize=12*(dashi_native_fourier::x369_history::MAX_DISCOVERY_SCORE_ROWS+1);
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
// One representative-selection owner for publication and restoration.
// Equal loss is not enough to identify a model within a tied fibre.
fn canonical_solution(a:&TaskArchitecture,bank:&CreditBank,b:Budget)->R<Solution>{
    let shape=a.credit_shape()?;bank.compatible_window(&shape,shape.blocks.len())?;
    let s=bank.optimum(b)?.ok_or("empty retained model family")?;
    if bank.score_member(&s.coefficients)?!=Some(s.optimum.loss){return fail("retained optimum witness mismatch");}
    Ok(s)
}
fn model(a:&TaskArchitecture,bank:&CreditBank,b:Budget)->R<TaskModel>{
    let s=canonical_solution(a,bank,b)?;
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
// Original context evidence is a sparse relation on token addresses.
// Its emitted value is a legal original codeword, not a learned float.
// On the declared reset domain, preserve the base when no improvement
// is supported. When base refuses, back off through admitted evidence.
struct ContextReadout{
    majority:u32,
    bigram:BTreeMap<u32,u32>,
    mode:BTreeMap<Context,u32>,
    repair:BTreeMap<Context,u32>,
}
impl ContextReadout{
    fn from_evidence(global:&Evidence,bi:&BTreeMap<u32,Evidence>,contexts:&BTreeMap<Context,Evidence>)->R<Self>{
        Ok(Self{majority:global.mode().ok_or("empty training transitions")?.0,
            bigram:bi.iter().filter_map(|(&k,e)|e.mode().map(|v|(k,v.0))).collect(),
            mode:contexts.iter().filter_map(|(&k,e)|e.mode().map(|v|(k,v.0))).collect(),
            repair:contexts.iter().filter_map(|(&k,e)|e.repair().map(|id|(k,id))).collect()})
    }
    fn select(&self,key:Context,base:Option<u32>)->(u32,usize){
        if let Some(&id)=self.repair.get(&key){return (id,0);}
        if let Some(id)=base{return (id,1);}
        if let Some(&id)=self.mode.get(&key){return (id,2);}
        if let Some(&id)=self.bigram.get(&key.1){return (id,3);}
        (self.majority,4)
    }
}
fn audit(train:&Corpus,eval:&Corpus,bank:&CreditBank,a:&TaskArchitecture,b:Budget,quality:bool)->R<()>{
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
    let candidate=ContextReadout::from_evidence(&global,&bi,&contexts)?;
    let majority=candidate.majority;
    let repair=&candidate.repair;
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
    // New candidate is only evaluated on the one/two-step reset domain.
    // Longer lexical episodes retain the original audit contract.
    if quality&&prefix.iter().chain(eval.rows.iter()).all(|r|(2..=3).contains(&r.len())){
        context_quality(&candidate,&m,a,prefix,&eval.rows)?;
    }
    Ok(())
}
// Compare a train-only contextual consumer on the exact reset domain.
// The free run uses its last one/two *own* lexical inputs, recomputing
// the reset history. This is deliberately not a claim of equivalence
// to the original continuous recurrent generator.
fn context_quality(c:&ContextReadout,m:&TaskModel,a:&TaskArchitecture,
                   train:&[Vec<u32>],eval:&[Vec<u32>])->R<()>{
    let reset=a.reset_history()?;
    let mut cache=HashMap::<Context,Option<u32>>::new();
    let mut base=|key:Context|->R<Option<u32>>{
        if let Some(&p)=cache.get(&key){return Ok(p);}
        let h=if let Some(prev)=key.0{m.predict(prev,&reset)?.next_history}else{reset.clone()};
        let p=m.predict(key.1,&h)?.token;
        cache.insert(key,p);Ok(p)
    };
    // Seal all emitted addresses through the original codebook.
    for id in c.repair.values().chain(c.mode.values()).chain(c.bigram.values()).chain(std::iter::once(&c.majority)){
        a.output_codes.encode(*id)?;
    }
    let mut train_exact=0u64;let mut train_native=0u64;let mut tokens=0u64;
    let mut exact=0u64;let mut native=0u64;let mut invalid=0u64;let mut used=[0u64;5];
    let mut unseen=0u64;let mut unseen_exact=0u64;
    let mut position_tokens=[0u64;2];let mut position_exact=[0u64;2];let mut position_native=[0u64;2];
    for (learning,rows) in [(true,train),(false,eval)]{
        for row in rows{
            for (i,pair) in row.windows(2).enumerate(){
                let key=(if i==0{None}else{Some(row[i-1])},pair[0]);
                let p=base(key)?;let (y,how)=c.select(key,p);
                let hit=(y==pair[1]) as u64;let old=(p==Some(pair[1])) as u64;
                if learning{train_exact+=hit;train_native+=old;}
                else{
                    tokens+=1;exact+=hit;native+=old;invalid+=p.is_none() as u64;used[how]+=1;
                    position_tokens[i]+=1;position_exact[i]+=hit;position_native[i]+=old;
                    if !c.mode.contains_key(&key){unseen+=1;unseen_exact+=hit;}
                }
            }
        }
    }
    if train_exact<train_native{return fail("context candidate reduced original train exact score");}
    // Deterministic prompt sample; neither targets nor future inputs
    // enter feedback. Track cycles explicitly, not just valid length.
    let mut seeds=BTreeSet::new();
    let mut sample_rows=Vec::new();
    let mut native_complete=0usize;let mut candidate_complete=0usize;
    let mut native_valid=0usize;let mut candidate_unique=0usize;
    let mut candidate_cycles=0usize;
    for row in eval{
        if seeds.len()==64{break;}
        let seed=row[0];if !seeds.insert(seed){continue;}
        let mut old=seed;let mut h=reset.clone();let mut native_out=Vec::new();
        for _ in 0..32{
            let p=m.predict(old,&h)?;
            if let Some(y)=p.token{native_out.push(y);old=y;h=p.next_history;}else{break;}
        }
        native_valid+=native_out.len();native_complete+=(native_out.len()==32) as usize;
        let mut key=(None,seed);
        let mut states=BTreeSet::new();let mut out=Vec::new();let mut cycle=false;
        for _ in 0..32{
            if !states.insert(key){cycle=true;}
            let (y,_)=c.select(key,base(key)?);
            a.output_codes.encode(y)?;
            out.push(y);key=(Some(key.1),y);
        }
        candidate_complete+=(out.len()==32) as usize;
        candidate_unique+=out.iter().copied().collect::<BTreeSet<_>>().len();
        candidate_cycles+=cycle as usize;
        if sample_rows.len()<8{
            sample_rows.push(format!("{{\"prompt\":{},\"native\":{:?},\"candidate\":{:?},\"candidate_repeated_state\":{}}}",seed,native_out,out,cycle));
        }
    }
    println!("{{\"schema\":\"x369.context-quality.v1\",\"train_native_exact\":{},\"train_candidate_exact\":{},\"tokens\":{},\"native_exact\":{},\"candidate_exact\":{},\"native_invalid\":{},\"candidate_invalid\":0,\"selection_counts\":{:?},\"position_tokens\":{:?},\"position_native_exact\":{:?},\"position_candidate_exact\":{:?},\"unseen_context_tokens\":{},\"unseen_context_exact\":{},\"prompt_count\":{},\"horizon\":32,\"native_completed\":{},\"native_valid_tokens\":{},\"candidate_completed\":{},\"candidate_unique_token_sum\":{},\"candidate_repeated_state_prompts\":{},\"samples\":[{}]}}",
        train_native,train_exact,tokens,native,exact,invalid,used,position_tokens,position_native,position_exact,
        unseen,unseen_exact,seeds.len(),native_complete,native_valid,candidate_complete,candidate_unique,candidate_cycles,sample_rows.join(","));
    Ok(())
}
// Explicit independently admitted context stream. Source references,
 // causal alignment, and hashes are checked by the Leech owner.
 // No hidden lookup, floating score, or target-derived evidence.
struct ParallelStep{token:u32,target:u32,axes:[SupportAxis;SUPPORT_AXES]}
struct ParallelCorpus{vocab:u32,width:usize,transported:bool,rows:Vec<Vec<ParallelStep>>}
// Compact lossless transport of the existing all-missing V2 rows.
// Header: X369PARALLEL2M vocab width windows LF.
// Each row: u8 transition count (1 or 2), then k+1 u16 LE token IDs.
// Reset boundaries and lexical continuity are structural; zero support
// is declared once by the format. No change to model/credit semantics.
fn parallel_missing_compact(raw:&[u8])->R<ParallelCorpus>{
    let nl=raw.iter().position(|&x|x==b'\n').ok_or("compact parallel header")?;
    if nl>128{return fail("compact parallel header extent");}
    let mut it=std::str::from_utf8(&raw[..nl])?.split_whitespace();
    if it.next()!=Some("X369PARALLEL2M"){return fail("compact parallel version");}
    let vocab:u32=num(&mut it)?;let width:usize=num(&mut it)?;let n:usize=num(&mut it)?;
    ParallelChart::new(vocab,width)?;
    let body=&raw[nl+1..];
    if it.next().is_some()||!(2..=65536).contains(&vocab)||n==0||n>1_000_000||
        body.len()<5*n||body.len()>7*n{return fail("compact parallel extent");}
    let zero=SupportAxis{present:false,positive:false,negative:false,authenticated:false};
    let mut rows=Vec::with_capacity(n);let mut pos=0usize;
    for _ in 0..n{
        let k=*body.get(pos).ok_or("compact parallel missing row")? as usize;pos+=1;
        if !(1..=2).contains(&k){return fail("compact parallel episode scope");}
        let bytes=body.get(pos..pos+2*(k+1)).ok_or("compact parallel truncated row")?;
        pos+=bytes.len();
        let mut ids=[0u32;3];
        for (i,b) in bytes.chunks_exact(2).enumerate(){
            ids[i]=u16::from_le_bytes([b[0],b[1]]) as u32;
            if ids[i]>=vocab{return fail("compact parallel token address");}
        }
        rows.push((0..k).map(|i|ParallelStep{token:ids[i],target:ids[i+1],
            axes:[zero;SUPPORT_AXES]}).collect());
    }
    if pos!=body.len(){return fail("compact parallel trailing data");}
    Ok(ParallelCorpus{vocab,width,transported:true,rows})
}
fn parallel_corpus(path:&Path)->R<ParallelCorpus>{
    let mut bytes=Vec::new();
    fs::File::open(path)?.take((64<<20)+1).read_to_end(&mut bytes)?;
    if bytes.len()>64<<20{return fail("input byte budget");}
    if bytes.starts_with(b"X369PARALLEL2M "){return parallel_missing_compact(&bytes);}
    let raw=String::from_utf8(bytes)?;let mut it=raw.split_whitespace();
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
// Reuse the original contextual audit only for its exact lexical reset
// domain, after checking the original V2 frames, no evidence present.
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
    // Audit only the actual acquired prefix, not subsequent train rows.
    let prefix=parallel_audit_lexical(train,bank.windows())?;
    let development=parallel_audit_lexical(eval,eval.rows.len())?;
    let zero=[SupportAxis{present:false,positive:false,negative:false,authenticated:false};SUPPORT_AXES];
    for token in 0..train.vocab{
        if chart.frame(&a,token,&zero)?!=a.input_codes.encode(token)?{
            return fail("parallel audit lexical frame differs from source");
        }
    }
    audit(&prefix,&development,&bank,&a,b,true)?;
    joint_quality(train,eval,&prefix,&development,&bank,&a,&chart,b)?;
    projected_quality(&prefix,&development,&a,chart.lexical_width,b)
}
// Weighted whole-token evidence on the original reset domain. IDs are
// addresses; the selected model has original ternary coefficients.
type JointRow=(Option<u32>,u32,u32,u32);
fn joint_rows(c:&Corpus)->Vec<JointRow>{
    let mut groups=BTreeMap::<(Option<u32>,u32,u32),u32>::new();
    for row in &c.rows{
        for (i,pair) in row.windows(2).enumerate(){
            *groups.entry((if i==0{None}else{Some(row[i-1])},pair[0],pair[1])).or_default()+=1;
        }
    }
    groups.into_iter().map(|((p,x,y),n)|(p,x,y,n)).collect()
}
// Consumer-indexed refinement of a previous-token fibre, with the
// current token retained exactly. A projection is categorical, not a
// semantic metric on numeric token IDs. Choose the projection on a
// train-only held-context split, and refit only after selection.
// No development labels select a feature, count or fallback.
type TargetCounts=BTreeMap<u32,u64>;
fn count_mode(c:&TargetCounts)->Option<u32>{
    c.iter().max_by_key(|&(&y,&n)|(n,std::cmp::Reverse(y))).map(|(&y,_)|y)
}
fn count_add(c:&mut TargetCounts,y:u32,n:u32){*c.entry(y).or_default()+=u64::from(n);}
type PairRow=(u32,u32,u32); // previous address, target address, multiplicity
type Projection=(usize,Option<usize>);
fn packed_address(mut x:u32,digits:usize)->u32{
    let mut p=0u32;
    for i in 0..digits{p|=(x%3)<<(2*i);x/=3;}
    p
}
fn projection(p:u32,(i,j):Projection)->u32{
    let a=(p>>(2*i))&3;
    if let Some(j)=j{a+3*((p>>(2*j))&3)}else{a}
}
fn held_context(p:u32)->bool{
    // Stable group assignment; every occurrence of a previous address
    // for this exact current token goes to the same side.
    let mut x=p.wrapping_add(0x9e3779b9);
    x=(x^(x>>16)).wrapping_mul(0x85ebca6b);
    x=(x^(x>>13)).wrapping_mul(0xc2b2ae35);
    (x^(x>>16))&3==0
}
fn fit_projection(rows:&[PairRow],digits:usize,feature:Projection,fit_only:bool)->BTreeMap<u32,TargetCounts>{
    let mut bins=BTreeMap::<u32,TargetCounts>::new();
    for &(p,y,n) in rows{
        if fit_only&&held_context(p){continue;}
        count_add(bins.entry(projection(packed_address(p,digits),feature)).or_default(),y,n);
    }
    bins
}
fn bin_mode(bins:&BTreeMap<u32,TargetCounts>,key:u32)->Option<u32>{
    let c=bins.get(&key)?;
    if c.values().sum::<u64>()<2{return None;}
    count_mode(c)
}
struct ProjectedReadout{
    global:TargetCounts,
    bigram:BTreeMap<u32,TargetCounts>,
    exact:BTreeMap<Context,TargetCounts>,
    refined:BTreeMap<u32,(Projection,BTreeMap<u32,TargetCounts>)>,
    digits:usize,
    validation_tokens:u64,
    validation_backoff:u64,
    validation_refined:u64,
}
impl ProjectedReadout{
    fn learn(rows:&[JointRow],digits:usize,b:Budget)->R<Self>{
        if digits==0||digits>11||rows.is_empty(){return fail("projected context domain");}
        let features=(0..digits).flat_map(|i|std::iter::once((i,None))
            .chain((i+1..digits).map(move |j|(i,Some(j))))).collect::<Vec<_>>();
        let work=rows.len().checked_mul(features.len()+1).and_then(|n|n.checked_mul(4))
            .ok_or("projected context work overflow")?;
        if work>b.work||rows.len().saturating_mul(4)>b.cells{return fail("projected context budget");}
        let mut m=Self{global:BTreeMap::new(),bigram:BTreeMap::new(),exact:BTreeMap::new(),
            refined:BTreeMap::new(),digits,validation_tokens:0,validation_backoff:0,validation_refined:0};
        let mut pairs=BTreeMap::<u32,Vec<PairRow>>::new();
        let mut reset=BTreeMap::<u32,TargetCounts>::new();
        for &(p,x,y,n) in rows{
            count_add(&mut m.global,y,n);count_add(m.bigram.entry(x).or_default(),y,n);
            count_add(m.exact.entry((p,x)).or_default(),y,n);
            if let Some(p)=p{pairs.entry(x).or_default().push((p,y,n));}
            else{count_add(reset.entry(x).or_default(),y,n);}
        }
        // Global fitting fallback excludes every validation pair,
        // including those belonging to other current-token fibres.
        let mut fit_global=TargetCounts::new();
        for &(p,_,y,n) in rows{
            if p.map_or(true,|p|!held_context(p)){count_add(&mut fit_global,y,n);}
        }
        let fallback=count_mode(&fit_global).ok_or("empty projected fit evidence")?;
        let mut retained_cells=0usize;
        for (x,rs) in pairs{
            let mut fit=reset.remove(&x).unwrap_or_default();
            let mut fit_groups=BTreeSet::new();let mut validation_groups=BTreeSet::new();
            let mut val_mass=0u64;
            for &(p,y,n) in &rs{
                if held_context(p){validation_groups.insert(p);val_mass+=u64::from(n);}
                else{fit_groups.insert(p);count_add(&mut fit,y,n);}
            }
            if fit_groups.len()<3||validation_groups.len()<2||val_mass<8{continue;}
            let base=count_mode(&fit).unwrap_or(fallback);
            let base_hits=rs.iter().filter(|&&(p,y,_)|held_context(p)&&y==base).map(|&(_,_,n)|u64::from(n)).sum::<u64>();
            let mut best=None;let mut hits=base_hits;
            for &feature in &features{
                let bins=fit_projection(&rs,digits,feature,true);
                let score=rs.iter().filter(|&&(p,y,_)|held_context(p)&&
                    bin_mode(&bins,projection(packed_address(p,digits),feature)).unwrap_or(base)==y)
                    .map(|&(_,_,n)|u64::from(n)).sum::<u64>();
                if score>hits{hits=score;best=Some(feature);}
            }
            m.validation_tokens+=val_mass;m.validation_backoff+=base_hits;m.validation_refined+=hits;
            if let Some(feature)=best{
                let bins=fit_projection(&rs,digits,feature,false);
                retained_cells=retained_cells.checked_add(bins.values().map(|v|v.len()).sum::<usize>())
                    .ok_or("projected context cells overflow")?;
                if retained_cells.saturating_add(rows.len().saturating_mul(4))>b.cells{return fail("projected retained cells budget");}
                m.refined.insert(x,(feature,bins));
            }
        }
        Ok(m)
    }
    fn backoff(&self,key:Context)->u32{
        self.exact.get(&key).and_then(count_mode)
            .or_else(||self.bigram.get(&key.1).and_then(count_mode))
            .unwrap_or_else(||count_mode(&self.global).unwrap())
    }
    fn select(&self,key:Context)->(u32,bool){
        if self.exact.contains_key(&key){return (self.backoff(key),false);}
        if let (Some(p),Some(&(feature,ref bins)))=(key.0,self.refined.get(&key.1)){
            if let Some(y)=bin_mode(bins,projection(packed_address(p,self.digits),feature)){return (y,true);}
        }
        (self.backoff(key),false)
    }
}
fn projected_quality(train:&Corpus,eval:&Corpus,a:&TaskArchitecture,digits:usize,b:Budget)->R<()>{
    let rows=joint_rows(train);let dev=joint_rows(eval);
    let m=ProjectedReadout::learn(&rows,digits,b)?;
    let mut tokens=0u64;let mut exact=0u64;let mut baseline=0u64;let mut used=0u64;
    let mut unseen=0u64;let mut unseen_exact=0u64;let mut unseen_baseline=0u64;
    let mut unseen_window_tokens=0u64;let mut unseen_window_exact=0u64;let mut unseen_window_baseline=0u64;
    let train_windows=train.rows.iter().map(|r|r.as_slice()).collect::<BTreeSet<_>>();
    for &(p,x,y,n) in &dev{
        let key=(p,x);let (out,refined)=m.select(key);let base=m.backoff(key);
        a.output_codes.encode(out)?;let n=u64::from(n);
        tokens+=n;exact+=(out==y) as u64*n;baseline+=(base==y) as u64*n;used+=refined as u64*n;
        if !m.exact.contains_key(&key){unseen+=n;unseen_exact+=(out==y) as u64*n;unseen_baseline+=(base==y) as u64*n;}
    }
    for row in &eval.rows{
        if train_windows.contains(row.as_slice()){continue;}
        for (i,pair) in row.windows(2).enumerate(){
            let key=(if i==0{None}else{Some(row[i-1])},pair[0]);
            unseen_window_tokens+=1;
            unseen_window_exact+=(m.select(key).0==pair[1]) as u64;
            unseen_window_baseline+=(m.backoff(key)==pair[1]) as u64;
        }
    }
    let mut seeds=BTreeSet::new();let mut samples=Vec::new();let mut cycles=0usize;let mut unique=0usize;
    for row in &eval.rows{
        if seeds.len()==64{break;}
        let seed=row[0];if !seeds.insert(seed){continue;}
        let mut key=(None,seed);let mut seen=BTreeSet::new();let mut repeat=false;let mut out=Vec::new();
        for _ in 0..32{
            if !seen.insert(key){repeat=true;}
            let y=m.select(key).0;a.output_codes.encode(y)?;out.push(y);key=(Some(key.1),y);
        }
        cycles+=repeat as usize;unique+=out.iter().copied().collect::<BTreeSet<_>>().len();
        if samples.len()<8{samples.push(format!("{{\"prompt\":{},\"tokens\":{:?},\"repeated_state\":{}}}",seed,out,repeat));}
    }
    println!("{{\"schema\":\"x369.projected-quality.v1\",\"tokens\":{},\"exact\":{},\"backoff_exact\":{},\"invalid\":0,\"refined_predictions\":{},\"selected_current_fibres\":{},\"internal_validation_tokens\":{},\"internal_validation_backoff_exact\":{},\"internal_validation_selected_exact\":{},\"unseen_context_tokens\":{},\"unseen_context_exact\":{},\"unseen_context_backoff_exact\":{},\"unseen_window_tokens\":{},\"unseen_window_exact\":{},\"unseen_window_backoff_exact\":{},\"prompt_count\":{},\"horizon\":32,\"repeated_state_prompts\":{},\"unique_token_sum\":{},\"samples\":[{}]}}",
        tokens,exact,baseline,used,m.refined.len(),m.validation_tokens,m.validation_backoff,m.validation_refined,
        unseen,unseen_exact,unseen_baseline,unseen_window_tokens,unseen_window_exact,unseen_window_baseline,
        seeds.len(),cycles,unique,samples.join(","));
    Ok(())
}
fn joint_hits(rows:&[JointRow],classes:&[usize])->u64{
    rows.iter().map(|&(p,x,y,n)|if reset_predict(classes,p,x)==y{u64::from(n)}else{0}).sum()
}
fn joint_loss(h:&BatchCredit,classes:&[usize])->u64{
    classes.iter().enumerate().map(|(i,&q)|u64::from(h.class_loss(i,q))).sum()
}
// Coordinate ascent on the joint original token objective. Hold all
// other digits fixed, condition the existing 36-bin credit on them
// being correct, and exactly optimize one class. Lexicographic
// (whole-token hits, lower trit loss); ties keep the current member.
fn joint_sweep(h:&BatchCredit,rows:&[JointRow],mut classes:Vec<usize>,sweeps:usize)
    ->R<Vec<usize>>{
    if !reset_admissible(h.vocab,&classes)?{return fail("joint seed vocabulary guard");}
    for _ in 0..sweeps{
        let mut changed=false;
        for i in 0..h.digits{
            let place=3u32.pow(i as u32);
            let mut counts=vec![0u32;36];let mut mass=0usize;
            for &(p,x,y,n) in rows{
                let output=reset_predict(&classes,p,x);
                let yd=y/place%3;let od=output/place%3;
                if output-od*place!=y-yd*place{continue;}
                let xd=(x/place%3) as usize;let yd=yd as usize;
                let bin=if let Some(p)=p{9+9*(p/place%3) as usize+3*xd+yd}else{3*xd+yd};
                counts[bin]+=n;mass+=n as usize;
            }
            let conditional=BatchCredit{vocab:h.vocab,width:h.width,digits:1,windows:h.windows,
                transitions:mass,counts};
            let old=classes[i];let mut best=old;
            let score=|q:usize|(mass as u32-conditional.class_loss(0,q),std::cmp::Reverse(h.class_loss(i,q)));
            let mut value=score(old);
            for q in 0..CLASSES{
                if score(q)<=value{continue;}
                classes[i]=q;
                if reset_admissible(h.vocab,&classes)?{best=q;value=score(q);}
            }
            classes[i]=best;changed|=best!=old;
        }
        if !changed{break;}
    }
    Ok(classes)
}
fn joint_quality(train:&ParallelCorpus,eval:&ParallelCorpus,prefix:&Corpus,development:&Corpus,
                 bank:&CreditBank,a:&TaskArchitecture,chart:&ParallelChart,b:Budget)->R<()>{
    let canonical=canonical_solution(a,bank,b)?;
    let h=batch_prefix(train,bank.windows())?;
    let native_classes=h.member_classes(&canonical.coefficients)?;
    let rows=joint_rows(prefix);let dev=joint_rows(development);
    // Four sweeps, two seeds at most. Bound scope and actual grouped
    // observation work; no claim of a global optimum.
    let work=rows.len().checked_mul(h.digits).and_then(|v|v.checked_mul(h.digits))
        .and_then(|v|v.checked_mul(8)).ok_or("joint work overflow")?;
    if rows.len()+dev.len()>b.cells||work>b.work{return fail("joint quality budget");}
    let mut counts=BTreeMap::<u32,u64>::new();
    for &(_,_,y,n) in &rows{*counts.entry(y).or_default()+=u64::from(n);}
    let majority=counts.iter().max_by_key(|&(&y,&n)|(n,std::cmp::Reverse(y))).ok_or("empty joint evidence")?;
    let majority_id=*majority.0;let majority_hits=*majority.1;
    let constant=(0..h.digits).map(|i|30+10*(majority_id/3u32.pow(i as u32)%3) as usize).collect::<Vec<_>>();
    let mut candidate=joint_sweep(&h,&rows,constant,4)?;
    let rank=|classes:&[usize]|(joint_hits(&rows,classes),std::cmp::Reverse(joint_loss(&h,classes)));
    if reset_admissible(h.vocab,&native_classes)?{
        let trial=joint_sweep(&h,&rows,native_classes.clone(),4)?;
        if rank(&trial)>=rank(&candidate){candidate=trial;}
    }
    let hits=joint_hits(&rows,&candidate);let loss=joint_loss(&h,&candidate);
    if hits<majority_hits||!reset_admissible(h.vocab,&candidate)?{return fail("joint candidate guard");}
    let coefficients=h.lift_classes(&canonical.coefficients,&candidate)?;
    if bank.score_member(&coefficients)?!=Some(loss){return fail("joint original member score mismatch");}
    let m=a.lower_member(&coefficients,dashi_native_fourier::x369_junction_learning::Score{loss,count:Some(1)},
        dashi_native_fourier::x369_junction_learning::Work::default())?;
    // Independent actual original TaskModel forward on BOTH partitions.
    let (train_metrics,_,_)=batch_replay_cached(train,bank.windows(),chart,a,&m)?;
    let (dev_metrics,_,_)=batch_replay_cached(eval,eval.rows.len(),chart,a,&m)?;
    let dev_hist=batch_prefix(eval,eval.rows.len())?;
    if train_metrics.exact!=hits||train_metrics.trit_loss!=loss||train_metrics.invalid!=0||
        dev_metrics.exact!=joint_hits(&dev,&candidate)||dev_metrics.trit_loss!=joint_loss(&dev_hist,&candidate)||
        dev_metrics.invalid!=0{
        return fail("joint candidate original forward mismatch");
    }
    let seen=rows.iter().map(|&(p,x,_,_)|(p,x)).collect::<BTreeSet<_>>();
    let mut unseen_tokens=0u64;let mut unseen_native=0u64;let mut unseen_joint=0u64;
    let mut dev_native=0u64;
    for &(p,x,y,n) in &dev{
        let base=(reset_predict(&native_classes,p,x)==y) as u64*u64::from(n);
        dev_native+=base;
        if !seen.contains(&(p,x)){
            unseen_tokens+=u64::from(n);unseen_native+=base;
            unseen_joint+=(reset_predict(&candidate,p,x)==y) as u64*u64::from(n);
        }
    }
    let reset=a.reset_history()?;let mut seeds=BTreeSet::new();let mut samples=Vec::new();
    let mut repeated=0usize;let mut unique_sum=0usize;
    for row in &development.rows{
        if seeds.len()==64{break;}
        let seed=row[0];if !seeds.insert(seed){continue;}
        let mut key=(None,seed);let mut states=BTreeSet::new();let mut cycle=false;let mut out=Vec::new();
        for _ in 0..32{
            if !states.insert(key){cycle=true;}
            let history=if let Some(p)=key.0{m.predict(p,&reset)?.next_history}else{reset.clone()};
            let y=m.step(key.1,&history)?.token;
            if y!=reset_predict(&candidate,key.0,key.1){return fail("joint free-run original parity");}
            out.push(y);key=(Some(key.1),y);
        }
        repeated+=cycle as usize;unique_sum+=out.iter().copied().collect::<BTreeSet<_>>().len();
        if samples.len()<8{samples.push(format!("{{\"prompt\":{},\"tokens\":{:?},\"repeated_state\":{}}}",seed,out,cycle));}
    }
    println!("{{\"schema\":\"x369.joint-quality.v1\",\"train_tokens\":{},\"train_native_exact\":{},\"train_majority_exact\":{},\"train_exact\":{},\"train_trit_loss\":{},\"development_tokens\":{},\"development_native_exact\":{},\"development_exact\":{},\"development_trit_loss\":{},\"development_invalid\":0,\"unseen_context_tokens\":{},\"unseen_context_native_exact\":{},\"unseen_context_exact\":{},\"maximum_reset_output\":{},\"maximum_two_token_output\":{},\"classes\":{:?},\"native_classes\":{:?},\"reset_domain_admissible\":true,\"global_optimum_claimed\":false,\"prompt_count\":{},\"horizon\":32,\"repeated_state_prompts\":{},\"unique_token_sum\":{},\"samples\":[{}]}}",
        train_metrics.tokens,joint_hits(&rows,&native_classes),majority_hits,hits,loss,dev_metrics.tokens,
        dev_native,dev_metrics.exact,dev_metrics.trit_loss,unseen_tokens,unseen_native,unseen_joint,
        reset_output_max(h.vocab,&candidate,false)?,reset_output_max(h.vocab,&candidate,true)?,
        candidate,native_classes,seeds.len(),repeated,unique_sum,samples.join(","));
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
// Cache the ORIGINAL lowered program's predictions, not the GPU
// credit chart. This preserves the independent native replay.
// For the admitted all-missing reset domain the first input is the
// full context at step one; (first, second) is the full context at
// step two. Labels never choose a cached prediction.
#[derive(Clone,Copy)]
struct ReplayReadout{token:Option<u32>,word:[u32;2]}
fn replay_readout(p:&dashi_native_fourier::x369_task::TaskPrediction)->R<ReplayReadout>{
    if p.readout.as_words().len()!=1{return fail("packed replay readout extent");}
    Ok(ReplayReadout{token:p.token,word:p.readout.as_words()[0]})
}
fn replay_score(total:&mut TokenMetrics,p:ReplayReadout,target:u32,y:[u32;2]){
    total.tokens+=1;
    total.exact+=(p.token==Some(target)) as u64;
    total.invalid+=p.token.is_none() as u64;
    // The canonical nonzero/positive masks encode each trit uniquely.
    // One bit is charged even when BOTH mask planes differ.
    total.trit_loss+=((p.word[0]^y[0])|(p.word[1]^y[1])).count_ones() as u64;
}
fn batch_replay_cached(c:&ParallelCorpus,windows:usize,chart:&ParallelChart,
                       a:&TaskArchitecture,m:&TaskModel)->R<(TokenMetrics,usize,usize)>{
    use std::collections::hash_map::Entry;
    // Recheck the narrow cache domain. Never key a nonmissing or
    // longer recurrent history by lexical IDs alone.
    if !c.transported||windows==0||windows>c.rows.len()||chart.lexical_width>32{
        return fail("cached original replay domain");
    }
    let zero=SupportAxis{present:false,positive:false,negative:false,authenticated:false};
    let reset=a.reset_history()?;
    let mut targets=Vec::with_capacity(c.vocab as usize);
    for id in 0..c.vocab{
        let y=m.output_codes.encode(id)?;
        if y.width()!=chart.lexical_width||y.as_words().len()!=1{
            return fail("packed replay target extent");
        }
        targets.push(y.as_words()[0]);
    }
    let mut first=HashMap::<u32,(ReplayReadout,Vec<dashi_native_fourier::x369::Field>)>::new();
    let mut second=HashMap::<(u32,u32),ReplayReadout>::new();
    let mut total=TokenMetrics::default();
    for row in &c.rows[..windows]{
        if row.is_empty()||row.len()>2||row.iter().any(|s|
            s.token>=c.vocab||s.target>=c.vocab||s.axes.iter().any(|a|*a!=zero)){
            return fail("cached replay requires original one/two-step missing-support source");
        }
        let s=&row[0];
        let (p,h)=match first.entry(s.token){
            Entry::Occupied(e)=>e.into_mut(),
            Entry::Vacant(e)=>{
                let x=chart.frame(a,s.token,&s.axes)?;
                let p=m.predict_field(&x,&reset)?;
                let y=replay_readout(&p)?;
                e.insert((y,p.next_history))
            }
        };
        replay_score(&mut total,*p,s.target,targets[s.target as usize]);
        if let Some(t)=row.get(1){
            if s.target!=t.token{return fail("cached replay lexical continuity");}
            let p=match second.entry((s.token,t.token)){
                Entry::Occupied(e)=>*e.get(),
                Entry::Vacant(e)=>{
                    let x=chart.frame(a,t.token,&t.axes)?;
                    let p=m.predict_field(&x,h)?;
                    *e.insert(replay_readout(&p)?)
                }
            };
            replay_score(&mut total,p,t.target,targets[t.target as usize]);
        }
    }
    Ok((total,first.len(),second.len()))
}
fn batch_commit(c:&ParallelCorpus,id:&str,windows:usize,table:&Path,dir:&Path,b:Budget)->R<()>{
    let start=std::time::Instant::now();
    let h=batch_prefix(c,windows)?;
    let n=h.digits*CLASSES;
    let losses=read_credit_table(table,n)?;
    let q=h.quotient_optimum(&losses,b)?;
    let bank=h.quotient_bank(&losses,b)?;
    let verified_ns=start.elapsed().as_nanos();
    let chart=ParallelChart::new(c.vocab,c.width)?;let a=chart.transported_architecture(c.vocab)?;
    if bank.score_member(&q.coefficients)?!=Some(q.optimum.loss){return fail("GPU table optimum witness");}
    // The quotient certificate establishes the optimal loss, not the
    // canonical representative of the retained checkpoint. Evaluate the
    // same representative that parallel-eval and generation restore.
    let selection_start=std::time::Instant::now();
    let s=canonical_solution(&a,&bank,b)?;
    if s.optimum.loss!=q.optimum.loss{return fail("quotient and checkpoint optimum disagree");}
    let canonical_selection_ns=selection_start.elapsed().as_nanos();
    let peak_scope=q.work.peak_scope.max(s.work.peak_scope);
    let m=a.lower_member(&s.coefficients,s.optimum,s.work)?;
    let replay_start=std::time::Instant::now();
    let (total,first_contexts,second_contexts)=batch_replay_cached(c,windows,&chart,&a,&m)?;
    let replay_ns=replay_start.elapsed().as_nanos();
    if total.tokens!=h.transitions as u64||total.trit_loss!=s.optimum.loss{
        return fail("GPU credit original native replay mismatch");
    }
    fs::create_dir_all(dir)?;
    let arch=format!("parallel-panel-v2-w{}",c.width);
    let dst=save_arch(dir,id,c.vocab,&arch,&bank)?;
    println!("{{\"windows\":{},\"tokens\":{},\"trit_loss\":{},\"exact\":{},\"invalid\":{},\"retained_rows\":{},\"verified_gpu_rows\":{},\"represented_member_rows\":{},\"peak_scope\":{},\"verification_and_import_ns\":{},\"canonical_selection_ns\":{},\"original_replay_ns\":{},\"first_contexts\":{},\"second_contexts\":{},\"original_forward_calls\":{},\"commit_ns\":{},\"checkpoint\":\"{}\"}}",
        windows,total.tokens,total.trit_loss,total.exact,total.invalid,bank.rows(),n,h.digits*MEMBERS,peak_scope,
        verified_ns,canonical_selection_ns,replay_ns,first_contexts,second_contexts,first_contexts+second_contexts,
        start.elapsed().as_nanos(),dst.file_name().unwrap().to_string_lossy());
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
        Some("history-persist-quality"|"history-reopen-quality") if args.len()==8=>{
            let load=|p:&str|->R<dashi_native_fourier::x369_history::Source>{
                let mut raw=Vec::new();fs::File::open(p)?.take((64<<20)+1).read_to_end(&mut raw)?;
                if raw.len()>64<<20{return fail("history bytes");}
                Ok(dashi_native_fourier::x369_history::parse(&raw)?)
            };
            use dashi_native_fourier::x369_history::Model;
            let dev=load(&args[2])?;let id=&args[3];let path=Path::new(&args[4]);let b=budget(&args[5..8])?;
            if !identity(id){return fail("history checkpoint identity");}
            let m=if args[0]=="history-persist-quality"{
                let train=load(&args[1])?;
                let acquired=Model::learn(&train,b)?;let raw=acquired.snapshot(id)?;
                let restored=Model::restore(&raw,id,b)?;
                let before=acquired.report(&dev)?;let after=restored.report(&dev)?;
                if before!=after{return fail("history checkpoint report mismatch");}
                let recurrent=restored.recurrent_report(&dev)?;
                let mut f=fs::OpenOptions::new().write(true).create_new(true).open(path)?;
                f.write_all(raw.as_bytes())?;f.sync_all()?;drop(f);
                println!("{}",after);println!("{}",recurrent);return Ok(());
            }else{
                if args[1]!="-"{return fail("history reopen does not consume train");}
                Model::restore(&read(path,128<<20)?,id,b)?
            };
            println!("{}",m.report(&dev)?);println!("{}",m.recurrent_report(&dev)?);Ok(())
        },
        Some("history-weld-architecture-acquire") if args.len()==10=>{
            use dashi_native_fourier::x369_history::{EventModel,ContextResidual,ContextCredit,ArchitectureCredit,parse};
            let b=budget(&args[7..10])?;let id=&args[2];let basepath=Path::new(&args[3]);
            let raw=fs::read(&args[1])?;
            if raw!=fs::read(basepath.with_extension("evidence"))?{return fail("architecture base evidence mismatch");}
            let base=EventModel::restore(&read(basepath,128<<20)?,id,b)?;
            let context=ContextResidual::restore(&fs::read(&args[4])?,id,b)?;
            let credit=ContextCredit::restore(&fs::read(&args[5])?,id,b)?;
            let architecture_credit=ArchitectureCredit::from_source(&parse(&raw)?,b)?;
            let model=architecture_credit.learn(&base,&context,&credit,b)?;
            let path=Path::new(&args[6]);
            let mut f=fs::OpenOptions::new().write(true).create_new(true).open(path)?;
            f.write_all(&model.snapshot(id)?)?;f.sync_all()?;drop(f);
            let mut f=fs::OpenOptions::new().write(true).create_new(true).open(path.with_extension("credit"))?;
            f.write_all(&architecture_credit.snapshot(id)?)?;f.sync_all()?;Ok(())
        },
        Some("history-weld-architecture-extend") if args.len()==12=>{
            use dashi_native_fourier::x369_history::{EventModel,ContextResidual,ContextCredit,ArchitectureCredit,parse};
            let b=budget(&args[9..12])?;let id=&args[4];
            let old=ArchitectureCredit::restore(&fs::read(&args[1])?,&args[3],b)?;
            let delta=parse(&fs::read(&args[2])?)?;
            let credit=old.merged(ArchitectureCredit::from_source(&delta,b)?,b)?;
            let base=EventModel::restore(&read(Path::new(&args[5]),128<<20)?,id,b)?;
            let context=ContextResidual::restore(&fs::read(&args[6])?,id,b)?;
            let context_credit=ContextCredit::restore(&fs::read(&args[7])?,id,b)?;
            let model=credit.learn(&base,&context,&context_credit,b)?;
            let path=Path::new(&args[8]);
            let mut f=fs::OpenOptions::new().write(true).create_new(true).open(path)?;
            f.write_all(&model.snapshot(id)?)?;f.sync_all()?;drop(f);
            let mut f=fs::OpenOptions::new().write(true).create_new(true).open(path.with_extension("credit"))?;
            f.write_all(&credit.snapshot(id)?)?;f.sync_all()?;Ok(())
        },
        Some("history-weld-architecture-generate") if args.len()>=10=>{
            use dashi_native_fourier::x369_history::{EventModel,ContextResidual,ArchitectureResidual};
            let b=budget(&args[6..9])?;let id=&args[1];
            let base=EventModel::restore(&read(Path::new(&args[2]),128<<20)?,id,b)?;
            let context=ContextResidual::restore(&fs::read(&args[3])?,id,b)?;
            let m=ArchitectureResidual::restore(&fs::read(&args[4])?,id,b)?;
            let steps=args[5].parse::<usize>()?;
            let prompt=args[9..].iter().map(|v|v.parse::<u32>()).collect::<Result<Vec<_>,_>>()?;
            println!("{{\"schema\":\"x369.architecture-generation.v1\",\"prompt_ids\":{:?},\"tokens\":{:?}}}",prompt,m.generate(&base,&context,&prompt,steps,b)?);Ok(())
        },
        Some("history-weld-architecture-report") if args.len()==9=>{
            use dashi_native_fourier::x369_history::{EventModel,ContextResidual,ArchitectureResidual,parse};
            let b=budget(&args[6..9])?;let id=&args[2];
            let base=EventModel::restore(&read(Path::new(&args[3]),128<<20)?,id,b)?;
            let context=ContextResidual::restore(&fs::read(&args[4])?,id,b)?;
            let m=ArchitectureResidual::restore(&fs::read(&args[5])?,id,b)?;
            println!("{}",m.report(&base,&context,&parse(&fs::read(&args[1])?)?,b)?);Ok(())
        },
        Some("history-weld-context-rollout-acquire") if args.len()==10=>{
            use dashi_native_fourier::x369_history::{EventModel,ContextResidual,ContextCredit,RolloutPolicy,parse};
            let b=budget(&args[7..10])?;let id=&args[2];
            let basepath=Path::new(&args[3]);
            let trainbytes=fs::read(&args[1])?;
            if trainbytes!=fs::read(basepath.with_extension("evidence"))?{return fail("rollout base evidence mismatch");}
            let train=parse(&trainbytes)?;
            let base=EventModel::restore(&read(basepath,128<<20)?,id,b)?;
            let model=ContextResidual::restore(&fs::read(&args[4])?,id,b)?;
            let credit=ContextCredit::restore(&fs::read(&args[5])?,id,b)?;
            let (policy,report)=RolloutPolicy::acquire(&base,&model,&credit,&train,b)?;
            let mut f=fs::OpenOptions::new().write(true).create_new(true).open(&args[6])?;
            f.write_all(policy.snapshot(id)?.as_bytes())?;f.sync_all()?;println!("{}",report);Ok(())
        },
        Some("history-weld-pnf-witness-report") if args.len()==10=>{
            use dashi_native_fourier::x369_history::{EventModel,ContextResidual,ArchitectureResidual,parse};
            let b=budget(&args[7..10])?;let id=&args[3];let basepath=Path::new(&args[4]);
            let bytes=fs::read(&args[1])?;
            if bytes!=fs::read(basepath.with_extension("evidence"))?{return fail("structural witness source mismatch");}
            let base=EventModel::restore(&read(basepath,128<<20)?,id,b)?;
            let context=ContextResidual::restore(&fs::read(&args[5])?,id,b)?;
            let a=ArchitectureResidual::restore(&fs::read(&args[6])?,id,b)?;
            println!("{}",a.structural_witness_report(&base,&context,&parse(&bytes)?,&parse(&fs::read(&args[2])?)?,b)?);Ok(())
        },
        Some("history-weld-pnf-semantic-acquire") if args.len()==13=>{
            use dashi_native_fourier::x369_history::{EventModel,ContextResidual,ContextCredit,ArchitectureResidual,ArchitectureCredit,RolloutPolicy,PnfRank,parse};
            let b=budget(&args[10..13])?;let id=&args[2];let basepath=Path::new(&args[3]);
            let bytes=fs::read(&args[1])?;
            if bytes!=fs::read(basepath.with_extension("evidence"))?{return fail("joint rollout original source mismatch");}
            let base=EventModel::restore(&read(basepath,128<<20)?,id,b)?;
            let context=ContextResidual::restore(&fs::read(&args[4])?,id,b)?;
            let cc=ContextCredit::restore(&fs::read(&args[5])?,id,b)?;
            let ab=fs::read(&args[6])?;let a=ArchitectureResidual::restore(&ab,id,b)?;
            let ac=ArchitectureCredit::restore(&fs::read(&args[7])?,id,b)?;
            if ac.learn(&base,&context,&cc,b)?.snapshot(id)?!=ab{return fail("joint rollout architecture credit mismatch");}
            let rank=PnfRank::restore(&read(Path::new(&args[9]),128<<20)?,id)?;
            let (policy,report)=RolloutPolicy::acquire_semantic(&base,&context,&cc,&a,&ac,&parse(&bytes)?,id,b,&rank)?;
            let mut f=fs::OpenOptions::new().write(true).create_new(true).open(&args[8])?;
            f.write_all(policy.as_bytes())?;f.sync_all()?;println!("{}",report);Ok(())
        },
        // Persist rank-only trajectory credit. The assay wrapper authenticates
        // prior credit and binds scope to executable, source, all fitted
        // carriers and budget. A bare CLI scope is NOT an authenticity proof.
        Some("history-weld-pnf-semantic-continue") if args.len()==16=>{
            use dashi_native_fourier::x369_history::{EventModel,ContextResidual,ContextCredit,ArchitectureResidual,ArchitectureCredit,RolloutPolicy,PnfRank,parse};
            let b=budget(&args[13..16])?;let id=&args[2];let basepath=Path::new(&args[3]);
            let bytes=fs::read(&args[1])?;
            if bytes!=fs::read(basepath.with_extension("evidence"))?{return fail("joint rollout original source mismatch");}
            let base=EventModel::restore(&read(basepath,128<<20)?,id,b)?;
            let context=ContextResidual::restore(&fs::read(&args[4])?,id,b)?;
            let cc=ContextCredit::restore(&fs::read(&args[5])?,id,b)?;
            let ab=fs::read(&args[6])?;let a=ArchitectureResidual::restore(&ab,id,b)?;
            let ac=ArchitectureCredit::restore(&fs::read(&args[7])?,id,b)?;
            if ac.learn(&base,&context,&cc,b)?.snapshot(id)?!=ab{return fail("joint rollout architecture credit mismatch");}
            let rank=PnfRank::restore(&read(Path::new(&args[9]),128<<20)?,id)?;
            let prior=if args[11]=="-"{None}else{Some(read(Path::new(&args[11]),128<<20)?)};
            let (policy,report,credit)=RolloutPolicy::acquire_semantic_continue(
                &base,&context,&cc,&a,&ac,&parse(&bytes)?,id,b,&rank,&args[10],prior.as_deref())?;
            let mut f=fs::OpenOptions::new().write(true).create_new(true).open(&args[8])?;
            f.write_all(policy.as_bytes())?;f.sync_all()?;
            let mut f=fs::OpenOptions::new().write(true).create_new(true).open(&args[12])?;
            f.write_all(credit.as_bytes())?;f.sync_all()?;println!("{}",report);Ok(())
        },
        Some("history-weld-pnf-semantic-report") if args.len()==11=>{
            use dashi_native_fourier::x369_history::{EventModel,ContextResidual,ArchitectureResidual,RolloutPolicy,PnfRank,parse};
            let b=budget(&args[8..11])?;let id=&args[2];
            let base=EventModel::restore(&read(Path::new(&args[3]),128<<20)?,id,b)?;
            let context=ContextResidual::restore(&fs::read(&args[4])?,id,b)?;
            let architecture=ArchitectureResidual::restore(&fs::read(&args[5])?,id,b)?;
            let policy=read(Path::new(&args[6]),1024)?;
            let rank=PnfRank::restore(&read(Path::new(&args[7]),128<<20)?,id)?;
            println!("{}",RolloutPolicy::report_acquired_semantic(&base,&context,&architecture,&parse(&fs::read(&args[1])?)?,&policy,id,b,&rank)?);Ok(())
        },
        Some("history-weld-pnf-joint-acquire") if args.len()==12=>{
            use dashi_native_fourier::x369_history::{EventModel,ContextResidual,ContextCredit,ArchitectureResidual,ArchitectureCredit,RolloutPolicy,parse};
            let b=budget(&args[9..12])?;let id=&args[2];let basepath=Path::new(&args[3]);
            let bytes=fs::read(&args[1])?;
            if bytes!=fs::read(basepath.with_extension("evidence"))?{return fail("joint rollout original source mismatch");}
            let base=EventModel::restore(&read(basepath,128<<20)?,id,b)?;
            let context=ContextResidual::restore(&fs::read(&args[4])?,id,b)?;
            let cc=ContextCredit::restore(&fs::read(&args[5])?,id,b)?;
            let ab=fs::read(&args[6])?;let a=ArchitectureResidual::restore(&ab,id,b)?;
            let ac=ArchitectureCredit::restore(&fs::read(&args[7])?,id,b)?;
            if ac.learn(&base,&context,&cc,b)?.snapshot(id)?!=ab{return fail("joint rollout architecture credit mismatch");}
            let (policy,report)=RolloutPolicy::acquire_joint(&base,&context,&cc,&a,&ac,&parse(&bytes)?,id,b)?;
            let mut f=fs::OpenOptions::new().write(true).create_new(true).open(&args[8])?;
            f.write_all(policy.as_bytes())?;f.sync_all()?;println!("{}",report);Ok(())
        },
        Some("history-weld-pnf-learned-report") if args.len()==10=>{
            use dashi_native_fourier::x369_history::{EventModel,ContextResidual,ArchitectureResidual,RolloutPolicy,parse};
            let b=budget(&args[7..10])?;let id=&args[2];
            let base=EventModel::restore(&read(Path::new(&args[3]),128<<20)?,id,b)?;
            let context=ContextResidual::restore(&fs::read(&args[4])?,id,b)?;
            let architecture=ArchitectureResidual::restore(&fs::read(&args[5])?,id,b)?;
            let policy=read(Path::new(&args[6]),1024)?;
            println!("{}",RolloutPolicy::report_acquired_joint(&base,&context,&architecture,&parse(&fs::read(&args[1])?)?,&policy,id,b)?);Ok(())
        },
        Some("history-weld-pnf-joint-report") if args.len()==10=>{
            use dashi_native_fourier::x369_history::{EventModel,ContextResidual,ArchitectureResidual,RolloutPolicy,parse};
            let b=budget(&args[7..10])?;let id=&args[2];
            let base=EventModel::restore(&read(Path::new(&args[3]),128<<20)?,id,b)?;
            let context=ContextResidual::restore(&fs::read(&args[4])?,id,b)?;
            let architecture=ArchitectureResidual::restore(&fs::read(&args[5])?,id,b)?;
            let policy=RolloutPolicy::restore(&read(Path::new(&args[6]),1024)?,id)?;
            println!("{}",policy.joint_report(&base,&context,&architecture,&parse(&fs::read(&args[1])?)?,b)?);Ok(())
        },
        Some("history-weld-context-rollout-report") if args.len()==9=>{
            use dashi_native_fourier::x369_history::{EventModel,ContextResidual,RolloutPolicy,parse};
            let b=budget(&args[6..9])?;let id=&args[2];
            let base=EventModel::restore(&read(Path::new(&args[3]),128<<20)?,id,b)?;
            let model=ContextResidual::restore(&fs::read(&args[4])?,id,b)?;
            let policy=RolloutPolicy::restore(&read(Path::new(&args[5]),1024)?,id)?;
            println!("{}",policy.report(&base,&model,&parse(&fs::read(&args[1])?)?,b)?);Ok(())
        },
        Some("history-weld-context-rollout-generate") if args.len()>=10=>{
            use dashi_native_fourier::x369_history::{EventModel,ContextResidual,RolloutPolicy};
            let b=budget(&args[6..9])?;let id=&args[1];
            let base=EventModel::restore(&read(Path::new(&args[2]),128<<20)?,id,b)?;
            let model=ContextResidual::restore(&fs::read(&args[3])?,id,b)?;
            let policy=RolloutPolicy::restore(&read(Path::new(&args[4]),1024)?,id)?;
            let steps=args[5].parse::<usize>()?;
            let prompt=args[9..].iter().map(|v|v.parse::<u32>()).collect::<Result<Vec<_>,_>>()?;
            println!("{{\"schema\":\"x369.context-rollout-generation.v1\",\"prompt_ids\":{:?},\"tokens\":{:?}}}",prompt,policy.generate(&base,&model,&prompt,steps,b)?);Ok(())
        },
        Some("history-weld-context-persist"|"history-weld-context-reopen") if args.len()==9=>{
            use dashi_native_fourier::x369_history::{EventModel,ContextResidual,ContextCredit,parse};
            let load=|p:&str|->R<dashi_native_fourier::x369_history::Source>{
                let mut raw=Vec::new();fs::File::open(p)?.take((64<<20)+1).read_to_end(&mut raw)?;
                if raw.len()>64<<20{return fail("context history bytes");}Ok(parse(&raw)?)
            };
            let id=&args[3];let base=Path::new(&args[4]);let path=Path::new(&args[5]);let b=budget(&args[6..9])?;
            let weld=EventModel::restore(&read(base,128<<20)?,id,b)?;
            let dev=load(&args[2])?;
            if args[0]=="history-weld-context-persist"{
                // Exact admitted original train, not a different source
                // supplied with the same training identity.
                if fs::read(base.with_extension("evidence"))?!=fs::read(&args[1])?{return fail("context base evidence mismatch");}
                let train=load(&args[1])?;let credit=ContextCredit::from_source(&train,b)?;
                let m=credit.learn(&weld,b)?;
                let before=m.report(&weld,&dev,b)?;let raw=m.snapshot(id)?;drop(m);
                let restored=ContextResidual::restore(&raw,id,b)?;let after=restored.report(&weld,&dev,b)?;
                if before!=after{return fail("context reopen parity");}
                let mut f=fs::OpenOptions::new().write(true).create_new(true).open(path)?;
                f.write_all(&raw)?;f.sync_all()?;drop(f);
                let mut f=fs::OpenOptions::new().write(true).create_new(true).open(path.with_extension("credit"))?;
                f.write_all(&credit.snapshot(id)?)?;f.sync_all()?;
                println!("{}",after);
            }else{
                if args[1]!="-"{return fail("context reopen does not consume train");}
                let raw=fs::read(path)?;
                if raw.len()>256<<20{return fail("context checkpoint bytes");}
                let m=ContextResidual::restore(&raw,id,b)?;
                println!("{}",m.report(&weld,&dev,b)?);
            }
            Ok(())
        },
        Some("history-weld-context-extend") if args.len()==11=>{
            use dashi_native_fourier::x369_history::{EventModel,ContextCredit,parse};
            let b=budget(&args[8..11])?;
            let raw=fs::read(&args[1])?;if raw.len()>256<<20{return fail("context credit bytes");}
            let old=ContextCredit::restore(&raw,&args[4],b)?;
            let delta=parse(&fs::read(&args[2])?)?;let dev=parse(&fs::read(&args[3])?)?;
            let credit=old.merged(ContextCredit::from_source(&delta,b)?,b)?;
            let id=&args[5];let base=EventModel::restore(&read(Path::new(&args[6]),128<<20)?,id,b)?;
            let model=credit.learn(&base,b)?;let report=model.report(&base,&dev,b)?;
            let path=Path::new(&args[7]);
            let mut f=fs::OpenOptions::new().write(true).create_new(true).open(path)?;
            f.write_all(&model.snapshot(id)?)?;f.sync_all()?;drop(f);
            let mut f=fs::OpenOptions::new().write(true).create_new(true).open(path.with_extension("credit"))?;
            f.write_all(&credit.snapshot(id)?)?;f.sync_all()?;
            println!("{}",report);Ok(())
        },
        Some("history-weld-context-generate") if args.len()>=9=>{
            use dashi_native_fourier::x369_history::{EventModel,ContextResidual};
            let id=&args[1];let b=budget(&args[5..8])?;
            let base=EventModel::restore(&read(Path::new(&args[2]),128<<20)?,id,b)?;
            let raw=fs::read(&args[3])?;if raw.len()>256<<20{return fail("context checkpoint bytes");}
            let m=ContextResidual::restore(&raw,id,b)?;
            let steps=args[4].parse::<usize>()?;
            let prompt=args[8..].iter().map(|x|x.parse::<u32>()).collect::<Result<Vec<_>,_>>()?;
            println!("{{\"schema\":\"x369.history-context-generation.v1\",\"prompt_ids\":{:?},\"tokens\":{:?}}}",prompt,m.generate(&base,&prompt,steps,b)?);
            Ok(())
        },
        Some("history-weld-persist"|"history-weld-reopen") if args.len()==8=>{
            use dashi_native_fourier::x369_history::{EventModel,EventCredit,parse,encode_source};
            let load=|p:&str|->R<dashi_native_fourier::x369_history::Source>{
                let mut raw=Vec::new();fs::File::open(p)?.take((64<<20)+1).read_to_end(&mut raw)?;
                if raw.len()>64<<20{return fail("weld history bytes");}Ok(parse(&raw)?)
            };
            let dev=load(&args[2])?;let id=&args[3];let path=Path::new(&args[4]);let b=budget(&args[5..8])?;
            if !identity(id){return fail("weld checkpoint identity");}
            if args[0]=="history-weld-persist"{
                let train=load(&args[1])?;
                let credit=EventCredit::from_source(&train)?;
                let m=credit.learn(b)?;
                let raw=m.snapshot(id)?;let restored=EventModel::restore(&raw,id,b)?;
                let before=m.report(&dev)?;let after=restored.report(&dev)?;
                if before!=after{return fail("weld checkpoint report mismatch");}
                let ledger=encode_source(&train)?;
                if parse(&ledger)?!=train{return fail("weld evidence roundtrip");}
                let mut f=fs::OpenOptions::new().write(true).create_new(true).open(path)?;
                f.write_all(raw.as_bytes())?;f.sync_all()?;drop(f);
                let mut f=fs::OpenOptions::new().write(true).create_new(true).open(path.with_extension("evidence"))?;
                f.write_all(&ledger)?;f.sync_all()?;drop(f);
                let mut f=fs::OpenOptions::new().write(true).create_new(true).open(path.with_extension("credit"))?;
                f.write_all(&credit.snapshot(id)?)?;f.sync_all()?;drop(f);
                println!("{}",after);
            }else{
                if args[1]!="-"{return fail("weld reopen does not consume train");}
                let m=EventModel::restore(&read(path,128<<20)?,id,b)?;
                println!("{}",m.report(&dev)?);
            }
            Ok(())
        },
        Some("history-weld-device-plan") if args.len()>=8=>{
            use dashi_native_fourier::x369_history::EventModel;
            let id=&args[1];let path=Path::new(&args[2]);let out=Path::new(&args[3]);
            let steps:usize=args[4].parse()?;
            let b=budget(&args[5..8])?;
            let prompt=args[8..].iter().map(|v|v.parse::<u32>()).collect::<Result<Vec<_>,_>>()?;
            let model=EventModel::restore(&read(path,128<<20)?,id,b)?;
            let (packet,oracle)=model.device_plan(&prompt,steps)?;
            fs::create_dir(out)?;
            for (name,raw) in [("packet.json",packet),("oracle.json",oracle)]{
                let mut f=fs::OpenOptions::new().write(true).create_new(true).open(out.join(name))?;
                f.write_all(raw.as_bytes())?;f.sync_all()?;
            }
            Ok(())
        },
        Some("history-discovery-plan") if args.len()==6=>{
            use dashi_native_fourier::x369_history::{EventCredit,parse};
            let mut raw=Vec::new();fs::File::open(&args[1])?.take((64<<20)+1).read_to_end(&mut raw)?;
            if raw.len()>64<<20{return fail("history discovery source bytes");}
            let credit=EventCredit::from_source(&parse(&raw)?)?;
            let packet=credit.discovery_plan(budget(&args[3..6])?)?;
            let mut f=fs::OpenOptions::new().write(true).create_new(true).open(&args[2])?;
            f.write_all(packet.as_bytes())?;f.sync_all()?;Ok(())
        },
        Some("history-discovery-commit") if args.len()==9=>{
            use dashi_native_fourier::x369_history::{EventCredit,EventModel,parse,encode_source};
            let load=|p:&str|->R<dashi_native_fourier::x369_history::Source>{
                let mut raw=Vec::new();fs::File::open(p)?.take((64<<20)+1).read_to_end(&mut raw)?;
                if raw.len()>64<<20{return fail("history discovery source bytes");}Ok(parse(&raw)?)
            };
            let train=load(&args[1])?;let dev=load(&args[2])?;let id=&args[3];let path=Path::new(&args[5]);
            let b=budget(&args[6..9])?;
            if !identity(id){return fail("history discovery identity");}
            let mut raw=Vec::new();fs::File::open(&args[4])?.take((DISCOVERY_TABLE_BYTES+1) as u64).read_to_end(&mut raw)?;
            let credit=EventCredit::from_source(&train)?;
            let m=credit.learn_device_discovery(b,&raw)?;
            let snapshot=m.snapshot(id)?;let reopened=EventModel::restore(&snapshot,id,b)?;
            let report=m.report(&dev)?;if report!=reopened.report(&dev)?{return fail("device discovery checkpoint parity");}
            for (p,bytes) in [(path.to_path_buf(),snapshot.into_bytes()),
                (path.with_extension("credit"),credit.snapshot(id)?),(path.with_extension("evidence"),encode_source(&train)?)]{
                let mut f=fs::OpenOptions::new().write(true).create_new(true).open(p)?;
                f.write_all(&bytes)?;f.sync_all()?;
            }
            println!("{}",report);Ok(())
        },
        Some("history-credit-discovery-plan"|"history-credit-discovery-commit") if
            (args[0]=="history-credit-discovery-plan"&&args.len()==8)||
            (args[0]=="history-credit-discovery-commit"&&args.len()==11)=>{
            use dashi_native_fourier::x369_history::{EventCredit,EventModel,parse};
            let bytes=|p:&str,cap:usize|->R<Vec<u8>>{
                let mut raw=Vec::new();fs::File::open(p)?.take(cap as u64+1).read_to_end(&mut raw)?;
                if raw.len()>cap{return fail("weighted device continuation bytes");}Ok(raw)
            };
            let planning=args[0]=="history-credit-discovery-plan";
            let old_id=if planning{&args[3]}else{&args[4]};
            let mut credit=EventCredit::restore(&bytes(&args[1],128<<20)?,old_id)?;
            credit.extend(EventCredit::from_source(&parse(&bytes(&args[2],64<<20)?)?)?)?;
            if planning{
                let packet=credit.discovery_plan(budget(&args[5..8])?)?;
                let mut f=fs::OpenOptions::new().write(true).create_new(true).open(&args[4])?;
                f.write_all(packet.as_bytes())?;f.sync_all()?;return Ok(());
            }
            let dev=parse(&bytes(&args[3],64<<20)?)?;let id=&args[5];let path=Path::new(&args[7]);
            let b=budget(&args[8..11])?;
            if !identity(id){return fail("weighted device continuation identity");}
            let m=credit.learn_device_discovery(b,&bytes(&args[6],DISCOVERY_TABLE_BYTES)?)?;
            let raw=m.snapshot(id)?;let reopened=EventModel::restore(&raw,id,b)?;
            let report=m.report(&dev)?;if report!=reopened.report(&dev)?{return fail("weighted device continuation parity");}
            for (p,bytes) in [(path.to_path_buf(),raw.into_bytes()),(path.with_extension("credit"),credit.snapshot(id)?)]{
                let mut f=fs::OpenOptions::new().write(true).create_new(true).open(p)?;
                f.write_all(&bytes)?;f.sync_all()?;
            }
            println!("{}",report);Ok(())
        },
        // Local device continuation: exact prior inference/shadow
        // checkpoint and prior counted evidence are both required.
        Some("history-local-discovery-plan"|"history-local-discovery-commit") if
            (args[0]=="history-local-discovery-plan"&&args.len()==9)||
            (args[0]=="history-local-discovery-commit"&&args.len()==12)=>{
            use dashi_native_fourier::x369_history::{EventCredit,EventModel,parse};
            let bytes=|p:&str,cap:usize|->R<Vec<u8>>{
                let mut raw=Vec::new();fs::File::open(p)?.take(cap as u64+1).read_to_end(&mut raw)?;
                if raw.len()>cap{return fail("local device continuation bytes");}Ok(raw)
            };
            let planning=args[0]=="history-local-discovery-plan";
            let old_id=if planning{&args[4]}else{&args[5]};
            let b=if planning{budget(&args[6..9])?}else{budget(&args[9..12])?};
            let prior=EventModel::restore(&read(Path::new(&args[2]),128<<20)?,old_id,b)?;
            let mut credit=EventCredit::restore(&bytes(&args[1],128<<20)?,old_id)?;
            let delta=EventCredit::from_source(&parse(&bytes(&args[3],64<<20)?)?)?;
            if planning{
                let packet=credit.discovery_plan_local(delta,&prior,b)?;
                let mut f=fs::OpenOptions::new().write(true).create_new(true).open(&args[5])?;
                f.write_all(packet.as_bytes())?;f.sync_all()?;return Ok(());
            }
            let dev=parse(&bytes(&args[4],64<<20)?)?;let id=&args[6];let path=Path::new(&args[8]);
            if !identity(id){return fail("local device continuation identity");}
            let m=credit.learn_device_local(delta,&prior,b,&bytes(&args[7],DISCOVERY_TABLE_BYTES)?)?;
            let raw=m.snapshot(id)?;let reopened=EventModel::restore(&raw,id,b)?;
            let report=m.report(&dev)?;if report!=reopened.report(&dev)?{return fail("local device continuation parity");}
            for (p,bytes) in [(path.to_path_buf(),raw.into_bytes()),(path.with_extension("credit"),credit.snapshot(id)?)]{
                let mut f=fs::OpenOptions::new().write(true).create_new(true).open(p)?;
                f.write_all(&bytes)?;f.sync_all()?;drop(f);
            }
            println!("{}",report);Ok(())
        },
        Some("history-credit-extend-local") if args.len()==12=>{
            use dashi_native_fourier::x369_history::{EventCredit,EventModel,parse};
            let bytes=|p:&str,cap:usize|->R<Vec<u8>>{
                let mut raw=Vec::new();fs::File::open(p)?.take(cap as u64+1).read_to_end(&mut raw)?;
                if raw.len()>cap{return fail("local continuation bytes");}Ok(raw)
            };
            let mut credit=EventCredit::restore(&bytes(&args[1],128<<20)?,&args[5])?;
            let delta=parse(&bytes(&args[3],64<<20)?)?;let dev=parse(&bytes(&args[4],64<<20)?)?;
            let id=&args[6];let path=Path::new(&args[7]);let b=budget(&args[8..11])?;
            if !identity(id)||args[11]!="admitted-prior-disjoint-assets"{return fail("local continuation scope");}
            let prior=EventModel::restore(&read(Path::new(&args[2]),128<<20)?,&args[5],b)?;
            let (m,affected,reused)=credit.extend_local(EventCredit::from_source(&delta)?,&prior,b)?;
            let raw=m.snapshot(id)?;let restored=EventModel::restore(&raw,id,b)?;
            let report=m.report(&dev)?;if report!=restored.report(&dev)?{return fail("local continuation reopen parity");}
            for (p,bytes) in [(path.to_path_buf(),raw.into_bytes()),(path.with_extension("credit"),credit.snapshot(id)?)]{
                let mut f=fs::OpenOptions::new().write(true).create_new(true).open(p)?;
                f.write_all(&bytes)?;f.sync_all()?;
            }
            eprintln!("{{\"schema\":\"x369.local-fibre-reuse.v1\",\"affected_fibres\":{affected},\"unchanged_fibres\":{reused}}}");
            println!("{}",report);Ok(())
        },
        Some("history-credit-extend") if args.len()==11=>{
            use dashi_native_fourier::x369_history::{EventCredit,EventModel,parse};
            let bytes=|p:&str,cap:usize|->R<Vec<u8>>{
                let mut raw=Vec::new();fs::File::open(p)?.take(cap as u64+1).read_to_end(&mut raw)?;
                if raw.len()>cap{return fail("history credit bytes");}Ok(raw)
            };
            let mut credit=EventCredit::restore(&bytes(&args[1],128<<20)?,&args[4])?;
            let delta=parse(&bytes(&args[2],64<<20)?)?;let dev=parse(&bytes(&args[3],64<<20)?)?;
            let id=&args[5];let path=Path::new(&args[6]);let b=budget(&args[7..10])?;
            if !identity(id)||args[10]!="disjoint-assets"{return fail("event credit extension scope");}
            credit.extend(EventCredit::from_source(&delta)?)?;
            let m=credit.learn(b)?;let raw=m.snapshot(id)?;
            let restored=EventModel::restore(&raw,id,b)?;
            let before=m.report(&dev)?;let after=restored.report(&dev)?;
            if before!=after{return fail("event credit continuation parity");}
            let mut f=fs::OpenOptions::new().write(true).create_new(true).open(path)?;
            f.write_all(raw.as_bytes())?;f.sync_all()?;drop(f);
            let mut f=fs::OpenOptions::new().write(true).create_new(true).open(path.with_extension("credit"))?;
            f.write_all(&credit.snapshot(id)?)?;f.sync_all()?;drop(f);
            println!("{}",after);Ok(())
        },
        Some("history-weld-extend") if args.len()==10=>{
            use dashi_native_fourier::x369_history::{EventModel,parse,encode_source,extend_source};
            let load=|p:&str|->R<dashi_native_fourier::x369_history::Source>{
                let mut raw=Vec::new();fs::File::open(p)?.take((64<<20)+1).read_to_end(&mut raw)?;
                if raw.len()>64<<20{return fail("weld extension bytes");}Ok(parse(&raw)?)
            };
            let old=load(&args[1])?;let delta=load(&args[2])?;let dev=load(&args[3])?;
            let id=&args[4];let path=Path::new(&args[5]);let b=budget(&args[6..9])?;
            if !identity(id)||args[9]!="disjoint-assets"{return fail("weld extension scope");}
            let joined=extend_source(&old,&delta)?;
            let m=EventModel::learn_weld(&joined,b)?;let raw=m.snapshot(id)?;
            let restored=EventModel::restore(&raw,id,b)?;
            let before=m.report(&dev)?;let after=restored.report(&dev)?;
            if before!=after{return fail("weld extension parity");}
            let mut f=fs::OpenOptions::new().write(true).create_new(true).open(path)?;
            f.write_all(raw.as_bytes())?;f.sync_all()?;drop(f);
            let mut f=fs::OpenOptions::new().write(true).create_new(true).open(path.with_extension("evidence"))?;
            f.write_all(&encode_source(&joined)?)?;f.sync_all()?;drop(f);
            println!("{}",after);Ok(())
        },
        Some("history-event-quality"|"history-event-confirmed-quality"|"history-weld-quality") if args.len()==6=>{
            let load=|p:&str|->R<dashi_native_fourier::x369_history::Source>{
                let mut raw=Vec::new();fs::File::open(p)?.take((64<<20)+1).read_to_end(&mut raw)?;
                if raw.len()>64<<20{return fail("event history bytes");}
                Ok(dashi_native_fourier::x369_history::parse(&raw)?)
            };
            let train=load(&args[1])?;let dev=load(&args[2])?;
            let b=budget(&args[3..6])?;
            let m=if args[0]=="history-weld-quality"{
                dashi_native_fourier::x369_history::EventModel::learn_weld(&train,b)?
            }else if args[0]=="history-event-confirmed-quality"{
                dashi_native_fourier::x369_history::EventModel::learn_confirmed(&train,b)?
            }else{dashi_native_fourier::x369_history::EventModel::learn(&train,b)?};
            println!("{}",m.report(&dev)?);Ok(())
        },
        Some("history-quality"|"history-fusion-quality") if args.len()==6=>{
            let load=|p:&str|->R<dashi_native_fourier::x369_history::Source>{
                let mut raw=Vec::new();fs::File::open(p)?.take((64<<20)+1).read_to_end(&mut raw)?;
                if raw.len()>64<<20{return fail("history bytes");}
                Ok(dashi_native_fourier::x369_history::parse(&raw)?)
            };
            let train=load(&args[1])?;let dev=load(&args[2])?;
            let b=budget(&args[3..6])?;
            if args[0]=="history-fusion-quality"{
                let m=dashi_native_fourier::x369_history::Fusion::learn(&train,b)?;
                println!("{}",m.report(&dev)?);
            }else{
                let m=dashi_native_fourier::x369_history::Model::learn(&train,b)?;
                println!("{}",m.report(&dev)?);
            }
            Ok(())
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
            audit(&train,&eval,&bank,&a,b,false)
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
        _=>fail("usage: x369_corpus train|eval|generate|audit|parallel-train|parallel-eval|parallel-quality|history-quality|history-fusion-quality|history-event-quality|history-event-confirmed-quality|history-weld-quality|history-persist-quality|history-reopen-quality|parallel-credit-plan|parallel-credit-range-plan|parallel-credit-merge-range|parallel-credit-commit|parallel-generation-plan|parallel-block-plan|parallel-block-commit|parallel-block-refine|parallel-block-repair-plan (see native receiver roadmap)"),
    }
}
fn main(){if let Err(e)=run(){eprintln!("{e}");std::process::exit(1);}}
