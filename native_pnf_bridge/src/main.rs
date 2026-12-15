//! Thin LILA consumer of the original SLR native PNF producer.
//! Original SLR source and incidence owners retained; no second parser,
//! no semantic authority from lexical tokens or candidate-only factors.
use sensiblaw_core::shared_incidence::{SharedIncidence, IncrementalBinaryMoments};
use sensiblaw_pg_source_store::{DirectNumericSentenceCandidate, CandidatePnfRole, validate_native_numeric_sentence_closure};
use sensiblaw_evidential_reopen::{SparseDependencyIndex,SourceCoordinate,SourceCoordinateKind,
    ReverseDependency,ConsumerFibreKey};
use serde::{Deserialize,Serialize};
use sha2::{Digest,Sha256};
use std::{collections::{BTreeMap,BTreeSet},env,fs,io::{BufWriter,Write},path::{Path,PathBuf}};

type R<T>=Result<T,Box<dyn std::error::Error>>;
const DONOR:&str="6e88fc4ccd07044d6d3310b8e13b6cdcc1008bff";
fn ensure(ok:bool,msg:&'static str)->R<()>{if ok{Ok(())}else{Err(msg.into())}}
fn sha(raw:&[u8])->String{format!("{:x}",Sha256::digest(raw))}
fn checked(path:&Path,expected:&str)->R<Vec<u8>>{
    let b=fs::read(path)?;ensure(sha(&b)==expected,"source digest")?;Ok(b)
}
fn local(root:&Path,p:&str)->R<PathBuf>{
    let path=root.join(p).canonicalize()?;
    ensure(!Path::new(p).is_absolute()&&path.starts_with(root)&&path.is_file(),"local source path")?;
    Ok(path)
}
fn fresh(path:&Path)->R<BufWriter<fs::File>>{
    Ok(BufWriter::new(fs::OpenOptions::new().write(true).create_new(true).open(path)?))
}
fn finish(mut f:BufWriter<fs::File>)->R<()>{f.flush()?;f.get_ref().sync_all()?;Ok(())}
#[derive(Deserialize)]
struct Alignment{
    schema:String,training_identity:String,vocab:u32,rows:usize,rows_sha256:String,
    split_sha256:BTreeMap<String,String>,documents:Vec<Document>,semantic_authority:bool,
}
#[derive(Deserialize)]
struct Document{
    asset:String,split:String,canonical_sha256:String,canonical_path:String,codepoints:usize,
}
#[derive(Deserialize)]
struct Row{split:String,row:usize,group:u32,asset:String,token_start:usize,tokens:Vec<(u32,i64,i64)>}
#[derive(Deserialize)]
struct Bindings{schema:String,alignment_sha256:String,slr_pin:String,assets:Vec<Binding>}
#[derive(Deserialize)]
struct Binding{asset:String,source_revision_ref:String,original_parser_run_ref:String,slices:Vec<Input>}
#[derive(Deserialize)]
struct Input{path:String,sha256:String}
#[derive(Deserialize)]
struct Slice{
    schema:String,source_revision_ref:String,original_source_sha256:String,
    original_parser_run_ref:String,numeric_run_ref:String,source_document_ref:String,
    first_sentence:usize,next_sentence:usize,represented_sentence_count:usize,
    source_inventory_sha256:Option<String>,candidate_only:bool,governed_identity_paid:bool,
    level_three_paid:bool,direct_production_activation_paid:bool,
    sentences:Vec<DirectNumericSentenceCandidate>,
}
#[derive(Debug,Clone,Eq,PartialEq,Ord,PartialOrd,Serialize,Deserialize)]
struct Owner{asset:String,group:u32,window_start:usize,position:usize}
#[derive(Serialize,Deserialize)]
struct PanelRow{owner:Owner,candidate:[u32;3],columns:Vec<usize>}
#[derive(Debug,Clone,Eq,PartialEq,Ord,PartialOrd,Serialize)]
enum Coordinate{
    Candidate(u32,u32,u32),
    Predicate(String,String,i16,i16),
    Role(String,String,String),
    Residual(String,String,String),
    ParserRole(String,String),
    EntityLabel(String),
}
#[derive(Debug,Clone,Eq,PartialEq,Ord,PartialOrd,Serialize)]
enum FactorRef{
    NumericFactor{source_revision:String,parser_run:String,sentence:String,factor_digest:[u8;32],slice_sha256:String},
    ParserRole{source_revision:String,parser_run:String,sentence:String,token_ref:String,
        head_token_ref:String,ordinal:i32,span:(i64,i64),role:String,lemma:String,dependency_ref:String,slice_sha256:String},
    EntityOccurrence{source_revision:String,parser_run:String,sentence:String,entity_ref:String,
        entity_digest:[u8;32],span:(i64,i64),label:String,slice_sha256:String},
}
struct Sentence{lo:i64,hi:i64,features:BTreeSet<Coordinate>,refs:Vec<FactorRef>}
fn symbol(s:&DirectNumericSentenceCandidate,id:i64,kind:i16)->R<String>{
    let idx=usize::try_from(id.checked_sub(1).ok_or("symbol range")?)?;
    let (k,value)=s.symbol_inverse.get(idx).ok_or("symbol inverse")?;
    ensure(*k==kind&&!value.is_empty(),"symbol namespace")?;
    Ok(value.clone())
}
fn read_sentence(s:DirectNumericSentenceCandidate,source:&[char],b:&Binding,page:&str)->R<Sentence>{
    ensure(s.start_char>=0&&s.end_char>s.start_char&&s.end_char as usize<=source.len(),
           "sentence source span")?;
    ensure(!s.sentence_ref.is_empty()&&s.numeric_tokens.len()==s.token_inverse.len(),
           "sentence inverse extent")?;
    validate_native_numeric_sentence_closure(1,&s.closure)?;
    let mut tokens=BTreeSet::new();
    for (i,(t,v)) in s.numeric_tokens.iter().zip(&s.token_inverse).enumerate(){
        ensure(t.token_id==i as i64+1&&t.start_char==v.start_char&&t.end_char==v.end_char&&
               !v.creates_semantic_authority&&!v.token_ref.is_empty()&&
               v.original_compilation_key==s.original_compilation_key&&
               v.start_char>=s.start_char&&v.end_char<=s.end_char&&v.end_char>v.start_char&&
               tokens.insert(t.token_id),"token source inverse")?;
        let text:String=source[v.start_char as usize..v.end_char as usize].iter().collect();
        ensure(text==v.orth,"parser surface mismatch")?;
    }
    let mut features=BTreeSet::new();let mut refs=Vec::new();let mut factor_ids=BTreeSet::new();
    for f in &s.closure.factors{
        ensure(factor_ids.insert(f.factor_digest)&&f.support_token_ids.iter().all(|id|tokens.contains(id))&&
               f.slots.iter().all(|slot|tokens.contains(&slot.source_token_id)),"factor source inverse")?;
        let kind=symbol(&s,f.factor_type_symbol_id,10)?;let predicate=symbol(&s,f.predicate_symbol_id,11)?;
        features.insert(Coordinate::Predicate(kind.clone(),predicate.clone(),f.modal_state,f.temporal_state));
        for role in &f.slots{features.insert(Coordinate::Role(kind.clone(),predicate.clone(),symbol(&s,role.role_symbol_id,12)?));}
        for residual in &f.residual_symbol_ids{features.insert(Coordinate::Residual(kind.clone(),predicate.clone(),symbol(&s,*residual,13)?));}
        refs.push(FactorRef::NumericFactor{source_revision:b.source_revision_ref.clone(),parser_run:b.original_parser_run_ref.clone(),
            sentence:s.sentence_ref.clone(),factor_digest:f.factor_digest,slice_sha256:page.to_owned()});
    }
    // Broad-language roles use the existing SLR generic role producer
    // directly on the checked numeric inverse, not legal rule coverage.
    for role in s.source_role_candidates()?{
        let name=match role.role{
            CandidatePnfRole::Actor=>"actor",CandidatePnfRole::Patient=>"patient",
            CandidatePnfRole::Predicate=>"predicate",CandidatePnfRole::Qualifier=>"qualifier",
            CandidatePnfRole::Other=>continue,
        }.to_owned();
        ensure(role.candidate_only,"parser role authority")?;
        features.insert(Coordinate::ParserRole(name.clone(),role.dependency_ref.clone()));
        refs.push(FactorRef::ParserRole{source_revision:b.source_revision_ref.clone(),
            parser_run:b.original_parser_run_ref.clone(),sentence:s.sentence_ref.clone(),
            token_ref:role.token_ref,head_token_ref:role.head_token_ref,ordinal:role.source_token_ordinal,
            span:(role.start_char,role.end_char),role:name,lemma:role.lemma,
            dependency_ref:role.dependency_ref,slice_sha256:page.to_owned()});
    }
    let mut entity_refs=BTreeSet::new();
    for e in &s.entity_observations{
        ensure(e.source_candidate_only&&!e.creates_semantic_authority&&!e.entity_ref.is_empty()&&
               !e.label_ref.is_empty()&&e.original_compilation_key==s.original_compilation_key&&
               e.start_char>=s.start_char&&e.end_char<=s.end_char&&e.start_char<e.end_char&&
               entity_refs.insert(e.entity_ref.clone()),"entity occurrence inverse")?;
        let surface:String=source[e.start_char as usize..e.end_char as usize].iter().collect();
        ensure(surface==e.surface,"entity surface mismatch")?;
        features.insert(Coordinate::EntityLabel(e.label_ref.clone()));
        refs.push(FactorRef::EntityOccurrence{source_revision:b.source_revision_ref.clone(),
            parser_run:b.original_parser_run_ref.clone(),sentence:s.sentence_ref.clone(),
            entity_ref:e.entity_ref.clone(),entity_digest:e.entity_digest,span:(e.start_char,e.end_char),
            label:e.label_ref.clone(),slice_sha256:page.to_owned()});
    }
    Ok(Sentence{lo:s.start_char,hi:s.end_char,features,refs})
}
fn load_sentences(root:&Path,doc:&Document,source:&[char],b:&Binding)->R<Vec<Sentence>>{
    ensure(!b.source_revision_ref.is_empty()&&!b.original_parser_run_ref.is_empty()&&!b.slices.is_empty(),
           "unbound SLR original source")?;
    let mut next=0usize;let mut scope=None;let mut sentences=Vec::new();let mut refs=BTreeSet::new();
    for input in &b.slices{
        let raw=checked(&local(root,&input.path)?,&input.sha256)?;
        let page:Slice=serde_json::from_slice(&raw)?;
        ensure(page.schema=="slr-direct-numeric-candidate-slice-v1"&&page.candidate_only&&
               !page.governed_identity_paid&&!page.level_three_paid&&!page.direct_production_activation_paid&&
               page.source_revision_ref==b.source_revision_ref&&page.original_parser_run_ref==b.original_parser_run_ref&&
               page.original_source_sha256==doc.canonical_sha256&&page.first_sentence==next&&
               page.next_sentence==next.checked_add(page.sentences.len()).ok_or("slice cursor")?&&
               page.next_sentence<=page.represented_sentence_count,"SLR source slice scope")?;
        let inventory=page.source_inventory_sha256.ok_or("missing SLR inventory fence")?;
        let k=(inventory,page.numeric_run_ref,page.source_document_ref,page.represented_sentence_count);
        ensure(!k.0.is_empty()&&!k.1.is_empty()&&!k.2.is_empty()&&scope.as_ref().map_or(true,|p|p==&k),
               "SLR inventory changed")?;
        if scope.is_none(){scope=Some(k);}
        next=page.next_sentence;
        for s in page.sentences{
            ensure(refs.insert(s.sentence_ref.clone()),"duplicate SLR sentence")?;
            sentences.push(read_sentence(s,source,b,&input.sha256)?);
        }
    }
    ensure(scope.is_some_and(|k|next==k.3),"incomplete SLR sentence inventory")?;
    sentences.sort_by_key(|s|(s.lo,s.hi));
    ensure(sentences.windows(2).all(|w|w[0].hi<=w[1].lo),"overlapping SLR sentence regions")?;
    Ok(sentences)
}
fn fit(group:u32)->bool{group%5>=2}
fn safe_cutoff(tokens:&[(u32,i64,i64)],j:usize)->Option<i64>{
    if j<2||j>=tokens.len(){return None;}
    let (_,lo,hi)=tokens[j];let (_,plo,phi)=tokens[j-1];
    // Overlapping normalized pieces and zero-length target spans are not
    // evidence of a causal source cutoff. Refuse rather than guess.
    (lo<hi&&plo<phi&&phi<=lo).then_some(phi)
}
fn main()->R<()>{
    let args=env::args().skip(1).collect::<Vec<_>>();
    if args.first().map(String::as_str)==Some("spectral-rank"){return spectral_rank(&args[1..]);}
    ensure(args.len()==5,"usage: bridge ALIGNMENT_RECEIPT SHA256 BINDINGS SHA256 NEW_OUTPUT")?;
    let alignment_path=Path::new(&args[0]).canonicalize()?;
    let alignment_root=alignment_path.parent().ok_or("alignment root")?;
    let binding_path=Path::new(&args[2]).canonicalize()?;
    let binding_root=binding_path.parent().ok_or("binding root")?;
    let a:Alignment=serde_json::from_slice(&checked(&alignment_path,&args[1])?)?;
    let b:Bindings=serde_json::from_slice(&checked(&binding_path,&args[3])?)?;
    ensure(a.schema=="x369.original-pnf-alignment.v1"&&!a.semantic_authority&&
           a.training_identity.len()==64&&(2..=65536).contains(&a.vocab)&&
           b.schema=="x369.slr-source-bindings.v1"&&b.alignment_sha256==args[1]&&b.slr_pin==DONOR,
           "bridge identity")?;
    let rows_raw=checked(&alignment_root.join("rows.jsonl"),&a.rows_sha256)?;
    let rows:Vec<Row>=std::str::from_utf8(&rows_raw)?.lines().map(serde_json::from_str).collect::<Result<_,_>>()?;
    ensure(rows.len()==a.rows&&rows.len()<=2_000_000,"alignment row extent")?;
    let docs=a.documents.iter().map(|d|(d.asset.as_str(),d)).collect::<BTreeMap<_,_>>();
    let binds=b.assets.iter().map(|d|(d.asset.as_str(),d)).collect::<BTreeMap<_,_>>();
    ensure(docs.len()==a.documents.len()&&binds.len()==b.assets.len(),"duplicate asset binding")?;
    let mut scopes=BTreeMap::new();let mut row_keys=BTreeSet::new();let mut fit_assets=BTreeSet::new();
    for r in &rows{
        let d=docs.get(r.asset.as_str()).ok_or("missing alignment document")?;
        ensure(d.split==r.split&&row_keys.insert((r.split.as_str(),r.row))&&r.tokens.len()>=2&&
               r.tokens.len()<=4096&&r.tokens.iter().all(|(y,lo,hi)|*y<a.vocab&&*lo>=0&&*hi>=*lo&&*hi as usize<=d.codepoints)&&
               r.tokens.windows(2).all(|w|w[0].1<=w[1].1&&w[0].2<=w[1].2),"row source extent")?;
        let key=(r.split.as_str(),r.group);
        ensure(scopes.get(&key).map_or(true,|v|*v==r.asset.as_str()),"group source identity")?;
        scopes.insert(key,r.asset.as_str());
        if r.split=="train"&&fit(r.group){fit_assets.insert(r.asset.as_str());}
    }
    ensure(binds.keys().copied().collect::<BTreeSet<_>>()==fit_assets,"bindings must cover fit assets only")?;
    let mut compiled=BTreeMap::new();
    for asset in &fit_assets{
        let doc=docs[asset];let source=checked(&local(alignment_root,&doc.canonical_path)?,&doc.canonical_sha256)?;
        let chars=std::str::from_utf8(&source)?.chars().collect::<Vec<_>>();
        ensure(chars.len()==doc.codepoints,"canonical codepoint extent")?;
        compiled.insert(*asset,load_sentences(binding_root,doc,&chars,binds[asset])?);
    }
    let mut incidence_rows=Vec::new();let mut provenance=BTreeMap::new();
    let mut total=0usize;let mut cells=0usize;let mut covered=0usize;
    let mut original_positions=BTreeSet::new();
    for row in rows.iter().filter(|r|r.split=="train"&&fit(r.group)){
        let list=&compiled[row.asset.as_str()];
        let start=row.tokens[0].1;
        let mut cursor=list.partition_point(|s|s.lo<start);
        let mut last_features=BTreeSet::new();let mut last_refs=Vec::new();
        for j in 1..row.tokens.len(){
            total=total.checked_add(1).ok_or("fit mass")?;
            ensure(total<=2_000_000,"fit mass bound")?;
            let Some(cutoff)=safe_cutoff(&row.tokens,j)else{continue;};
            // Complete original parser sentence must lie entirely within the
            // reset window's consumed prefix. Nothing from the target/future.
            while cursor<list.len()&&list[cursor].hi<=cutoff{
                last_features.extend(list[cursor].features.iter().cloned());
                last_refs.extend(list[cursor].refs.iter().cloned());cursor+=1;
            }
            if last_refs.is_empty(){continue;}
            let mut features=last_features.clone();
            let (x,y,z)=(row.tokens[j-2].0,row.tokens[j-1].0,row.tokens[j].0);
            features.insert(Coordinate::Candidate(x,y,z));
            cells=cells.checked_add(features.len()+last_refs.len()).ok_or("incidence cell count")?;
            ensure(cells<=8_000_000,"incidence budget")?;
            let owner=Owner{asset:row.asset.clone(),group:row.group,window_start:row.token_start,position:row.token_start.checked_add(j).ok_or("source token position")?};
            ensure(original_positions.insert((owner.asset.clone(),owner.position))&&
                   provenance.insert(owner.clone(),last_refs.clone()).is_none(),"duplicate original occurrence")?;
            incidence_rows.push((owner,features));covered+=1;
        }
    }
    let incidence=SharedIncidence::from_rows(incidence_rows).ok_or("duplicate incidence owner")?;
    // The native SLR moment owner retains exact marginals and intersections.
    // Unresolved rows are not imputed as known negative evidence; this panel
    // is conditional on represented candidates, not a calibrated MP null.
    let moments=IncrementalBinaryMoments::new(incidence,128);
    let panel=moments.panel().checkpoint();
    let candidates=moments.incidence().coordinates().iter().filter_map(|(c,owners)|
        if let Coordinate::Candidate(x,y,z)=c{Some(((*x,*y,*z),owners))}else{None}).collect::<Vec<_>>();
    let out=Path::new(&args[4]);fs::create_dir(out)?;
    let mut rank=fresh(&out.join("rank.x369"))?;
    writeln!(rank,"X369PNFRANK1 {} {} {}",a.training_identity,a.vocab,candidates.len())?;
    let mut postings=fresh(&out.join("postings.jsonl"))?;
    let mut panel_rows=fresh(&out.join("panel_rows.jsonl"))?;
    let panel_columns=panel.columns.iter().enumerate().map(|(i,(c,_))|(c.clone(),i)).collect::<BTreeMap<_,_>>();
    let mut dependencies=Vec::new();
    for ((x,y,z),owners) in &candidates{
        writeln!(rank,"{x} {y} {z} {}",owners.len())?;
        let demand=format!("{x}:{y}:{z}");
        for owner in *owners{
            let factors=&provenance[owner];
            let support=moments.incidence().row(owner).ok_or("panel owner missing")?;
            let mut columns=support.iter().filter_map(|c|panel_columns.get(c).copied()).collect::<Vec<_>>();columns.sort_unstable();
            serde_json::to_writer(&mut panel_rows,&PanelRow{owner:owner.clone(),candidate:[*x,*y,*z],columns})?;writeln!(panel_rows)?;
            serde_json::to_writer(&mut postings,&serde_json::json!({"candidate":[x,y,z],"owner":owner,"source_evidence":factors}))?;
            writeln!(postings)?;
            for f in factors{
                let source=SourceCoordinate{kind:SourceCoordinateKind::Evidence,
                    stable_ref:serde_json::to_string(f)?};
                let consumer=ConsumerFibreKey{demand_ref:demand.clone(),consumer_ref:"lila-pnf-rank".into(),
                    query_ref:a.training_identity.clone(),policy_ref:"candidate-order-v1".into()};
                dependencies.push(ReverseDependency{source,consumer,minimum_horizon:3});
            }
        }
    }
    finish(rank)?;finish(postings)?;finish(panel_rows)?;
    // Compile the original SLR reverse index, and preserve the exact
    // dependency declarations for later transaction-level delta reopening.
    let index=SparseDependencyIndex::new(&dependencies,&[]);
    ensure(index.affected_closure(&[],1)?.wakes.is_empty(),"empty dependency closure")?;
    let mut deps=fresh(&out.join("dependencies.jsonl"))?;
    let mut unique=BTreeSet::new();
    for d in dependencies{
        let record=(d.source.stable_ref,d.consumer.demand_ref);
        if unique.insert(record.clone()){
            serde_json::to_writer(&mut deps,&record)?;writeln!(deps)?;
        }
    }
    finish(deps)?;
    let mut p=fresh(&out.join("moments.json"))?;
    serde_json::to_writer(&mut p,&serde_json::json!({"n":panel.n,"eligible":panel.eligible,
        "columns":panel.columns,"pairs":panel.pairs,"conditional_on_represented":true,
        "mp_signal_admitted":false}))?;finish(p)?;
    let receipt=serde_json::json!({"schema":"x369.slr-pnf-rank.v1","slr_pin":DONOR,
        "alignment_sha256":args[1],"bindings_sha256":args[3],"training_identity":a.training_identity,
        "train_sha256":a.split_sha256.get("train").ok_or("train identity")?,
        "vocab":a.vocab,"fit_transitions":total,"represented_transitions":covered,
        "unresolved_transitions":total-covered,"candidate_cells":candidates.len(),"dependency_cells":unique.len(),
        "rank_sha256":sha(&fs::read(out.join("rank.x369"))?),
        "postings_sha256":sha(&fs::read(out.join("postings.jsonl"))?),
        "dependencies_sha256":sha(&fs::read(out.join("dependencies.jsonl"))?),
        "moments_sha256":sha(&fs::read(out.join("moments.json"))?),
        "panel_rows_sha256":sha(&fs::read(out.join("panel_rows.jsonl"))?),
        "rank_file":"rank.x369","rank_mode":"full-candidate","rank_represented_transitions":covered,
        "semantic_authority":false,"gpu_executed":false});
    let mut f=fresh(&out.join("receipt.json"))?;serde_json::to_writer_pretty(&mut f,&receipt)?;finish(f)?;
    Ok(())
}
// MP proposes selected represented coordinates; the existing native
// incidence panel, NOT an inferred semantic graph, determines the exact
// candidate counts. Full provenance stays in the original posting owner.
fn spectral_rank(args:&[String])->R<()>{
    ensure(args.len()==4,"usage: spectral-rank BASE_RECEIPT SHA256 PROPOSAL SHA256")?;
    let base_path=Path::new(&args[0]).canonicalize()?;
    let root=base_path.parent().ok_or("rank root")?;
    let proposal_path=Path::new(&args[2]).canonicalize()?;
    ensure(base_path==root.join("receipt.json")&&proposal_path==root.join("spectral.proposal.json"),
           "spectral receipt scope")?;
    let mut receipt:serde_json::Value=serde_json::from_slice(&checked(&base_path,&args[1])?)?;
    let proposal:serde_json::Value=serde_json::from_slice(&checked(&proposal_path,&args[3])?)?;
    let string=|v:&serde_json::Value,k:&str|v.get(k).and_then(|x|x.as_str()).map(str::to_owned).ok_or("receipt string");
    ensure(receipt["schema"]=="x369.slr-pnf-rank.v1"&&receipt["slr_pin"]==DONOR&&
           receipt["rank_mode"]=="full-candidate"&&receipt["semantic_authority"]==false&&
           proposal["schema"]=="x369.pnf-mp-proposal.v1"&&proposal["source_rank_receipt_sha256"]==args[1]&&
           proposal["panel_rows_sha256"]==receipt["panel_rows_sha256"]&&proposal["candidate_only"]==true,
           "spectral proposal scope")?;
    let rows_raw=checked(&root.join("panel_rows.jsonl"),&string(&receipt,"panel_rows_sha256")?)?;
    let moments:serde_json::Value=serde_json::from_slice(&checked(&root.join("moments.json"),&string(&receipt,"moments_sha256")?)?)?;
    checked(&root.join("rank.x369"),&string(&receipt,"rank_sha256")?)?;
    let columns=moments["columns"].as_array().ok_or("moment columns")?;
    let selection=proposal["selected_columns"].as_array().ok_or("spectral columns")?;
    let mut selected=BTreeSet::new();
    for i in selection{
        let i=usize::try_from(i.as_u64().ok_or("spectral index")?)?;
        ensure(i<columns.len()&&columns[i].as_array().is_some_and(|c|c.len()==2&&c[0].get("Candidate").is_none())&&selected.insert(i),
               "spectral nonsemantic or duplicate column")?;
    }
    ensure(proposal["null_calibrated"]==true||selected.is_empty(),"uncalibrated spectral nomination")?;
    let vocab=u32::try_from(receipt["vocab"].as_u64().ok_or("rank vocabulary")?)?;
    let mut counts=BTreeMap::<[u32;3],usize>::new();let mut seen=BTreeSet::new();
    let mut admitted=0usize;
    let mut selection_file=fresh(&root.join("spectral.selection.jsonl"))?;
    for line in std::str::from_utf8(&rows_raw)?.lines(){
        let row:PanelRow=serde_json::from_str(line)?;
        ensure(fit(row.owner.group)&&row.owner.position>row.owner.window_start&&
            row.candidate.iter().all(|&t|t<vocab)&&row.columns.iter().all(|&i|i<columns.len())&&
            row.columns.windows(2).all(|w|w[0]<w[1])&&seen.insert(row.owner.clone()),"spectral original row")?;
        if row.columns.iter().any(|i|selected.contains(i)){
            *counts.entry(row.candidate).or_default()+=1;admitted+=1;
            serde_json::to_writer(&mut selection_file,&row)?;writeln!(selection_file)?;
        }
    }
    ensure(Some(seen.len() as u64)==moments["n"].as_u64()&&Some(seen.len() as u64)==receipt["represented_transitions"].as_u64(),
           "spectral full panel coverage")?;
    finish(selection_file)?;
    let mut rank=fresh(&root.join("spectral.rank.x369"))?;
    writeln!(rank,"X369PNFRANK1 {} {} {}",string(&receipt,"training_identity")?,vocab,counts.len())?;
    for ([x,y,z],n) in &counts{writeln!(rank,"{x} {y} {z} {n}")?;}
    finish(rank)?;
    receipt["rank_source_receipt_sha256"]=serde_json::json!(args[1]);
    receipt["rank_file"]=serde_json::json!("spectral.rank.x369");
    receipt["rank_mode"]=serde_json::json!("mp-proposal");
    receipt["rank_represented_transitions"]=serde_json::json!(admitted);
    receipt["candidate_cells"]=serde_json::json!(counts.len());
    receipt["rank_sha256"]=serde_json::json!(sha(&fs::read(root.join("spectral.rank.x369"))?));
    receipt["spectral_proposal_sha256"]=serde_json::json!(args[3]);
    receipt["spectral_selection_sha256"]=serde_json::json!(sha(&fs::read(root.join("spectral.selection.jsonl"))?));
    let mut f=fresh(&root.join("spectral.receipt.json"))?;serde_json::to_writer_pretty(&mut f,&receipt)?;finish(f)?;
    Ok(())
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test] fn causal_cutoff_rejects_overlap_and_zero_width(){
        assert_eq!(safe_cutoff(&[(1,0,1),(2,1,3),(3,3,4)],2),Some(3));
        assert_eq!(safe_cutoff(&[(1,0,1),(2,1,3),(3,2,4)],2),None);
        assert_eq!(safe_cutoff(&[(1,0,1),(2,1,3),(3,3,3)],2),None);
        assert_eq!(safe_cutoff(&[(1,0,1),(2,1,3)],1),None);
    }
    #[test] fn original_incidence_delta_keeps_moments(){
        use sensiblaw_core::shared_incidence::CheckedRowDelta;
        let a=BTreeSet::from([Coordinate::Candidate(1,2,3)]);
        let b=BTreeSet::from([Coordinate::Candidate(1,2,4)]);
        let i=SharedIncidence::from_rows([(1,a.clone()),(2,b.clone()),(3,a.clone())]).unwrap();
        let mut m=IncrementalBinaryMoments::new(i,8);
        let delta=CheckedRowDelta::from([(1,(Some(a.clone()),Some(b.clone())))]);
        assert!(m.apply_checked_row_delta(&delta).is_some());
        let fresh=IncrementalBinaryMoments::new(SharedIncidence::from_rows([(1,b.clone()),(2,b),(3,a)]).unwrap(),8);
        assert_eq!(m.panel().checkpoint(),fresh.panel().checkpoint());
        assert!(m.apply_checked_row_delta(&delta).is_none());
    }
}
