# LILA separate architecture max-cut — 2026-12-15

## Objective and baseline

Unify the architecture taxonomy by **observable causal consumers**, not by
equating named neural architectures with finite categorical operators.
No driver work. Keep original compact GPU candidate and +94 context
checkpoint immutable. Operator-reported baseline: weld 7191/16128;
context 7285/16128 (251 gain,157 loss,1298 changes); pooling 1175/1298.
Generation context 34/64 repeated 8-gram prompts vs weld 12/64;
unique tokens 4171 vs 4602. Rollout branch a3c88cc9 not yet measured.
Intervention frequency is not proof of pooling necessity or per-method gain.

## Audited owners (immutable source pins)

Core source pin [a3c88cc9](https://github.com/chboishabba/dashiCORE/tree/a3c88cc9a9edf34b4d7c90c8cdc9aa3610061b88);
Leech source pin [17142bce](https://github.com/chboishabba/LeechTransformer/tree/17142bce086d39d6224c2d3ef12221000f9cc693);
Agda master [9f1bbba7](https://github.com/chboishabba/dashi_agda/tree/9f1bbba7f0c11f1bff65991bdb8cb3855984398b).
Trees were nontruncated. Owner content selectively inspected; no exhaustive
audit of all other branches. Existing owner names alone are not acceptance.

| Category / node | Existing owner(s) | Actual residual obligation |
|---|---|---|
| Token embedding, positions, unembedding, normalization, MLP, QKV attention | Leech models/model.py (LeechGPT/LeechBlock/LeechAttention); Core x369_task.rs TokenCodebook/TaskModel, x369.rs Field | Original fitted continuous operator equivalence not established; reuse codebook/selected geometry and exact integer normalization in categorical graph |
| LAST/EOS, MEAN, sequence pooling | Leech x369_fibre_attention.py FibreState/MomentState/causal_moment_scan; core context residual | native LAST-query and MEAN moment candidates attached; typed sequence-level endpoint supervision open |
| Context compression, landmarks, KV, cross-attention | FibreState, MomentState, causal_moment_scan, x369_context_residual.rs; Agda MultiResolutionAttentionFutureSufficiencyExact, X369ConsumerSufficientCompressionNoGoExact | Query-indexed sparse evidence pooling added; actual fixed-size sufficient compression/landmark equivalence open |
| Recurrent/LSTM/GRU/SSM/S4/Mamba/RWKV/linear attention | Leech x369_fixed_recurrent_executor.py, x369_connectome_recurrent.py, x369_fibre_attention.py; Core EventState, retained session; Agda X369IndexedRecurrentResidualWeldExact | New bounded causal phase and exact categorical mixed-moment state/readouts; literal learned gates/state-space and fitted floating moment transport into resident learner open |
| NTM/DNC, memory network, kNN-LM | Core EventCredit, ContextCredit, EventState bank, x369_constituent.rs addresses; Agda MemoryFibre, MemoryCommandSeparationExact | Addressed target memory/slot reads added; learned writes, nearest-neighbor metric and external memory budget open |
| Slot/object binding, capsules | EventState banks; Leech x369_binary_hyperfabric.py, x369_fibre_tree.py; Agda DepthWheelMemoryHyperfabric | Fixed slot and cross-slot hyperedges added; learned object binding and capsule routing-by-agreement open |
| Graph/GNN, hypergraph, sets | Leech x369_connectome_recurrent.py and x369_binary_hyperfabric.py; Core x369_junction_learning.rs and x369_constituent.rs Fabric/Attachment/consumer_mask | Original-target bipartite message passing and higher-arity cells added; actual arbitrary graph/learned incidence and constituent lowering open |
| MoE, MoD, ACT, early exit | Leech history_orbit_moe.py, x369_fixed_recurrent_executor.py; Core TaskModel route_decision, AdaptiveBank, BlockSection | Signed conditional routing and bounded output-stability exit added; dependency-pruned selected-route execution added; learned per-token depth/halting cost open |
| Neural ODE, DEQ, fixed-point, diffusion/denoising | Core x369_block_section.rs ranked completion/refine; Agda LatentAttractorDenoising, ContinuousOscillatorMemoryRefinementExact; Leech connectome recurrence | Bounded anchored message refinement added; fixed-point certificate, continuous solver, learned denoising/noise schedule and nonautoregressive transport open |
| Multimodal pooling/cross-attention | Core audio_context.rs resolve/rank_sequence; Leech x369_embodied_lila.py (path donor, not audited here); Agda MultimodalPhaseFutureEquivalenceExact | Actual aligned paired source, modality-labelled distribution ports and measured cross-modal transfer open |
| Latent/state, emission, intervention/control | Core EventModel, ContextResidual, RolloutPolicy; Agda AttentionValueActuationSeparationExact, X369InputIndexedFutureConsumerExact, X369JointIndexedConsumerClosureExact | Native shared architecture receiver + free-running assay added; joint rollout/architecture composition, resident causal transport open |

## BIDI weld and new executable slice

Forward: original chronological stream -> bounded ternary phase register,
existing event bank, six typed addresses -> original weighted target counts.
Backward: original suffix residual -> signed group-confirmed route -> required
addressed target evidence -> candidate readout. Existing non-suffix and
context interventions are preserved. Shared witness is an original vocabulary
target, not an abstract neuron label.

Ten candidate readouts: recurrent; slot; hyperedge; addressed attention;
context plus selected geometry; bipartite message passing; bounded refinement;
normalized context/geometry/graph mixture; LAST-query and MEAN recurrent mixed-moment pooling. All count tables are built on
role 2; roles 0 and 1 propose and confirm; all original training groups
refit only after freezing routes. Earlier context routes used these roles;
this is not an independent test of complete-model selection. At inference
only intervene on the suffix-equal residual of the measured context weld.
Integer normalizations round down and singleton cells are refused; this is
not exact real softmax nor an information-preserving compression theorem.

Phase recurrence p_j <- (2 p_j + x mod 9 + 1) mod 9 on clock j mod 3.
It is a finite recurrent sketch, not the original floating recurrent state.
Distinct long histories can collide. Do not infer semantic sufficiency.
Iteration uses an anchored graph and reweights source nodes that support
the previous selected target; stop on two consecutive unchanged targets
or three rounds. Output stability is not full-state convergence.

## Controlling max-cut and acceptance

A — shared original target distribution and causal state graph: source
implemented in x369_context_architecture.rs, native execution unmeasured.
B — signed train-only selection, checkpoint, generation and reference
report: source implemented. Assay uses old context checkpoint, reports
incremental gain/loss, recurrence and unique-token controls, refit route
counts and iteration activity. No development-based route selection.
C — independent per-node contribution: paired gain/loss by selected node now
reported; controlled ablations and new-source transfer remain open.
D — exact fitted continuous F/T, donor-specific consumer squares and
compression residuals: open. Reuse the existing Agda future theorem and
counterexamples instead of claiming named-architecture equivalence.
E — adaptive write/halting, actual multimodal, graph topology, learned
iterative/noise schedule: open as specified in table; no fabricated data.
F — native/resident integration, additive graph credit/disjoint-source merge now source-implemented;
full-source streaming limits, physical new-source learning and throughput: open. Reuse compact packet/shard and
credit machinery after native quality is measured. Do not requalify drivers.
G — testing: source-level Rust tests, 90s per stage, fresh output;
separate controls frozen. Native compiler unavailable in author environment.
No claim of all max-cut gates closed.

## Run

    python scripts/x369_architecture_assay.py \
      --handoff /var/tmp/x369-resident-d22eaa71/handoff.json \
      --context-receipt /var/tmp/x369-context-residual-fresh/receipt.json \
      --output /var/tmp/x369-architecture-fresh

This builds only Rust, runs named architecture tests, acquires and seals the
new sidecar, reports and reopens against the same development controls.
The rollout experiment remains independently runnable and is not assumed
accepted. Original generation, context generation and architecture generation
must be compared before a promotion. No new-source claim for same corpus.

## Attribution / literature calibration

Original Leech-LILA: Anatolii Kornienko, DOI 10.5281/zenodo.18784424.
DASHI-specific distribution receiver and BIDI weld are extensions.
Katharopoulos et al., Transformers are RNNs, arXiv:2006.16236; Gu and Dao,
Mamba, arXiv:2312.00752: external architecture comparators, not equivalences.
Agda MultiResolutionAttentionFutureSufficiencyExact retains its existing
DeepSeek-V4 source boundary; LatentAttractorDenoising retains its
CognitiveResearchSources attribution. No new DOI claimed for those modules.

Formal companion: [X369DistributionArchitectureFederationExact.agda](https://github.com/chboishabba/dashi_agda/blob/9a56852626192c48c776b10fb5265c73a04c39c5/DASHI/Cognition/PNF/X369DistributionArchitectureFederationExact.agda), reuses inputIndexedTraceDescent. A gate, both readouts, and next state must descend together. A finite pooled-code collision refutes future sufficiency when addressed memory distinguishes it. Agda kernel execution open.

Counted graph credit now retains additive fit-role target tables and original held tuples (group, 16-token suffix, 3 event banks, 3 phase registers, clock, target). Extend merges disjoint groups without replaying old fit rows, then reacquires routes against the new admitted context/weld shadows. This is specific to the present address families, not a proof of sufficient compression for arbitrary new features. Rust tests assert canonical one-shot/merged credit parity and repeated-group refusal. Native extension command history-weld-architecture-extend takes old credit, delta, old identity, new identity, new admitted base, new context model, new context credit, output, budget; caller owns original source lineage.

### Linear-attention donor attachment
Leech [causal_moment_scan](https://github.com/chboishabba/LeechTransformer/blob/17142bce086d39d6224c2d3ef12221000f9cc693/models/x369_fibre_attention.py) accumulates key mass and mixed K⊗V moments, then reads a normalized query contraction. Its finite specialization here takes K=e(previous token mod 3), V=e(current observed token mod 3). M is the 3×3 sum of outer products. LAST uses current token residue as query; MEAN uses the uniform query (column sums, common scale cancels). This updates only after consuming an input; no next-token target leaks. Readouts lift residue evidence onto retained lexical target support using integer factors total+1+3 M[v]. The additive prior and signed route confirmation are DASHI candidate design, not the original floating attention formula. Held credit retains all nine moments; X369ARCH2 / X369ARCHCREDIT2 are explicit new formats. This is bounded-state categorical attention, not equivalence to original QKV, trained Mamba, or sequence classification.

## Independent finite-reference testing performed in author environment

- 16,384 selected-route vs full-graph comparisons (2,048 synthetic count banks × eight original graph methods), 1,024 recurrent split/resume comparisons, explicit finite phase-sketch collision: PASS.
- 24,636 prefix mixed-moment direct-scan comparisons across 512 original-token sequences, 128 disjoint-group weighted merge controls: PASS.
- These are independent Python mathematical reference checks, not Rust execution, not the original source corpus and not an empirical quality result. The new Rust tests exercise actual 10-route selected/full proposals, moment direct-prefix equality, persistence, and credit merge/refusal. Native compiler and Agda kernel absent here; workstation assay required. No CI.


## PNF hyperfabric / joint trajectory tranche — 2026-12-15

Operator-reported frozen controls (not re-executed in author environment):
context exact 7285/16128, architecture 7332/16128; context rollout
0 repeated 8-grams, 4974 summed unique tokens, 8187 supported pairs.
Keep both prior checkpoint families immutable.

The canonical semantic owners remain DASHI.Reasoning.TypedHyperfabricCore,
DASHI.Cognition.PNF.PNFEvidenceHyperformalism, EvidenceHorizon369,
NumericHyperfabric, MemoryFibre, LearningAlgebra,
DASHI.Unified.PNFHyperfabric and PredicateNormalWorldModelCore.
Source of actual PNF predicates remains SensibLaw's shared reducer, not
a new language-model-specific parser:
https://github.com/chboishabba/SensibLaw/blob/f9c4670ef04b40e8153caa7dd00fa1eba7013ef4/docs/pnf_itir_primer.md
and the existing numeric compiler contract. Preserve source identity,
roles, temporal revision and authority boundaries. Sheaf-hypergraph
restriction pattern attribution remains Duta, Cassarà, Silvestri and Liò,
arXiv:2309.17116. Original Leech-LILA: Anatolii Kornienko,
DOI 10.5281/zenodo.18784424.

Implemented source-level:
- One Recurrent transition and architecture readout in speculative and
  committed rollout. Original context controls remain explicit.
- Typed six-address structural evidence projection uses existing tables.
  Unobserved incidence remains unresolved; overlapping support counts are
  not independent witnesses. This does not create predicate roles or H9.
- Fit-only architecture/context readout using existing frozen route
  identities; choose among seven policy modes (greedy, horizons 1/4/8,
  structural-evidence orderings at 1/4/8). Only discovery winner can be
  confirmed; no development selection. Prior routes used the same held
  roles, so confirmation is conditional, not a fresh test split.
- Persist group-indexed outcome receipts and policy before development;
  bind original chronological source, architecture credit replay, context
  and policy hashes. No claim of additive new-source trajectory-credit
  extension or per-edge semantic learning.
- Demand-first provenance reopening: selected initial development
  readout/address queries checked against one pass of original admitted
  chronological training evidence, with exact count and first original
  group / scan ordinal. No duplicate persistent graph.
- Factorial controls, separate structural ordering and separately acquired
  joint policy. Preserve exact teacher-forced classifier and compare
  supported pairs, repetition, diversity, prefix hits and charged work.
  Quality pass separate from execution and never silently inferred.
- Formal companion on dashi_agda research branch:
  X369DistributionArchitectureFederationExact now includes autoregressive
  candidate replay and canonical PNF compatible-section attachment boundary.

Independent author-environment reference check: 6144 full-state branch
vs direct-prefix comparisons (2048 random prefixes, three horizons);
four group-admission cases including negative controls passed. These are
Python finite references, not Rust/Agda kernel executions. Native
regression tests written; compiler unavailable in author environment.
No CI, driver qualification, GPU execution or new-source claim.

Open: actual aligned original PNF predicate and role import from SLR
(source spans and token alignment not present in X369HISTORY1);
semantic relation learning and section transport; incremental disjoint
trajectory credit; learned memory writes/object binding, arbitrary graph
topology and continuous/fitted operator equivalence; semantic and
multimodal qualification; resident GPU lowering. Do not promote
structural incidence into semantic truth. Keep existing resident branch.

Consolidated native assay source: scripts/x369_pnf_joint_assay.py.
It accepts handoff, context-receipt, architecture-receipt, rollout-receipt,
and output; all frozen files must be available. Native and Agda execution
remain outstanding. This is one joint host qualification, not completion
of the semantic/resident architecture.

## SLR donor re-audit and corrected max-cut — 2026-12-15

Immutable donor pin: [SLR 807d4f62](https://github.com/chboishabba/slr/tree/807d4f62bde9eeff36108a1491dd886a2e746db9).
These are source-inspected APIs, not freshly compiled dependencies or LILA
acceptance receipts. Retain original SLR ownership and attribution; no
duplicate incidence, semantic parser, spectral certificate or reverse index.

| Weld | Reusable owner at donor pin | Remaining acceptance |
|---|---|---|
| A Source acquisition | [DirectNumericSentenceCandidate and compile_direct_numeric_candidates](https://github.com/chboishabba/slr/blob/807d4f62/crates/sl-pg-source-store/src/numeric_pnf_pipeline.rs), CandidateFibre in numeric_pnf_native.rs, EvidentialBridgeReceipt in sl-evidential-reopen | Recover actual canonical corpus bytes, original source revision, parser/token inverse, token-to-span many-to-many alignment, occurrence, role and residual IDs; preserve chronology and original split/asset identities. Local codec IDs are not global identities; direct producer must not be confused with reviewed semantic correspondence. The inspected lexicon includes specific legal normative operators; actual broad-language LILA coverage must be measured. X369HISTORY1 alone cannot recover any of these. |
| B Incidence and spectral acquisition | [SharedIncidence, IncrementalBinaryMoments, transport_binary_panel](https://github.com/chboishabba/slr/blob/807d4f62/crates/sl-core/src/shared_incidence.rs); existing PNF MP admission; [persistent Certificate](https://github.com/chboishabba/slr/blob/807d4f62/crates/sl-consumer-residual/src/spectral/persistent.rs) | Attach producer-native IDs and authenticated row deltas; use temporal/group-aware null and held consumer admission. Binary panels are not arbitrary weighted moments; rank changes need exact new posting intersections. Existing spectral certificate supports four interleaved paired sectors across width divisible by eight, linear covector consumers, trusted owner-issued unchanged-sector masks. Arbitrary chart, nonlinear recurrence, and GPU execution are not established by it. |
| C Incremental causal credit and memory | Existing ArchitectureCredit extend; [SparseDependencyIndex::affected_closure](https://github.com/chboishabba/slr/blob/807d4f62/crates/sl-evidential-reopen/src/lib.rs), SharedIncidence checked row deltas, actual CandidateFibre and canonical memory donors | Bind each policy trial to original prompt identity, model/route generation, read dependencies and sample selection. Use the indexed closure, not the unindexed sparse_wake scan; closure nominates work, not proof of changed output. Changed policies require complete dependent invalidation unless future-consumer equivalence is proved. Learn and confirm writes/retrieval/object binding rather than equating fixed slots with learned identities. |
| D Fitted and multimodal equivalence | Existing architecture donor table and Agda input-indexed future consumer owner | Authenticate actual fitted state, aligned paired modality observations, emission, transition and gate equivalence; do not infer continuous equivalence from a finite phase recurrence or output-only match. |
| E Resident lowering and admission | Existing qualified native resident candidate and frozen assay controls | Lower actual newly attached consumers, preserve prior performance and quality receipts, qualify physical backend once the full candidate is ready. |

Exact binary moment update for a checked old/new incidence row transaction:
for each retained pair a,b, subtract the old row's joint indicator and add
the new row's joint indicator; sum over changed rows. Recover newly selected
column pairs by exact posting intersection. For binary observations the
centered covariance is (M_ab - m_a*m_b/n)/(n-1), n>1. MP nominates modes;
consumer residuals, provenance and held tests govern admissible restriction.
Neither a small eigenvalue nor an MP bulk membership grants omission.

Incremental trajectory credit is more constrained than additive architecture
credit. The current balanced() selector round-robins sorted groups under a
prompt cap. At cap 3, old group 4 has prompts a,b; group 8 has c: selected
(4,a),(8,c),(4,b). Appending disjoint group 12 with d selects
(4,a),(8,c),(12,d), evicting an old prompt. Thus group-disjointness alone
does not justify adding old and new group metric receipts, even at an
unchanged policy. Reconcile original prompt membership before applying
signed metric deltas. Changed consumer dependencies also invalidate old
trajectory receipts; use authenticated dependency closure or conservative
replay. Existing group aggregates cannot identify every evicted prompt or
prove future equivalence. No new runtime trajectory implementation claimed.

Formal attachment correction [Agda e8982e96](https://github.com/chboishabba/dashi_agda/commit/e8982e96cb6d26d80f4fd09d6eae11917c57f3a5):
the prior global section and selected candidate were independent fields.
Require the selected candidate's producer-owned stalk realization and
canonical independent possibility/accessibility/support witness; derive
incident-edge compatibility from the section. No automatic authority
promotion and no producer completeness claim; kernel execution open.

Frozen quality correction [Core df6ec68b](https://github.com/chboishabba/dashiCORE/commit/df6ec68babff84518e0334efa73d0bdc02272b6b):
quality now preserves the greater of baseline/rollout diversity, the smaller
repeated-prompt count, the rollout repeated-gram/pair/prefix controls,
matching evaluation scope, and nonempty equal sample coverage. Execution
status remains separate. This is a deliberate stronger quality gate on
the research assay; it does not change old candidate checkpoints.

Independent local reference controls: 110592 exact binary moment
replacement comparisons; 72 candidate/section/axis combinations
(3 fully admitted, 0 mismatched admissions); explicit capped sample
eviction counterexample; 15 synthetic quality and coverage controls.
These are finite Python references, not native Rust/Agda execution or
actual source-corpus measurements. No CI or workstation run requested.


## Native source attachment and bounded consumer weld

SLR source attachment branch: [6e88fc4c](https://github.com/chboishabba/slr/tree/6e88fc4ccd07044d6d3310b8e13b6cdcc1008bff), based on the original 807d4f62 donor. Its small extension exports existing generic source-role candidates on the original native inverse; it neither substitutes a parser nor promotes semantic authority.

Implemented at source level on the research branch:

- `scripts/x369_pnf_original_alignment.py`: verify immutable original Leech source-coordinate/tokenizer owners, source assets, split/group and exact prepared rows. Recover canonical source text and Unicode token spans without decoding tokens into guessed source.
- `scripts/x369_pnf_slr_attach.py`: bounded native direct-inspect pages against an explicit, digest-bound map of the actual original SLR source revisions and parser runs. Build/test native bridge offline; retain page artifacts; invoke full and MP-restricted rank construction. Original parser jobs must already exist and be complete; this is not a parser registration/drain implementation.
- `native_pnf_bridge`: consume native SLR roles, factors, residuals and entity occurrences; admit only whole parser sentences consumed within the original reset window before target. Retain original occurrence addresses, exact SLR shared incidence/moments and reverse dependency declarations. Refuse overlapping represented source positions. No automatic cross-generation indexed replay.
- `scripts/x369_pnf_mp_propose.py`: use the original DASHI MP numerical owner at e8982e96, exact retained moments and a bounded group-balanced sample of contiguous represented runs. 63 within-run circular-shift replicates nominate columns. This is a diagnostic conditional reference, not an IID or exchangeability theorem or a finite significance claim. Empty/uncalibrated nomination cannot promote a nonempty rank. Native rank restriction consumes retained incidence rows, not rescanned parser text.
- `history-weld-pnf-semantic-acquire/report`: candidate-only lexical rank prior conditioned on represented SLR source; independently compare full and MP-restricted rank arms to the same structural horizon and held training groups, then report development without tuning. Retain read addresses including misses; reconcile prompt membership and reuse an unchanged adaptive read path within the exact same fixed base/fit/architecture view. Rank probes and cache validation charged against work budget. No cross-model generation cache claim. Separate execution and quality flags; no new GPU claim.
- Agda [ba87c5a](https://github.com/chboishabba/dashi_agda/commit/ba87c5a15fa7bd2ab6417171fefab86ccb2911e2): bounded adaptive read sufficiency and causal source cutoff in the original federation owner. Kernel checking outstanding.

Local independent controls actually executed this tranche (not native tests):
81 real SentencePiece piece surface checks and 18 toy source-window checks,
6 negative controls; 27,648 adaptive program/environment pairs (9,216
unchanged-read paths preserve result and trace; 18,432 changed-read paths
not admitted by that test), 512 binary covariance identities, 1,008 circular
shift marginal/autocorrelation checks. Rust/Cargo/Agda unavailable in author
environment. Native and original corpus quality unmeasured.

### Remaining controlling implementation and run gate

| Cut | Status |
|---|---|
| Original source alignment and native source attachment | Code wired; actual asset/parser binding, original coverage and compilation unpaid |
| Full and spectral candidate relationship nomination | Code wired; held consumer gain, null adequacy and quality unmeasured; not full semantic compatibility learning |
| Persistent incremental trajectory credit | Fixed-view read-path reuse implemented; across disjoint source/model generations, persisted trial reopen and signed dependency-indexed invalidation remain open |
| Consumer-sufficient nonlinear recurrence | Adaptive read theorem for fixed executable consumer; general recurrent projection/transition/write/gate certificate and persistent spectral consumer attachment open |
| Learned memory writes, generation-time object binding | Open; imported entity evidence alone is not a learned write policy |
| Fitted original neural and multimodal equivalence | Actual fitted operators, paired source, transport proof and executable attachment open |
| Resident lowering | New PNF consumers not lowered to existing qualified resident backend; physical qualification unpaid |

Do not request a full workstation run as if all cuts are source complete.
Keep the qualified resident checkpoints immutable. A consolidated real run
requires original assets/window provenance/tokenizer, actual SLR parser map
and completed inventory, pinned local donor checkouts and available offline
toolchains, fitted and multimodal sources, and the remaining native consumer
attachments. Host joint assay accepts full rank and MP rank receipts and
their explicit SHA256s; it is not a full resident training run. No CI.


## Persistent rank-generation trajectory credit — 2026-12-15

Forward edge: exact fitted view and selected original prompt row determine
the adaptive trial. Backward edge: retain each observed rank key/value,
including misses, per policy mode; preserve the selected row's entire
token sequence. The shared requirement is equality of the values on
the previous adaptive read path, not equality of all rank entries.
For a fixed program and non-rank fit view, the first changed decision
would need a first changed observed value. If all old reads agree, both
the outcome and trace agree, even across successive rank generations.
Agda [309cafc7](https://github.com/chboishabba/dashi_agda/commit/309cafc72dd7d68d2c23d60a276ca6d8104d6870)
extends the existing FixedConsumerTrial owner with trace preservation
and two-generation reuse; kernel execution unpaid.

Native source-level implementation:
- X369TRIALCREDIT1 persists both zero-rank controls and both rank
  discovery/confirmation runs, exact original selected prompt rows,
  seven mode outcomes and all observed rank coordinates. Reopen checks
  role, selected membership, exact row tokens, extents, metrics bounds,
  missing-read values and trailing data. Reconstruct group aggregates
  from prompt outcomes rather than accepting stored totals.
- history-weld-pnf-semantic-continue reopens a prior candidate and the
  zero-rank controls. For each selected prompt/mode, verify the prior
  observed values, then try the control's observed values, then execute
  anew if neither suffices. Reacquire the candidate's policy against
  the same independent zero-rank control; never import predecessor
  selection. Distinguish current validation/execution work from logical
  cold trial work. New credit files and policies are create-only.
- The existing consolidated assay authenticates prior bytes with an
  explicit SHA256 and binds scope to training identity, executable
  SHA256, original source rows, base, context, architecture and their
  fit credits, plus budget. Rank bytes are intentionally excluded
  from the fixed-view scope so the full-to-MP transition can continue.
  New rank arms automatically chain credit across processes. External
  prior is optional and must match the same scope. A different compiled
  executable, source, model or budget is refused, not silently reused.
  A bare native CLI scope is not an authenticity proof: only accept
  trusted prior acquisition receipts, not arbitrary caller-fabricated
  metrics or their self-supplied digests.
- Optional --verify-trajectory-cold independently reacquires each rank
  and checks policy, group metrics, original prompt outcomes, all rank
  reads and logical work, including the structural control. Added native
  snapshot/refusal and warm/cold parity regression tests. Quality gate
  now explicitly refuses zero coverage and mismatched baseline coverage.

Independent local finite reference (not the native program): 59,049
adaptive rank transitions, 7,047 predecessor reuses, 5,814 zero-control
fallback reuses, 46,188 reruns; all outcomes and ordered traces matched
cold evaluation. Eight changed-view scope refusals and one canonical
scope ordering check, eight quality controls passed. Rust/Cargo/Agda
unavailable in author environment; no native execution or source/GPU
quality result claimed. No CI and no qualified checkpoint mutation.

This closes the source implementation of persistent **rank-only**
trajectory continuation under an authenticated identical non-rank
view. It does not establish general cross-source/model-generation
reuse, indexed producer-native wake closure for all non-rank consumer
reads, learned semantic compatibility, learned writes/object binding,
fitted/multimodal equivalence or resident PNF lowering. Existing SLR
SparseDependencyIndex remains the owner for producer-native dependency
closure; the native trial reader directly validates recorded rank
values and does not introduce a replacement index. Complete the actual
remaining cuts before a real workstation run.
