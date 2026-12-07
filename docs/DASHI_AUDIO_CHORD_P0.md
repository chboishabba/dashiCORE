# DASHI audio chord consumer P0 (2026-12-07)
JMD/DASHI integration; classical STFT, harmonic dictionary/NNLS, chroma,
Tonnetz, circular transport and chord-recognition prior art retain attribution.

## Reuse
Native Fourier PR #5 head 14ae4b7c: existing resident plan, pipeline and
strict VkFFT comparator; do not duplicate FFT or device manager.
Mathematical Fourier #1576; Music #1582 db819c5d: finite mask catalogue,
transported fifths/correlations, C3/C4 mixed residual. Paper9 #1546 and
Machin #1579: phase accuracy/exact arithmetic provenance, not a per-frame
pi calculation or evidence of audio speedup. Plan roots64 currently uses
host TAU/trig, not certified roots.

## Actual acoustic cut
Capture PipeWire/ALSA or decoded PCM, 48kHz mono initial; bounded ring,
timestamps and discontinuity handling. Multi-window 4096/8192/16384/32768
with hop 480/960; fast onset and slow bass evidence, explicit causal latency.
Use original native Fourier real packing or explicit complex input initially;
no implicit fallback; CPU SIMD and strict VkFFT separately measured.
Fused window/gather, magnitude, harmonic projections, chroma, C3/C4;
retain spectra or acquire missing bins on demand. Full FFT vs selected
output cut is costed, not automatically sparse; every DFT bin depends on
all original samples. New Rust audio::HarmonicReceiver consumes a declared
one-sided magnitude spectrum and precomputed normalized dictionary, cached
Gram, bounded NNLS sweeps, KKT and residual diagnostics. Magnitude mixture
is approximate (phase cancellation, leakage, timbre and noise); use actual
complex or multi-frame observation when needed. Fit not a proof of physical
source recovery. Keep pitch register and bass candidate. feasible_masks
enumerates required/possible support intervals; bounds must be calibrated,
not inferred as certified from residual alone. Feed actual masks into
existing chord catalogue, root/quality labels remain contextual candidates.
No new FFT implementation, no direct microphone or native GPU hookup yet.

## Independent executed diagnostic
Local Python NumPy Hann+rFFT, 48kHz N16384; MIDI 40..84; six harmonics,
45 columns, cached Gram and 25 cyclic coordinate sweeps. Eight shapes:
maj/min/7/m7/half-dim7/dim7/maj7/m6; roots MIDI 48..59, all 12 transpositions.
Random phases and amplitudes .5..1.5, normal noise sigma 0,.08,.25.
Ordinary harmonic decay 1/h^1.2 dictionary, mixture exponents 1..1.5:
basic chroma and NNLS each 288/288 top-oracle-cardinality pitch support.
Strong overtone dictionary fundamental .18, h>1 decay h^-.45;
mixture exponent .35..55: simple local-peak chroma 60/54/67 of 96;
NNLS 94/93/91 of 96. Both use known pitch-set cardinality. Synthetic
matched instrument, not root labels, real performance, or a benchmark
against Chordino. Median hard-fixture fit time ~1.55ms CPU, excluding FFT,
setup, capture, chroma and I/O. Independent Python reproduction, not Rust
execution. Rust/Cargo absent here, no CI or GPU run.

## SOTA target and gates
MIREX 2026 https://music-ir.org/mirex/wiki/2026:Audio_Chord_Estimation_Results
Chordino, ChordFormer, MuQ-BTC and SLASH; BTC baseline. JSIR
https://arxiv.org/abs/2610.15356 (267 recordings/44 standards), JAAH,
Isophonics, GuitarSet, classical aligned performances where licensed.
Split by tune/composition and artist, prevent recording overlap; published
offline scores not directly comparable with causal streaming. Evaluate
duration-weighted mir_eval root/majmin/sevenths/bass, segmentation,
extended chord coverage, note F1, silence/refusal, calibrated ambiguity,
real-time factor, latency p50/p95/p99, CPU/GPU power and device stability.
Ablate FFT vs front end, tuning, harmonic recovery, bass, fifths/Tonnetz,
temporal context, residual acquisition. No SOTA claim without same
audio/annotations/splits/vocabulary/causality. First deliver native tests,
bounded capture, actual existing plan spectrum adapter, cached windows,
calibration and real recording benchmark. Native FFT release gates remain
independent. No GPU dispatch without existing operational admission.

## P1. Physical collision and sound bounded acquisition
Inspect the actual waveform, not only the FFT: with f=C3, let
c(t)=sin(2pi f t), g(t)=sin(2pi 3f t). Sources (c+g,-g) sum to c,
identical to a single pure c. Exact harmonic G is about 1.955 cents
above equal-tempered G. Different source supports, same microphone
signal; no deterministic FFT, longer window or higher precision
distinguishes them without another physical assumption/observation.
The previous NNLS magnitude model is an approximation: magnitude
of a sum is not sum of magnitudes. Mauch/Dixon ISMIR 2010
https://ismir2010.ismir.net/proceedings/ismir2010-25.pdf and Chordino
https://isophonics.net/nnls-chroma retain prior-art attribution.

New native audio_bounds module uses exact integer coefficient matrix A
and integer bands l<=Ax<=u, real nonnegative x in declared grid units.
For each nonzero a_j, with other contributions bounded by L,U,
lower=floor(max(0,l-U)/a_j), upper=ceil((u-L)/a_j).
Intersect with prior box; update row totals in O(rows*columns) per sweep.
Refuse inconsistent row sums and missing observed columns. u128 checked
totals, no float rounding or implicit integer restriction of real sources.
Finite sweeps yield sound outer bounds, not necessarily tight or feasible.
Support masks derive from positive lower and nonzero upper, then call
original audio::feasible_masks. Shared row [1,1] reading 6 leaves [0,6]
for each; extra independent [1,0] reading 4 gives exact (4,2).
Fractional case 2x=1 must return [0,1], not refuse. Never convert NNLS
KKT or residual to physical uncertainty without calibrated bands.
If A is quantized from a physical model, widen bands by coefficient
error times independent source amplitude limits and measurement error;
phase cancellation must be excluded or included in that error budget.
No physical certification for arbitrary mixtures.

Independent local Python: 2000 rational fixtures / 6923 coordinate
containments and 3506 feasible integer point containments; waveform
max abs discrepancy 1.11e-16 and rFFT discrepancy 4.55e-13.
This was not native Rust execution. No CI, no microphone, no GPU dispatch.
Causal acquisition must check same timestamp/source state, retain all
alternatives if a later window cannot be assumed stationary. An independent
row is a mathematical requirement, not a promise that a second FFT
resolution supplies it. Candidate selection must account for acquisition
latency, uncertainty and actual ambiguity reduction. Capture/privacy:
local-only by default, bounded buffer and no recording retention without
explicit opt-in; explicit source/device selection, no mic permission until
user starts capture, confidence/refusal visible without color alone.
Risk, quality and human-centred design controls are design targets,
not an ISO/NIST certification. Remaining P0: calibrated band producer,
bounded capture/FFT adapter on existing admitted device, actual chord
label/context inference, signed multi-source model and benchmark against
real data with no oracle cardinality. Native code tests await Cargo.

## P2. Costed consumer-relative reference selection

The native [audio reference selector](../native_fourier/src/audio_reference.rs)
accepts signed, closed integer prediction intervals for every possible
consumer label. More than one physical hypothesis can carry the same label.
Sweep endpoint events; insert starts before counting, remove ends after.
Count DISTINCT labels (not hypotheses), including exact endpoint ties.
The maximum is attained at an endpoint: between endpoints the live set
is constant. Select the query maximizing guaranteed removed labels / cost,
compare ratios with exact integer cross products. Zero guaranteed reduction
means refuse this acquisition, not guess. This is a one-step minimax rule,
not a global optimal adaptive experiment tree. Worst-case guarantee is
for a point report including uncertainty already widened into prediction
bands. A general interval observation can retain more; the retain API
checks overlap with the whole interval. Model coverage and calibrated
query predictions remain required. No claim that another FFT alone can
resolve an identical-waveform collision.

Independent [Python controls](../scripts/check_audio_reference.py) ran
3000 decisions, 13564 endpoint-sweep comparisons against direct endpoint
enumeration and 237790 point reports checking true-label retention and
the guaranteed worst-case survivor bound. Local executed checker blob
0187fe53289cd430593c2e83fdeb1e3fa3d2215f. Native Rust test bodies written;
not compiled here. No GPU execution or CI.

## P3. Causal PCM-to-note evidence, explicit CPU baseline

[Original-plan audio stream](../native_fourier/src/audio_stream.rs)
implements the actual Plan gather, stage indices and cached roots64
on reusable CPU amplitude buffers; no new FFT planning algorithm.
Backend trait declares magnitude length and identity and refuses shape
mismatch. GPU backend remains the existing resident executor, not yet
bound to this Rust trait. Hann window ring emits exclusive sample-end
timestamps, first frame after N samples and every hop thereafter. Exact
chunk sequence required; discontinuity refuses until explicit reset.
Nonfinite/out-of-range PCM and sample overflow refuse before mutation;
consumer failure poisons stream until reset. No partial padding or
future data. Bounded input chunk and ring; frame outputs not retained.
Dictionary is generated at setup from the same Hann and backend using
declared equal-tempered notes and harmonic decay; excludes above-Nyquist
partials. This is a matched approximate magnitude model, not a calibrated
physical instrument inverse. No note-count oracle or chord certainty.

[Raw PCM CLI](../native_fourier/src/bin/audio_chords.rs) is a separate
explicit CPU-plan-f64 binary; consumes mono signed little-endian PCM16
from stdin, including partial read boundaries, emits streaming JSONL
chroma, per-note amplitudes, approximate bass candidate, fit residual
and KKT diagnostic. No microphone access by the binary, no recording
retention or network. For a local decoded fixture use an explicit raw
PCM producer such as ffmpeg; do not send a WAV header. Pipeline capture
process is responsible for detecting hardware XRUNs and timestamps;
stdin alone cannot certify device continuity. Source tests for plan vs
direct DFT, causal chunking/reset, error poisoning and silence. Native
Cargo acceptance remains unpaid; no actual microphone/GPU execution.

### Verification and architecture

See [C4 container/component view](DASHI_AUDIO_CHORD_P0.puml) (PlantUML
source; no renderer available here). Solid paths are source-implemented,
not native acceptance. Dotted paths are outstanding integration.
[Independent stream checker](../scripts/check_audio_stream.py) ran
340 original stage schedules / 21010 one-sided complex output comparisons
against NumPy rFFT, max absolute error 3.18e-14; 300 random chunk patterns
and 14270 causal window readbacks against direct slicing. Window checks
used the same NumPy Hann coefficients on both sides and test indexing,
not Rust trigonometric evaluation. Executed source blob
31eb69691edb73eb7321d8ee6de7e0517ebf6829.
[Residual visual checker](../scripts/check_audio_residual.py) produces
the three-panel cancellation and reference plot; local verification used
an absolute output path, committed script uses a caller-selected or
relative output path. Arithmetic and visualization logic unchanged.

Quality gates: known input format, finite bounded state, explicit backend
identity, explicit reset, no hidden fallback, consumer failure refusal,
separate source and executed acceptance. Human-facing output distinguishes
approximate evidence, ambiguity and model failure; do not present
confidence as certified. Local-only capture by explicit action; no
persistent recording by the CLI, no raw microphone access in library.
External capture process and stdout consumer may record or transmit;
their configuration and retention are separately controlled. Treat
these as quality, service, privacy, security, AI risk and accessibility
design controls; no claim of certification to ISO 9001/27001/27701/42001,
NIST AI RMF or other named standards, nor a complete compliance audit.

## P4. No-oracle chord candidates and harmonic-family mismatch

[Chord ranker](../native_fourier/src/audio_chord_rank.rs) enumerates 204
root/quality templates (17 shapes, all twelve transpositions). Soft
support cost is sum of absolute differences between binary template
and clipped normalized chroma. Identical masks have identical scores;
all tied names are retained, not reduced to one root. Optional exact
support interval filters templates; this does not make the soft cost a
probability. Zero/threshold silence has no candidates. Noise rejection
threshold and label confidence are not yet calibrated.

The original stream now supports a bounded bank of up to four
precomputed harmonic families, total dictionary cells capped at
8,388,736. Each frame shares the actual FFT across fits. Single-family
API remains explicit; bank API returns every fit. CLI selects lowest
magnitude residual heuristically and outputs all family residuals and
the selected fit's tied chord labels. This is not guaranteed physical
family identification, and ties/near ties across families remain
unresolved by the CLI's selected-family view.

[Independent rank/bank checker](../scripts/check_audio_chord_rank_bank.py):
204 exact template controls plus silence. Synthetic PCM-like
floating mixtures, 48kHz, N=16384, 45 notes, six harmonics, random
phases/amplitudes, Gaussian noise sigma .02; 96 chords per family,
no true note-count input. Single ordinary dictionary recovered only
correct-mask top candidates on 96/96 matched and 2/96 mismatched
strong-overtone mixtures (correct mask included on 20/96 latter).
Two matched families selected by residual: 96/96 and 86/96 respectively;
correct mask included on 96/96 and 86/96. These are designed synthetic
fixtures, not held-out instrument, jazz, microphone or SOTA results.
Distinct names for same mask remain ambiguous. Checker blob
27e9443db9f51c8f9a765fa388712c7c8dd042fd.
Next: real corpus and open-set/no-chord calibration, mixed timbres,
tuning, bass/context scoring, family uncertainty, calibrated band
producer, actual native Rust acceptance and admitted Vulkan consumer.

## P5. 369 phase fibre and real-input Fourier

[Real packing](../native_fourier/src/audio_real_fft.rs) uses the classical
even+i*odd packing and half-length complex DFT. Original CPU Plan gather
and stages now run at N/2 for even audio lengths; the final one-sided
complex spectrum is reconstructed with cached original-N phase roots.
Odd lengths use the original full complex plan. DC and Nyquist retained;
complex phase is exposed before the magnitude boundary. This is an
algebraic work reduction, not a measured speedup against VkFFT. The
existing GPU resident plan can consume the same packed input, but the
actual GPU-side reconstruction/fused window and projection binding
remain unpaid. No GPU admission weakened. [Independent checker](../scripts/check_audio_real_pack.py):
252 transforms, 900760 complex bins, max absolute error 4.01e-12
against NumPy rFFT, executed blob 535af526853347fe936675a14e4ffb340519d6d5.
Rust source tests compare real and imaginary parts, not just magnitudes.

[Phase18 receiver](../native_fourier/src/audio_phase369.rs) indexes
h=r+3k, k mod2=i, k mod3=j, k=(3i+4j) mod6. Mod6 and mod9 observations
are row and column totals of three 2x3 grids. Rank twelve; kernel six;
two signed coordinates per grid plus margins reconstruct exactly.
Checked i128 arithmetic for signed i64 coefficients, incompatible
totals refused. Treat complex real/imaginary axes independently.
This is phase-sampled field aliasing, not a claim of access to
independent source phases in a passive mixed microphone recording.

Mauch/Dixon (ISMIR 2010) and Lawson/Hanson NNLS retain attribution.
Their original logarithmic spectrum (third-semitone bins), tuning
correction, local spectral standardization, geometric harmonic decay,
bass and treble chroma and DBN are distinct from our current linear-FFT
power-law bank. The NNLS objective admits an exact dual bound: for
r=y-Ax, u=r-t*1 with t=max(0,max_j (A^T r)_j / sum_i A_ij)
is dual feasible for nonnegative nonzero columns. Dual objective
y^T u - ||u||^2/2 lower bounds optimum. Prediction error to any
optimum is at most sqrt(2*gap), not a bound on individual note
amplitudes absent conditioning. Runtime Fit now returns direct
floating-point dual gap and dual violation diagnostics; no claim
of certified rounding or physical uncertainty. Original fit unchanged.
Independent 400 random dual and coordinate-step checks against SciPy
NNLS, including duplicate columns; not Rust execution.

Next: GPU packed-real lowering, actual device-resident projection,
calibrated error bands, original NNLS chroma baseline reproduction,
real corpus. No SOTA claim from these arithmetic checks.

### P5.1 Controlled ternary power recovery

For coherent stationary sources a,b and controlled rotation of a only,
p_j=|b+a omega^j|^2=S+q omega^j+conj(q) omega^(-j), where
S=|a|^2+|b|^2, q=a conj(b). The normalized C3 Fourier readback
recovers S and q even though each reading is a real nonnegative power.
The unordered source powers solve t^2-S t+|q|^2=0.
Discriminant is (|a|^2-|b|^2)^2. Recover small root by product
over large root to avoid cancellation. Equal powers are ill-conditioned,
and the identities of the two roots are not recovered without an
independent reference. Native audio_phase369::phase_power uses scaled
floating arithmetic and refuses incompatible powers, but is NOT a
calibrated interval solver. [Independent checker](../scripts/check_audio_phase_power.py)
ran 10006 cases with maximum unordered power error 2.1073424560924536e-08.
Checker blob 8aab14938bc2904221e7e8ac5bd986fe997d2698. No Rust/GPU
execution. This is controlled active measurement, not passive
microphone source identification.

### P5.2 Actual downstream projection cut

For a fixed normalized dictionary A, retain z=A^T y and energy q=y^T y.
Cache G=A^T A and c=A^T 1. The entire NNLS objective is
( q - 2 z^T x + x^T G x )/2. The coordinate solver now has a single
shared owner. With t=max(0,max_j (z-Gx)_j/c_j), the shifted residual
dual has gap x^T G x-z^T x+t*c^T x+m*t^2/2 and violation
max(0,max_j(z-Gx-t*c)_j). No spectrum transfer is required for these
diagnostics in exact arithmetic. Native audio::project and fit_projected
implement this consumer; projected stats need actual same-dictionary
provenance and do not certify physical source support. Direct residual
path remains available for cancellation-sensitive checks. Numerical
near-zero residual is not a proof; clamp only bounded floating negative
roundoff and refuse larger inconsistency.
[Independent checker](../scripts/check_audio_projection.py) ran 1000
random comparisons of objective, dual gap and dual feasibility against
direct arrays, max abs discrepancy 9.95e-14, executed blob
55bb4a4b04592b6edc06bc5228f04be95a3e92e7.
At N=16384 and two 45-note dictionaries, transfer target is 90
projections plus ONE shared energy scalar vs 8193 magnitude bins,
90.03x fewer equal-width values (not a measured throughput increase).
Actual GPU producer, precision bounds and device-resident fusion unpaid.

## P6. Actual resident packed-real projection graph

[Audio plan](../gpu_dashi_audio_projection.py) appends two real-audio
stages to the existing smooth half-length forward CT plan. The first
[unpacks and takes magnitudes](../gpu_shaders/dashi_fft_audio_magnitude.comp)
on device; the second [projects pairs of rows](../gpu_shaders/dashi_fft_audio_project.comp)
with 64-lane reductions, computing one shared energy scalar in its
designated lane. Padding lane is canonical zero. No intermediate
host spectrum or second FFT, no alternative device manager. 90
dictionary rows => 46 complex results = 92 scalar slots (91 useful);
8193/92 = 89.05x physical equal-width readback reduction. Input
PCM windowing/packing remains on host, projection weights resident;
dense projection repeats magnitude reads per pair, so runtime and
memory benefit must be measured rather than assumed. FP32/FP64
explicit; same dictionary effective precision required for consumer.
No automatic normalization of caller rows, exact metadata receipt
binds serialized weights (not an authenticated physical model).
Original descriptor spans, initialized producer prefix, shader build
identity, generation lease, barriers and retirement retained. Audio
graph shape, direction, root chart, row normalization, zero energy/
padding weights and LDS limits admitted; no CPU FFT fallback.
Current wrapper supplies actual resident statistics; downstream Rust
projected receiver remains the owner, cross-process transport still
needs integration. No GPU/GLSL execution or performance claim.

### P6.1 Exact dictionary transport and explicit Rust fit bridge

[Projected Rust CLI](../native_fourier/src/bin/audio_projected.rs)
prepares the original two-family normalized FP64 dictionary using the
existing CPU reference setup, exports magic/rate/window + 90 ordered
rows, and accepts timestamped projected frames against that exact
dictionary without renormalizing it. [Host bridge](../gpu_dashi_audio_bridge.py)
loads those bytes, exposes their SHA256, constructs the resident FP64
plan from the same weights, and serializes timestamp + 90 projections
+ energy. Consumer retains ties in chord names; family selection remains
heuristic. No CPU execution of the runtime input transform in this path.
The caller must pair the same dictionary file with the fit process;
the digest is a provenance receipt, not authentication of arbitrary
external frames. Host uses Hann coefficients generated by NumPy;
last-bit variation from Rust trig is not a physical certificate.
No microphone acquisition or device creation in either bridge.
Reject unsupported unsmooth half lengths before FFT setup. Validate
forward prefix span and gather-placement order in the audio graph.
Independent [shader arithmetic checker](../scripts/check_audio_resident_math.py)
passed 280 FP32 and 280 FP64 fixtures, 8176 useful scalars each,
max scaled errors 2.015e-7 / 1.413e-15 against NumPy rFFT/dots.
The packed FFT itself was NumPy, not compiled resident GPU execution.
Executed checker blob 59a031eaa8dc55586f06d4f7fe963a30718c6f64.
No native Cargo/GLSL/Vulkan acceptance yet.

### P6.2 Acceptance and strict baseline

[Host and physical acceptance harness](../check_dashi_audio_projection.py)
checks actual plan creation, immutable table metadata, descriptor/producer
prefixes, packed ABI, forward-order root/gather chart and adversarial
mutations. Host mode does not create a Vulkan device. Explicit physical
mode requires existing native schedule and audio_projected binaries,
strict VkFFT v4 FP64, shader compilation/validation and prior operational
admission on target (flag alone is NOT admission). Compare the same
packed half-length complex transform and same dictionary, with VkFFT
readback plus host magnitude/projections. This is a matched implementation
baseline, not an optimized device-resident VkFFT feature graph or vendor
real FFT performance ceiling. Independent NumPy reference on every frame,
then actual Rust family/chord/chroma parity. Report host-wall feature
latency and separate dictionary/setup time; no GPU timestamps or power
claims. No success emitted after a mismatch. No hidden fallback or
automatic recovery. This harness is source-written, not executed here.
Audio graph now checks literal mixed-radix gather chart against its
actual stage sequence and refuses external buffer borrowing.

## P7. Structured paired harmonic support

[Paired sparse plan](../gpu_dashi_audio_sparse.py) retains the largest K
weights per row, pairs the same note across the two equal family axes,
and uses the sorted union of their retained frequency indices. The
[resident sparse shader](../gpu_shaders/dashi_fft_audio_sparse_project.comp)
shares a magnitude load across the pair, computes the full energy
separately, and emits the same scalar-pair ABI. Both metadata spans,
sorted indices, normalized-row upper norm, zero padding, LDS, shader
identity, graph direction and original initialized prefixes are admitted.
No alternate device owner. Explicit sparse class returns head, energy,
and outward dyadic omitted norms in original family-major order; the
ordinary dense wrapper refuses a sparse graph. The tail is computed
using integer squares of ceil(weight*2^40) and ceil integer square root.
For exact y>=0, 0<=A^Ty-B^Ty<=tail*sqrt(q), per row. No device rounding
or physical microphone error included. Native consumer must use
intervals rather than feed a truncated projection into the original
exact-statistics fit. No implicit dense rerun; caller chooses acquisition.
At N16384 independent NumPy reconstruction of the two existing harmonic
families gave max tail norm 0.00180751 for K64 and 3255 paired entries
vs 368685 dense entries (113.27x count reduction excluding energy,
index overhead and FFT). This is a setup-side diagnostic, not compiled
Rust dictionary byte equivalence, GPU timing or SOTA accuracy.

### P7.1 Bounded NNLS and physical coherent-to-additive calibration

The original exact-statistics projected fit must not consume a sparse
head. The new audio::HarmonicReceiver::fit_bounded accepts lower/upper
full projection and energy bands. Choose a nonnegative candidate x by
the original solver at the midpoint, G=A^T A, c=A^T 1. A common
shift t=max(0,max_j (z_hi-Gx)_j/c_j) is feasible for every admitted
z. Thus gap <= x^T G x-z_lo^T x+t*c^T x+m*t^2/2. Primal interval
uses energy low/high and the opposite z endpoints. This gives an
interval for the optimum, plus sqrt(2*gap_upper) for fitted-spectrum
error; dependent columns still prevent individual note certainty.
Arithmetic here is f64 diagnostics, not directed rounding; physical
and arithmetic band provenance remains external. Family elimination
requires separated objective intervals, otherwise keep alternatives.

New audio_bounds::coherent_magnitude_band derives an exact additive
magnitude enclosure from a calibrated band [l,u] on |sum z_j| and
independent per-source caps M_j. For every pivot k, triangle and reverse
triangle yield 0 <= sum|z_j|-|sum z_j| <= 2 sum_{j!=k}|z_j|.
Therefore additive magnitude lies in [l,min(sum M_j,u+2(sum M_j-max M_j))].
Checked u128 accumulation; refusal if caps contradict l. This admits
destructive interference explicitly, including the zero-resultant 369
case. It does not infer caps or microphone error from NNLS. Connect to
original nonnegative row envelope only when dictionary amplitude model
and cap/error units are actually established.

### P7.2 Bounded transport and temporal context

The original dense frame ABI remains unchanged. Sparse bridge sends
timestamp + 90 lower projections + 90 upper projections + two energy
bounds only to Rust audio_projected fit-bounded. The caller provides
head error and energy bands; absence of physical/FP calibration is
not silently replaced by a fit residual. Retain every family whose
optimum lower bound is <= best upper bound. Output candidate chroma
and fit diagnostics, not a falsely certain chord label. Increases
host transport versus the dense-statistic bridge but GPU readback
remains the same 46 complex slots.

[Temporal context](../native_fourier/src/audio_context.rs) implements
bounded forward/backward integer min-plus inference over tagged chord
states. Transition costs use shortest fifths distance in q=7p mod12
and mask symmetric difference; explicit silence cost. Lower
min-marginals are compared to the best upper path cost; any true
optimal path under the admitted emission intervals is retained.
Survivors can be an outer approximation, not a jointly feasible
path set. rank_sequence reuses the original chord ranker with
explicit heuristic score bands and configurable candidate delta;
no trained probability, no causal streaming integration yet.
If using delta<12, guarantee is only over retained vocabulary.
This is a bounded offline context receiver, not yet beat-aligned
key/cadence or corpus acceptance.

### P7.3 Verification and corpus gate

[Independent P7 checker](../scripts/check_audio_p7.py) executed locally:
800 bounded NNLS cases (SciPy NNLS oracle, duplicate columns included),
4444 sparse coordinate enclosures, 3000 coherent source-cap cases,
600 temporal graphs, 21789 exhaustive paths, 2104 actual optimal-state
retentions. Checker blob 5f5a5a833669cd5e185757699fcff7a26fca5aa7.
The tests use independent arithmetic, not compiled Rust/GLSL.
Host graph harness now includes sparse reconstructed-row and tail
checks plus malformed offset, index and weight refusals; this
integrated host harness is source-written, not run here.
Formal companion dashi_agda #1582 4bb57824 writes finite Cauchy-Schwarz,
coherent cap, objective band and optimal path retention.
The 2026 JSIR paper (https://arxiv.org/abs/2610.15356) provides 267
recordings of 44 standards and public aligned annotations. Audio is
commercially released; annotation access is not audio redistribution
permission. Use lawful local audio, exact recording IDs, composition-
disjoint and artist-disjoint evaluation, and the MIREX 2026 vocabulary/
scoring definitions. No real recordings or SOTA scores measured here.
The controlling remaining gates: actual Cargo and shader builds,
host graph admission, physically admitted GPU benchmark, calibrated
spectral errors and source caps, temporal integration/beat-key
calibration, real corpus comparison. Sparse setup currently compiles
the dense metadata first; peak setup allocation and wall cost must
be measured and improved independently of resident traffic.

## P8. One resident spectrum, disjoint nested acquisition

[Resident nested chart](../gpu_dashi_audio_nested.py) uses the original
borrowed-buffer direct-query owner for a magnitude cache, not a second
FFT or device manager. Stable descending coefficient order per row
defines nested supports. Initial all-pair query acquires energy once.
Subsequent selected pair queries acquire only the disjoint rank slice
between consecutive levels; inactive pairs write canonical zero.
New [delta shader](../gpu_shaders/dashi_fft_audio_delta_project.comp)
has no energy reduction. Same FP32/FP64 magnitude cache remains
resident across increments. Per-frame token, explicit finish,
bounded query cache, full source/destination spans, immutable metadata,
generation leases and fence retirement; no submission on stale token
or exhausted pair. Query metadata setup/upload can cost more than
arithmetic savings; report separately. Host accumulation roundoff
must be included in supplied bands. No guarantee of a speedup.

### P8.1 Consumer stopping and ambiguity

The projected fit now encloses every optimum coefficient in exact
arithmetic: radial NNLS optimality gives ||Ax*||<=||y||; nonnegative
columns imply x*_j<=sqrt(q_hi)/||A_j||. Prediction radius R implies
|(Gx*)_i-(Gx)_i|<=||A_i||R. Eight cyclic nonnegative Gram row
intersections give conservative note boxes, then chroma boxes.
Original normalized soft occupancy and all 204 named templates have
interval scores: retain every label whose lower cost <= best upper.
Silence is retained independently if the lower peak permits it.
Family elimination uses objective intervals; union the retained
families' chord masks and names. Stop only when a single mask and no
possible silence remain, or only silence remains. Same-mask aliases
remain tied. These are model-relative exact-arithmetic inequalities;
f64 implementation is not formally rounded and does not certify
physical source truth or unseen chord vocabulary.

Native fit-bounded JSON supplies mask status, names and stable pair
priority by current projection interval width (heuristic, not global
optimality). adaptive_frame orchestrates the existing Rust callback
and resident cache, filters exhausted pairs, advances bounded batches,
and explicitly returns model-mask, exhausted-ambiguous or
budget-ambiguous. Caller supplies error bands including accumulation
and same-dictionary provenance. No live microphone calibration,
GPU execution, or real corpus claim. Runtime integration still
requires a callback to the existing Rust executable (not a Python
NNLS or chord implementation).

### P8.2 Persistent native revision protocol

The existing projected Rust CLI dense mode still requires strictly
increasing timestamps. Bounded mode explicitly admits equal-timestamp
revisions, intersects their projection/energy bands and refuses
disjoint or backward revisions. The driver finishes one frame before
starting another. RustBoundedFitProcess uses one native process and
exact exported dictionary identity, bounded POSIX nonblocking pipes,
a 90-second maximum per request, finite reply size, and explicit
failure/close; no reloading the dictionary on each refinement.
It has no GPU ownership. Caller must preserve the local dictionary
file during process startup and supply actual calibrated error bounds.
No device dispatch or native compilation executed here.

### P8.3 Conditioning-driven early stop

The first Gram/prediction bound was too loose: on 12 ideal additive
harmonic fixtures, known dictionary, six reached one mask only at
full 8193 bins and six remained unresolved. No false mask elimination.
Refine using actual fixed dictionary conditioning. For symmetric PSD G
and approximate inverse H, if rho=||I-GH||_inf<1, then the Neumann
series gives ||G^-1||_inf<=||H||_inf/(1-rho), hence lambda_min(G)
>= (1-rho)/||H||_inf. Cached pivoted inverse and actual residual
check (f64 diagnostic margin, not directed rounding); singular case
retains prior conservative Gram enclosure.

For candidate x>=0, g=Gx-zmid, let r_j=g_j if x_j>0 and
min(g_j,0) otherwise. The remaining gradient is in the nonnegative
normal complement. Comparing the two variational inequalities gives
||x-x*|| <= (||r||+||z-zmid||)/lambda, valid for every admitted z.
Intersect with earlier coefficient box. This improves accuracy of
the model-relative mask stop without relaxing uncertainty. Independent
NumPy/SciPy nominal diagnostic using inverse residual and exact-model
inputs: six of twelve cases at K128, six at K256, none required full
8193-bin acquisition; no false mask elimination. Known single family
and ideal additive magnitude, not the two-family physical pipeline.
Rust inverse and rounding/retirement acceptance unpaid.

### P8.4 Verification

Executed independent [nested checker](../scripts/check_audio_nested.py):
240 charts, 111696 disjoint coefficient acquisitions, 55598 projection
and 55598 optimal coefficient enclosures, 8296 mask retention checks.
[Original harmonic diagnostic](../scripts/check_audio_nested_music.py)
and [conditioned diagnostic](../scripts/check_audio_nested_music_v2.py)
preserve the negative baseline and the 12/12 earlier model-mask stops.
[Conditioning checker](../scripts/check_audio_conditioned.py) passed 600
nonsingular bounds vs eigvalsh and SciPy NNLS, 200 singular refusals,
4828 coefficient coordinates. All independent Python, not compiled
native execution. Integrated host harness adds actual nested metadata
and prefix tests; not run here. New-frame timestamps strictly advance
in adaptive driver, same-frame revisions explicitly intersect in Rust.
Remaining performance gate: run actual compiled host, Cargo, shader
and physically admitted GPU; compare dense, sparse and nested under
same dictionary and precision, including metadata setup, actual
query count/latency, transport and ambiguous stops. No measured GPU
or corpus improvement, no calibrated physical certainty.

### P8.5 Timing boundary

Nested owner records parent upload and compute submit wall, query setup
wall (including cache eviction), query submit wall, query count, cache
hits, acquired paired entries, native consumer wall and total frame
wall separately. Parent setup is separately retained. Returned legacy
ms is only query submission wall; use metrics for total workload.
These are instrumentation fields, not measured numbers in this round.
See formal companion dashi_agda #1582 commit 060b0222.

## P9. Shared decision geometry and costed acquisition

The independent chord-score intervals lose the common terms. For binary
mask m and occupancy o, C_m(o)=sum o_i+sum_{i in m}(1-2o_i).
For fixed m, its favourable corner (upper occupancy on m, lower elsewhere)
simultaneously minimizes C_m-C_n for EVERY competitor n. Thus m can
minimize somewhere in the rectangular occupancy box iff it minimizes
at this corner. Actual chroma may occupy a smaller set; retain these
as outer alternatives, with silence and all equal-mask aliases.
Use tighter coordinate ratio bounds accounting for the coordinate's
own contribution to the peak. Native rank_bounded now checks the
actual shared score differences; no change to the original point rank.
For conditioned NNLS, the same normal-cone residual s also implies
objective gap <= s^2/(2 lambda) by maximizing s*d-lambda*d^2/2.
Intersect with the original dual bound; retain fallback if singular.
Floating evaluation is not certified rounding.

Rust reports intersected projection widths and distinct-mask disagreement
weights 1+4p(1-p), with p the fraction of surviving masks containing
the pitch class. This heuristic preserves a positive baseline because
notes are coupled through G. The chart precomputes actual paired union
entry counts. Costed scheduling selects a same-next-level prefix by
weighted potential interval-width reduction / (entries + submission
charge). Not a guarantee of elimination or a hardware latency model.
Uniform and legacy width controls remain explicit. Default uniform,
45 pairs, 64 revisions: the nominal diagnostic showed submission costs
can outweigh sparse entry savings. Costed policy is opt-in until physical
latency measurements justify a different default. All strategies retain
the identical uncertainty and stop semantics.

### P9.1 Independent execution

[Shared-score and costed controls](../scripts/check_audio_costed.py):
3000 boxes, 12000 sampled chord winner retentions, 204 template
controls. Strict improvement in 2741 boxes, 302783 -> 67817 total
distinct surviving masks. The separate run_music entry point uses
both nominal harmonic families as competing dictionaries, ideal additive
magnitude input from one known generating family, and the conditioned
radius (not the Rust Gram-box intersection). All 12 cases resolve:
legacy width batch8 63894 paired entries /193 queries; costed batch45
charge256 64528 /62; uniform batch45 69168 /42. Initial query counted.
At proxy charge256, aggregate cost 113302, 80400, 79920 respectively.
No timing, held-out corpus or physical certainty. Uniform default
is a conservative choice given these results; costed remains opt-in.
[Strong objective control](../scripts/check_audio_p9_gap.py): 600
enclosures against SciPy NNLS, 200 singular refusals, tighter than
shifted dual gap in 97 cases. These are independent Python diagnostics.
Executed blobs 8c32c9105eb248210cc6c4949e1f42de06366675 and
e04bff6480253b325736a9fead5576ebed3da788.

### P9.2 Matched acceptance gate

Existing [audio graph harness](../check_dashi_audio_projection.py)
now offers --native-host with --fit for the actual Rust revision
protocol (no GPU); --execute-gpu --compare-adaptive explicitly invokes
[policy comparison](../check_audio_policy_acceptance.py). Requires
prior operational hardware admission, native schedule/fit binaries,
FP64 Vulkan/shader build acceptance and SciPy reference. Runs dense,
fixed64, uniform, width and costed policies sequentially against
identical dictionary and windowed PCM fixtures; same bounded Rust
consumer. Checks actual head/energy versus literal retained supports
and retains independent SciPy NNLS winners. Reports cold frame and
warm median, per-frame decisions, entry count, query count, actual
wall latency, setup/prepare and adaptive subphase metrics.
Benchmark bands are fixed synthetic tolerance contracts and checked
against independent reference; not physical error certificates.
Near ties may conservatively fail the reference test; no fallback,
no recovery on uncertainty. Separate strict VkFFT gate remains
unchanged. Harness source-written, not compiled or GPU-executed.

## P9.3 Local compiled acceptance and residual build cut

User-provided local receipt, pinned dashiCORE 8ab698030d30c6bef55c63131500c2c4a668d809:
native_fourier cargo test 29/29 (0.70 s); release bins build PASS
(3.27 s); actual audio_projected native_host revision PASS, including
disjoint projection revision refusal; shader build stub positive 11,
refusals 11; audio host graph 70 dense plans/410 refusals, 40 sparse
plans/120 refusals, 160 nested queries. Zero GPU execution.
Broad glslc -O0 and spirv-val sweep: 148 successful shaders, three
legacy integer Eisenstein shaders failed with reserved identifier
active. This tranche renames that local identifier only in
geometric_eisenstein, packed_eisenstein and rank20_eisenstein; no
change to arithmetic, masks, phase conventions, or ABI. No shadow
copies at spv/comp for these three in the pinned tree.
[Real compiler gate](../check_dashi_shader_native.py) now calls the
actual content-bound build owner for all 68 registered precision
variants (13 FP kinds x2, 42 integer kinds), with target, defines,
source and tool receipts, fresh cache by default, no Vulkan import.
The broad file sweep is not a substitute for explicit FP64 variants.
New shader sources and actual gate still require local execution.
Host acceptance is paid for the pinned earlier revision only; no
physical audio benchmark or directed-rounded calibration receipt.
X369 lease/checkpoint state stays independent; no reset, CI or GPU
dispatch requested here. Formal lane requires separate Mathlib
project; see dashi_agda acoustic roadmap.
