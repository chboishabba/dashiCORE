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
