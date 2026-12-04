# Resident SPIR-V streaming P0 — 2026-12-04

Reuse the existing DASHICORE Vulkan allocator, dispatcher, compiler and
storage-buffer convention. Distinguish independent repeated dispatch
benchmarks from ordered dependent recurrence. No Torch/HIP dependency
in the reusable core. LILA model ABI and shader remain in LeechTransformer
(PR5); original Leech-LILA Anatolii Kornienko, DASHI extension distinct.
DSpine Zhang et al. arXiv:2609.36173v2 is a source inspiration for
device-resident candidate traversal, not a general live-history proof.

## Implemented
- gpu_vulkan_stream.py: exclusive physical GPU queue, explicit named
  FP32/u32/i32 storage ports, access declarations r/w/rw, record-time
  required-state / produced-state ledger, no read from uninitialized
  source or implicit aliasing. Trusted shader ABI must fully initialize
  every w port; partial writer uses rw.
- Persistent device-local allocation and coherent staging only for
  explicit boundaries. Charge actual VkBuffer memory requirement sizes
  (not full driver/pipeline allocation, actual process VRAM separate).
  Optional copy-only programs, repeated recorded command buffers,
  cached pipelines, source-pinned private compilation, independent host
  output copies. Single-owner thread, failure poisons the stream,
  wait idle before destruction. No software/CPU fallback.
- Inter-stage and inter-submission conservative memory dependencies
  (RAW/WAR/WAW), one queue submit and one fence per recorded program.
  Explicit buffer/port rebinding supports ping-pong recurrence and
  arbitrary heterogeneous DAGs linearized in causal order. No claim
  of asynchronous ring buffers, zero-copy foreign-runtime import,
  or general compact nonlinear map composition.
- spv/comp/stream_finite_maps.comp plus FiniteMapStream exact u32
  table traversal with retained endpoint and optional trace readback.
  Original frozen-map candidate producer stays external.
- tests/gpu/test_vulkan_resident_stream.py: pure port-plan tests and
  physical AMD Vulkan acceptance using existing gemv_or_rollout
  dependent stages (4 dispatches / 1 fence, no interior copy),
  cross-submission continuation, changed source upload, exact ordered
  finite-map tiles. Source written; no physical GPU run or shader
  compile in author environment.

## Runtime closure
1. Compile/validate SPIR-V and run actual device tests on RX580 RADV
   using the normal DASHICORE runtime; prove selected hardware identity.
2. Admit actual signed C3 LILA recurrence from its real checkpoint,
   original ordered IDs/signs and numerical output/history/weight parity;
   measure staged bridge, shader dispatch, repeated tile and weight
   revision costs independently. LILA own source ABI and guards.
3. Replace cross-runtime staged boundaries by whole resident SPIR-V
   producer/consumer graph or independently verified external memory
   and semaphore ownership. Explicit Vulkan memory visibility and
   immutable parameter revision at every proposal; no guessed interop.
4. Integrate forward-only optimizer observations and accepted update
   boundaries; source replay remains authority. Actual time/token,
   memory, energy, quality and continuation evidence; do not equate
   device launch count with learning throughput.
5. Optimize selected coalesced ports and tiled contractions from
   measured physical work. No universal speedup claim, no CI.

## RX580 physical feedback and recovery
Operator f6110b90 physical Vulkan tests 3/3 passed. CFFI interior limit
view invalidated during real 12-layer model allocation. Monolithic CS
at B4 T63 triggered gfx and compute queue ring timeout. 953efc46 /
503011c7 prefer dedicated compute and copy required limit fields into
owned Python values; device-loss teardown preserves originating error.
85ab6d61 adds physical GC/churn and queue test. Native rerun unpaid.
LeechTransformer PR5 076f6620 now records bounded layer and recurrence
tile submissions, complete device-resident boundaries, no interior
host transfers; measured >0.5s segment refuses progress. This is
not a proof of TDR avoidance. Actual sustained 900 training tok/s
is the controlling LILA admission, not measured core throughput.
