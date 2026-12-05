# DASHI extension-aware native Fourier stage P0

Mathematical reference and controlling roadmap: https://github.com/chboishabba/dashi_agda/pull/1576 (scalar/plan commit fd8fa99c015363e20f98f7492f3429d956197fb3). Reuse existing VulkanHandles, gpu_common_methods.compile_shader, and VkFFTExecutor as comparator. This tranche supplies source for a restricted CT native lowering; not a live Vulkan executor, not full arbitrary length, not benchmarked.

## Same original cyclic transform

For ordered radix factors r_0,...,r_(d-1), split input by successive residue classes. Gather indices by recursion visit(base+j*stride,stride*r,remaining). At leaf, write base. This is a bijection by mixed-radix uniqueness. Then bottom-up at span=r*m, each group contains r length-m child transforms; output k reads child j at k mod m with phase z_N^(j*k*N/span). This is exactly the DFT kernel from the residue split. Last stage returns ordinary frequency order. For inverse use conjugate roots and one final 1/N. N=1 is identity. No conjugate-symmetry or consumer pruning is assumed.

Rust crate native_fourier compiles checked factors, gather indices, Stage push constants, direction-specific root tables and an explicit proxy cost schedule. Limits N<=65535, radices 2..16; the exponent index fits u32 since j*k*N/span<radix*N. Unsupported lengths fail rather than pretending to be native. CRT, Rader, Bluestein, real packing, multidimensional axes and phase fusion are distinct remaining lowering obligations. This is not an alternate tensor owner. Dynamic programming uses all divisor factor orders with arithmetic/movement/dispatch proxy weights; no calibrated occupancy, cache or bandwidth prediction.

## GLSL ABI

gpu_shaders/dashi_fft_gather.comp: three storage buffers (src,dst,u32 gather table), 4 byte push constant n.
gpu_shaders/dashi_fft_stage.comp: three storage buffers (src,dst,root table), 16 byte Stage push constants in Rust repr(C). Distinct buffers required. local_size_x=64. Dispatch ceil(n/64). Default complex32 layout vec2; DASHI_FP64 uses dvec2 and requires shaderFloat64 device feature. Build separate SPIR-V outputs for precision variants; do not use same cached path. Host root table is f64 trig then cast to f32 if needed, not a certified numerical root producer. No GPU compilation claimed.

Submission contract: gather once; barrier shader-write -> shader-read; execute each stage with ping-pong src/dst, barrier between stages; root table and metadata immutable until fence retirement. Record command buffer once per plan where possible. Keep all buffers resident and use existing shared VulkanHandles ownership; no repeated model/queue creation. Only read back on explicit consumer boundary. No actual submission code yet. Existing VkFFTExecutor may fallback to NumPy and coerce to complex64; benchmark must independently verify actual backend and effective dtype, fail otherwise. No timing or energy claims.

Local independent Python/NumPy reproduction of stage index law passed 34 forward/inverse comparisons across 17 radix lists, max absolute error 1.7495085916501026e-14 (f64). This did not execute committed Rust or GLSL. Container lacks rustc/cargo/glslc, so source-written tests and shader compilation are pending. No CI requested. 
