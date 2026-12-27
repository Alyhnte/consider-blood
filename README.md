# consider-blood

**The [Blood](https://github.com/anomalyco/blood) language implementation of the [`consider`](https://github.com/Alyhnte/consider) hybrid cognitive memory & full-duplex 80 ms agent core.**

Built natively for Blood `0.0.25`, leveraging Blood's compile-time ownership, **linear types**, **effect/service injection**, **built-in `std.hash.Blake3` + constant-time `std.crypto.ct_eq`**, and **native `std.Tape` property-based testing**:

- **Sealed Immutable Constitution (`constitution.blood`):** `ConstitutionalCore` stores all fields as `priv` with zero `mut` methods; `CognitiveCell.constitution` returns a read-only `view` that online learning can never mutate.
- **True Linear Capability Tokens (`interlock.blood`):** `ApprovedAction` is a `pub linear struct` sealed to `consider_blood.interlock`—the Blood compiler rejects any code path that drops an authorized action without explicitly consuming it via `ApprovedAction.consume(move action)`, gated by single-use `BLAKE3(payload || nonce)`.
- **Four-Channel Hybrid Memory, Linear `std.ReadMap` & Consolidation:** $O(1)$ LSH static base (`engram.blood`) with zero-copy `BLAKE3`-verified `std.ReadMap` DRAM offload (`mmap_engram.blood`), `std.simd.f64x4` vectorized episodic scans (`simd_ops.blood`), uncertainty-aware `k-WTA` episodic slots & HeLa-Mem neighbor-enriched consolidation (`episodic.blood`), Hope CMS + MIRAS-YAAD Huber-delta + RWKV-7 intuition matrices (`cms_matrix.blood`), clamp-free $[0, 1]$ zero-diagonal sparse CSR Hebbian graph (`hebbian.blood`), and head-wise symmetric familiarity tracking (`familiarity.blood`).
- **Kahan-Parlett Orthogonal Circuit Breaker, Agglutinative Turn-Taking & Bounded `Channel` Runtime:** Two-pass modified Gram-Schmidt with relative collinearity guard (`circuit_breaker.blood`), Turkish/English agglutinative syntactic completion & backchannel estimation (`syntax.blood`), $w_1 > w_4$ politeness/emergency gate (`duplex.blood`), bounded `std.sync.Channel<SensoryFrame>` full-duplex runtime (`runtime.blood`), and zero-`exp` linear-scaling + damped-Newton Sinkhorn-Knopp mHC working memory (`math.blood`, `arbitrator.blood`).
- **Service-Injected Tamper-Evident Persistence (`persistence.blood`):** `BLAKE3`-signed online memory snapshots using Blood's `needs { std.sys.Fs }` service (testable in-memory under `provide { std.sys.MemFs }`), deliberately excluding `ConstitutionalCore`.
- **Native 3-Modality Multilingual Omni-LLM 80 ms Inference & Agent Stack (100% Cross-Language Parity with Rust & PyTorch):** Pure-Blood `SafeTensors` binary parser/serializer (`safetensors.blood`), 7-script lossless UTF-8 `MorphBPE` tokenizer (`tokenizer.blood`), per-output-channel symmetric `INT8` (`3.73×` compression) linear engine (`quant.blood`), 80 ms / 12.5 Hz `RFSQ` streaming audio codec (`codec_infer.blood`), true **`1:1` Fovea + Area-Box anti-aliased Global + STC-Cacher `TemporalDeltaPatchCache` + 2D-RoPE `StreamingVisionEngine`** (`vision_infer.blood`, supporting `tiny`/`nano`/`hd 256×256`/`uhd 384×384`), *StreamingVLM* Attention-Sink KV-cache + 3-modality `OmniLmEngine` (`lm_infer.blood`), linear `ApprovedAction` `BLAKE3(payload || nonce)` agent action loop (`agent_actions.blood`), and `FullDuplexVoiceSession` with Per-Modality Constitutional Guard, cross-session `BLAKE3` online memory persistence, and offline sleep consolidation (`voice_session.blood`). Loads Rust- or PyTorch-trained bundles (`vision/` + `codec/` + `lm/` + `tokenizer.json`) directly with `BLAKE3` verification and matches Rust tick-for-tick on 40/40 RFSQ codes and 10/10 duplex decisions.

---

## Quickstart

Requires [Blood](https://github.com/anomalyco/blood) (`v0.0.25+`):

```bash
# Type-check & lint (0 findings)
blood check
blood lint

# Run the complete 37/37 test suite (VM property tests + native host-effect CancelSource/MemFs/ReadMap/Channel/TrainablePhi/Demo + Phase 6–10 MorphBPE/SafeTensors/RFSQ/INT8/1:1 Fovea/STC-Cacher/Attention-Sink KV-Cache/3-Modality LM/Linear BLAKE3 Agent Actions/Sleep Persistence + heavy stress)
blood test --all-reaching

# Run the live 3-act 80 ms full-duplex CLI telemetry demo
blood run

# Load a Rust (`cognitive-train`) or PyTorch (`consider_hf`) SafeTensors bundle directly in Blood (INT8 or FP32)
blood run -- <bundle_dir> --int8

# Run native -O3 heavy scale benchmark (250 ticks, dim=128, H=8, N_e=256, N_a=16)
blood test --release -k "stress blood heavy native" --slowest 5
```

---

## Module Layout

```text
consider-blood/
├── package.blood           # Blood package manifest
├── lib.blood               # Package entry
├── error.blood             # CoreError enum
├── math.blood              # DenseMatrix, zero-exp Sinkhorn-Knopp + Newton, Jacobi spectral norm
├── constitution.blood      # Read-only ConstitutionalCore (priv fields, zero mut methods)
├── engram.blood            # O(1) LSH StaticEngramStore & ENGR0001 serializer
├── mmap_engram.blood       # Linear std.ReadMap zero-copy DRAM-offload engram store
├── simd_ops.blood          # std.simd.f64x4 vectorized dot & episodic cosine scan
├── episodic.blood          # Uncertainty-aware k-WTA & HeLa-Mem consolidation
├── cms_matrix.blood        # Hope CMS + MIRAS-YAAD Huber + RWKV-7
├── hebbian.blood           # Clamp-free [0,1] zero-diagonal CSR graph
├── familiarity.blood       # Head-wise symmetric familiarity tracker (C_t, nu_t)
├── memory.blood            # LiveMemoryState & 4-channel readout
├── circuit_breaker.blood   # Two-pass Kahan-Parlett orthogonal CircuitBreaker
├── arbitrator.blood        # KAIST arbitrator, Sinkhorn mHC & RuleOperator trait
├── duplex.blood            # 80 ms full-duplex communication gate (w_1 > w_4)
├── syntax.blood            # Agglutinative (Turkish/English) clause & backchannel estimator
├── perception.blood        # Streaming text/audio/vision encoders & self-voice EchoTracker
├── trainable_phi.blood     # Trainable 2-layer residual MLP RuleOperator + BLAKE3 checkpoints
├── runtime.blood           # Linear std.sync.Channel<SensoryFrame> 80 ms full-duplex runtime
├── interlock.blood         # Linear ApprovedAction & single-use BLAKE3 interlock
├── persistence.blood       # BLAKE3-signed snapshots via std.sys.Fs / MemFs
├── cell.blood              # Integrated 6-stage CognitiveCell
├── safetensors.blood       # Pure-Blood SafeTensors F32 parser/serializer + BLAKE3 bundle verification
├── tokenizer.blood         # 7-script lossless UTF-8 MorphBPE tokenizer (`morphbpe-v1` JSON + BLAKE3)
├── quant.blood             # Per-channel symmetric INT8 (~3.73x) & FP32 row-major linear operators
├── codec_infer.blood       # 80 ms (12.5 Hz) 1D-Conv + 8-stage RFSQ streaming audio codec engine
├── vision_infer.blood      # True 1:1 Fovea + Area-Box Global + STC-Cacher DeltaCache + 2D-RoPE VisionEngine
├── lm_infer.blood          # StreamingVLM Attention-Sink KV-cache + 3-modality Sinkhorn mHC OmniLmEngine
├── agent_actions.blood     # Linear ApprovedAction BLAKE3(payload || nonce) agent action loop & TR/EN intent parser
├── voice_session.blood     # Unified 80 ms 3-modality FullDuplexVoiceSession, memory persistence & sleep consolidation
├── demo.blood              # Runnable live 3-act demo (`blood run`) & cross-language 3-modality bundle chat (`blood run -- DIR --int8`)
├── invariants_tests.blood  # 5 mathematical invariants + std.Tape property tests
├── scenarios_tests.blood   # 4 behavioral scenarios + cancellation + snapshot tests
├── phase2_tests.blood      # SIMD, syntax, linear ReadMap mmap & Channel runtime tests
├── phase4_tests.blood      # Multimodal perception, EchoTracker & TrainableRuleOperator SGD tests
├── phase8a_tests.blood     # MorphBPE, SafeTensors, RFSQ codec, INT8/KV-cache & FullDuplexVoiceSession tests
├── phase9_10_tests.blood   # 1:1 Fovea, Area-Box, STC-Cacher, Attention-Sink, 3-modality LM, linear BLAKE3 actions & sleep tests
└── stress_tests.blood      # Light & heavy adversarial numerical/interlock stress suite
```

---

## TODO

- [x] **Memory-Mapped Engram (`std.ReadMap`):** Zero-copy DRAM-offload $O(1)$ engram store with `BLAKE3` integrity verification (`mmap_engram.blood`).
- [x] **Bounded 80 ms Full-Duplex Runtime & Agglutinative Syntax (`std.sync.Channel`):** Stale-backlog dropping `DuplexRuntime` (`runtime.blood`) + Turkish/English syntactic turn-taking estimator (`syntax.blood`).
- [x] **SIMD Vectorization (`std.simd.f64x4`):** Vectorized dot products and episodic cosine scans (`simd_ops.blood`).
- [x] **Native Multimodal Encoders, Echo Suppression & Trainable $\Phi_\theta$:** `TextHashEncoder`, `AudioFrameEncoder` + `EchoTracker`, `VisionFrameEncoder` (`perception.blood`), and analytical SGD `TrainableRuleOperator` with `BLAKE3` checkpoints (`trainable_phi.blood`).
- [x] **Runnable 80 ms Live Telemetry CLI (`demo.blood`):** Single-command `blood run` 3-act full-duplex showcase.
- [x] **Native Multilingual Omni-LLM 80 ms KV-Cache + INT8 Inference Engine (`safetensors.blood`, `tokenizer.blood`, `quant.blood`, `codec_infer.blood`, `lm_infer.blood`, `voice_session.blood`):** Zero-dependency SafeTensors + `BLAKE3` bundle loader, 7-script lossless `MorphBPE`, 80 ms `RFSQ` streaming codec, `3.73×` per-channel `INT8` KV-cache `OmniLmEngine`, and `FullDuplexVoiceSession` with Per-Modality Constitutional Guard verified to 100% tick-for-tick parity against Rust `cognitive-infer`.
- [x] **Phases 9 / 9B / 10 — 3-Modality `1:1` Fovea Vision, Attention-Sink KV-Cache, Linear `BLAKE3` Agent Actions & Sleep Persistence (`vision_infer.blood`, `agent_actions.blood`, `lm_infer.blood`, `voice_session.blood`, `phase9_10_tests.blood`):** Exact `1:1` pixel-exact Fovea (`INF dB`) + Area-Box anti-aliased Global (`100%` 1 px UI line survival) + STC-Cacher `TemporalDeltaPatchCache` + 2D-RoPE `StreamingVisionEngine` (`vision.safetensors` + `BLAKE3`), *StreamingVLM* Attention-Sink KV-cache (`sink_tokens = 4`), 3-modality `step_tick_with_vision`, compile-time linear `ApprovedAction` agent action loop (`See -> Think -> BLAKE3 Consent -> Act`), cross-session `BLAKE3` online memory persistence + offline sleep consolidation, verified with 37/37 tests, 0 lint findings, and live Rust ↔ Blood 3-modality bundle parity.
- [ ] **GPU Compute Shaders (`pkg/gpu`):** Offload large-scale episodic scans, Sinkhorn-Knopp, and CMS updates to GPU compute shaders once Blood's `pkg/gpu` matures.
