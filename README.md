# consider-blood

**The [Blood](https://github.com/anomalyco/blood) language implementation of the [`consider`](https://github.com/Alyhnte/consider) hybrid cognitive memory & full-duplex 80 ms agent core.**

Built natively for Blood `0.0.24`, leveraging Blood's compile-time ownership, **linear types**, **effect/service injection**, **built-in `std.hash.Blake3` + constant-time `std.crypto.ct_eq`**, and **native `std.Tape` property-based testing**:

- **Sealed Immutable Constitution (`constitution.blood`):** `ConstitutionalCore` stores all fields as `priv` with zero `mut` methods; `CognitiveCell.constitution` returns a read-only `view` that online learning can never mutate.
- **True Linear Capability Tokens (`interlock.blood`):** `ApprovedAction` is a `pub linear struct` sealed to `consider_blood.interlock`—the Blood compiler rejects any code path that drops an authorized action without explicitly consuming it via `ApprovedAction.consume(move action)`, gated by single-use `BLAKE3(payload || nonce)`.
- **Four-Channel Hybrid Memory & Consolidation:** $O(1)$ LSH static base (`engram.blood`), uncertainty-aware `k-WTA` episodic slots & HeLa-Mem neighbor-enriched consolidation (`episodic.blood`), Hope CMS + MIRAS-YAAD Huber-delta + RWKV-7 intuition matrices (`cms_matrix.blood`), clamp-free $[0, 1]$ zero-diagonal sparse CSR Hebbian graph (`hebbian.blood`), and head-wise symmetric familiarity tracking (`familiarity.blood`).
- **Kahan-Parlett Orthogonal Circuit Breaker & 80 ms Full-Duplex Gate:** Two-pass modified Gram-Schmidt with relative collinearity guard (`circuit_breaker.blood`) paired with a $w_1 > w_4$ politeness/emergency gate (`duplex.blood`) and zero-`exp` linear-scaling + damped-Newton Sinkhorn-Knopp mHC working memory (`math.blood`, `arbitrator.blood`).
- **Service-Injected Tamper-Evident Persistence (`persistence.blood`):** `BLAKE3`-signed online memory snapshots using Blood's `needs { std.sys.Fs }` service (testable in-memory under `provide { std.sys.MemFs }`), deliberately excluding `ConstitutionalCore`.

---

## Quickstart

Requires [Blood](https://github.com/anomalyco/blood) (`v0.0.24+`):

```bash
# Type-check & lint (0 findings)
blood check
blood lint

# Run all 17 pure invariants, std.Tape property tests, scenarios, and light/heavy stress tests on the VM
blood test --engine vm -k "invariant" -k "stress" -k "scenario 1" -k "scenario 2" -k "scenario 3" -k "scenario 4" -k "scenario 5:" -k "scenario 6:"

# Run the complete suite including native host-effect tests (std.tasks.CancelSource & std.sys.MemFs) with Clang 16+
blood test --all-reaching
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
├── engram.blood            # O(1) LSH StaticEngramStore & builder
├── episodic.blood          # Uncertainty-aware k-WTA & HeLa-Mem consolidation
├── cms_matrix.blood        # Hope CMS + MIRAS-YAAD Huber + RWKV-7
├── hebbian.blood           # Clamp-free [0,1] zero-diagonal CSR graph
├── familiarity.blood       # Head-wise symmetric familiarity tracker (C_t, nu_t)
├── memory.blood            # LiveMemoryState & 4-channel readout
├── circuit_breaker.blood   # Two-pass Kahan-Parlett orthogonal CircuitBreaker
├── arbitrator.blood        # KAIST arbitrator, Sinkhorn mHC & RuleOperator trait
├── duplex.blood            # 80 ms full-duplex communication gate (w_1 > w_4)
├── interlock.blood         # Linear ApprovedAction & single-use BLAKE3 interlock
├── persistence.blood       # BLAKE3-signed snapshots via std.sys.Fs / MemFs
├── cell.blood              # Integrated 6-stage CognitiveCell
├── invariants_tests.blood  # 5 mathematical invariants + std.Tape property tests
├── scenarios_tests.blood   # 4 behavioral scenarios + cancellation + snapshot tests
└── stress_tests.blood      # Light & heavy adversarial numerical/interlock stress suite
```

---

## TODO

- [ ] **Memory-Mapped Engram (`std.ReadMap`):** Port DRAM-offload $O(1)$ engram lookups onto Blood's linear `std.ReadMap` (`std.sys.Fs.mmap_ro_os`).
- [ ] **Structured Concurrency 80 ms Runtime (`std.tasks`):** Non-blocking full-duplex actor loop using `scope`, `race`, `Channel<T>`, and `Tasks.Deterministic` simulation tests.
- [ ] **SIMD & GPU Acceleration (`std.simd` / `pkg/gpu`):** Vectorize episodic cosine scans and fused CMS Huber-delta updates.
- [ ] **Native Multimodal Encoders & Trained $\Phi_\theta$:** Streaming audio/vision capture and learned latent rule operators.
