<p align="center">
  <h1 align="center">◈ NEURON</h1>
  <p align="center"><strong>A statically typed, natively differentiable language for verifiable ML &amp; causal systems.</strong></p>
  <p align="center">
    Compile-time temporal lookahead safety, Tian–Shpitser causal identification (<code>ID</code>/<code>IDC</code>),<br>
    effect-tracked mutability, tracked uncertainty, batched autograd, and a zero-dependency WebAssembly engine.
  </p>
</p>

> [!NOTE]
> **Status**: Active research &amp; engineering release. NEURON runs natively via bytecode VM, Cranelift JIT, AOT, and browser WebAssembly (`neuron-wasm`), and ships with [**PyCheck**](https://github.com/neuronlabs-ai/pycheck) (`pip install pycheck-neuron`) for scanning existing Python ML pipelines. See [`examples/causal_policy_lab.nr`](examples/causal_policy_lab.nr) and [`examples/transformer_train_demo.nr`](examples/transformer_train_demo.nr) for end-to-end verified runs.

<p align="center">
  <a href="https://neuron-lab.org">Live WASM Playground</a> •
  <a href="#why-neuron">Why NEURON?</a> •
  <a href="#academic-papers--formal-specifications">Papers</a> •
  <a href="#quickstart">Quickstart</a> •
  <a href="#language-tour">Language Tour</a> •
  <a href="#pycheck--python-ml-safety-analyzer">PyCheck Linter</a> •
  <a href="#execution-backends">Backends</a>
</p>

---

## Academic Papers & Formal Specifications

- **[NEURON: Compile-Time Prevention of Temporal, Causal, and Uncertainty Errors in ML Programs](paper/neuron_paper.md)** ([LaTeX Source](paper/neuron_paper.tex))  
  *The core system paper detailing language design, typing rules, compiler pipeline, GPU kernel fusion, and benchmark evaluations.*
- **[Formal Semantics and Metatheoretical Soundness of NEURON ($\lambda_{\text{neuron}}$)](paper/formal_semantics.md)** ([LaTeX Source](paper/formal_semantics.tex))  
  *Complete mathematical formalization of the core calculus: labeled operational semantics, store validity, Read Horizon Boundedness Lemma, Temporal Non-Interference Theorem, and Causal Mode Soundness.*
- **[NEURON: Architectural Overview, Type Safety Foundations, and Compiler Engine](paper/neuron_overview.md)** ([LaTeX Source](paper/neuron_overview.tex))  
  *Comprehensive architectural tour, type safety foundations, empirical machine unlearning (`forget()`) with audit certificates, and multi-target compiler toolchain.*

---

## Why NEURON?

Existing ML frameworks bolt differentiation and safety onto Python as runtime libraries. When things break — whether it's a silent dimension mismatch, a $100M lookahead bias leak, or an inability to legally prove model unlearning — they fail silently in production.

**NEURON compiles temporal safety, causal identification, uncertainty tracking, effect mutability, and neural training into one language — no Python/PyTorch glue required.**

```python
// Verified batched [B, S, d_model] Pre-Norm Causal Transformer in pure NEURON
model CausalTransformer(d_model: Int, d_ff: Int):
  ln1_gamma: Tensor[1, d_model] = ones(1, d_model)
  ln1_beta: Tensor[1, d_model] = zeros(1, d_model)
  wq: Tensor[d_model, d_model] = glorot(d_model, d_model)
  wk: Tensor[d_model, d_model] = glorot(d_model, d_model)
  wv: Tensor[d_model, d_model] = glorot(d_model, d_model)
  wo: Tensor[d_model, d_model] = glorot(d_model, d_model)
  ff_w1: Tensor[d_model, d_ff] = glorot(d_model, d_ff)
  ff_w2: Tensor[d_ff, d_model] = glorot(d_ff, d_model)

  fn forward(self, x: Tensor[B, S, d_model]) -> Tensor[B, S, d_model]:
    let m = x.mean(-1)
    let c = x - m
    let ln1 = (c / sqrt((c * c).mean(-1) + 1e-5)) * self.ln1_gamma + self.ln1_beta
    let q = ln1 @ self.wq
    let k = ln1 @ self.wk
    let v = ln1 @ self.wv
    let scores = causal_mask((q @ transpose(k, -2, -1)) * (1.0 / sqrt(self.d_model * 1.0)))
    let h1 = x + ((softmax(scores) @ v) @ self.wo)
    return h1 + (gelu(h1 @ self.ff_w1) @ self.ff_w2)

  fn train_step(self, x: Tensor[B, S, d_model], target: Tensor[B, S, d_model]) -> Tensor [Effect[Mut[self]]]:
    let loss = mse(self.forward(x), target)
    update self by adam(grad(loss), lr=0.05)
    return loss
```

Runs identically via `neuronc run examples/transformer_train_demo.nr` (MSE loss `1.1503 -> 0.0065`) and in the client-side WebAssembly engine (`1.8714 -> 0.0061`).

---

## What Makes NEURON Different

| Feature | Python / PyTorch / DoWhy | NEURON |
|---|---|---|
| **Gradients & Effects** | Untracked `.backward()` + arbitrary in-place mutation | **Reverse-mode `GradTape` (`grad()`, `hessian()`, HVP) + compile-time `[Effect[Mut[self]]]` checking** |
| **Temporal Data Leakage** | Silent runtime failure (inflated backtest metrics) | **Compile-time checks (`error[TemporalLeak]`)** across directions and signed step offsets (`-5 + 2 = -3`) |
| **Causality & Identifiability** | Separate libraries (`DoWhy`) checked manually | **First-class `causal model` + Tian–Shpitser `ID`/`IDC` (with `ID-Hedge` refusal) & counterfactuals** |
| **Machine Unlearning** | Ad-hoc retraining | **Built-in `forget()` / `forget_fact()`** with `ForgetCertificate` bounds |
| **Uncertainty** | Manual propagation; raw floats look identical | **`Uncertain[T]` type** with `UncertaintyIgnored` warnings when `.confidence` is bypassed |
| **Execution Targets** | Python host runtime required | **Rust VM, Cranelift JIT, Native AOT, Client-Side WASM (+ CUDA / Triton kernel codegen)** |

---

## Quickstart

### 1. Build from Source (Rust 1.70+)

```bash
git clone https://github.com/neuronlabs-ai/neuron-lang
cd neuron-lang
cargo build --release
```

The `neuronc` compiler binary will be at `target/release/neuronc`.

### 2. Run Interactive REPL Terminal

```bash
neuronc repl
```

```
  ╔══════════════════════════════════════════════════╗
  ║   ◈ NEURON  Interactive Terminal                 ║
  ║   v1.0.0 — The AI-Native Programming Language    ║
  ╚══════════════════════════════════════════════════╝

  nr │ randn(3, 3)
  Tensor[3, 3]

  nr │ softmax(randn(1, 5))
  [0.0462, 0.5159, 0.0513, 0.1799, 0.2066]

  nr │ :load examples/causal_policy_lab.nr
  ✓ Loaded and executed examples/causal_policy_lab.nr
```

### 3. Launch Desktop Terminal / Web IDE

NEURON comes with a standalone Web IDE powered by client-side WebAssembly:

```bash
python run_desktop.py
```
Opens `http://localhost:8080/desktop/` with syntax highlighting, live execution, and built-in examples.

---

## Language Tour

### 1. Compile-Time Temporal Safety (Lookahead Bias Prevention)

In time-series forecasting and sequence modeling, lookahead bias is fatal. NEURON's type checker verifies temporal data flow at compile time:

```python
fn predict_signal(prices: Temporal[Tensor, past_to_future]) -> Temporal[Tensor, -20]:
  let features = prices.before(20)
  let w = glorot(20, 1)
  return features @ w

fn backtest_with_leak(prices: Temporal[Tensor, past_to_future]) -> Temporal[Tensor, -20]:
  let future_prices = prices.after(1)   // Peek 1 step into the future (+1)
  return predict_signal(future_prices)  // COMPILE ERROR: TemporalLeak (+1 > 0)
```

```text
error[TemporalLeak]: Temporal offset violation: data has future offset +1 (crosses 1 step(s) into future), but context requires offset <= 0
  --> examples/demo_million_dollar_bug.nr:23:10
23 |   return predict_signal(future_prices)
              ^^^^^^^^^^^^^^
  expected: offset <= 0
  got:      offset +1
  help: Use .lag(1) or .shift(-1) to restrict temporal data to the past
```

#### Offset-Based Temporal Algebra & Multi-Horizon Alignment (§3.1.1)

NEURON also tracks exact signed integer step horizons with compile-time algebraic composition (see [`examples/causal_policy_lab.nr`](examples/causal_policy_lab.nr)):

```python
fn encode_patient_window(history: Temporal[Tensor, 0]) -> Tensor:
  let lookback = history.shift(-5)   // Temporal[Tensor, -5]
  let aligned = lookback.shift(2)    // Temporal[Tensor, -3]
  return aligned.snapshot()          // PASS: offset -3 <= 0 -> Tensor

// Unsafe crossing into future: 0 -> -5 -> +1
fn bad_window(history: Temporal[Tensor, 0]) -> Tensor:
  let crossed = history.shift(-5).shift(6)
  return crossed.snapshot()          // COMPILE ERROR: TemporalLeak (+1 > 0)
```

---

### 2. Machine Unlearning (`forget()`) with Verifiable Certificates

Erase specific training data representations from model weights on command:

```python
// Erase copyrighted or sensitive dataset using Fisher Scrubbing or Gradient Ascent
let cert = forget(model, sensitive_data, "FisherScrubbing", 0.5)
print(cert)
```

**Output on a 120,832-parameter Transformer:**
```text
<ForgetCertificate>
  certificate_id:          CERT-75A0D2BFBE344562
  method:                  FisherScrubbing
  strength:                0.500000
  params_modified:         120832
  task_alignment_before:   0.991036
  task_alignment_after:    0.990978
  forgotten_loss_before:   0.008964
  forgotten_loss_after:    0.009022
  bounds_satisfied:        true
  forgetting_successful:   true
```

---

### 3. Causal Inference (Observation vs. Intervention)

NEURON distinguishes associational observation from Pearl's interventional $do$-calculus at the type level, preventing confounding bias:

```python
model TreatmentModel:
  x: Tensor[10, 1] = randn(10, 1)

fn evaluate_treatment(m: TreatmentModel):
  let obs: Causal[Tensor, "observed"] = m.observe()
  let act: Causal[Tensor, "intervened"] = m.intervene()

  # Type system strictly prevents mixed-mode arithmetic without identification:
  # let invalid = act - obs   # COMPILE ERROR: CausalTypeMismatch ("intervened" vs "observed")

  # Explicit extraction under verified do-calculus identification:
  let ate = act.extract() - obs.extract()
  return ate
```

---

### 4. Uncertainty Propagation

```python
fn prescribe_dosage(patient_weight: Uncertain[Float]) -> Uncertain[Float]:
  let dose = patient_weight * 0.12  // Uncertainty automatically propagates
  return dose
```

---

## PyCheck — Python ML Safety Analyzer

NEURON ships with **PyCheck** (`pycheck-neuron` on PyPI), an AST static analyzer and 2-pass data flow & provenance engine that scans **existing Python ML & quant code** for temporal leaks, causal confusion, and uncertainty bugs:

```bash
pip install pycheck-neuron
pycheck examples/leaky_transformer_pipeline.py
```

```text
=================================================================
  PyCheck — Python ML Safety Analyzer
  Scanning: leaky_transformer_pipeline.py
  Rules: 37 active + Data Flow & Provenance Engine
=================================================================

  ERROR[T001]: .shift(-1) accesses data 1 rows INTO THE FUTURE
  ERROR[T014]: .diff(-5) computes difference using future data
  ERROR[T010]: .fit_transform() on full dataset leaks test statistics into training
  ERROR[T012]: KFold() shuffles time-series data across folds, leaking future into training

  Summary: 4 error(s), 0 warning(s)
  Note: Heuristic findings include [confidence: medium] caveats for context review.
```

- **37 Static AST Rules**: 22 Temporal (`T001`–`T022`), 7 Causal (`C001`–`C007`), 6 Uncertainty (`U001`–`U006`), 2 Data Quality (`D002`–`D003`) — covering `pandas`, Polars, PyTorch, JAX, scikit-learn, and FreqAI conventions.
- **AST Data Provenance & Flow Engine (`F001`, `F002`, `L001`)**: Tracks partition lineage across splits, aliases, cross-file module boundaries, container keys (`data_dictionary["train_features"]`), and concatenation (`X_train = pd.concat([X_train, X_test])`), while flagging heuristic checks with `[confidence: medium]` + `[Caution]` review notes.
- **Unified CLI (`neuronc pycheck`) & Suppress Annotations**: `neuronc pycheck` delegates directly to installed `pycheck-neuron` (`v1.2.3+`, with bundled fallback), supporting `.py`/`.ipynb`/directories, SARIF v2.1.0, GitLab Code Quality, JSON, HTML audit reports, and inline comments (`# pycheck: ignore[RULE_ID] reason: ...`).
- **VS Code Extension**: Real-time inline red/yellow squiggles on temporal leaks as you write Python.

---

## Execution Backends

NEURON compiles a single Intermediate Representation (IR) across multiple execution targets and developer tools:

```bash
neuronc run       file.nr   # 1. Stack-based VM Interpreter with autograd tape (--f32 / --f64)
neuronc jit       file.nr   # 2. Dual-tier JIT: in-memory Cranelift JIT + cached IR-to-Rust rustc JIT
neuronc aot       file.nr   # 3. Ahead-Of-Time standalone native binary (.exe / ELF)
wasm-pack build   wasm/     # 4. In-browser WebAssembly target (+ CUDA NVRTC / OpenAI Triton GPU codegen)
```

---

## Language Ergonomics & Compiler Features

- **Control Flow & Indexing**: Multi-argument `range(stop)` / `range(start, stop, step)`, negative list & tensor indexing (`arr[-1]`), and dynamic variable slicing (`arr[i:j]`).
- **Strings & Aggregations**: Built-in `str()` conversion, automatic string concatenation (`"val=" + 42`), and free-standing or method reductions (`sum()`, `mean()`, `min()`, `max()`) on lists and tensors.
- **Modules & Math**: Unaliased bare imports (`import math`), higher-order automatic differentiation (`grad`, `hessian`, Hessian-vector products), and Tian-Shpitser `ID`/`IDC` causal identification in `neuron-runtime`.

---

## 6-Pass Compiler Optimizer

NEURON includes an enterprise-grade IR optimization pipeline:

1. **Constant Folding**: Evaluates constant tensor and scalar sub-trees at compile time.
2. **Algebraic Simplification**: Identity elimination ($X + 0 \to X$, $X \times 1 \to X$, $X \times 0 \to 0$).
3. **Common Subexpression Elimination (CSE)**: Eliminates redundant matrix multiplications and tensor passes.
4. **Dead Code Elimination (DCE)**: Prunes unreferenced IR nodes and side-effect-free instructions.
5. **Loop-Invariant Code Motion (LICM)**: Hoists static loop expressions outside loop bodies.
6. **Tensor Operator Fusion**: Fuses element-wise chains (e.g. `relu(matmul(x, w) + b)`) to minimize memory allocation and feed NVRTC/Triton GPU kernels.

---

## Standard Library (17 Modules)

```
stdlib/
├── agi.nr                 # Working memory, episodic memory, planning primitives
├── causal.nr              # Causal graphs, observe, intervene, counterfactuals
├── causal_ml.nr           # Causal ML estimators and structural learners
├── curvature.nr           # Second-order curvature, Hessian, and Newton steps
├── data.nr                # DataLoader, Dataset, sequence batching
├── distributions.nr       # Gaussian, Bernoulli, Dirichlet, Categorical sampling
├── finance.nr             # Quantitative finance & time-series risk helpers
├── math.nr                # Scalar and numerical math routines
├── nn.nr                  # Linear, LayerNorm, RMSNorm, MultiHeadAttention, Transformer
├── optim.nr               # Adam, SGD, AdamW, learning rate schedulers
├── physics.nr             # Symplectic integrators and physics operators
├── probability.nr         # Probability distributions and divergence helpers
├── reversible_evidence.nr # Reversible evidence accumulation utilities
├── rl.nr                  # PPO, DQN, GAE, replay buffers
├── timeseries.nr          # Safe causal lag/rolling primitives
├── uncertainty.nr         # Calibrated uncertainty intervals and checks
└── unlearning.nr          # Fisher Scrubbing, Gradient Ascent, Task Negation helpers
```

---

## Verification & Testing

NEURON is backed by a multi-tier test suite:

```bash
# Run all end-to-end example verifications
powershell -ExecutionPolicy Bypass -File .\test_all.ps1

# Run core Rust workspace test suite
cargo test --workspace

# Run PyCheck test suite
cd pycheck && pytest
```

| Test Suite | Total Tests | Result |
|---|---|---|
| **Core Rust Workspace Suite** (`neuron-compiler`, `neuron-runtime`, `neuron-wasm` across 30 targets) | 218 tests | **218/218 PASS** |
| **PyCheck Linter Test Suite** | 385 test cases | **384 PASS, 1 XFAIL** |
| **Standard Library Static Check** (`stdlib/*.nr`) | 17 modules | **17/17 PASS** |
| **Endurance Suite** | 100,000 iterations | **0 memory leaks, 0 NaN** |
| **Property Tests (VM == JIT parity)** | 100 random programs | **100% Parity** |

---

## Tools & Integrations

- **`tools/py2nr.py`**: Experimental Python → `.nr` input helper for tensor scripts.
- **`editors/vscode`**: Language Server Protocol (LSP) client for `.nr` syntax, diagnostics, and hover types.
- **`pycheck/pycheck-vscode`**: VS Code extension for Python ML safety diagnostics.
- **`desktop/`**: Standalone browser IDE with WebAssembly runtime.

---

## License & Commercial Inquiries

NEURON is licensed under the [Community and Commercial Enterprise License (BSL 1.1)](LICENSE).
- **Free for non-commercial research, education, and evaluation.**
- **Production use, live algorithmic trading, and commercial cloud hosting require an enterprise commercial license.**

For commercial enterprise licensing, hedge fund execution licenses, compliance audit certificates, or custom AOT hardware backends, contact: **`licensing@neuron-lab.org`** | **`sales@neuron-lab.org`**.

---

<p align="center">
  <strong>NEURON</strong> — <em>Because the language you think in shapes the intelligence you create.</em>
</p>
