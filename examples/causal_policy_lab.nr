// ============================================================================
//  NEURON Flagship Showcase: Causal, Temporal, Stateful & Epistemic Policy Lab
//  Zero external glue — all five verification & learning subsystems in .nr:
//    1. Backdoor & IDC estimation from confounded clinical cohort data
//    2. Pearl Layer-3 Counterfactual with outcome abduction
//    3. Tian-Shpitser ID: Bow graph (ID-Hedge refusal) vs Frontdoor mediator
//    4. Compile-time temporal offset algebra (0 -> -5 -> -3 -> .snapshot())
//    5. Stateful PolicyAdam with [Effect[Mut[self]]] & contextual `grad` param
//    6. Finite-sample Wald SE + Normal CDF confidence passed to Uncertain[Float]
// ============================================================================

import uncertainty

causal model ClinicalTrial:
  variables: [Severity, Treatment, Recovery]
  Severity -> Treatment: 0.85
  Severity -> Recovery: -0.70
  Treatment -> Recovery: 0.65

causal model HiddenConfounderTrial:
  variables: [Treatment, Recovery]
  Treatment -> Recovery: 0.5
  Treatment <-> Recovery: 0.8

causal model FrontdoorBiomarkerTrial:
  variables: [Treatment, Biomarker, Recovery]
  Treatment -> Biomarker: 0.85
  Biomarker -> Recovery: 0.75
  Treatment <-> Recovery: 0.7

// Stateful Adam optimizer with explicit [Effect[Mut[self]]] and contextual `grad` parameter
model PolicyAdam(lr: Float, beta1: Float, beta2: Float, eps: Float):
  m: Tensor[1, 3] = zeros(1, 3)
  v: Tensor[1, 3] = zeros(1, 3)
  steps: Int = 0

  fn step(self, w: Tensor[1, 3], grad: Tensor[1, 3]) -> Tensor[1, 3] [Effect[Mut[self]]]:
    self.steps = self.steps + 1
    let t = self.steps
    let new_m = self.m * self.beta1 + grad * (1.0 - self.beta1)
    let new_v = self.v * self.beta2 + (grad * grad) * (1.0 - self.beta2)
    self.m = new_m
    self.v = new_v
    let b1 = 1.0 - pow(self.beta1, t)
    let b2 = 1.0 - pow(self.beta2, t)
    let m_hat = new_m * (1.0 / b1)
    let v_hat = new_v * (1.0 / b2)
    return w - (m_hat / (sqrt(v_hat) + self.eps)) * self.lr

// Compile-time temporal offset algebra: 0 -> -5 -> -3 -> Tensor
fn encode_patient_window(history: Temporal[Tensor, 0]) -> Tensor:
  let lookback = history.shift(-5)
  let aligned = lookback.shift(2)
  return aligned.snapshot()

// Compute stratified Binomial ATE variance & one-sided Normal CDF P(ATE > 0)
fn compute_wald_ate_belief(rows: List[List[String]], ate_est: Float) -> Uncertain[Float]:
  let n_total = len(rows)
  let s0_t1_r1 = 0
  let s0_t1_n = 0
  let s0_t0_r1 = 0
  let s0_t0_n = 0
  let s1_t1_r1 = 0
  let s1_t1_n = 0
  let s1_t0_r1 = 0
  let s1_t0_n = 0

  for row in rows:
    let sev = row[0]
    let trt = row[1]
    let rec = row[2]
    if sev == "0":
      if trt == "1":
        s0_t1_n = s0_t1_n + 1
        if rec == "1":
          s0_t1_r1 = s0_t1_r1 + 1
      else:
        s0_t0_n = s0_t0_n + 1
        if rec == "1":
          s0_t0_r1 = s0_t0_r1 + 1
    else:
      if trt == "1":
        s1_t1_n = s1_t1_n + 1
        if rec == "1":
          s1_t1_r1 = s1_t1_r1 + 1
      else:
        s1_t0_n = s1_t0_n + 1
        if rec == "1":
          s1_t0_r1 = s1_t0_r1 + 1

  let w0 = to_float(s0_t1_n + s0_t0_n) / to_float(n_total)
  let w1 = to_float(s1_t1_n + s1_t0_n) / to_float(n_total)

  // Jeffreys-smoothed stratum proportions so zero-count cells still yield finite variance
  let p01 = (to_float(s0_t1_r1) + 0.5) / (to_float(s0_t1_n) + 1.0)
  let p00 = (to_float(s0_t0_r1) + 0.5) / (to_float(s0_t0_n) + 1.0)
  let p11 = (to_float(s1_t1_r1) + 0.5) / (to_float(s1_t1_n) + 1.0)
  let p10 = (to_float(s1_t0_r1) + 0.5) / (to_float(s1_t0_n) + 1.0)

  let v0 = (p01 * (1.0 - p01)) / to_float(s0_t1_n) + (p00 * (1.0 - p00)) / to_float(s0_t0_n)
  let v1 = (p11 * (1.0 - p11)) / to_float(s1_t1_n) + (p10 * (1.0 - p10)) / to_float(s1_t0_n)
  let se_ate = sqrt(w0 * w0 * v0 + w1 * w1 * v1)
  let z = ate_est / se_ate
  let p_positive = normal_cdf(z)
  return Uncertain(ate_est, se_ate, p_positive)

fn deploy_or_hold(belief: Uncertain[Float]) -> String:
  let conf = belief.confidence
  let val = belief.value
  if conf >= 0.95:
    if val > 0.10:
      return "APPROVE: Positive causal ATE verified at >= 95% statistical confidence."
  return "HOLD: Insufficient statistical evidence of positive causal uplift."

fn main():
  print("=================================================================")
  print("  NEURON CAUSAL, TEMPORAL & EPISTEMIC POLICY LAB")
  print("=================================================================")

  let cohort_rows = [
    ["0", "0", "0"],
    ["0", "0", "0"],
    ["0", "0", "1"],
    ["0", "0", "1"],
    ["0", "0", "1"],
    ["0", "1", "1"],
    ["0", "1", "1"],
    ["0", "1", "1"],
    ["1", "0", "0"],
    ["1", "0", "0"],
    ["1", "0", "0"],
    ["1", "0", "0"],
    ["1", "1", "0"],
    ["1", "1", "1"],
    ["1", "1", "1"],
    ["1", "1", "1"],
    ["1", "1", "0"],
    ["1", "1", "0"]
  ]

  let trial = ClinicalTrial()
  let cohort = causal_dataset(["Severity", "Treatment", "Recovery"], cohort_rows)

  let do_treat = trial.estimate_distribution(cohort, ["Recovery"], [["Treatment", "1"]], [])
  let do_ctrl  = trial.estimate_distribution(cohort, ["Recovery"], [["Treatment", "0"]], [])
  let severe_treat = trial.estimate_distribution(cohort, ["Recovery"], [["Treatment", "1"]], [["Severity", "1"]])

  print("1) Backdoor P(Recovery | do(Treatment=1)):")
  print("   Method:  " + do_treat.method)
  print("   Formula: " + do_treat.formula)
  print(do_treat.distribution)

  print("2) Backdoor P(Recovery | do(Treatment=0)):")
  print(do_ctrl.distribution)

  print("3) Stratified IDC P(Recovery | do(Treatment=1), Severity=1):")
  print("   Method:  " + severe_treat.method)
  print("   Formula: " + severe_treat.formula)
  print(severe_treat.distribution)

  // 2. Pearl Layer-3 Counterfactual including outcome abduction on Recovery
  let bias = trial.confounding_bias("Treatment", "Recovery", 1.0)
  let cf = trial.counterfactual([["Severity", 1.5], ["Treatment", 0.0], ["Recovery", -1.2]], [["Treatment", 1.0]], ["Recovery"])
  print("4) SCM Confounding Bias: " + str(bias))
  print("   Counterfactual (Severe, untreated, observed poor recovery=-1.2 -> do(Treatment=1)):")
  print(cf)

  // 3. Tian-Shpitser ID: Bow graph (unidentifiable hedge) vs Frontdoor mediator (identifiable)
  let bow = HiddenConfounderTrial()
  let bow_id = bow.identify(["Recovery"], ["Treatment"])
  print("5) Bow Graph ID Check (identifiable=" + str(bow_id.identifiable) + ", method=" + bow_id.method + "):")
  print("   " + bow_id.formula)

  let fd = FrontdoorBiomarkerTrial()
  let fd_id = fd.identify(["Recovery"], ["Treatment"])
  print("6) Frontdoor Graph ID Check (identifiable=" + str(fd_id.identifiable) + ", method=" + fd_id.method + "):")
  print("   " + fd_id.formula)

  // 4. Temporal-safe feature projection -> stateful PolicyAdam fit using tensor([[...]])
  let raw_hist: Temporal[Tensor, 0] = tensor([[0.6, 0.8, 0.4]])
  let x = encode_patient_window(raw_hist)
  let causal_ate = do_treat.distribution[1].probability - do_ctrl.distribution[1].probability
  let target = tensor([[causal_ate]])
  let w = tensor([[0.05, 0.05, 0.05]])
  let opt = PolicyAdam(lr = 0.08, beta1 = 0.9, beta2 = 0.999, eps = 0.00000001)

  let epoch = 0
  while epoch < 25:
    let pred = x @ transpose(w)
    let err = pred - target
    let step_grad = (err * x) * 2.0
    w = opt.step(w, step_grad)
    epoch = epoch + 1

  let final_pred = x @ transpose(w)
  print("7) Fitted PolicyAdam weights after " + str(opt.steps) + " stateful steps:")
  print(w)
  print("   Backdoor Causal ATE: " + str(causal_ate) + " | Temporal[-3] policy prediction: " + str(item(final_pred)))

  // 5. Finite-sample statistical confidence P(ATE > 0) = Phi(ATE / SE)
  let ate_belief = compute_wald_ate_belief(cohort_rows, causal_ate)
  let verdict = deploy_or_hold(ate_belief)
  print("8) Statistical ATE Belief: " + str(ate_belief))
  print("   Decision:               " + verdict)
