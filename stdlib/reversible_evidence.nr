// Reversible Causal Evidence Core
//
// Every estimate is recomputed from the currently active source registry.
// Source effects are assumed independent within a study; between-study
// heterogeneity is estimated with the DerSimonian-Laird random-effects rule.
// Inputs are study-level effect summaries and variances, not raw observations.

fn shift_outcomes(values: List[Float], delta: Float) -> List[Float]:
  let shifted = []
  for i in range(len(values)):
    let shifted = shifted + [values[i] + delta]
  return shifted

fn difference_in_means(treatment: List[Float], control: List[Float]) -> List[Float]:
  // Returns [mean(treatment)-mean(control), sampling variance, total N].
  // Requires independent arms with randomized assignment or exchangeability.
  // For observational data, register an adjusted estimate and its variance.
  // The variance is s_t^2/n_t + s_c^2/n_c; each arm needs at least 2 rows.
  let n_t = len(treatment)
  let n_c = len(control)
  if n_t < 2 or n_c < 2:
    return [0.0, 999.0, 0.0]

  let sum_t = 0.0
  let sum_c = 0.0
  for i in range(n_t):
    let sum_t = sum_t + treatment[i]
  for i in range(n_c):
    let sum_c = sum_c + control[i]
  let mean_t = sum_t / (n_t * 1.0)
  let mean_c = sum_c / (n_c * 1.0)

  let ss_t = 0.0
  let ss_c = 0.0
  for i in range(n_t):
    let delta_t = treatment[i] - mean_t
    let ss_t = ss_t + delta_t * delta_t
  for i in range(n_c):
    let delta_c = control[i] - mean_c
    let ss_c = ss_c + delta_c * delta_c

  let variance_t = ss_t / ((n_t - 1) * 1.0)
  let variance_c = ss_c / ((n_c - 1) * 1.0)
  let sampling_variance = variance_t / (n_t * 1.0) + variance_c / (n_c * 1.0)
  return [mean_t - mean_c, sampling_variance, (n_t + n_c) * 1.0]

fn summarize_claim(
    effects: List[Float],
    variances: List[Float],
    active: List[Float],
    depends_on: List[Float]
) -> List[Float]:
  let n = len(effects)
  if len(variances) != n or len(active) != n or len(depends_on) != n:
    return [0.0, 999.0, 0.0, 0.0, 0.0]

  let selected_effects = []
  let selected_variances = []
  for i in range(n):
    if active[i] > 0.5 and depends_on[i] > 0.5 and variances[i] > 0.0:
      let selected_effects = selected_effects + [effects[i]]
      let selected_variances = selected_variances + [variances[i]]

  let k = len(selected_effects)
  if k == 0:
    return [0.0, 999.0, 0.0, 0.0, 0.0]

  let fixed_num = 0.0
  let fixed_den = 0.0
  let fixed_weight_sq = 0.0
  for i in range(k):
    let weight = 1.0 / selected_variances[i]
    let fixed_num = fixed_num + weight * selected_effects[i]
    let fixed_den = fixed_den + weight
    let fixed_weight_sq = fixed_weight_sq + weight * weight

  let fixed_mean = fixed_num / fixed_den
  let q = 0.0
  for i in range(k):
    let delta = selected_effects[i] - fixed_mean
    let q = q + delta * delta / selected_variances[i]

  let tau_sq = 0.0
  if k > 1:
    let c = fixed_den - fixed_weight_sq / fixed_den
    if c > 1e-12 and q > (k - 1):
      let tau_sq = (q - (k - 1)) / c

  let random_num = 0.0
  let random_den = 0.0
  for i in range(k):
    let weight = 1.0 / (selected_variances[i] + tau_sq)
    let random_num = random_num + weight * selected_effects[i]
    let random_den = random_den + weight

  let mean = random_num / random_den
  let standard_error = sqrt(1.0 / random_den)
  return [mean, standard_error, k * 1.0, tau_sq, q]

fn revoke_source(active: List[Float], source_index: Int) -> List[Float]:
  let updated = []
  for i in range(len(active)):
    if i == source_index:
      let updated = updated + [0.0]
    else:
      let updated = updated + [active[i]]
  return updated

fn claims_affected_by_source(dependencies: List[List[Float]], source_index: Int) -> List[Int]:
  let affected = []
  for claim_index in range(len(dependencies)):
    let row = dependencies[claim_index]
    if source_index >= 0 and source_index < len(row) and row[source_index] > 0.5:
      let affected = affected + [claim_index]
  return affected

fn select_experiment_by_uncertainty(
    uncertainty_scores: List[Float],
    identifiable: List[Float]
) -> Int:
  // Caller supplies comparable, preferably dimensionless uncertainty scores.
  // This priority heuristic is not formal expected information gain.
  // Ties resolve to the first claim.
  if len(uncertainty_scores) != len(identifiable) or len(uncertainty_scores) == 0:
    return -1
  let best_index = -1
  let best_uncertainty = -1.0
  for i in range(len(uncertainty_scores)):
    if identifiable[i] > 0.5 and uncertainty_scores[i] < 999.0 and uncertainty_scores[i] > best_uncertainty:
      let best_index = i
      let best_uncertainty = uncertainty_scores[i]
  return best_index

fn authorize_benefit(summary: List[Float], identifiable: Float, min_sources: Int) -> Int:
  // Conservative small-study gate: require the requested number of independent
  // sources, an identifiable estimand, and a t-style interval below zero.
  // This is a simple guard, not a calibrated regulatory confidence procedure.
  if len(summary) < 3 or identifiable < 0.5:
    return 0
  let mean = summary[0]
  let standard_error = summary[1]
  let source_count = summary[2]
  if source_count < min_sources * 1.0:
    return 0
  let critical = 1.96
  if source_count < 10.0:
    let critical = 2.306
  if source_count < 9.0:
    let critical = 2.365
  if source_count < 8.0:
    let critical = 2.447
  if source_count < 7.0:
    let critical = 2.571
  if source_count < 6.0:
    let critical = 2.776
  if source_count < 5.0:
    let critical = 3.182
  if source_count < 4.0:
    let critical = 4.303
  if source_count < 3.0:
    let critical = 12.706
  if mean + critical * standard_error < 0.0:
    return 1
  return 0

agent CausalEvidenceLedger:
  source_names: List[String] = []
  source_provenance: List[String] = []
  active_sources: List[Float] = []
  claim_names: List[String] = []
  effects_by_claim: List[List[Float]] = []
  variances_by_claim: List[List[Float]] = []
  dependencies_by_claim: List[List[Float]] = []
  audit_events: List[String] = []

  fn add_source(self, name: String, provenance: String) -> Int [Effect[Mut[self]]]:
    // Freeze the source set after the first claim so existing dependency rows
    // cannot silently become misaligned with the registry.
    if len(self.claim_names) > 0:
      return -1
    for existing_name in self.source_names:
      if existing_name == name:
        return -1
    for existing_provenance in self.source_provenance:
      if existing_provenance == provenance:
        return -1
    let source_index = len(self.source_names)
    let self.source_names = self.source_names + [name]
    let self.source_provenance = self.source_provenance + [provenance]
    let self.active_sources = self.active_sources + [1.0]
    let self.audit_events = self.audit_events + ["REGISTER SOURCE: " + name + " | " + provenance]
    return source_index

  fn add_claim(
      self,
      name: String,
      effects: List[Float],
      variances: List[Float],
      dependencies: List[Float]
  ) -> Int [Effect[Mut[self]]]:
    let source_count = len(self.source_names)
    if len(effects) != source_count:
      return -1
    if len(variances) != source_count or len(dependencies) != source_count:
      return -1
    for existing_name in self.claim_names:
      if existing_name == name:
        return -1
    for i in range(source_count):
      if dependencies[i] < 0.0 or dependencies[i] > 1.0:
        return -1
      if dependencies[i] > 0.5 and variances[i] <= 0.0:
        return -1
    let claim_index = len(self.claim_names)
    let self.claim_names = self.claim_names + [name]
    let self.effects_by_claim = self.effects_by_claim + [effects]
    let self.variances_by_claim = self.variances_by_claim + [variances]
    let self.dependencies_by_claim = self.dependencies_by_claim + [dependencies]
    let self.audit_events = self.audit_events + ["REGISTER CLAIM: " + name]
    return claim_index

  fn recompute(
      self,
      effects: List[Float],
      variances: List[Float],
      depends_on: List[Float]
  ) -> List[Float]:
    let n = len(effects)
    if len(variances) != n or len(self.active_sources) != n or len(depends_on) != n:
      return [0.0, 999.0, 0.0, 0.0, 0.0]

    let selected_effects = []
    let selected_variances = []
    for i in range(n):
      if self.active_sources[i] > 0.5 and depends_on[i] > 0.5 and variances[i] > 0.0:
        let selected_effects = selected_effects + [effects[i]]
        let selected_variances = selected_variances + [variances[i]]

    let k = len(selected_effects)
    if k == 0:
      return [0.0, 999.0, 0.0, 0.0, 0.0]

    let fixed_num = 0.0
    let fixed_den = 0.0
    let fixed_weight_sq = 0.0
    for i in range(k):
      let weight = 1.0 / selected_variances[i]
      let fixed_num = fixed_num + weight * selected_effects[i]
      let fixed_den = fixed_den + weight
      let fixed_weight_sq = fixed_weight_sq + weight * weight

    let fixed_mean = fixed_num / fixed_den
    let q = 0.0
    for i in range(k):
      let delta = selected_effects[i] - fixed_mean
      let q = q + delta * delta / selected_variances[i]

    let tau_sq = 0.0
    if k > 1:
      let c = fixed_den - fixed_weight_sq / fixed_den
      if c > 1e-12 and q > (k - 1):
        let tau_sq = (q - (k - 1)) / c

    let random_num = 0.0
    let random_den = 0.0
    for i in range(k):
      let weight = 1.0 / (selected_variances[i] + tau_sq)
      let random_num = random_num + weight * selected_effects[i]
      let random_den = random_den + weight

    let mean = random_num / random_den
    let standard_error = sqrt(1.0 / random_den)
    return [mean, standard_error, k * 1.0, tau_sq, q]

  fn revoke(self, source_index: Int, reason: String) -> Int [Effect[Mut[self]]]:
    if source_index < 0:
      return 0
    if source_index >= len(self.source_names):
      return 0
    if self.active_sources[source_index] < 0.5:
      return 0
    let source_name = self.source_names[source_index]
    let updated_active = []
    for i in range(len(self.active_sources)):
      if i == source_index:
        let updated_active = updated_active + [0.0]
      else:
        let updated_active = updated_active + [self.active_sources[i]]
    let self.active_sources = updated_active
    let affected = self.affected_claims(source_index)
    let self.audit_events = self.audit_events + ["REVOKE SOURCE: " + source_name + " | " + reason]
    for claim_index in affected:
      let claim_name = self.claim_names[claim_index]
      let self.audit_events = self.audit_events + ["INVALIDATE CLAIM: " + claim_name]
      let refreshed = self.recompute(
        self.effects_by_claim[claim_index],
        self.variances_by_claim[claim_index],
        self.dependencies_by_claim[claim_index]
      )
      let self.audit_events = self.audit_events + ["RECOMPUTE CLAIM: " + claim_name]
    return len(affected)

  fn summary(self, claim_index: Int) -> List[Float]:
    if claim_index < 0:
      return [0.0, 999.0, 0.0, 0.0, 0.0]
    if claim_index >= len(self.claim_names):
      return [0.0, 999.0, 0.0, 0.0, 0.0]
    return self.recompute(
      self.effects_by_claim[claim_index],
      self.variances_by_claim[claim_index],
      self.dependencies_by_claim[claim_index]
    )

  fn affected_claims(self, source_index: Int) -> List[Int]:
    let affected = []
    for claim_index in range(len(self.dependencies_by_claim)):
      let dependencies = self.dependencies_by_claim[claim_index]
      if source_index >= 0 and source_index < len(dependencies):
        if dependencies[source_index] > 0.5:
          let affected = affected + [claim_index]
    return affected

  fn sources(self) -> List[String]:
    return self.source_names

  fn claims(self) -> List[String]:
    return self.claim_names

  fn audit(self) -> List[String]:
    return self.audit_events
