// ═══════════════════════════════════════════════════════════════════
//  stdlib/optim.nr — NEURON Optimizer Standard Library
//  Complete optimizer implementations with learning rate schedulers.
// ═══════════════════════════════════════════════════════════════════

// ─────────────────────────────────────────────
//  Optimizers
// ─────────────────────────────────────────────

model SGDOptimizer(lr: Float, momentum: Float, weight_decay: Float):
  velocity: Tensor[1, 1] = zeros(1, 1)
  step_count: Int = 0

  fn step(self, params: Tensor[N, D], grads: Tensor[N, D]) -> Tensor[N, D] [Effect[Mut[self]]]:
    // SGD with momentum and weight decay:
    // v_t = momentum * v_{t-1} + grad + weight_decay * params
    // params = params - lr * v_t
    if self.step_count == 0:
      self.velocity = grads * 0.0
    self.step_count = self.step_count + 1
    let wd_term = params * self.weight_decay
    let grad_with_wd = grads + wd_term
    let new_velocity = self.velocity * self.momentum + grad_with_wd
    self.velocity = new_velocity
    let updated_params = params - new_velocity * self.lr
    return updated_params

model AdamOptimizer(lr: Float, beta1: Float, beta2: Float, eps: Float, weight_decay: Float):
  m: Tensor[1, 1] = zeros(1, 1)  // First moment estimate
  v: Tensor[1, 1] = zeros(1, 1)  // Second moment estimate
  step_count: Int = 0

  fn step(self, params: Tensor[N, D], grads: Tensor[N, D]) -> Tensor[N, D] [Effect[Mut[self]]]:
    // Adam (Kingma & Ba 2015) with L2 decay, true sqrt(v_hat), and pow(beta, t) bias correction
    if self.step_count == 0:
      self.m = grads * 0.0
      self.v = grads * 0.0
    let t = self.step_count + 1
    self.step_count = t
    let eff_grads = grads + params * self.weight_decay
    let new_m = self.m * self.beta1 + eff_grads * (1.0 - self.beta1)
    let new_v = self.v * self.beta2 + eff_grads * eff_grads * (1.0 - self.beta2)
    self.m = new_m
    self.v = new_v
    let beta1_t = pow(self.beta1, t)
    let beta2_t = pow(self.beta2, t)
    let m_hat = new_m * (1.0 / (1.0 - beta1_t))
    let v_hat = new_v * (1.0 / (1.0 - beta2_t))
    let v_denom = sqrt(v_hat) + self.eps
    let step_update = m_hat / v_denom
    return params - step_update * self.lr

model AdamWOptimizer(lr: Float, beta1: Float, beta2: Float, eps: Float, weight_decay: Float):
  m: Tensor[1, 1] = zeros(1, 1)
  v: Tensor[1, 1] = zeros(1, 1)
  step_count: Int = 0

  fn step(self, params: Tensor[N, D], grads: Tensor[N, D]) -> Tensor[N, D] [Effect[Mut[self]]]:
    // AdamW (Loshchilov & Hutter 2019): decoupled weight decay + bias-corrected Adam moment update
    if self.step_count == 0:
      self.m = grads * 0.0
      self.v = grads * 0.0
    let decayed_params = params * (1.0 - self.lr * self.weight_decay)
    let t = self.step_count + 1
    self.step_count = t
    let new_m = self.m * self.beta1 + grads * (1.0 - self.beta1)
    let new_v = self.v * self.beta2 + grads * grads * (1.0 - self.beta2)
    self.m = new_m
    self.v = new_v
    let beta1_t = pow(self.beta1, t)
    let beta2_t = pow(self.beta2, t)
    let m_hat = new_m * (1.0 / (1.0 - beta1_t))
    let v_hat = new_v * (1.0 / (1.0 - beta2_t))
    let v_denom = sqrt(v_hat) + self.eps
    let step_update = m_hat / v_denom
    return decayed_params - step_update * self.lr

model RMSpropOptimizer(lr: Float, alpha: Float, eps: Float, momentum: Float):
  v: Tensor[1, 1] = zeros(1, 1)     // Running average of squared gradients
  buf: Tensor[1, 1] = zeros(1, 1)   // Momentum buffer
  step_count: Int = 0

  fn step(self, params: Tensor[N, D], grads: Tensor[N, D]) -> Tensor[N, D] [Effect[Mut[self]]]:
    if self.step_count == 0:
      self.v = grads * 0.0
      self.buf = grads * 0.0
    self.step_count = self.step_count + 1
    let new_v = self.v * self.alpha + grads * grads * (1.0 - self.alpha)
    self.v = new_v
    let rms = sqrt(new_v) + self.eps
    let scaled_grad = grads / rms
    let new_buf = self.buf * self.momentum + scaled_grad
    self.buf = new_buf
    return params - new_buf * self.lr

model AdagradOptimizer(lr: Float, eps: Float, weight_decay: Float):
  sum_sq: Tensor[1, 1] = zeros(1, 1)  // Accumulated squared gradients
  step_count: Int = 0

  fn step(self, params: Tensor[N, D], grads: Tensor[N, D]) -> Tensor[N, D] [Effect[Mut[self]]]:
    if self.step_count == 0:
      self.sum_sq = grads * 0.0
    self.step_count = self.step_count + 1
    let grad_with_wd = grads + params * self.weight_decay
    let new_sum_sq = self.sum_sq + grad_with_wd * grad_with_wd
    self.sum_sq = new_sum_sq
    let denom = sqrt(new_sum_sq) + self.eps
    return params - (grad_with_wd / denom) * self.lr

model AdadeltaOptimizer(lr: Float, rho: Float, eps: Float):
  v: Tensor[1, 1] = zeros(1, 1)       // Running avg of squared gradients
  delta_sq: Tensor[1, 1] = zeros(1, 1) // Running avg of squared updates
  step_count: Int = 0

  fn step(self, params: Tensor[N, D], grads: Tensor[N, D]) -> Tensor[N, D] [Effect[Mut[self]]]:
    if self.step_count == 0:
      self.v = grads * 0.0
      self.delta_sq = grads * 0.0
    self.step_count = self.step_count + 1
    let new_v = self.v * self.rho + grads * grads * (1.0 - self.rho)
    self.v = new_v
    let rms_delta = sqrt(self.delta_sq + self.eps)
    let rms_grad = sqrt(new_v + self.eps)
    let delta = grads * (rms_delta / rms_grad)
    self.delta_sq = self.delta_sq * self.rho + delta * delta * (1.0 - self.rho)
    return params - delta * self.lr

model LAMBOptimizer(lr: Float, beta1: Float, beta2: Float, eps: Float, weight_decay: Float):
  m: Tensor[1, 1] = zeros(1, 1)
  v: Tensor[1, 1] = zeros(1, 1)
  step_count: Int = 0

  fn step(self, params: Tensor[N, D], grads: Tensor[N, D]) -> Tensor[N, D] [Effect[Mut[self]]]:
    if self.step_count == 0:
      self.m = grads * 0.0
      self.v = grads * 0.0
    let t = self.step_count + 1
    self.step_count = t
    let new_m = self.m * self.beta1 + grads * (1.0 - self.beta1)
    let new_v = self.v * self.beta2 + grads * grads * (1.0 - self.beta2)
    self.m = new_m
    self.v = new_v
    let m_hat = new_m * (1.0 / (1.0 - pow(self.beta1, t)))
    let v_hat = new_v * (1.0 / (1.0 - pow(self.beta2, t)))
    let adam_update = m_hat / (sqrt(v_hat) + self.eps) + params * self.weight_decay
    let param_norm = norm(params)
    let update_norm = norm(adam_update)
    let trust_ratio = 1.0
    if param_norm > 0.0 && update_norm > 0.0:
      trust_ratio = param_norm / update_norm
    return params - adam_update * trust_ratio * self.lr

model LARSOptimizer(lr: Float, momentum: Float, weight_decay: Float, trust_coeff: Float):
  velocity: Tensor[1, 1] = zeros(1, 1)
  step_count: Int = 0

  fn step(self, params: Tensor[N, D], grads: Tensor[N, D]) -> Tensor[N, D] [Effect[Mut[self]]]:
    // LARS (You et al. 2017) — Layer-wise Adaptive Rate Scaling
    if self.step_count == 0:
      self.velocity = grads * 0.0
    self.step_count = self.step_count + 1
    let param_norm = norm(params)
    let grad_norm = norm(grads)
    let local_lr = 1.0
    if param_norm > 0.0 && grad_norm > 0.0:
      local_lr = self.trust_coeff * param_norm / (grad_norm + self.weight_decay * param_norm + 1e-8)
    let scaled_grad = (grads + params * self.weight_decay) * local_lr
    let new_velocity = self.velocity * self.momentum + scaled_grad
    self.velocity = new_velocity
    return params - new_velocity * self.lr

model LionOptimizer(lr: Float, beta1: Float, beta2: Float, weight_decay: Float):
  m: Tensor[1, 1] = zeros(1, 1)
  step_count: Int = 0

  fn step(self, params: Tensor[N, D], grads: Tensor[N, D]) -> Tensor[N, D] [Effect[Mut[self]]]:
    // Lion (Chen et al. 2023) — EvoLved Sign Momentum optimizer
    if self.step_count == 0:
      self.m = grads * 0.0
    self.step_count = self.step_count + 1
    let interpolated = self.m * self.beta1 + grads * (1.0 - self.beta1)
    let update_dir = tanh(interpolated * 100.0)
    let decayed = params * (1.0 - self.lr * self.weight_decay)
    self.m = self.m * self.beta2 + grads * (1.0 - self.beta2)
    return decayed - update_dir * self.lr

// ─────────────────────────────────────────────
//  Learning Rate Schedulers
// ─────────────────────────────────────────────

fn cosine_annealing(base_lr: Float, step: Int, total_steps: Int, min_lr: Float) -> Float:
  // Cosine annealing: lr = min_lr + 0.5 * (base_lr - min_lr) * (1 + cos(pi * step / total_steps))
  let progress = min(step * 1.0 / total_steps, 1.0)
  let cosine_val = cos(3.141592653589793 * progress)
  return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + cosine_val)

fn linear_warmup(base_lr: Float, step: Int, warmup_steps: Int) -> Float:
  // Linear warmup: lr = base_lr * step / warmup_steps (for step < warmup_steps)
  let warmup_factor = step * 1.0 / warmup_steps
  let clamped = min(warmup_factor, 1.0)
  return base_lr * clamped

fn warmup_cosine(base_lr: Float, step: Int, warmup_steps: Int, total_steps: Int, min_lr: Float) -> Float:
  // Linear warmup for warmup_steps, then cosine decay to min_lr
  if step < warmup_steps:
    let warmup_factor = step * 1.0 / warmup_steps
    return base_lr * warmup_factor
  else:
    let decay_steps = total_steps - warmup_steps
    let decay_step = step - warmup_steps
    let progress = min(decay_step * 1.0 / decay_steps, 1.0)
    let cosine_val = cos(3.141592653589793 * progress)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + cosine_val)

fn exponential_decay(base_lr: Float, step: Int, decay_rate: Float, decay_steps: Int) -> Float:
  // Exponential decay: lr = base_lr * decay_rate^(step / decay_steps)
  let exponent = (step * 1.0) / decay_steps
  return base_lr * pow(decay_rate, exponent)

fn step_decay(base_lr: Float, step: Int, step_size: Int, gamma: Float) -> Float:
  // Step decay: lr = base_lr * gamma^(step // step_size)
  let num_steps = step / step_size
  return base_lr * pow(gamma, num_steps)

fn one_cycle(base_lr: Float, max_lr: Float, step: Int, total_steps: Int) -> Float:
  // 1Cycle policy (Smith 2018)
  let phase1_end = total_steps * 45 / 100
  let phase2_end = total_steps * 90 / 100
  if step < phase1_end:
    let progress = step * 1.0 / phase1_end
    return base_lr + (max_lr - base_lr) * progress
  else:
    if step < phase2_end:
      let progress = (step - phase1_end) * 1.0 / (phase2_end - phase1_end)
      return max_lr - (max_lr - base_lr) * progress
    else:
      let progress = (step - phase2_end) * 1.0 / (total_steps - phase2_end)
      return base_lr * (1.0 - progress)

fn polynomial_decay(base_lr: Float, step: Int, total_steps: Int, end_lr: Float, power: Float) -> Float:
  // Polynomial decay: lr = (base_lr - end_lr) * (1 - step/total_steps)^power + end_lr
  let progress = min(step * 1.0 / total_steps, 1.0)
  let decay = pow(1.0 - progress, power)
  return (base_lr - end_lr) * decay + end_lr

// ─────────────────────────────────────────────
//  Gradient Utilities
// ─────────────────────────────────────────────

fn clip_grad_norm(grads: Tensor[N, D], max_norm: Float) -> Tensor[N, D]:
  // Clip gradient by global L2 norm: if ||g|| > max_norm, g = g * max_norm / ||g||
  let grad_norm = norm(grads)
  if grad_norm > max_norm && grad_norm > 0.0:
    return grads * (max_norm / (grad_norm + 1e-8))
  return grads

fn clip_grad_value(grads: Tensor[N, D], clip_value: Float) -> Tensor[N, D]:
  let scaled = grads * (1.0 / clip_value)
  let clamped = tanh(scaled)
  return clamped * clip_value

model GradientAccumulator(accumulation_steps: Int):
  accumulated: Tensor[1, 1] = zeros(1, 1)
  current_step: Int = 0

  fn accumulate(self, grads: Tensor[N, D]) -> Tensor[N, D] [Effect[Mut[self]]]:
    // Accumulate gradients over accumulation_steps, then return averaged grads and reset
    if self.current_step == 0:
      self.accumulated = grads * 0.0
    let new_accumulated = self.accumulated + grads
    let step = self.current_step + 1
    if step >= self.accumulation_steps:
      let avg_grads = new_accumulated * (1.0 / self.accumulation_steps)
      self.accumulated = grads * 0.0
      self.current_step = 0
      return avg_grads
    else:
      self.accumulated = new_accumulated
      self.current_step = step
      return grads * 0.0

model EMAModel(decay: Float):
  // Exponential Moving Average of model parameters
  shadow: Tensor[1, 1] = zeros(1, 1)
  initialized: Int = 0

  fn step(self, params: Tensor[N, D]) -> Tensor[N, D] [Effect[Mut[self]]]:
    if self.initialized == 0:
      self.shadow = params
      self.initialized = 1
      return params
    let new_shadow = self.shadow * self.decay + params * (1.0 - self.decay)
    self.shadow = new_shadow
    return new_shadow

model ReduceOnPlateau(patience: Int, factor: Float, min_lr: Float):
  best_loss: Float = 1e10
  wait: Int = 0
  current_lr: Float = 1.0

  fn check(self, loss: Float, current_lr: Float) -> Float [Effect[Mut[self]]]:
    // If loss hasn't improved for `patience` checks, reduce lr by `factor`
    if loss < self.best_loss:
      self.best_loss = loss
      self.wait = 0
      self.current_lr = current_lr
      return current_lr
    else:
      let new_wait = self.wait + 1
      if new_wait >= self.patience:
        let new_lr = max(current_lr * self.factor, self.min_lr)
        self.wait = 0
        self.current_lr = new_lr
        return new_lr
      else:
        self.wait = new_wait
        return current_lr
