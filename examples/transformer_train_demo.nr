// ============================================================================
//  NEURON Verified 3D Causal Transformer Training Demo
//  Real batched [B, S, D] = [2, 4, 8] Pre-Norm Causal Transformer:
//    - LayerNorm via x.mean(-1)
//    - Scaled dot-product attention via (Q @ transpose(K, -2, -1)) * scale
//    - True lower-triangular causal_mask() (future tokens masked to 0.0 weight)
//    - Residual + SwiGLU/GeLU FFN + Output projection
//    - Trained end-to-end with adam(grad(loss), lr=0.05) across all parameters
// ============================================================================

@compile(target="auto")
model CausalTransformer(d_model: Int, d_ff: Int):
  ln1_gamma: Tensor[1, d_model] = ones(1, d_model)
  ln1_beta: Tensor[1, d_model] = zeros(1, d_model)
  wq: Tensor[d_model, d_model] = glorot(d_model, d_model)
  wk: Tensor[d_model, d_model] = glorot(d_model, d_model)
  wv: Tensor[d_model, d_model] = glorot(d_model, d_model)
  wo: Tensor[d_model, d_model] = glorot(d_model, d_model)
  ln2_gamma: Tensor[1, d_model] = ones(1, d_model)
  ln2_beta: Tensor[1, d_model] = zeros(1, d_model)
  ff_w1: Tensor[d_model, d_ff] = glorot(d_model, d_ff)
  ff_b1: Tensor[1, d_ff] = zeros(1, d_ff)
  ff_w2: Tensor[d_ff, d_model] = glorot(d_ff, d_model)
  ff_b2: Tensor[1, d_model] = zeros(1, d_model)

  fn forward(self, x: Tensor[B, S, d_model]) -> Tensor[B, S, d_model]:
    // 1. Pre-Norm LayerNorm
    let m1 = x.mean(-1)
    let c1 = x - m1
    let v1 = (c1 * c1).mean(-1)
    let ln1 = (c1 / sqrt(v1 + 1e-5)) * self.ln1_gamma + self.ln1_beta

    // 2. Causal Self-Attention: softmax(causal_mask(Q K^T / sqrt(d_model))) V W_o
    let q = ln1 @ self.wq
    let k = ln1 @ self.wk
    let v = ln1 @ self.wv
    let scale = 1.0 / sqrt(self.d_model * 1.0)
    let scores = causal_mask((q @ transpose(k, -2, -1)) * scale)
    let attn = softmax(scores)
    let h1 = x + ((attn @ v) @ self.wo)

    // 3. Pre-Norm GeLU Feed-Forward + Residual
    let m2 = h1.mean(-1)
    let c2 = h1 - m2
    let v2 = (c2 * c2).mean(-1)
    let ln2 = (c2 / sqrt(v2 + 1e-5)) * self.ln2_gamma + self.ln2_beta
    let ff = (gelu(ln2 @ self.ff_w1 + self.ff_b1)) @ self.ff_w2 + self.ff_b2
    return h1 + ff

  fn train_step(self, x: Tensor[B, S, d_model], target: Tensor[B, S, d_model]) -> Tensor [Effect[Mut[self]]]:
    let pred = self.forward(x)
    let loss = mse(pred, target)
    update self by adam(grad(loss), lr=0.05)
    return loss

fn main():
  print("=================================================================")
  print("  NEURON 3D CAUSAL TRANSFORMER END-TO-END TRAINING")
  print("=================================================================")

  let net = CausalTransformer(8, 16)
  // Batched 3D input/target: B=2 sequences, S=4 tokens, D=8 features
  let x = reshape(glorot(8, 8), 2, 4, 8)
  let target = reshape(ones(8, 8) * 0.25, 2, 4, 8)

  // Verify causal masking zeroes out upper-triangular attention weights (j > i)
  let raw_scores = ones(2, 4, 4)
  let masked_probs = softmax(causal_mask(raw_scores))
  let upper_leak = masked_probs[0, 0, 1]
  let lower_valid = masked_probs[0, 3, 2]
  print("Causal attention upper-triangle weight (must be 0.0): " + str(upper_leak))
  print("Causal attention lower-triangle weight (row 3, col 2 = 0.25): " + str(lower_valid))

  let initial_loss = item(net.train_step(x, target))
  print("Step  1 MSE loss: " + str(initial_loss))

  let step = 2
  let latest_loss = initial_loss
  while step <= 25:
    latest_loss = item(net.train_step(x, target))
    if step == 5 || step == 10 || step == 25:
      print("Step " + str(step) + " MSE loss: " + str(latest_loss))
    step = step + 1
