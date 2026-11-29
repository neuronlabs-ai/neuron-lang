// test_dynamic_slicing.nr — Test suite for dynamic list and tensor slicing

fn main():
  // ── 1. Basic Variable Slicing on Lists ──
  let xs = [10, 20, 30, 40, 50, 60]
  let s = 1
  let e = 4
  let sub = xs[s:e]
  print(sub) // Expected: [20, 30, 40]

  // ── 2. Open-ended Dynamic Slicing ──
  let tail = xs[s:]
  print(tail) // Expected: [20, 30, 40, 50, 60]

  let head = xs[:e]
  print(head) // Expected: [10, 20, 30, 40]

  // ── 3. Arithmetic Expressions in Slice Bounds ──
  let offset = 2
  let window = 3
  let window_slice = xs[offset : offset + window]
  print(window_slice) // Expected: [30, 40, 50]

  // ── 4. Negative Dynamic Slicing ──
  let neg_s = -4
  let neg_e = -1
  let neg_slice = xs[neg_s : neg_e]
  print(neg_slice) // Expected: [30, 40, 50]

  // ── 5. Dynamic Slicing Inside Loops (Rolling Window) ──
  let prices = [100, 102, 105, 103, 108, 110]
  for i in range(3):
    let cur_window = prices[i : i + 3]
    let cur_mean = mean(cur_window)
    print("Window mean:")
    print(cur_mean)

  // ── 6. 1D List Float Slicing ──
  let t1 = [1.0, 2.0, 3.0, 4.0, 5.0]
  let ts = 1
  let te = 4
  let t_sub = t1[ts:te]
  print(t_sub) // Expected: [2.0, 3.0, 4.0]

  // ── 7. 2D Tensor Slicing with Dynamic Rows and Columns ──
  let mat = zeros(4, 4)
  let r_start = 1
  let r_end = 3
  let c_start = 0
  let c_end = 2
  let mat_sub = mat[r_start : r_end, c_start : c_end]
  print("2D sliced submatrix:")
  print(mat_sub) // Expected: Tensor[2, 2]

  let row_idx = 2
  let row_slice = mat[row_idx, :]
  print("Row slice:")
  print(row_slice) // Expected: Tensor[1, 4]

  print("✓ Dynamic slicing test passed successfully!")
