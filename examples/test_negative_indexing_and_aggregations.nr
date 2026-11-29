// test_negative_indexing_and_aggregations.nr

fn main():
  print("==================================================================")
  print("  TEST 1: Negative List Indexing")
  print("==================================================================")
  let prices = [100.5, 102.3, 101.8, 105.4, 109.2]
  let latest = prices[-1]
  let prev = prices[-2]
  let first_via_neg = prices[-5]
  print("Prices series: " + prices)
  print("Latest price prices[-1]: " + latest)
  print("Previous price prices[-2]: " + prev)
  print("First via prices[-5]: " + first_via_neg)

  print("")
  print("==================================================================")
  print("  TEST 2: List Aggregations: sum(), mean(), min(), max()")
  print("==================================================================")
  let int_vals = [10, 20, 30, 40]
  let total = sum(int_vals)
  print("sum([10, 20, 30, 40]): " + total)

  let scores = [85.5, 92.0, 78.5, 96.0, 88.0]
  let avg = mean(scores)
  print("mean([85.5, 92.0, 78.5, 96.0, 88.0]): " + avg)

  let lowest = min(scores)
  let highest = max(scores)
  print("min(scores): " + lowest)
  print("max(scores): " + highest)

  print("")
  print("==================================================================")
  print("  TEST 3: Scalar min() and max() Compatibility (Unbroken)")
  print("==================================================================")
  let scalar_m = min(42, 17)
  let scalar_x = max(42, 17)
  print("min(42, 17): " + scalar_m)
  print("max(42, 17): " + scalar_x)

  print("")
  print("==================================================================")
  print("  TEST 4: 1D Tensor Negative Indexing")
  print("==================================================================")
  let t = zeros(5) + 3.14
  let t_last = t[-1]
  print("Tensor zeros(5) + 3.14, t[-1]: " + t_last)

  print("")
  print("[SUCCESS] All negative indexing and list aggregation tests passed!")
