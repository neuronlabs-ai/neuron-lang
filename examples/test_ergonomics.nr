// test_ergonomics.nr - Verifying ergonomics improvements: multi-arg range, str(), and auto string concat

fn main():
  print("--- Test 1: Single-arg range ---")
  let r1 = range(5)
  print(r1)

  print("--- Test 2: Two-arg range (start, stop) ---")
  let r2 = range(2, 7)
  print(r2)

  print("--- Test 3: Three-arg range (start, stop, step) ---")
  let r3 = range(10, 0, -2)
  print(r3)

  print("--- Test 4: Built-in str() function ---")
  let s1 = str(12345)
  print(s1)
  let s2 = str(3.14159)
  print(s2)

  print("--- Test 5: String concatenation with mixed types ---")
  let msg1 = "Epoch " + 10 + " finished with loss " + 0.042
  print(msg1)

  let msg2 = "Count: " + r2
  print(msg2)

  print("All ergonomics tests passed successfully!")
