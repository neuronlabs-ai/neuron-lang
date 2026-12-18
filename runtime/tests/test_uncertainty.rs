use neuron_compiler::compile;
use neuron_runtime::vm::VM;

#[test]
fn test_integration_uncertainty() {
    let src = r#"let x = Normal(10.0, 1.0)
let val = x.value
let conf = x.confidence
let std_dev = x.std
print(val)
"#;
    let out = compile(src, "uncertainty.nr");
    assert!(out.is_ok(), "Expected compilation to succeed, got: {:?}", out.err());
    
    let output = out.unwrap();
    let mut vm = VM::new();
    vm.load(&output.ir);
    let result = vm.run_main();
    assert!(result.is_ok(), "Runtime failed: {:?}", result.err());
}

#[test]
fn test_uncertainty_explicit_confidence_and_near_zero_mean() {
    let src = r#"
fn main() -> List[Float]:
  let zero_precise = Normal(0.0, 0.02)
  let z_conf = zero_precise.confidence
  let explicit = Uncertain(0.25, 0.12, 0.981)
  let e_conf = explicit.confidence
  let _zv = zero_precise.value
  let _ev = explicit.value
  return [z_conf, e_conf]
"#;
    let out = compile(src, "unc_explicit.nr").expect("3-arg Uncertain should compile");
    let mut vm = VM::new();
    vm.load(&out.ir);
    let res = vm.run_main().expect("3-arg Uncertain should execute");
    let disp = res.display();
    assert!(disp.contains("0.98") && disp.contains("0.981"), "Expected near-zero precision (0.98) and explicit confidence (0.981), got: {}", disp);
}
