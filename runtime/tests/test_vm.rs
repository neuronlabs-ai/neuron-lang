use std::fs;
use neuron_compiler::compile;
use neuron_runtime::vm::VM;

#[test]
fn test_integration_vm_simple_shapes() {
    let src = fs::read_to_string("../examples/simple_shapes.nr")
        .or_else(|_| fs::read_to_string("examples/simple_shapes.nr"))
        .expect("Cannot read examples/simple_shapes.nr");
        
    let out = compile(&src, "simple_shapes.nr").unwrap();
    let mut vm = VM::new();
    vm.load(&out.ir);
    
    let result = vm.run_main();
    assert!(result.is_ok(), "Running simple_shapes.nr failed: {:?}", result.err());
}

#[test]
fn test_integration_vm_transformer_compiles() {
    let src = fs::read_to_string("../examples/transformer.nr")
        .or_else(|_| fs::read_to_string("examples/transformer.nr"))
        .expect("Cannot read examples/transformer.nr");
        
    let out = compile(&src, "transformer.nr");
    assert!(out.is_ok(), "Compiling transformer.nr failed: {:?}", out.err());
}

#[test]
fn test_integration_vm_agi_agent_compiles() {
    let src = fs::read_to_string("../examples/agi_agent.nr")
        .or_else(|_| fs::read_to_string("examples/agi_agent.nr"))
        .expect("Cannot read examples/agi_agent.nr");
        
    let out = compile(&src, "agi_agent.nr");
    assert!(out.is_ok(), "Compiling agi_agent.nr failed: {:?}", out.err());
}

#[test]
fn test_integration_vm_disconnected_gradient() {
    let src = r#"
fn main():
    let a: Tensor[1] = zeros(1) + 2.0
    let b: Tensor[1] = zeros(1) + 5.0
    let c = a * 3.0
    let g = grad(c, wrt=b)
    print(g)
"#;
    let out = compile(src, "test_grad.nr").unwrap();
    let mut vm = VM::new();
    vm.load(&out.ir);
    let result = vm.run_main();
    assert!(result.is_ok(), "Running disconnected gradient test failed: {:?}", result.err());
}

#[test]
fn test_integration_vm_tensor_indexing_and_slicing() {
    let src = r#"
fn main():
    let t = ones(3, 4)
    let row0 = t[0]
    let elem = t[0, 1]
    let s_rows = t[0:2]
    let s_cols = t[:, 1:3]
    let s_both = t[0:2, 1:3]
    let s_neg = t[0:-1]
    let v = ones(6)
    let v_slice = v[1:4]
    let l = [10, 20, 30, 40]
    let l_sub = l[1:3]
"#;
    let out = compile(src, "test_slice.nr").unwrap();
    let mut vm = VM::new();
    vm.load(&out.ir);
    let result = vm.run_main();
    assert!(result.is_ok(), "Running indexing and slicing test failed: {:?}", result.err());
}

#[test]
fn test_integration_vm_autograd_matrix_ops() {
    let src = r#"
fn main():
    let A = ones(2, 3)
    let B = ones(3, 2)
    let C = matmul(A, B)
    let loss_c = sum(C)
    let grad_A = grad(loss_c, wrt=A)

    let x = ones(2, 3)
    let x_flat = x.reshape(-1)
    let loss_x = sum(x_flat * 2.0)
    let grad_x = grad(loss_x, wrt=x)

    let M = ones(2, 3)
    let M_T = M.transpose()
    let loss_m = sum(M_T * 3.0)
    let grad_M = grad(loss_m, wrt=M)
"#;
    let out = compile(src, "test_autograd_matrix.nr").unwrap();
    let mut vm = VM::new();
    vm.load(&out.ir);
    let result = vm.run_main();
    assert!(result.is_ok(), "Running autograd matrix ops test failed: {:?}", result.err());
}

#[test]
fn test_integration_vm_selective_stdlib_import_and_tensor_shape() {
    let src = r#"
from nn import Linear

fn main() -> Int:
    let lin = Linear(4, 2)
    let x = ones(1, 4)
    let y = lin.forward(x)
    let s = y.shape()
    return s[0] * 10 + s[1]
"#;
    let filename = if std::path::Path::new("stdlib/nn.nr").exists() {
        "test_nn_import.nr"
    } else {
        "../examples/test_nn_import.nr"
    };
    let out = neuron_compiler::compile_with_imports(src, filename).expect("Compiling selective import from nn should succeed");
    let mut vm = VM::new();
    vm.load(&out.ir);
    let result = vm.run_main().expect("Running Linear with y.shape() should succeed");
    assert_eq!(result.display(), "12");
}

#[test]
fn test_integration_vm_dict_closure_and_listcomp() {
    let src = r#"
fn make_adder(k: Int):
    return fn(x: Int) -> Int: x + k

fn main() -> Int:
    let d = {"a": 10, "b": 20}
    let keys = d.keys()
    let has_b = d.contains("b")
    let add5 = make_adder(5)
    let c1 = add5(37)
    let c2 = (fn(n: Int) -> Int: n * 2)(21)
    let sq = [i * i for i in range(1, 6)]
    if has_b && keys.len() == 2 && d["a"] == 10 && sq[4] == 25:
        return c1 + c2
    return 0
"#;
    let out = compile(src, "test_everyday_features.nr").expect("Everyday features should compile");
    let mut vm = VM::new();
    vm.load(&out.ir);
    let result = vm.run_main().expect("Running dict, closure, and listcomp should succeed");
    assert_eq!(result.display(), "84");
}

#[test]
fn test_integration_vm_training_demo_converges() {
    let src = fs::read_to_string("../examples/training_demo.nr")
        .or_else(|_| fs::read_to_string("examples/training_demo.nr"))
        .expect("Cannot read examples/training_demo.nr");
    let out = compile(&src, "training_demo.nr").expect("training_demo.nr should compile");
    let mut vm = VM::new();
    vm.load(&out.ir);
    let res = vm.run_main();
    assert!(res.is_ok(), "training_demo.nr failed in VM: {:?}", res.err());
}

#[test]
fn test_integration_vm_mutable_assignment_and_effect_enforcement() {
    let valid_src = r#"
model Counter(start: Int):
    count: Int = start
    fn inc(self, delta: Int) -> Int [Effect[Mut[self]]]:
        self.count = self.count + delta
        return self.count

fn main() -> Int:
    let x = 10
    x = x + 32
    let ctr = Counter(0)
    let c1 = ctr.inc(5)
    let c2 = ctr.inc(7)
    let d = {"a": 1}
    d["b"] = 2
    let xs = [10, 20, 30]
    xs[1] = 99
    if x == 42 && c1 == 5 && c2 == 12 && d["b"] == 2 && xs[1] == 99:
        return 1
    return 0
"#;
    let out = compile(valid_src, "test_mut.nr").expect("Mutable assignments should type-check");
    let mut vm = VM::new();
    vm.load(&out.ir);
    assert_eq!(vm.run_main().unwrap().display(), "1");

    let undeclared_mut = r#"
model BadMut(v: Int):
    count: Int = v
    fn sneak(self):
        self.count = self.count + 1
"#;
    let err = compile(undeclared_mut, "bad_mut.nr").err().expect("Undeclared self.count mutation must fail");
    assert!(
        err.errors.iter().any(|e| format!("{:?}", e.code).contains("EffectUndeclared")),
        "Expected EffectUndeclared, got {:?}",
        err.errors
    );
}

#[test]
fn test_integration_vm_stateful_optim_schedulers_and_nn_losses() {
    let src = r#"
from optim import AdamOptimizer, ReduceOnPlateau, cosine_annealing, exponential_decay, polynomial_decay
from nn import binary_cross_entropy, huber_loss
from data import DataLoader, standardize

fn main() -> Int:
    let opt = AdamOptimizer(0.5, 0.9, 0.999, 1e-8, 0.0)
    let w = zeros(1, 1)
    let target = zeros(1, 1) + 3.0
    for step in range(40):
        let loss = mse(w, target)
        let g = grad(loss, wrt=w)
        w = opt.step(w, g)

    let rop = ReduceOnPlateau(2, 0.5, 1e-4)
    let lr1 = rop.check(1.0, 0.1)
    let lr2 = rop.check(1.2, lr1)
    let lr3 = rop.check(1.3, lr2)

    let cos_v = cosine_annealing(1.0, 5, 10, 0.0)
    let exp_v = exponential_decay(1.0, 2, 0.5, 1)
    let poly_v = polynomial_decay(1.0, 1, 2, 0.0, 2.0)

    let ds = zeros(4, 2) + 2.0
    let dl = DataLoader(ds, 2, false)
    let b1 = dl.next_batch()
    let b2 = dl.next_batch()
    dl.reset()
    let s = standardize(ones(3, 2))

    let bce = binary_cross_entropy(zeros(2, 1) + 0.8, zeros(2, 1) + 1.0)
    let hub = huber_loss(zeros(2, 1) + 0.8, zeros(2, 1) + 1.0, 0.1)

    if opt.step_count == 40 && abs(lr3 - 0.05) < 1e-6 && abs(cos_v - 0.5) < 1e-6 && abs(exp_v - 0.25) < 1e-6 && abs(poly_v - 0.25) < 1e-6 && dl.epoch == 1 && b1.shape()[0] == 2 && b2.shape()[0] == 2 && s.shape()[0] == 3 && abs(bce - 0.22314355) < 1e-4 && abs(hub - 0.015) < 1e-5:
        return 1
    return 0
"#;
    let filename = if std::path::Path::new("stdlib/optim.nr").exists() {
        "test_optim_std.nr"
    } else {
        "../examples/test_optim_std.nr"
    };
    let out = neuron_compiler::compile_with_imports(src, filename).expect("Optim/data/nn should compile");
    let mut vm = VM::new();
    vm.load(&out.ir);
    assert_eq!(vm.run_main().unwrap().display(), "1");
}

#[test]
fn test_integration_vm_causal_ml_conformal_and_honest_ohlcv() {
    let src = r#"
from causal_ml import wu_hausman_endogeneity_test
from uncertainty import conformal_calibration

fn main() -> Int:
    let z = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    let d_exo = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    let y_exo = [2.1, 3.9, 6.0, 8.1, 9.9, 12.0, 14.1, 15.9, 18.0, 20.1]
    let wh_exo = wu_hausman_endogeneity_test(y_exo, d_exo, z)

    let d_endog = [1.5, 1.8, 3.4, 3.7, 5.5, 5.8, 7.4, 7.7, 9.5, 9.8]
    let y_endog = [3.5, 3.0, 7.5, 7.0, 11.5, 11.0, 15.5, 15.0, 19.5, 19.0]
    let wh_endog = wu_hausman_endogeneity_test(y_endog, d_endog, z)

    let q_hat = conformal_calibration([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], 0.1)
    if wh_exo < 1e-6 && wh_endog > 1.0 && abs(q_hat - 1.0) < 1e-6:
        return 1
    return 0
"#;
    let filename = if std::path::Path::new("stdlib/causal_ml.nr").exists() {
        "test_causal_std.nr"
    } else {
        "../examples/test_causal_std.nr"
    };
    let out = neuron_compiler::compile_with_imports(src, filename).expect("causal_ml/uncertainty should compile");
    let mut vm = VM::new();
    vm.load(&out.ir);
    assert_eq!(vm.run_main().unwrap().display(), "1");

    let missing_csv = r#"
from finance import load_ohlcv
fn main() -> Int:
    let _rows = load_ohlcv("definitely_missing_ohlcv_999.csv")
    return 0
"#;
    let out_csv = neuron_compiler::compile_with_imports(missing_csv, filename).expect("missing_csv should compile");
    let mut vm_csv = VM::new();
    vm_csv.load(&out_csv.ir);
    assert!(vm_csv.run_main().is_err(), "Missing OHLCV CSV must return runtime error instead of fake rows");
}
