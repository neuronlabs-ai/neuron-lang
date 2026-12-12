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
fn test_integration_py_transpile_training_leaf_params() {
    let src = fs::read_to_string("../examples/training_demo.nr")
        .or_else(|_| fs::read_to_string("examples/training_demo.nr"))
        .expect("Cannot read examples/training_demo.nr");
    let out = compile(&src, "training_demo.nr").expect("training_demo.nr should compile");
    let py_code = neuron_compiler::py_transpiler::PyTranspiler::transpile(&out.ir);
    assert!(py_code.contains("def py_as_param("), "PyTranspiler should define py_as_param helper");
    assert!(py_code.contains("py_as_param("), "Constructor self fields should be detached leaf params");
}
