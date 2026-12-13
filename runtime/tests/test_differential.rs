use std::process::Command;
use neuron_compiler::compile;
use neuron_compiler::transpiler::Transpiler;
use neuron_runtime::vm::{Value, VM};

fn run_jit(src: &str) -> Result<Value, String> {
    let compile_res = compile(src, "test_jit_input.nr")
        .map_err(|e| format!("{:?}", e))?;
    
    let mut rust_code = Transpiler::transpile(&compile_res.ir);
    rust_code = format!("#![allow(warnings)]\n{}", rust_code);
    
    let temp_dir = std::env::temp_dir().join(format!(
        "neuron_jit_diff_project_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let src_dir = temp_dir.join("src");
    std::fs::create_dir_all(&src_dir).unwrap();
    
    let runtime_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .to_string_lossy()
        .replace('\\', "/");
    let cargo_toml_content = format!(r#"[package]
name = "neuron_jit_diff"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib"]

[dependencies]
neuron-runtime = {{ path = "{}" }}
"#, runtime_path);
    std::fs::write(temp_dir.join("Cargo.toml"), cargo_toml_content).unwrap();
    std::fs::write(src_dir.join("lib.rs"), rust_code).unwrap();
    
    let compile_status = Command::new("cargo")
        .arg("build")
        .current_dir(&temp_dir)
        .status()
        .map_err(|e| format!("Failed to run cargo: {:?}", e))?;
        
    if !compile_status.success() {
        return Err("JIT compilation failed".to_string());
    }
    
    let lib_path = if cfg!(target_os = "windows") {
        temp_dir.join("target").join("debug").join("neuron_jit_diff.dll")
    } else if cfg!(target_os = "macos") {
        temp_dir.join("target").join("debug").join("libneuron_jit_diff.dylib")
    } else {
        temp_dir.join("target").join("debug").join("libneuron_jit_diff.so")
    };
    
    let unique_dll_name = format!(
        "neuron_jit_diff_{}.dll",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis()
    );
    let load_lib_path = temp_dir.join("target").join("debug").join(&unique_dll_name);
    std::fs::copy(&lib_path, &load_lib_path).unwrap();

    let lib = unsafe { libloading::Library::new(&load_lib_path) }
        .map_err(|e| format!("Failed to load JIT library: {:?}", e))?;
        
    let result = unsafe {
        let run_main: libloading::Symbol<fn(&mut VM) -> Value> = lib
            .get(b"run_main")
            .map_err(|e| format!("Failed to resolve run_main: {:?}", e))?;
        let mut vm = VM::new();
        run_main(&mut vm)
    };
    
    drop(lib);
    let _ = std::fs::remove_dir_all(&temp_dir);
    Ok(result)
}

#[test]
fn test_differential_loops_and_shapes() {
    let src = r#"
fn run_math():
    let sum = 0.0
    let i = 0
    while i < 10:
        let sum = sum + (i * 1.5)
        let i = i + 1
    return sum

fn run_concat():
    let t1 = zeros(1, 2) + 1.0
    let t2 = zeros(1, 2) + 2.0
    let t3 = concat([t1, t2])
    return t3

fn main():
    let s = run_math()
    print(s)
    let t = run_concat()
    print(t)
    return 0
"#;

    // 1. VM Execution
    let compile_res = compile(src, "input.nr").unwrap();
    let mut vm = VM::new();
    vm.load(&compile_res.ir);
    
    let main_res = vm.run_main();
    assert!(main_res.is_ok(), "VM failed to execute main: {:?}", main_res.err());

    let math_res = vm.execute("run_math", vec![]).unwrap();
    assert_eq!(math_res.as_float(), 67.5);
    
    let concat_res = vm.execute("run_concat", vec![]).unwrap();
    if let Value::Tensor(t) = concat_res {
        assert_eq!(t.shape, vec![1, 4]);
        assert_eq!(t.data, vec![1.0, 1.0, 2.0, 2.0]);
    } else {
        panic!("Expected tensor, found {:?}", concat_res);
    }

    // 2. Native Rust JIT Execution parity
    let jit_math_res = run_jit(r#"
fn run_math():
    let sum = 0.0
    let i = 0
    while i < 10:
        let sum = sum + (i * 1.5)
        let i = i + 1
    return sum
fn main():
    return run_math()
"#).unwrap();
    assert_eq!(jit_math_res.as_float(), 67.5);

    let jit_concat_res = run_jit(r#"
fn main():
    let t1 = zeros(1, 2) + 1.0
    let t2 = zeros(1, 2) + 2.0
    return concat([t1, t2])
"#).unwrap();
    if let Value::Tensor(t) = jit_concat_res {
        assert_eq!(t.shape, vec![1, 4]);
        assert_eq!(t.data, vec![1.0, 1.0, 2.0, 2.0]);
    } else {
        panic!("Expected JIT tensor, found {:?}", jit_concat_res);
    }
}
