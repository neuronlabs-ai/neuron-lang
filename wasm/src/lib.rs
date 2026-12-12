use std::collections::HashMap;
use std::sync::{Mutex, Once};

use neuron_compiler::errors::CompileResult;
use neuron_runtime::causal::CausalModel;
use neuron_runtime::neuron_lm::NeuronLM;
use neuron_runtime::tensor::DType;
use neuron_runtime::vm::{Value, VM};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

const WASM_INPUT_NAME: &str = "wasm_input";

const STDLIB_MODULES: &[(&str, &str)] = &[
    ("agi", include_str!("../../stdlib/agi.nr")),
    ("causal", include_str!("../../stdlib/causal.nr")),
    ("causal_ml", include_str!("../../stdlib/causal_ml.nr")),
    ("curvature", include_str!("../../stdlib/curvature.nr")),
    ("data", include_str!("../../stdlib/data.nr")),
    ("distributions", include_str!("../../stdlib/distributions.nr")),
    ("finance", include_str!("../../stdlib/finance.nr")),
    ("math", include_str!("../../stdlib/math.nr")),
    ("nn", include_str!("../../stdlib/nn.nr")),
    ("optim", include_str!("../../stdlib/optim.nr")),
    ("physics", include_str!("../../stdlib/physics.nr")),
    ("probability", include_str!("../../stdlib/probability.nr")),
    ("reversible_evidence", include_str!("../../stdlib/reversible_evidence.nr")),
    ("rl", include_str!("../../stdlib/rl.nr")),
    ("timeseries", include_str!("../../stdlib/timeseries.nr")),
    ("uncertainty", include_str!("../../stdlib/uncertainty.nr")),
    ("unlearning", include_str!("../../stdlib/unlearning.nr")),
];

static PANIC_HOOK_INIT: Once = Once::new();
static VIRTUAL_USER_MODULES: Mutex<Option<HashMap<String, String>>> = Mutex::new(None);
static WASM_LLM: Mutex<Option<NeuronLM>> = Mutex::new(None);

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(inline_js = "export function neuron_wasm_console_error(msg) { if (typeof console !== 'undefined' && console.error) { console.error(msg); } }")]
extern "C" {
    fn neuron_wasm_console_error(msg: &str);
}

#[cfg(not(target_arch = "wasm32"))]
fn neuron_wasm_console_error(_msg: &str) {}

fn ensure_panic_hook() {
    PANIC_HOOK_INIT.call_once(|| {
        std::panic::set_hook(Box::new(|info| {
            neuron_wasm_console_error(&format!("[neuron-wasm panic] {}", info));
        }));
    });
}

fn build_virtual_modules() -> HashMap<String, String> {
    let mut map = HashMap::with_capacity(STDLIB_MODULES.len() + 4);
    for &(name, src) in STDLIB_MODULES {
        map.insert(name.to_string(), src.to_string());
    }
    if let Ok(guard) = VIRTUAL_USER_MODULES.lock() {
        if let Some(ref extra) = *guard {
            for (k, v) in extra {
                map.insert(k.clone(), v.clone());
            }
        }
    }
    map
}

fn lookup_diagnostic_source<'a>(
    filename: Option<&str>,
    main_source: &'a str,
    vmods: &'a HashMap<String, String>,
) -> Option<&'a str> {
    match filename {
        None | Some(WASM_INPUT_NAME) => Some(main_source),
        Some(path) => {
            if let Some(src) = vmods.get(path) {
                return Some(src.as_str());
            }
            let normalized = path.replace('\\', "/");
            let trimmed = normalized
                .strip_prefix("stdlib/")
                .unwrap_or(normalized.as_str())
                .strip_suffix(".nr")
                .unwrap_or_else(|| normalized.strip_prefix("stdlib/").unwrap_or(normalized.as_str()));
            vmods.get(trimmed).map(|s| s.as_str())
        }
    }
}

#[derive(Serialize, Deserialize, Clone)]
pub struct WasmDiagnostic {
    pub severity: String,
    pub code: String,
    pub message: String,
    pub filename: String,
    pub line: usize,
    pub col: usize,
    pub len: usize,
    pub expected: Option<String>,
    pub actual: Option<String>,
    pub fix: Option<String>,
    pub notes: Vec<String>,
}

#[derive(Serialize, Deserialize)]
pub struct WasmResult {
    pub success: bool,
    pub output: String,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
    pub diagnostics: Vec<WasmDiagnostic>,
    pub precision: String,
    pub functions_count: usize,
    pub stdlib_count: usize,
}

#[derive(Serialize, Deserialize)]
pub struct WasmStdlibModuleInfo {
    pub name: String,
    pub lines: usize,
}

#[derive(Serialize, Deserialize)]
pub struct WasmEngineInfo {
    pub version: String,
    pub target: String,
    pub stdlib_count: usize,
    pub stdlib_modules: Vec<String>,
    pub precision_modes: Vec<String>,
    pub optimizer_passes: usize,
    pub causal_id_supported: bool,
    pub backends: Vec<String>,
}

#[derive(Serialize, Deserialize)]
pub struct WasmCausalIdentification {
    pub success: bool,
    pub identifiable: bool,
    pub method: String,
    pub formula: String,
    pub adjustment_set: Vec<String>,
    pub hedge: Option<Vec<String>>,
    pub hedge_outer: Option<Vec<String>>,
    pub hedge_inner: Option<Vec<String>>,
    pub error: Option<String>,
}

fn collect_diagnostics(
    result: &CompileResult,
    main_source: &str,
    vmods: &HashMap<String, String>,
) -> (Vec<String>, Vec<String>, Vec<WasmDiagnostic>) {
    let mut errors = Vec::with_capacity(result.errors.len());
    let mut warnings = Vec::with_capacity(result.warnings.len());
    let mut diagnostics = Vec::with_capacity(result.errors.len() + result.warnings.len());

    for err in &result.errors {
        let src = lookup_diagnostic_source(err.filename.as_deref(), main_source, vmods);
        errors.push(err.format_with_source(src));
        diagnostics.push(WasmDiagnostic {
            severity: "error".to_string(),
            code: format!("{:?}", err.code),
            message: err.message.clone(),
            filename: err.filename.clone().unwrap_or_else(|| WASM_INPUT_NAME.to_string()),
            line: err.span.line,
            col: err.span.col,
            len: err.span.len.max(1),
            expected: err.expected.clone(),
            actual: err.actual.clone(),
            fix: err.fix.clone(),
            notes: err.notes.clone(),
        });
    }

    for warn in &result.warnings {
        let src = lookup_diagnostic_source(warn.filename.as_deref(), main_source, vmods);
        warnings.push(warn.format_with_source(src));
        diagnostics.push(WasmDiagnostic {
            severity: "warning".to_string(),
            code: format!("{:?}", warn.code),
            message: warn.message.clone(),
            filename: warn.filename.clone().unwrap_or_else(|| WASM_INPUT_NAME.to_string()),
            line: warn.span.line,
            col: warn.span.col,
            len: warn.span.len.max(1),
            expected: None,
            actual: None,
            fix: warn.fix.clone(),
            notes: warn.notes.clone(),
        });
    }

    (errors, warnings, diagnostics)
}

fn build_error_result(
    output_msg: &str,
    result: &CompileResult,
    main_source: &str,
    vmods: &HashMap<String, String>,
    precision: &str,
) -> String {
    let (errors, warnings, diagnostics) = collect_diagnostics(result, main_source, vmods);
    let res = WasmResult {
        success: false,
        output: output_msg.to_string(),
        errors,
        warnings,
        diagnostics,
        precision: precision.to_string(),
        functions_count: 0,
        stdlib_count: STDLIB_MODULES.len(),
    };
    serde_json::to_string(&res).unwrap_or_default()
}

fn build_success_result(
    output: String,
    result: &CompileResult,
    main_source: &str,
    vmods: &HashMap<String, String>,
    precision: &str,
    functions_count: usize,
) -> String {
    let (_errors, warnings, diagnostics) = collect_diagnostics(result, main_source, vmods);
    let res = WasmResult {
        success: true,
        output,
        errors: vec![],
        warnings,
        diagnostics,
        precision: precision.to_string(),
        functions_count,
        stdlib_count: STDLIB_MODULES.len(),
    };
    serde_json::to_string(&res).unwrap_or_default()
}

fn parse_precision_mode(precision: &str) -> Result<(DType, &'static str), String> {
    match precision.trim().to_ascii_lowercase().as_str() {
        "" | "f64" | "float64" => Ok((DType::F64, "f64")),
        "f32" | "float32" => Ok((DType::F32, "f32")),
        other => Err(format!(
            "Unsupported precision '{}'. Expected 'f64' or 'f32'.",
            other
        )),
    }
}

/// Register a virtual module for subsequent compile/eval calls inside WASM.
#[wasm_bindgen]
pub fn register_virtual_module(name: &str, source: &str) -> String {
    ensure_panic_hook();
    let clean = name.trim().trim_end_matches(".nr").to_string();
    if let Ok(mut guard) = VIRTUAL_USER_MODULES.lock() {
        let map = guard.get_or_insert_with(HashMap::new);
        map.insert(clean.clone(), source.to_string());
    }
    serde_json::json!({ "success": true, "module": clean }).to_string()
}

/// Clear all user-registered virtual modules (embedded stdlib remains active).
#[wasm_bindgen]
pub fn clear_virtual_modules() {
    if let Ok(mut guard) = VIRTUAL_USER_MODULES.lock() {
        if let Some(ref mut map) = *guard {
            map.clear();
        }
    }
}

/// List all embedded NEURON standard library modules available in WASM.
#[wasm_bindgen]
pub fn list_stdlib_modules() -> String {
    let list: Vec<WasmStdlibModuleInfo> = STDLIB_MODULES
        .iter()
        .map(|&(name, src)| WasmStdlibModuleInfo {
            name: name.to_string(),
            lines: src.lines().count(),
        })
        .collect();
    serde_json::to_string(&list).unwrap_or_else(|_| "[]".to_string())
}

/// Return NEURON WASM compiler/runtime engine metadata and supported capabilities.
#[wasm_bindgen]
pub fn engine_info() -> String {
    let info = WasmEngineInfo {
        version: env!("CARGO_PKG_VERSION").to_string(),
        target: if cfg!(target_arch = "wasm32") {
            "wasm32-unknown-unknown".to_string()
        } else {
            "native-host".to_string()
        },
        stdlib_count: STDLIB_MODULES.len(),
        stdlib_modules: STDLIB_MODULES.iter().map(|&(n, _)| n.to_string()).collect(),
        precision_modes: vec!["f64".to_string(), "f32".to_string()],
        optimizer_passes: 6,
        causal_id_supported: true,
        backends: vec![
            "vm".to_string(),
            "type_checker".to_string(),
            "pytorch_transpiler".to_string(),
            "triton_codegen".to_string(),
            "causal_id".to_string(),
            "gguf_lm".to_string(),
        ],
    };
    serde_json::to_string(&info).unwrap_or_default()
}

/// Type-check NEURON source code (with embedded 17-module stdlib) and return JSON diagnostics.
#[wasm_bindgen]
pub fn type_check(source: &str) -> String {
    ensure_panic_hook();
    let vmods = build_virtual_modules();
    let result = neuron_compiler::check_with_virtual_imports(source, WASM_INPUT_NAME, &vmods);
    if result.has_errors() {
        build_error_result("Type check failed.", &result, source, &vmods, "f64")
    } else {
        build_success_result(
            "Type check passed cleanly.".to_string(),
            &result,
            source,
            &vmods,
            "f64",
            0,
        )
    }
}

/// Compile NEURON source code to optimized IR representation (JSON).
#[wasm_bindgen]
pub fn compile_to_ir(source: &str) -> String {
    ensure_panic_hook();
    let vmods = build_virtual_modules();
    match neuron_compiler::compile_with_virtual_imports(source, WASM_INPUT_NAME, &vmods) {
        Ok(output) => build_success_result(
            format!("{:#?}", output.ir),
            &output.result,
            source,
            &vmods,
            "f64",
            output.ir.functions.len(),
        ),
        Err(result) => build_error_result("", &result, source, &vmods, "f64"),
    }
}

/// Evaluate NEURON source code in the VM with default f64 precision and return JSON output.
#[wasm_bindgen]
pub fn eval_neuron(source: &str) -> String {
    eval_neuron_with_precision(source, "f64")
}

/// Evaluate NEURON source code in the VM with explicit tensor precision ("f64" or "f32").
#[wasm_bindgen]
pub fn eval_neuron_with_precision(source: &str, precision: &str) -> String {
    ensure_panic_hook();
    let (dtype, precision_label) = match parse_precision_mode(precision) {
        Ok(pair) => pair,
        Err(msg) => {
            let res = WasmResult {
                success: false,
                output: String::new(),
                errors: vec![msg],
                warnings: vec![],
                diagnostics: vec![],
                precision: precision.to_string(),
                functions_count: 0,
                stdlib_count: STDLIB_MODULES.len(),
            };
            return serde_json::to_string(&res).unwrap_or_default();
        }
    };

    let vmods = build_virtual_modules();
    match neuron_compiler::compile_with_virtual_imports(source, WASM_INPUT_NAME, &vmods) {
        Ok(output) => {
            let fn_count = output.ir.functions.len();
            let mut vm = VM::new().with_precision(dtype);
            vm.load(&output.ir);

            match vm.run_main() {
                Ok(val) => {
                    let mut output_lines = vm.stdout_log.clone();
                    match val {
                        Value::Void => {
                            if output_lines.is_empty() {
                                output_lines.push("Executed successfully (Void return)".to_string());
                            }
                        }
                        v => {
                            output_lines.push(v.display());
                        }
                    }
                    build_success_result(
                        output_lines.join("\n"),
                        &output.result,
                        source,
                        &vmods,
                        precision_label,
                        fn_count,
                    )
                }
                Err(e) => {
                    let (_errs, warnings, mut diagnostics) =
                        collect_diagnostics(&output.result, source, &vmods);
                    let rt_msg = format!("Runtime Error: {}", e);
                    diagnostics.push(WasmDiagnostic {
                        severity: "error".to_string(),
                        code: "RuntimeError".to_string(),
                        message: e.clone(),
                        filename: WASM_INPUT_NAME.to_string(),
                        line: 1,
                        col: 1,
                        len: 1,
                        expected: None,
                        actual: None,
                        fix: None,
                        notes: vec![],
                    });
                    let res = WasmResult {
                        success: false,
                        output: vm.stdout_log.join("\n"),
                        errors: vec![rt_msg],
                        warnings,
                        diagnostics,
                        precision: precision_label.to_string(),
                        functions_count: fn_count,
                        stdlib_count: STDLIB_MODULES.len(),
                    };
                    serde_json::to_string(&res).unwrap_or_default()
                }
            }
        }
        Err(result) => build_error_result("", &result, source, &vmods, precision_label),
    }
}

/// Transpile NEURON source code into PyTorch Python script (JSON).
#[wasm_bindgen]
pub fn transpile_to_python(source: &str) -> String {
    ensure_panic_hook();
    let vmods = build_virtual_modules();
    match neuron_compiler::compile_with_virtual_imports(source, WASM_INPUT_NAME, &vmods) {
        Ok(output) => {
            let python_script = neuron_compiler::py_transpiler::PyTranspiler::transpile(&output.ir);
            build_success_result(
                python_script,
                &output.result,
                source,
                &vmods,
                "f64",
                output.ir.functions.len(),
            )
        }
        Err(result) => build_error_result("", &result, source, &vmods, "f64"),
    }
}

/// Generate fused OpenAI Triton `@triton.jit` GPU kernels from compiled NEURON IR (JSON).
#[wasm_bindgen]
pub fn compile_to_triton(source: &str) -> String {
    ensure_panic_hook();
    let vmods = build_virtual_modules();
    match neuron_compiler::compile_with_virtual_imports(source, WASM_INPUT_NAME, &vmods) {
        Ok(output) => {
            let mut scripts = Vec::new();
            for func in &output.ir.functions {
                for kernel in
                    neuron_compiler::triton_codegen::generate_triton_kernels(func, &output.ir.functions)
                {
                    scripts.push(format!("// Kernel: {}\n{}", kernel.name, kernel.code));
                }
            }
            let rendered = if scripts.is_empty() {
                "# No fusible tensor groups detected for Triton kernel emission.".to_string()
            } else {
                scripts.join("\n\n")
            };
            build_success_result(
                rendered,
                &output.result,
                source,
                &vmods,
                "f64",
                output.ir.functions.len(),
            )
        }
        Err(result) => build_error_result("", &result, source, &vmods, "f64"),
    }
}

/// Run Tian-Pearl / Shpitser-Pearl complete causal identification (`ID` / `IDC`) inside WASM.
/// Inputs are JSON arrays:
/// - `nodes_json`: `["X", "M", "Y"]`
/// - `directed_edges_json`: `[["X", "M"], ["M", "Y"]]`
/// - `bidirected_edges_json`: `[["X", "Y"]]`
/// - `outcomes_json`: `["Y"]`
/// - `treatments_json`: `["X"]`
/// - `conditions_json`: `[]` (empty for unconditional `ID`, non-empty for conditional `IDC`)
#[wasm_bindgen]
pub fn identify_causal_effect(
    nodes_json: &str,
    directed_edges_json: &str,
    bidirected_edges_json: &str,
    outcomes_json: &str,
    treatments_json: &str,
    conditions_json: &str,
) -> String {
    ensure_panic_hook();

    let parse_err = |msg: String| -> String {
        serde_json::to_string(&WasmCausalIdentification {
            success: false,
            identifiable: false,
            method: "Invalid".to_string(),
            formula: String::new(),
            adjustment_set: vec![],
            hedge: None,
            hedge_outer: None,
            hedge_inner: None,
            error: Some(msg),
        })
        .unwrap_or_default()
    };

    let nodes: Vec<String> = match serde_json::from_str(nodes_json) {
        Ok(v) => v,
        Err(e) => return parse_err(format!("Invalid nodes_json: {}", e)),
    };
    let directed: Vec<[String; 2]> = match serde_json::from_str(directed_edges_json) {
        Ok(v) => v,
        Err(e) => return parse_err(format!("Invalid directed_edges_json: {}", e)),
    };
    let bidirected: Vec<[String; 2]> = match serde_json::from_str(bidirected_edges_json) {
        Ok(v) => v,
        Err(e) => return parse_err(format!("Invalid bidirected_edges_json: {}", e)),
    };
    let outcomes: Vec<String> = match serde_json::from_str(outcomes_json) {
        Ok(v) => v,
        Err(e) => return parse_err(format!("Invalid outcomes_json: {}", e)),
    };
    let treatments: Vec<String> = match serde_json::from_str(treatments_json) {
        Ok(v) => v,
        Err(e) => return parse_err(format!("Invalid treatments_json: {}", e)),
    };
    let conditions: Vec<String> = if conditions_json.trim().is_empty() {
        vec![]
    } else {
        match serde_json::from_str(conditions_json) {
            Ok(v) => v,
            Err(e) => return parse_err(format!("Invalid conditions_json: {}", e)),
        }
    };

    let n = nodes.len();
    let mut name_to_idx = HashMap::with_capacity(n);
    for (i, name) in nodes.iter().enumerate() {
        name_to_idx.insert(name.as_str(), i);
    }

    let mut weights = vec![vec![0.0f64; n]; n];
    for pair in &directed {
        let Some(&src) = name_to_idx.get(pair[0].as_str()) else {
            return parse_err(format!("Unknown edge source node '{}'", pair[0]));
        };
        let Some(&dst) = name_to_idx.get(pair[1].as_str()) else {
            return parse_err(format!("Unknown edge target node '{}'", pair[1]));
        };
        weights[src][dst] = 1.0;
    }

    let mut model = CausalModel::new(nodes.clone(), weights, vec![1.0; n], vec![0.0; n]);
    for pair in &bidirected {
        model.add_bidirected(&pair[0], &pair[1]);
    }

    let res = if conditions.is_empty() {
        model.identify(&outcomes, &treatments)
    } else {
        model.identify_conditional(&outcomes, &treatments, &conditions)
    };

    serde_json::to_string(&WasmCausalIdentification {
        success: true,
        identifiable: res.identifiable,
        method: res.method,
        formula: res.formula,
        adjustment_set: res.adjustment_set,
        hedge: res.hedge,
        hedge_outer: res.hedge_outer,
        hedge_inner: res.hedge_inner,
        error: None,
    })
    .unwrap_or_default()
}

// ─────────────────────────────────────────────
// WASM LLM Direct Inference
// ─────────────────────────────────────────────

/// Load a GGUF model from a Uint8Array into WASM memory.
#[wasm_bindgen]
pub fn init_llm_gguf(model_bytes: &[u8]) -> String {
    ensure_panic_hook();
    match NeuronLM::new_from_gguf_bytes(model_bytes.to_vec()) {
        Ok(lm) => {
            let mut global = WASM_LLM.lock().unwrap();
            *global = Some(lm);
            let res = WasmResult {
                success: true,
                output: "GGUF model loaded cleanly into WASM memory.".to_string(),
                errors: vec![],
                warnings: vec![],
                diagnostics: vec![],
                precision: "f32".to_string(),
                functions_count: 0,
                stdlib_count: STDLIB_MODULES.len(),
            };
            serde_json::to_string(&res).unwrap_or_default()
        }
        Err(e) => {
            let res = WasmResult {
                success: false,
                output: String::new(),
                errors: vec![format!("Failed to load GGUF model: {}", e)],
                warnings: vec![],
                diagnostics: vec![],
                precision: "f32".to_string(),
                functions_count: 0,
                stdlib_count: STDLIB_MODULES.len(),
            };
            serde_json::to_string(&res).unwrap_or_default()
        }
    }
}

/// Generate reply for a prompt using the loaded WASM LLM model.
#[wasm_bindgen]
pub fn generate_llm_reply(prompt: &str) -> String {
    ensure_panic_hook();
    let global = WASM_LLM.lock().unwrap();
    if let Some(ref lm) = *global {
        let reply = lm.generate_reply(prompt);
        let res = WasmResult {
            success: true,
            output: reply,
            errors: vec![],
            warnings: vec![],
            diagnostics: vec![],
            precision: "f32".to_string(),
            functions_count: 0,
            stdlib_count: STDLIB_MODULES.len(),
        };
        serde_json::to_string(&res).unwrap_or_default()
    } else {
        let res = WasmResult {
            success: false,
            output: String::new(),
            errors: vec!["LLM model not initialized. Call init_llm_gguf first.".to_string()],
            warnings: vec![],
            diagnostics: vec![],
            precision: "f32".to_string(),
            functions_count: 0,
            stdlib_count: STDLIB_MODULES.len(),
        };
        serde_json::to_string(&res).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wasm_type_check() {
        let src = "fn main():\n  let x = 42\n  print(x)\n";
        let json_res = type_check(src);
        assert!(json_res.contains("\"success\":true"));
    }

    #[test]
    fn test_wasm_eval_neuron() {
        let src = "fn main() -> Int:\n  return 42\n";
        let json_res = eval_neuron(src);
        assert!(json_res.contains("42"));
        assert!(json_res.contains("\"success\":true"));
    }

    #[test]
    fn test_wasm_transpile_to_python() {
        let src = "fn main():\n  let x = randn(2, 2)\n";
        let json_res = transpile_to_python(src);
        assert!(json_res.contains("import torch"));
        assert!(json_res.contains("\"success\":true"));
    }

    #[test]
    fn test_wasm_qwen_mini_eval() {
        let src = include_str!("../../examples/qwen_mini_transpiled.nr");
        let json_res = eval_neuron(src);
        assert!(json_res.contains("\"success\":true"));
    }

    #[test]
    fn test_wasm_offset_temporal_check() {
        let valid_src = "fn safe(x: Temporal[Tensor, 0]) -> Tensor:\n  return x.snapshot()\n\nfn main():\n  let p: Temporal[Tensor, 0] = zeros(5, 5)\n  let s = p.shift(-5).shift(2)\n  safe(s)\n";
        let valid_json = type_check(valid_src);
        assert!(valid_json.contains("\"success\":true"), "Expected valid offset temporal check to pass in WASM");

        let invalid_src = "fn safe(x: Temporal[Tensor, 0]) -> Tensor:\n  return x.snapshot()\n\nfn main():\n  let p: Temporal[Tensor, 0] = zeros(5, 5)\n  let s = p.shift(3)\n  safe(s)\n";
        let invalid_json = type_check(invalid_src);
        assert!(invalid_json.contains("\"success\":false"), "Expected future offset leak to fail in WASM");
    }

    #[test]
    fn test_wasm_embedded_stdlib_imports() {
        let tc_src = "from math import square\nfrom nn import Linear\nfn main():\n  let l = Linear(4, 2)\n  print(square(-5.0))\n";
        let tc: WasmResult = serde_json::from_str(&type_check(tc_src)).unwrap();
        assert!(tc.success, "Expected embedded math + nn type_check to succeed: {:?}", tc.errors);
        assert!(tc.warnings.is_empty(), "Unexpected import warnings: {:?}", tc.warnings);

        let src = "from math import square, cube\nfn main():\n  print(square(-5.0))\n  print(cube(3.0))\n";
        let parsed: WasmResult = serde_json::from_str(&eval_neuron(src)).unwrap();
        assert!(parsed.success, "Expected embedded math stdlib execution to succeed: {:?}", parsed.errors);
        assert!(parsed.warnings.is_empty(), "Unexpected import warnings: {:?}", parsed.warnings);
        assert!(parsed.output.contains("25"));
        assert!(parsed.output.contains("27"));
        assert_eq!(parsed.stdlib_count, 17);
    }

    #[test]
    fn test_wasm_structured_diagnostics_and_source_carets() {
        let src = "fn safe(x: Temporal[Tensor, 0]) -> Tensor:\n  return x.snapshot()\n\nfn main():\n  let p: Temporal[Tensor, 0] = zeros(2, 2)\n  safe(p.after(1))\n";
        let json_res = type_check(src);
        let parsed: WasmResult = serde_json::from_str(&json_res).unwrap();
        assert!(!parsed.success);
        assert!(!parsed.diagnostics.is_empty());
        assert!(parsed.diagnostics.iter().any(|d| d.code == "TemporalLeak"));
        assert!(parsed.errors.iter().any(|e| e.contains("safe(p.after(1))") && e.contains("^^^")));
    }

    #[test]
    fn test_wasm_precision_f32_and_f64() {
        let src = "fn main():\n  let a = ones(2, 2) * 3.0\n  print(a.sum())\n";
        let res_f32: WasmResult = serde_json::from_str(&eval_neuron_with_precision(src, "f32")).unwrap();
        assert!(res_f32.success, "{:?}", res_f32.errors);
        assert_eq!(res_f32.precision, "f32");
        assert!(res_f32.output.contains("12"));

        let res_bad: WasmResult = serde_json::from_str(&eval_neuron_with_precision(src, "f16")).unwrap();
        assert!(!res_bad.success);
    }

    #[test]
    fn test_wasm_ergonomics_hessian_and_forget() {
        let src = r#"fn main():
  let nums = [10, 20, 30, 40]
  print("last=" + str(nums[-1]))
  print("slice=" + str(sum(nums[1:3])))
  for i in range(0, 5, 2):
    print(i)
  let w: Tensor[1] = zeros(1) + 10.0
  let diff = 3.0 * w - 6.0
  let loss = 0.5 * diff * diff
  let h = hessian(loss, wrt=w)
  print(h)
"#;
        let parsed: WasmResult = serde_json::from_str(&eval_neuron(src)).unwrap();
        assert!(parsed.success, "Ergonomics/Hessian failed in WASM: {:?}", parsed.errors);
        assert!(parsed.output.contains("last=40"));
        assert!(parsed.output.contains("slice=50"));
        assert!(parsed.output.contains("9"));
    }

    #[test]
    fn test_wasm_causal_identification_backdoor_and_hedge() {
        // Canonical frontdoor graph: X -> M -> Y, X <-> Y (identifiable!)
        let frontdoor: WasmCausalIdentification = serde_json::from_str(&identify_causal_effect(
            r#"["X","M","Y"]"#,
            r#"[["X","M"],["M","Y"]]"#,
            r#"[["X","Y"]]"#,
            r#"["Y"]"#,
            r#"["X"]"#,
            "[]",
        ))
        .unwrap();
        assert!(frontdoor.success);
        assert!(frontdoor.identifiable);

        // Bow graph: X -> Y, X <-> Y (non-identifiable, ID-Hedge!)
        let bow: WasmCausalIdentification = serde_json::from_str(&identify_causal_effect(
            r#"["X","Y"]"#,
            r#"[["X","Y"]]"#,
            r#"[["X","Y"]]"#,
            r#"["Y"]"#,
            r#"["X"]"#,
            "[]",
        ))
        .unwrap();
        assert!(bow.success);
        assert!(!bow.identifiable);
        assert_eq!(bow.method, "ID-Hedge");
        assert!(bow.hedge.is_some());
    }

    #[test]
    fn test_wasm_tooling_and_virtual_modules() {
        let info: WasmEngineInfo = serde_json::from_str(&engine_info()).unwrap();
        assert_eq!(info.stdlib_count, 17);
        assert!(info.causal_id_supported);

        let mods: Vec<WasmStdlibModuleInfo> = serde_json::from_str(&list_stdlib_modules()).unwrap();
        assert_eq!(mods.len(), 17);

        register_virtual_module("custom_mod", "fn triple(x: Int) -> Int:\n  return x * 3\n");
        let res: WasmResult = serde_json::from_str(&eval_neuron("import custom_mod\nfn main() -> Int:\n  return triple(7)\n")).unwrap();
        clear_virtual_modules();
        assert!(res.success, "{:?}", res.errors);
        assert!(res.output.contains("21"));
    }
}
