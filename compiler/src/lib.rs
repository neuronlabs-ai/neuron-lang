/// NEURON Compiler — the complete frontend for the NEURON language.
///
/// Provides: Lexer → Parser → TypeChecker → IR Lowering
/// Now with module import resolution.

pub mod token;
pub mod lexer;
pub mod ast;
pub mod parser;
pub mod errors;
pub mod types;
pub mod ir;
pub mod lower;
pub mod transpiler;
pub mod cuda_codegen;
pub mod triton_codegen;
pub mod optimize;

use errors::CompileResult;
use ir::IRProgram;
use ast::{Expr, Program, Stmt, TopLevel};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// Compile result: contains the IR program and any diagnostics.
pub struct CompileOutput {
    pub ir: IRProgram,
    pub result: CompileResult,
}

/// Search paths for module resolution, in priority order:
/// 1. Same directory as the importing file
/// 2. stdlib/ relative to the source file's directory
/// 3. stdlib/ relative to the compiler binary (for installed usage)
/// 4. NEURON_PATH environment variable (colon/semicolon separated)
fn resolve_module_path(module_name: &str, source_path: &str) -> Option<PathBuf> {
    // Convert module.submodule to module/submodule
    let relative = module_name.replace('.', std::path::MAIN_SEPARATOR_STR);

    let source = Path::new(source_path);
    let source_dir = source.parent().unwrap_or(Path::new("."));

    // Search order:
    let search_dirs: Vec<PathBuf> = vec![
        // 1. Same directory as the source file
        source_dir.to_path_buf(),
        // 2. stdlib/ relative to the source file
        source_dir.join("stdlib"),
        // 3. ../stdlib/ (if source is in examples/ or src/)
        source_dir.join("..").join("stdlib"),
        // 4. stdlib/ in current working directory
        PathBuf::from("stdlib"),
    ];

    let extensions = vec!["neuron", "nr"];

    for dir in &search_dirs {
        for ext in &extensions {
            let candidate = dir.join(format!("{}.{}", relative, ext));
            if candidate.exists() {
                return Some(candidate);
            }
        }
    }

    // 5. Check NEURON_PATH environment variable
    if let Ok(neuron_path) = std::env::var("NEURON_PATH") {
        let sep = if cfg!(windows) { ';' } else { ':' };
        for dir in neuron_path.split(sep) {
            for ext in &extensions {
                let candidate = Path::new(dir).join(format!("{}.{}", relative, ext));
                if candidate.exists() {
                    return Some(candidate);
                }
            }
        }
    }

    None
}

/// Parse a single source file into a Program AST.
fn parse_source(source: &str, filename: &str) -> Result<Program, CompileResult> {
    let tokens = match lexer::Lexer::new(source).tokenize() {
        Ok(t) => t,
        Err(e) => {
            let mut result = CompileResult::new(filename);
            result.add_error(e);
            return Err(result);
        }
    };

    match parser::Parser::new(tokens, filename).parse() {
        Ok(p) => Ok(p),
        Err(e) => {
            let mut result = CompileResult::new(filename);
            result.add_error(e);
            Err(result)
        }
    }
}

/// Lookup an imported module either from virtual in-memory modules (WASM / embedded stdlib)
/// or from disk paths relative to the source file and `stdlib/`.
fn load_module_source(
    module_name: &str,
    source_path: &str,
    virtual_modules: Option<&HashMap<String, String>>,
) -> Result<Option<(String, String)>, String> {
    if let Some(vmods) = virtual_modules {
        let slash_name = module_name.replace('.', "/");
        let candidates = [
            module_name.to_string(),
            slash_name.clone(),
            format!("{}.nr", slash_name),
            format!("stdlib/{}.nr", slash_name),
        ];
        for key in &candidates {
            if let Some(src) = vmods.get(key) {
                let display_path = if key.ends_with(".nr") {
                    key.clone()
                } else {
                    format!("stdlib/{}.nr", slash_name)
                };
                return Ok(Some((display_path, src.clone())));
            }
        }
    }

    if let Some(module_path) = resolve_module_path(module_name, source_path) {
        let module_source = std::fs::read_to_string(&module_path)
            .map_err(|e| format!("Cannot read module '{}': {}", module_name, e))?;
        let module_path_str = module_path.to_string_lossy().to_string();
        return Ok(Some((module_path_str, module_source)));
    }

    Ok(None)
}

/// Resolve all imports in a program by loading and parsing imported modules.
/// Returns a new program with imported declarations prepended.
/// Tracks already-imported modules to prevent cycles and duplicates.
fn resolve_imports(
    program: Program,
    source_path: &str,
    imported: &mut HashSet<String>,
    result: &mut CompileResult,
    virtual_modules: Option<&HashMap<String, String>>,
) -> Program {
    let mut merged_top_levels: Vec<TopLevel> = Vec::new();

    // First pass: process imports and collect imported declarations
    for tl in &program.top_levels {
        if let TopLevel::Import(imp) = tl {
            if imp.is_python {
                // Python interop imports — skip file resolution, keep the Import node
                continue;
            }

            let module_name = &imp.module;

            // Skip if already imported (cycle prevention)
            if imported.contains(module_name) {
                continue;
            }

            // Resolve the module file or virtual module
            match load_module_source(module_name, source_path, virtual_modules) {
                Ok(Some((module_path_str, module_source))) => {
                    imported.insert(module_name.clone());

                    match parse_source(&module_source, &module_path_str) {
                        Ok(module_program) => {
                            // Recursively resolve imports in the imported module
                            let resolved = resolve_imports(
                                module_program,
                                &module_path_str,
                                imported,
                                result,
                                virtual_modules,
                            );

                            // If specific names were requested (from X import A, B), include the
                            // requested declarations plus any module-internal helper declarations
                            // they transitively depend on (e.g., kaiming_uniform inside Linear).
                            let names = &imp.names;
                            if names.is_empty() {
                                for mod_tl in resolved.top_levels {
                                    match &mod_tl {
                                        TopLevel::Fn(f) if f.name == "main" => continue,
                                        _ => merged_top_levels.push(mod_tl),
                                    }
                                }
                            } else {
                                let selected_set = collect_transitive_imports(&resolved.top_levels, names);
                                for mod_tl in resolved.top_levels {
                                    if let Some(name) = top_level_decl_name(&mod_tl) {
                                        if selected_set.contains(name) {
                                            merged_top_levels.push(mod_tl);
                                        }
                                    }
                                }
                            }
                        }
                        Err(parse_err) => {
                            for err in parse_err.errors {
                                result.add_warning(errors::NeuronWarning::new(
                                    errors::WarningCode::ImportWarning,
                                    format!("Error in imported module '{}': {}", module_name, err),
                                    imp.span.clone(),
                                ));
                            }
                        }
                    }
                }
                Err(read_err) => {
                    result.add_warning(errors::NeuronWarning::new(
                        errors::WarningCode::ImportWarning,
                        read_err,
                        imp.span.clone(),
                    ));
                }
                Ok(None) => {
                    // Module not found — add a warning but don't fail
                    // (the type checker already defines imported names as Any)
                    result.add_warning(errors::NeuronWarning::new(
                        errors::WarningCode::ImportWarning,
                        format!(
                            "Module '{}' not found in search paths (stdlib/, ./, NEURON_PATH)",
                            module_name
                        ),
                        imp.span.clone(),
                    ));
                }
            }
        }
    }

    // Second pass: add all original top-level declarations (including Import nodes)
    for tl in program.top_levels {
        merged_top_levels.push(tl);
    }

    Program {
        top_levels: merged_top_levels,
    }
}

fn top_level_decl_name(tl: &TopLevel) -> Option<&str> {
    match tl {
        TopLevel::Fn(f) => Some(f.name.as_str()),
        TopLevel::Model(m) => Some(m.name.as_str()),
        TopLevel::Layer(l) => Some(l.name.as_str()),
        TopLevel::Agent(a) => Some(a.name.as_str()),
        TopLevel::Causal(c) => Some(c.name.as_str()),
        _ => None,
    }
}

fn collect_transitive_imports(top_levels: &[TopLevel], roots: &[String]) -> HashSet<String> {
    let mut selected: HashSet<String> = roots.iter().cloned().collect();
    let mut queue: Vec<String> = roots.to_vec();
    while let Some(cur) = queue.pop() {
        for tl in top_levels {
            if top_level_decl_name(tl) == Some(cur.as_str()) {
                let mut refs = HashSet::new();
                collect_tl_idents(tl, &mut refs);
                for r in refs {
                    if selected.insert(r.clone()) {
                        queue.push(r);
                    }
                }
            }
        }
    }
    selected
}

fn collect_tl_idents(tl: &TopLevel, refs: &mut HashSet<String>) {
    match tl {
        TopLevel::Fn(f) => {
            for p in &f.params {
                if let Some(ref d) = p.default { collect_expr_idents(d, refs); }
            }
            for s in &f.body { collect_stmt_idents(s, refs); }
        }
        TopLevel::Model(m) => {
            for f in &m.fields {
                if let Some(ref d) = f.default { collect_expr_idents(d, refs); }
            }
            for met in &m.methods {
                for s in &met.body { collect_stmt_idents(s, refs); }
            }
        }
        TopLevel::Layer(l) => {
            for f in &l.fields {
                if let Some(ref d) = f.default { collect_expr_idents(d, refs); }
            }
            for met in &l.methods {
                for s in &met.body { collect_stmt_idents(s, refs); }
            }
        }
        TopLevel::Agent(a) => {
            for f in &a.fields {
                if let Some(ref d) = f.default { collect_expr_idents(d, refs); }
            }
            for met in &a.methods {
                for s in &met.body { collect_stmt_idents(s, refs); }
            }
        }
        _ => {}
    }
}

fn collect_stmt_idents(stmt: &Stmt, refs: &mut HashSet<String>) {
    match stmt {
        Stmt::Let(l) => collect_expr_idents(&l.value, refs),
        Stmt::Assign(a) => {
            match &a.target {
                ast::AssignTarget::Var(name) => { refs.insert(name.clone()); }
                ast::AssignTarget::Field { obj, .. } => { refs.insert(obj.clone()); }
                ast::AssignTarget::Index { target, index } => {
                    refs.insert(target.clone());
                    collect_expr_idents(index, refs);
                }
            }
            collect_expr_idents(&a.value, refs);
        }
        Stmt::For(f) => {
            collect_expr_idents(&f.iter_expr, refs);
            for s in &f.body { collect_stmt_idents(s, refs); }
        }
        Stmt::While(w) => {
            collect_expr_idents(&w.cond, refs);
            for s in &w.body { collect_stmt_idents(s, refs); }
        }
        Stmt::If(i) => {
            collect_expr_idents(&i.cond, refs);
            for s in &i.then_body { collect_stmt_idents(s, refs); }
            for s in &i.else_body { collect_stmt_idents(s, refs); }
        }
        Stmt::Return(r) => collect_expr_idents(&r.value, refs),
        Stmt::Update(u) => collect_expr_idents(&u.expr, refs),
        Stmt::Expr(e) => collect_expr_idents(&e.expr, refs),
        Stmt::Constraint(c) => collect_expr_idents(&c.expr, refs),
    }
}

fn collect_expr_idents(expr: &Expr, refs: &mut HashSet<String>) {
    match expr {
        Expr::Ident(n, _) => { refs.insert(n.clone()); }
        Expr::BinOp(b) => { collect_expr_idents(&b.left, refs); collect_expr_idents(&b.right, refs); }
        Expr::UnaryOp(u) => collect_expr_idents(&u.operand, refs),
        Expr::FnCall(c) => {
            collect_expr_idents(&c.callee, refs);
            for a in &c.args { collect_expr_idents(&a.value, refs); }
        }
        Expr::Index(idx) => {
            collect_expr_idents(&idx.obj, refs);
            for item in &idx.indices {
                match item {
                    ast::IndexItem::Expr(e) => collect_expr_idents(e, refs),
                    ast::IndexItem::Slice { start, end } => {
                        if let Some(s) = start { collect_expr_idents(s, refs); }
                        if let Some(e) = end { collect_expr_idents(e, refs); }
                    }
                    ast::IndexItem::Full => {}
                }
            }
        }
        Expr::Dot(d) => collect_expr_idents(&d.obj, refs),
        Expr::Grad(g) => collect_expr_idents(&g.expr, refs),
        Expr::StopGrad(e, _) => collect_expr_idents(e, refs),
        Expr::Hessian(h) => collect_expr_idents(&h.expr, refs),
        Expr::Hvp(h) => { collect_expr_idents(&h.expr, refs); collect_expr_idents(&h.v, refs); }
        Expr::Do(d) => { for (_, val) in &d.assignments { collect_expr_idents(val, refs); } }
        Expr::Observe(o) => {
            collect_expr_idents(&o.obj, refs);
            for (_, val) in &o.assignments { collect_expr_idents(val, refs); }
        }
        Expr::Explain(e) => collect_expr_idents(&e.expr, refs),
        Expr::Merge(m) => {
            collect_expr_idents(&m.left, refs);
            collect_expr_idents(&m.right, refs);
            if let Some(ref s) = m.strategy { collect_expr_idents(s, refs); }
        }
        Expr::Forget(f) => {
            collect_expr_idents(&f.obj, refs);
            for a in &f.args { collect_expr_idents(&a.value, refs); }
        }
        Expr::List(elems, _) | Expr::Tuple(elems, _) => { for e in elems { collect_expr_idents(e, refs); } }
        Expr::Dict(entries, _) => { for (k, v) in entries { collect_expr_idents(k, refs); collect_expr_idents(v, refs); } }
        Expr::ListComp(lc) => { collect_expr_idents(&lc.iter, refs); collect_expr_idents(&lc.expr, refs); }
        Expr::Lambda { body, .. } => collect_expr_idents(body, refs),
        Expr::SearchExpr(s) => { collect_expr_idents(&s.space, refs); collect_expr_idents(&s.evaluate, refs); }
        Expr::RecallExpr(r) => { collect_expr_idents(&r.memory, refs); collect_expr_idents(&r.query, refs); }
        Expr::StoreExpr(s) => { collect_expr_idents(&s.memory, refs); collect_expr_idents(&s.item, refs); }
        _ => {}
    }
}

fn compile_program_inner(
    program: Program,
    filename: &str,
    extra_warnings: Vec<errors::NeuronWarning>,
) -> Result<CompileOutput, CompileResult> {
    // Phase 3: Type check
    let mut checker = types::TypeChecker::new(filename);
    checker.check(&program);

    // Merge import warnings into type checker result
    for warn in extra_warnings {
        checker.result.add_warning(warn);
    }

    let type_result = checker.result;

    if type_result.has_errors() {
        return Err(type_result);
    }

    // Phase 4: Lower to IR
    let lowerer = lower::Lowerer::new();
    let mut ir = lowerer.lower(&program);

    // Phase 5: Optimize IR
    optimize::optimize_program(&mut ir);

    Ok(CompileOutput {
        ir,
        result: type_result,
    })
}

/// Compile source code through all frontend phases (no import resolution).
pub fn compile(source: &str, filename: &str) -> Result<CompileOutput, CompileResult> {
    let program = parse_source(source, filename)?;
    compile_program_inner(program, filename, vec![])
}

fn compile_resolved(
    source: &str,
    filename: &str,
    virtual_modules: Option<&HashMap<String, String>>,
) -> Result<CompileOutput, CompileResult> {
    let program = parse_source(source, filename)?;

    // Resolve imports
    let mut imported = HashSet::new();
    let mut import_result = CompileResult::new(filename);
    let resolved_program = resolve_imports(program, filename, &mut imported, &mut import_result, virtual_modules);

    compile_program_inner(resolved_program, filename, import_result.warnings)
}

fn check_resolved(
    source: &str,
    filename: &str,
    virtual_modules: Option<&HashMap<String, String>>,
) -> CompileResult {
    let program = match parse_source(source, filename) {
        Ok(p) => p,
        Err(result) => return result,
    };

    let mut imported = HashSet::new();
    let mut import_result = CompileResult::new(filename);
    let resolved_program = resolve_imports(program, filename, &mut imported, &mut import_result, virtual_modules);

    let mut checker = types::TypeChecker::new(filename);
    checker.check(&resolved_program);

    for warn in import_result.warnings {
        checker.result.add_warning(warn);
    }

    checker.result
}

/// Compile source code with full import resolution.
/// Resolves `import X` and `from X import Y` by loading .nr files
/// from stdlib/, the source directory, or NEURON_PATH.
pub fn compile_with_imports(source: &str, filename: &str) -> Result<CompileOutput, CompileResult> {
    compile_resolved(source, filename, None)
}

/// Compile source code using virtual/in-memory modules (e.g., embedded WASM stdlib) before disk paths.
pub fn compile_with_virtual_imports(
    source: &str,
    filename: &str,
    virtual_modules: &HashMap<String, String>,
) -> Result<CompileOutput, CompileResult> {
    compile_resolved(source, filename, Some(virtual_modules))
}

/// Type-check only with import resolution. Used for `neuronc check`.
pub fn check_with_imports(source: &str, filename: &str) -> CompileResult {
    check_resolved(source, filename, None)
}

/// Type-check using virtual/in-memory modules (e.g., embedded WASM stdlib) before disk paths.
pub fn check_with_virtual_imports(
    source: &str,
    filename: &str,
    virtual_modules: &HashMap<String, String>,
) -> CompileResult {
    check_resolved(source, filename, Some(virtual_modules))
}

/// Type-check only (no IR generation, no import resolution). Used for basic checks.
pub fn check_only(source: &str, filename: &str) -> CompileResult {
    let program = match parse_source(source, filename) {
        Ok(p) => p,
        Err(result) => return result,
    };

    let mut checker = types::TypeChecker::new(filename);
    checker.check(&program);
    checker.result
}

