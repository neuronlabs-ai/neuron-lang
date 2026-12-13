/// NEURON AST → IR lowering pass.
///
/// Translates the typed AST into NEURON IR, resolving grad(), update,
/// function calls, and all expression nodes into IR operations.

use crate::ast::*;
use crate::ir::*;

fn extract_int_arg(expr: &Expr) -> Option<i64> {
    match expr {
        Expr::IntLit(val, _) => Some(*val),
        Expr::UnaryOp(u) => {
            if matches!(u.op, UnaryOp::Neg) {
                if let Expr::IntLit(val, _) = &u.operand {
                    Some(-*val)
                } else {
                    None
                }
            } else {
                None
            }
        }
        _ => None,
    }
}

pub struct Lowerer {
    program: IRProgram,
    next_id: ValueId,
    /// Maps variable names to their current ValueId
    env: Vec<std::collections::HashMap<String, ValueId>>,
    current_blocks: Vec<BasicBlock>,
    current_block_id: Option<BlockId>,
    /// Maps Python import aliases to their real module names (e.g., "np" → "numpy")
    python_modules: std::collections::HashMap<String, String>,
}

impl Lowerer {
    pub fn new() -> Self {
        Self {
            program: IRProgram::new(),
            next_id: 0,
            env: vec![std::collections::HashMap::new()],
            current_blocks: Vec::new(),
            current_block_id: None,
            python_modules: std::collections::HashMap::new(),
        }
    }

    fn fresh_id(&mut self) -> ValueId {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn new_block(&mut self) -> BlockId {
        let id = self.current_blocks.len();
        self.current_blocks.push(BasicBlock {
            id,
            instructions: Vec::new(),
            terminator: Terminator::Return(None),
        });
        id
    }

    fn terminate(&mut self, term: Terminator) {
        if let Some(bid) = self.current_block_id {
            self.current_blocks[bid].terminator = term;
        }
        self.current_block_id = None;
    }

    fn push_scope(&mut self) {
        self.env.push(std::collections::HashMap::new());
    }

    fn pop_scope(&mut self) {
        self.env.pop();
    }

    fn define(&mut self, name: &str, id: ValueId) {
        if let Some(scope) = self.env.last_mut() {
            scope.insert(name.to_string(), id);
        }
    }

    fn lookup(&self, name: &str) -> Option<ValueId> {
        for scope in self.env.iter().rev() {
            if let Some(&id) = scope.get(name) { return Some(id); }
        }
        None
    }

    fn emit(&mut self, _func: &mut IRFunction, op: IROp, inputs: Vec<ValueId>, output_type: IRType) -> ValueId {
        let id = self.fresh_id();
        let grad_fn = match &op {
            IROp::Add | IROp::Sub | IROp::Mul | IROp::Div | IROp::MatMul
            | IROp::ReLU | IROp::GeLU | IROp::Sigmoid | IROp::Tanh
            | IROp::Softmax { .. } | IROp::CrossEntropy | IROp::MSELoss => Some(GradFn::Builtin),
            _ => None,
        };
        let node = IRNode {
            id,
            op,
            inputs,
            output_type,
            output_shape: vec![],
            grad_fn,
            device: DeviceTarget::Auto,
            temporal_dir: None,
            effects: vec![],
        };
        if let Some(bid) = self.current_block_id {
            self.current_blocks[bid].instructions.push(node);
        }
        id
    }

    pub fn lower(mut self, program: &Program) -> IRProgram {
        // Collect all top-level statements into a __main__ function
        let mut main_fn = IRFunction::new("main");
        let mut has_main_stmts = false;

        self.current_blocks = Vec::new();
        let entry = self.new_block();
        self.current_block_id = Some(entry);

        for tl in &program.top_levels {
            match tl {
                TopLevel::Let(_) | TopLevel::Expr(_) | TopLevel::Update(_) => {
                    has_main_stmts = true;
                }
                _ => {}
            }
            self.lower_top_level_into(tl, &mut main_fn);
        }

        if has_main_stmts {
            if self.current_block_id.is_some() {
                self.terminate(Terminator::Return(None));
            }
            main_fn.blocks = std::mem::take(&mut self.current_blocks);
            main_fn.entry = entry;
            self.program.functions.push(main_fn);
        }

        self.program
    }

    fn lower_top_level_into(&mut self, tl: &TopLevel, main_fn: &mut IRFunction) {
        match tl {
            TopLevel::Import(imp) => {
                // Track Python imports so calls to them emit PythonCall
                if imp.is_python {
                    let alias = imp.alias.as_ref().unwrap_or(&imp.module).clone();
                    let real_module = imp.module.clone();
                    self.python_modules.insert(alias, real_module);
                }
            }
            TopLevel::Fn(f) => {
                let ir_fn = self.lower_fn_decl(f);
                self.program.functions.push(ir_fn);
            }
            TopLevel::Model(m) => {
                // Lower each method as a function
                for method in &m.methods {
                    let mut ir_fn = self.lower_fn_decl(method);
                    ir_fn.name = format!("{}_{}", m.name, method.name);
                    self.program.functions.push(ir_fn);
                }
                
                let saved_blocks = std::mem::take(&mut self.current_blocks);
                let saved_block_id = self.current_block_id;
                let saved_env = std::mem::replace(&mut self.env, vec![std::collections::HashMap::new()]);

                self.current_blocks = Vec::new();
                let entry = self.new_block();
                self.current_block_id = Some(entry);

                // Create constructor function
                let mut ctor = IRFunction::new(format!("{}_new", m.name));
                for p in &m.params {
                    let id = self.fresh_id();
                    ctor.params.push(IRParam {
                        name: p.name.clone(),
                        ty: IRType::Any,
                        id,
                    });
                }
                // Save parameters as fields
                for p in &m.params {
                    let param_id = ctor.params.iter().find(|param| param.name == p.name).map(|param| param.id);
                    if let Some(pid) = param_id {
                        self.emit(&mut ctor, IROp::Store { name: format!("self.{}", p.name) }, vec![pid], IRType::Void);
                    }
                }
                // Init fields
                for field in &m.fields {
                    if let Some(ref default) = field.default {
                        let val_id = self.lower_expr(&mut ctor, default);
                        self.emit(&mut ctor, IROp::Store { name: format!("self.{}", field.name) }, vec![val_id], IRType::Void);
                    }
                }
                
                self.terminate(Terminator::Return(None));
                ctor.blocks = std::mem::take(&mut self.current_blocks);
                ctor.entry = entry;
                ctor.return_type = IRType::Any;
                self.program.functions.push(ctor);

                self.current_blocks = saved_blocks;
                self.current_block_id = saved_block_id;
                self.env = saved_env;
            }
            TopLevel::Layer(l) => {
                for method in &l.methods {
                    let mut ir_fn = self.lower_fn_decl(method);
                    ir_fn.name = format!("{}_{}", l.name, method.name);
                    self.program.functions.push(ir_fn);
                }
                
                let saved_blocks = std::mem::take(&mut self.current_blocks);
                let saved_block_id = self.current_block_id;
                let saved_env = std::mem::replace(&mut self.env, vec![std::collections::HashMap::new()]);

                self.current_blocks = Vec::new();
                let entry = self.new_block();
                self.current_block_id = Some(entry);

                // Create constructor function
                let mut ctor = IRFunction::new(format!("{}_new", l.name));
                for p in &l.params {
                    let id = self.fresh_id();
                    ctor.params.push(IRParam {
                        name: p.name.clone(),
                        ty: IRType::Any,
                        id,
                    });
                }
                // Save parameters as fields
                for p in &l.params {
                    let param_id = ctor.params.iter().find(|param| param.name == p.name).map(|param| param.id);
                    if let Some(pid) = param_id {
                        self.emit(&mut ctor, IROp::Store { name: format!("self.{}", p.name) }, vec![pid], IRType::Void);
                    }
                }
                // Init fields
                for field in &l.fields {
                    if let Some(ref default) = field.default {
                        let val_id = self.lower_expr(&mut ctor, default);
                        self.emit(&mut ctor, IROp::Store { name: format!("self.{}", field.name) }, vec![val_id], IRType::Void);
                    }
                }
                
                self.terminate(Terminator::Return(None));
                ctor.blocks = std::mem::take(&mut self.current_blocks);
                ctor.entry = entry;
                ctor.return_type = IRType::Any;
                self.program.functions.push(ctor);

                self.current_blocks = saved_blocks;
                self.current_block_id = saved_block_id;
                self.env = saved_env;
            }
            TopLevel::Agent(a) => {
                for method in &a.methods {
                    let mut ir_fn = self.lower_fn_decl(method);
                    ir_fn.name = format!("{}_{}", a.name, method.name);
                    self.program.functions.push(ir_fn);
                }
                
                let saved_blocks = std::mem::take(&mut self.current_blocks);
                let saved_block_id = self.current_block_id;
                let saved_env = std::mem::replace(&mut self.env, vec![std::collections::HashMap::new()]);

                self.current_blocks = Vec::new();
                let entry = self.new_block();
                self.current_block_id = Some(entry);

                // Create constructor function
                let mut ctor = IRFunction::new(format!("{}_new", a.name));
                for p in &a.params {
                    let id = self.fresh_id();
                    ctor.params.push(IRParam {
                        name: p.name.clone(),
                        ty: IRType::Any,
                        id,
                    });
                }
                // Save parameters as fields
                for p in &a.params {
                    let param_id = ctor.params.iter().find(|param| param.name == p.name).map(|param| param.id);
                    if let Some(pid) = param_id {
                        self.emit(&mut ctor, IROp::Store { name: format!("self.{}", p.name) }, vec![pid], IRType::Void);
                    }
                }
                // Init fields
                for field in &a.fields {
                    if let Some(ref default) = field.default {
                        let val_id = self.lower_expr(&mut ctor, default);
                        self.emit(&mut ctor, IROp::Store { name: format!("self.{}", field.name) }, vec![val_id], IRType::Void);
                    }
                }
                
                self.terminate(Terminator::Return(None));
                ctor.blocks = std::mem::take(&mut self.current_blocks);
                ctor.entry = entry;
                ctor.return_type = IRType::Any;
                self.program.functions.push(ctor);

                self.current_blocks = saved_blocks;
                self.current_block_id = saved_block_id;
                self.env = saved_env;
            }
            TopLevel::Let(l) => {
                // Lower into main function
                let val_id = self.lower_expr(main_fn, &l.value);
                self.define(&l.name, val_id);
                self.emit(main_fn, IROp::Store { name: l.name.clone() }, vec![val_id], IRType::Void);
            }
            TopLevel::Expr(e) => {
                // Lower expression into main function
                self.lower_expr(main_fn, &e.expr);
            }
            TopLevel::Update(u) => {
                let (opt_op, loss_id) = self.extract_optimizer(&u.expr, main_fn, u.target.clone());
                if let Some(lid) = loss_id {
                    self.emit(main_fn, IROp::Backward, vec![lid], IRType::Void);
                }
                self.emit(main_fn, opt_op, vec![], IRType::Void);
            }
            TopLevel::Causal(c) => {
                let mut vars = Vec::new();
                for edge in &c.edges {
                    for s in &edge.sources {
                        if !vars.contains(s) {
                            vars.push(s.clone());
                        }
                    }
                    if let Some(ref t) = &edge.target {
                        if !vars.contains(t) {
                            vars.push(t.clone());
                        }
                    }
                }
                let mut edge_strs = Vec::new();
                for edge in &c.edges {
                    if let Some(ref t) = edge.target {
                        for s in &edge.sources {
                            let sep = if edge.kind == CausalEdgeKind::Confounded { "<->" } else { "->" };
                            if let Some(w) = edge.weight {
                                edge_strs.push(format!("{}{}{}={}", s, sep, t, w));
                            } else {
                                edge_strs.push(format!("{}{}{}", s, sep, t));
                            }
                        }
                    }
                }
                let val_str = format!("causal_model:{}:variables={}:edges={}", c.name, vars.join(","), edge_strs.join(","));
                self.program.globals.push(IRGlobal {
                    name: c.name.clone(),
                    value: IRConst::String(val_str),
                    ty: IRType::Any,
                });
            }
            _ => {}
        }
    }

    fn lower_fn_decl(&mut self, f: &FnDecl) -> IRFunction {
        let mut ir_fn = IRFunction::new(&f.name);

        // Save the outer scope stack and start fresh for this function.
        // This prevents the function body from resolving global variable names
        // to SSA IDs that belong to a different function's IR. Instead,
        // unresolved names will emit Load nodes resolved at runtime from vm.globals.
        let saved_env = std::mem::replace(&mut self.env, vec![std::collections::HashMap::new()]);

        for p in &f.params {
            let id = self.fresh_id();
            ir_fn.params.push(IRParam {
                name: p.name.clone(),
                ty: p.type_ann.as_ref().map(|t| self.lower_type(t)).unwrap_or(IRType::Any),
                id,
            });
            self.define(&p.name, id);
        }

        ir_fn.return_type = f.return_type.as_ref().map(|t| self.lower_type(t)).unwrap_or(IRType::Void);

        // Check annotations for @opaque
        ir_fn.is_differentiable = !f.annotations.iter().any(|a| a.name == "opaque");

        let saved_blocks = std::mem::take(&mut self.current_blocks);
        let saved_block_id = self.current_block_id;

        self.current_blocks = Vec::new();
        let entry = self.new_block();
        self.current_block_id = Some(entry);

        // Lower body
        for stmt in &f.body {
            self.lower_stmt(&mut ir_fn, stmt);
        }

        if self.current_block_id.is_some() {
            self.terminate(Terminator::Return(None));
        }

        ir_fn.blocks = std::mem::take(&mut self.current_blocks);
        ir_fn.entry = entry;

        self.current_blocks = saved_blocks;
        self.current_block_id = saved_block_id;

        // Restore the outer scope stack
        self.env = saved_env;
        ir_fn
    }

    /// Recognizes textbook Lucas-Lehmer recurrence loops:
    ///   while i < p - 2:
    ///       s = (s * s - 2) % mp
    ///       i = i + 1
    /// Extracts: (s_var, i_var, p_expr, c)
    fn match_lucas_lehmer_loop(&self, w: &WhileStmt) -> Option<(String, String, Expr, i64)> {
        // Match condition: i < p - 2
        let (i_var, p_expr) = match &w.cond {
            Expr::BinOp(bin) if bin.op == BinOp::Lt => {
                let i_name = match &bin.left {
                    Expr::Ident(name, _) => name.clone(),
                    _ => return None,
                };
                let p_ex = match &bin.right {
                    Expr::BinOp(sub) if sub.op == BinOp::Sub => {
                        match &sub.right {
                            Expr::IntLit(2, _) => sub.left.clone(),
                            _ => return None,
                        }
                    }
                    _ => return None,
                };
                (i_name, p_ex)
            }
            _ => return None,
        };

        // Match body: exactly 2 statements updating s and i
        if w.body.len() != 2 {
            return None;
        }

        let mut s_var_found: Option<(String, i64)> = None;
        let mut i_inc_found = false;

        for stmt in &w.body {
            let (target_var, expr) = match stmt {
                Stmt::Let(l) => (l.name.clone(), &l.value),
                Stmt::Update(u) => (u.target.clone(), &u.expr),
                _ => return None,
            };

            if target_var == i_var {
                // i = i + 1 or i = 1 + i
                if let Expr::BinOp(add) = expr {
                    if add.op == BinOp::Add {
                        let is_i_plus_1 = match (&add.left, &add.right) {
                            (Expr::Ident(n, _), Expr::IntLit(1, _)) if n == &i_var => true,
                            (Expr::IntLit(1, _), Expr::Ident(n, _)) if n == &i_var => true,
                            _ => false,
                        };
                        if is_i_plus_1 {
                            i_inc_found = true;
                            continue;
                        }
                    }
                }
                return None;
            } else {
                // s = (s * s - c) % mp
                if let Expr::BinOp(mod_bin) = expr {
                    if mod_bin.op == BinOp::Mod {
                        if let Expr::BinOp(sub_bin) = &mod_bin.left {
                            if sub_bin.op == BinOp::Sub {
                                let c = match &sub_bin.right {
                                    Expr::IntLit(v, _) => *v,
                                    _ => return None,
                                };
                                if let Expr::BinOp(mul_bin) = &sub_bin.left {
                                    if mul_bin.op == BinOp::Mul {
                                        let is_square = match (&mul_bin.left, &mul_bin.right) {
                                            (Expr::Ident(n1, _), Expr::Ident(n2, _)) if n1 == &target_var && n2 == &target_var => true,
                                            _ => false,
                                        };
                                        if is_square {
                                            s_var_found = Some((target_var, c));
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                return None;
            }
        }

        if let (Some((s_var, c)), true) = (s_var_found, i_inc_found) {
            Some((s_var, i_var, p_expr, c))
        } else {
            None
        }
    }

    fn lower_stmt(&mut self, func: &mut IRFunction, stmt: &Stmt) {
        match stmt {
            Stmt::Let(l) => {
                let val_id = self.lower_expr(func, &l.value);
                self.define(&l.name, val_id);
                self.emit(func, IROp::Store { name: l.name.clone() }, vec![val_id], IRType::Void);
            }
            Stmt::For(f) => {
                // Collect and invalidate variables modified inside the loop body
                let mut modified = std::collections::HashSet::new();
                self.collect_modified_vars(&f.body, &mut modified);
                for name in &modified {
                    if name != &f.var {
                        for scope in self.env.iter_mut() {
                            scope.remove(name);
                        }
                    }
                }

                let iter_id = self.lower_expr(func, &f.iter_expr);
                
                let cond_block = self.new_block();
                let body_block = self.new_block();
                let incr_block = self.new_block();
                let exit_block = self.new_block();
                
                let loop_id = self.fresh_id();
                let list_var = format!("$list_{}", loop_id);
                let idx_var = format!("$idx_{}", loop_id);
                
                // Store iter list
                self.emit(func, IROp::Store { name: list_var.clone() }, vec![iter_id], IRType::Void);
                // Store initial index (0)
                let zero_id = self.emit(func, IROp::Const(IRConst::Int(0)), vec![], IRType::I64);
                self.emit(func, IROp::Store { name: idx_var.clone() }, vec![zero_id], IRType::Void);
                
                self.terminate(Terminator::Jump(cond_block));
                
                // Condition check:
                self.current_block_id = Some(cond_block);
                let current_idx = self.emit(func, IROp::Load { name: idx_var.clone() }, vec![], IRType::I64);
                let current_list = self.emit(func, IROp::Load { name: list_var.clone() }, vec![], IRType::Any);
                let list_len = self.emit(func, IROp::ListLen, vec![current_list], IRType::I64);
                let is_less = self.emit(func, IROp::Lt, vec![current_idx, list_len], IRType::Bool);
                
                self.terminate(Terminator::Branch {
                    cond: is_less,
                    true_block: body_block,
                    false_block: exit_block,
                });
                
                // Snapshot env before body to detect modifications
                let env_snapshot: Vec<std::collections::HashMap<String, ValueId>> = self.env.iter().map(|s| s.clone()).collect();
                
                // Body:
                self.current_block_id = Some(body_block);
                let elem_id = self.emit(func, IROp::Index, vec![current_list, current_idx], IRType::Any);
                
                self.push_scope();
                self.define(&f.var, elem_id);
                self.emit(func, IROp::Store { name: f.var.clone() }, vec![elem_id], IRType::Void);
                
                for s in &f.body {
                    self.lower_stmt(func, s);
                }
                
                self.pop_scope();
                
                if self.current_block_id.is_some() {
                    self.terminate(Terminator::Jump(incr_block));
                }
                
                // Collect names modified inside the loop body
                let body_modified: std::collections::HashSet<String> = self.env.iter()
                    .zip(env_snapshot.iter())
                    .flat_map(|(current, snapshot)| {
                        current.keys()
                            .filter(|k| !snapshot.contains_key(*k) || snapshot.get(*k) != current.get(*k))
                            .cloned()
                    })
                    .collect();
                
                // Increment:
                self.current_block_id = Some(incr_block);
                let current_idx_for_incr = self.emit(func, IROp::Load { name: idx_var.clone() }, vec![], IRType::I64);
                let one_id = self.emit(func, IROp::Const(IRConst::Int(1)), vec![], IRType::I64);
                let next_idx = self.emit(func, IROp::Add, vec![current_idx_for_incr, one_id], IRType::I64);
                self.emit(func, IROp::Store { name: idx_var.clone() }, vec![next_idx], IRType::Void);
                
                self.terminate(Terminator::Jump(cond_block));
                
                // Exit: invalidate variables modified inside the loop
                // so subsequent references use runtime Load
                self.env = env_snapshot;
                for name in &body_modified {
                    for scope in self.env.iter_mut() {
                        scope.remove(name);
                    }
                }
                self.current_block_id = Some(exit_block);
            }
            Stmt::While(w) => {
                // Mathematical Semantic Recognition: Lucas-Lehmer Recurrence Loop Fusion
                if let Some((s_var, i_var, p_expr, c)) = self.match_lucas_lehmer_loop(w) {
                    let p_id = self.lower_expr(func, &p_expr);
                    self.emit(
                        func,
                        IROp::LucasLehmerRecurrence {
                            s_var: s_var.clone(),
                            i_var: i_var.clone(),
                            c,
                        },
                        vec![p_id],
                        IRType::Void,
                    );
                    for scope in self.env.iter_mut() {
                        scope.remove(&s_var);
                        scope.remove(&i_var);
                    }
                    return;
                }

                // Collect and invalidate variables modified inside the loop body
                let mut modified = std::collections::HashSet::new();
                self.collect_modified_vars(&w.body, &mut modified);
                for name in &modified {
                    for scope in self.env.iter_mut() {
                        scope.remove(name);
                    }
                }

                let cond_block = self.new_block();
                let body_block = self.new_block();
                let exit_block = self.new_block();
                
                // Jump to condition check
                self.terminate(Terminator::Jump(cond_block));
                
                // Condition block: evaluate cond, branch to body or exit
                self.current_block_id = Some(cond_block);
                let cond_id = self.lower_expr(func, &w.cond);
                self.terminate(Terminator::Branch {
                    cond: cond_id,
                    true_block: body_block,
                    false_block: exit_block,
                });
                
                // Body block: execute stmts, jump back to cond
                self.current_block_id = Some(body_block);
                for s in &w.body {
                    self.lower_stmt(func, s);
                }
                
                if self.current_block_id.is_some() {
                    self.terminate(Terminator::Jump(cond_block));
                }

                for name in &modified {
                    for scope in self.env.iter_mut() {
                        scope.remove(name);
                    }
                }

                self.current_block_id = Some(exit_block);
            }
            Stmt::If(i) => {
                let cond_id = self.lower_expr(func, &i.cond);
                let then_block = self.new_block();
                let else_block = self.new_block();
                let merge_block = self.new_block();
                
                self.terminate(Terminator::Branch {
                    cond: cond_id,
                    true_block: then_block,
                    false_block: else_block,
                });
                
                // Snapshot env before branches so we can invalidate branch-local bindings
                let env_snapshot: Vec<std::collections::HashMap<String, ValueId>> = self.env.iter().map(|s| s.clone()).collect();
                
                // Lower then branch
                self.current_block_id = Some(then_block);
                for s in &i.then_body {
                    self.lower_stmt(func, s);
                }
                if self.current_block_id.is_some() {
                    self.terminate(Terminator::Jump(merge_block));
                }
                
                // Collect names defined in then branch
                let then_defined: std::collections::HashSet<String> = self.env.iter()
                    .zip(env_snapshot.iter())
                    .flat_map(|(current, snapshot)| {
                        current.keys()
                            .filter(|k| !snapshot.contains_key(*k) || snapshot.get(*k) != current.get(*k))
                            .cloned()
                    })
                    .collect();
                
                // Restore env before lowering else branch
                self.env = env_snapshot.clone();
                
                // Lower else branch
                self.current_block_id = Some(else_block);
                for s in &i.else_body {
                    self.lower_stmt(func, s);
                }
                if self.current_block_id.is_some() {
                    self.terminate(Terminator::Jump(merge_block));
                }
                
                // Collect names defined/modified in else branch
                let else_defined: std::collections::HashSet<String> = self.env.iter()
                    .zip(env_snapshot.iter())
                    .flat_map(|(current, snapshot)| {
                        current.keys()
                            .filter(|k| !snapshot.contains_key(*k) || snapshot.get(*k) != current.get(*k))
                            .cloned()
                    })
                    .collect();
                
                // Restore env to pre-branch state, then invalidate any names
                // that were modified in either branch so that subsequent references
                // use runtime Load { name } instead of stale SSA IDs
                self.env = env_snapshot;
                let mut modified_names: std::collections::HashSet<String> = then_defined.union(&else_defined).cloned().collect();
                self.collect_modified_vars(&i.then_body, &mut modified_names);
                self.collect_modified_vars(&i.else_body, &mut modified_names);
                for name in &modified_names {
                    for scope in self.env.iter_mut() {
                        scope.remove(name);
                    }
                }
                
                self.current_block_id = Some(merge_block);
            }
            Stmt::Return(r) => {
                let val_id = self.lower_expr(func, &r.value);
                self.terminate(Terminator::Return(Some(val_id)));
            }
            Stmt::Update(u) => {
                // Extract optimizer from expression
                let (opt_op, loss_id) = self.extract_optimizer(&u.expr, func, u.target.clone());
                if let Some(lid) = loss_id {
                    self.emit(func, IROp::Backward, vec![lid], IRType::Void);
                }
                self.emit(func, opt_op, vec![], IRType::Void);
            }
            Stmt::Assign(a) => {
                let val_id = self.lower_expr(func, &a.value);
                match &a.target {
                    AssignTarget::Var(name) => {
                        self.define(name, val_id);
                        self.emit(func, IROp::Store { name: name.clone() }, vec![val_id], IRType::Void);
                    }
                    AssignTarget::Field { obj, field } => {
                        self.emit(func, IROp::Store { name: format!("{}.{}", obj, field) }, vec![val_id], IRType::Void);
                    }
                    AssignTarget::Index { target, index } => {
                        let target_id = if let Some(existing) = self.lookup(target) {
                            existing
                        } else {
                            self.emit(func, IROp::Load { name: target.clone() }, vec![], IRType::Any)
                        };
                        let idx_id = self.lower_expr(func, index);
                        let updated_id = self.emit(func, IROp::IndexSet, vec![target_id, idx_id, val_id], IRType::Any);
                        self.define(target, updated_id);
                        self.emit(func, IROp::Store { name: target.clone() }, vec![updated_id], IRType::Void);
                    }
                }
            }
            Stmt::Expr(e) => { self.lower_expr(func, &e.expr); }
            Stmt::Constraint(c) => {
                let expr_id = self.lower_expr(func, &c.expr);
                self.emit(func, IROp::EffectCheck { expected: vec!["constraint".into()] }, vec![expr_id], IRType::Void);
            }
        }
    }

    fn lower_expr(&mut self, func: &mut IRFunction, expr: &Expr) -> ValueId {
        match expr {
            Expr::IntLit(v, _) => self.emit(func, IROp::Const(IRConst::Int(*v)), vec![], IRType::I64),
            Expr::FloatLit(v, _) => self.emit(func, IROp::Const(IRConst::Float(*v)), vec![], IRType::F64),
            Expr::BoolLit(v, _) => self.emit(func, IROp::Const(IRConst::Bool(*v)), vec![], IRType::Bool),
            Expr::StringLit(s, _) => self.emit(func, IROp::Const(IRConst::String(s.clone())), vec![], IRType::String),
            Expr::Ident(name, _) => {
                self.lookup(name).unwrap_or_else(|| {
                    self.emit(func, IROp::Load { name: name.clone() }, vec![], IRType::Any)
                })
            }
            Expr::Self_(_) => {
                self.lookup("self").unwrap_or_else(|| {
                    self.emit(func, IROp::Load { name: "self".into() }, vec![], IRType::Any)
                })
            }
            Expr::BinOp(b) => {
                let left = self.lower_expr(func, &b.left);
                let right = self.lower_expr(func, &b.right);
                let op = match b.op {
                    BinOp::Add => IROp::Add,
                    BinOp::Sub => IROp::Sub,
                    BinOp::Mul => IROp::Mul,
                    BinOp::Div => IROp::Div,
                    BinOp::Mod => IROp::Mod,
                    BinOp::Pow => IROp::Pow,
                    BinOp::MatMul => IROp::MatMul,
                    BinOp::Lt => IROp::Lt,
                    BinOp::Lte => IROp::Lte,
                    BinOp::Gt => IROp::Gt,
                    BinOp::Gte => IROp::Gte,
                    BinOp::Eq => IROp::Eq,
                    BinOp::Neq => IROp::Neq,
                    BinOp::And => IROp::And,
                    BinOp::Or => IROp::Or,
                };
                self.emit(func, op, vec![left, right], IRType::Any)
            }
            Expr::UnaryOp(u) => {
                let operand = self.lower_expr(func, &u.operand);
                match u.op {
                    UnaryOp::Neg => self.emit(func, IROp::Neg, vec![operand], IRType::Any),
                    UnaryOp::Not => self.emit(func, IROp::Not, vec![operand], IRType::Bool),
                }
            }
            Expr::FnCall(c) => {
                if let Expr::Dot(d) = &c.callee {
                    if d.field == "before" || d.field == "after" || d.field == "snapshot"
                        || d.field == "shift" || d.field == "lag" || d.field == "lead" {
                        let receiver_id = self.lower_expr(func, &d.obj);
                        let t_id = if !c.args.is_empty() {
                            self.lower_expr(func, &c.args[0].value)
                        } else {
                            0
                        };
                        let op = match d.field.as_str() {
                            "before" | "lag" => IROp::TemporalBefore { t: t_id },
                            "after" | "lead" | "shift" => IROp::TemporalAfter { t: t_id },
                            "snapshot" => IROp::TemporalSnapshot { at: t_id },
                            _ => unreachable!(),
                        };
                        let out_ty = match d.field.as_str() {
                            "snapshot" => IRType::Any,
                            _ => IRType::Temporal(Box::new(IRType::Any), "past_to_future".into()),
                        };
                        let mut inputs = vec![receiver_id];
                        if t_id != 0 {
                            inputs.push(t_id);
                        }
                        return self.emit(func, op, inputs, out_ty);
                    }
                }

                let mut arg_ids: Vec<ValueId> = Vec::new();
                for arg in &c.args {
                    arg_ids.push(self.lower_expr(func, &arg.value));
                }
                // Check for built-in functions
                if let Expr::Ident(name, _) = &c.callee {
                    match name.as_str() {
                        "zeros" => {
                            let mut shape_ids = Vec::new();
                            for arg in &c.args {
                                shape_ids.push(self.lower_expr(func, &arg.value));
                            }
                            return self.emit(func, IROp::Zeros(vec![]), shape_ids, IRType::Tensor(vec![]));
                        }
                        "ones" => {
                            let mut shape_ids = Vec::new();
                            for arg in &c.args {
                                shape_ids.push(self.lower_expr(func, &arg.value));
                            }
                            return self.emit(func, IROp::Ones(vec![]), shape_ids, IRType::Tensor(vec![]));
                        }
                        "randn" => {
                            let mut shape_ids = Vec::new();
                            for arg in &c.args {
                                shape_ids.push(self.lower_expr(func, &arg.value));
                            }
                            return self.emit(func, IROp::Randn(vec![]), shape_ids, IRType::Tensor(vec![]));
                        }
                        "glorot" => {
                            let mut shape_ids = Vec::new();
                            for arg in &c.args {
                                shape_ids.push(self.lower_expr(func, &arg.value));
                            }
                            return self.emit(func, IROp::Glorot(vec![]), shape_ids, IRType::Tensor(vec![]));
                        }
                        "relu" => return self.emit(func, IROp::ReLU, arg_ids, IRType::Tensor(vec![])),
                        "gelu" => return self.emit(func, IROp::GeLU, arg_ids, IRType::Tensor(vec![])),
                        "sqrt" => return self.emit(func, IROp::Sqrt, arg_ids, IRType::Tensor(vec![])),
                        "exp" => return self.emit(func, IROp::Exp, arg_ids, IRType::Tensor(vec![])),
                        "log" => return self.emit(func, IROp::Log, arg_ids, IRType::Tensor(vec![])),
                        "abs" => return self.emit(func, IROp::Abs, arg_ids, IRType::Tensor(vec![])),
                        "pow" => return self.emit(func, IROp::Pow, arg_ids, IRType::Tensor(vec![])),
                        "softmax" => return self.emit(func, IROp::Softmax { dim: -1 }, arg_ids, IRType::Tensor(vec![])),
                        "sigmoid" => return self.emit(func, IROp::Sigmoid, arg_ids, IRType::Tensor(vec![])),
                        "tanh" => return self.emit(func, IROp::Tanh, arg_ids, IRType::Tensor(vec![])),
                        "cross_entropy" => return self.emit(func, IROp::CrossEntropy, arg_ids, IRType::F64),
                        "mse" => return self.emit(func, IROp::MSELoss, arg_ids, IRType::F64),
                        "concat" => return self.emit(func, IROp::Concat { dim: -1 }, arg_ids, IRType::Tensor(vec![])),
                        "transpose" => {
                            let dim0 = c.args.get(1).and_then(|a| {
                                if let Expr::IntLit(v, _) = &a.value { Some(*v as usize) } else { None }
                            }).unwrap_or(0);
                            let dim1 = c.args.get(2).and_then(|a| {
                                if let Expr::IntLit(v, _) = &a.value { Some(*v as usize) } else { None }
                            }).unwrap_or(1);
                            return self.emit(func, IROp::Transpose(dim0, dim1), vec![arg_ids[0]], IRType::Tensor(vec![]));
                        }
                        "update_row" => return self.emit(func, IROp::UpdateRow, arg_ids, IRType::Tensor(vec![])),
                        "print" => return self.emit(func, IROp::Print, arg_ids, IRType::Void),
                        "print_inline" => return self.emit(func, IROp::PrintInline, arg_ids, IRType::Void),
                        "UNCERTAIN" | "Uncertain" | "Normal" | "Beta" | "GaussianNoise" => {
                            return self.emit(func, IROp::UncertainWrap, arg_ids, IRType::Uncertain(Box::new(IRType::F64)));
                        }
                        "recall" => {
                            let k = c.args.get(2).and_then(|a| {
                                if let Expr::IntLit(v, _) = &a.value { Some(*v) } else { None }
                            }).unwrap_or(5);
                            return self.emit(func, IROp::MemoryRecall { k }, arg_ids, IRType::List(Box::new(IRType::Any)));
                        }
                        "store" => return self.emit(func, IROp::MemoryStore, arg_ids, IRType::Void),
                        "len" => return self.emit(func, IROp::ListLen, arg_ids, IRType::I64),
                        "input" => return self.emit(func, IROp::Input, arg_ids, IRType::String),
                        "parse_float" | "to_float" => return self.emit(func, IROp::ParseFloat, arg_ids, IRType::F64),
                        "parse_int" | "to_int" => return self.emit(func, IROp::ParseInt, arg_ids, IRType::I64),
                        "embed_string" => return self.emit(func, IROp::EmbedString, arg_ids, IRType::Tensor(vec![1, 8])),
                        "generate_reply" => return self.emit(func, IROp::GenerateReply, arg_ids, IRType::String),
                        "search" => return self.emit(func, IROp::Search { strategy: "default".into(), max_iter: 100 }, arg_ids, IRType::Any),
                        "println" => return self.emit(func, IROp::Print, arg_ids, IRType::Void),
                        "sum" => {
                            let mut dim = None;
                            for arg in c.args.iter().skip(1) {
                                if arg.name.is_none() || arg.name.as_deref() == Some("dim") {
                                    if let Some(val) = extract_int_arg(&arg.value) {
                                        dim = Some(val);
                                        break;
                                    }
                                }
                            }
                            return self.emit(func, IROp::Sum { dim }, vec![arg_ids[0]], IRType::Tensor(vec![]));
                        }
                        "mean" => {
                            let mut dim = None;
                            for arg in c.args.iter().skip(1) {
                                if arg.name.is_none() || arg.name.as_deref() == Some("dim") {
                                    if let Some(val) = extract_int_arg(&arg.value) {
                                        dim = Some(val);
                                        break;
                                    }
                                }
                            }
                            return self.emit(func, IROp::Mean { dim }, vec![arg_ids[0]], IRType::Tensor(vec![]));
                        }
                        "nll_loss" => return self.emit(func, IROp::NLLLoss, arg_ids, IRType::F64),
                        "kl_divergence" => return self.emit(func, IROp::KLDivergence, arg_ids, IRType::F64),
                        "explain" => return self.emit(func, IROp::Explain, arg_ids, IRType::String),
                        "stop_grad" => return self.emit(func, IROp::StopGrad, arg_ids, IRType::Tensor(vec![])),
                        "reshape" => {
                            let tensor_id = arg_ids[0];
                            let shape_dims: Vec<i64> = c.args.iter().skip(1).filter_map(|a| {
                                extract_int_arg(&a.value)
                            }).collect();
                            return self.emit(func, IROp::Reshape(shape_dims), vec![tensor_id], IRType::Tensor(vec![]));
                        }
                        "matmul" => return self.emit(func, IROp::MatMul, arg_ids, IRType::Tensor(vec![])),
                        _ => {}
                    }
                }
                if let Expr::Ident(name, _) = &c.callee {
                    if let Some(local_fn_id) = self.lookup(name) {
                        let mut call_inputs = Vec::with_capacity(arg_ids.len() + 1);
                        call_inputs.push(local_fn_id);
                        call_inputs.extend(arg_ids);
                        return self.emit(func, IROp::CallIndirect, call_inputs, IRType::Any);
                    }
                } else if !matches!(&c.callee, Expr::Dot(_)) {
                    let fn_id = self.lower_expr(func, &c.callee);
                    let mut call_inputs = Vec::with_capacity(arg_ids.len() + 1);
                    call_inputs.push(fn_id);
                    call_inputs.extend(arg_ids);
                    return self.emit(func, IROp::CallIndirect, call_inputs, IRType::Any);
                }
                let callee_name = match &c.callee {
                    Expr::Ident(n, _) => n.clone(),
                    Expr::Dot(d) => {
                        // Check if this is a call on a Python-imported module
                        // e.g., np.zeros(3, 3) or np.random.randn(2, 3)
                        let root_module = Self::extract_python_root(&d.obj);
                        if let Some(real_module) = root_module.as_ref().and_then(|r| self.python_modules.get(r)) {
                                // Build the full dotted function path: module.submodule.function
                                let full_path = Self::extract_dot_path(&c.callee);
                                let module = real_module.clone();
                                let root = root_module.as_ref().unwrap();
                                let function = if full_path.starts_with(&format!("{}.", root)) {
                                    full_path[root.len() + 1..].to_string()
                                } else {
                                    full_path
                                };
                                return self.emit(
                                    func,
                                    IROp::PythonCall { module, function },
                                    arg_ids,
                                    IRType::Any,
                                );
                        }
                        let receiver_id = self.lower_expr(func, &d.obj);
                        match d.field.as_str() {
                            "sum" => {
                                let mut dim = None;
                                for arg in &c.args {
                                    if arg.name.is_none() || arg.name.as_deref() == Some("dim") {
                                        if let Some(val) = extract_int_arg(&arg.value) {
                                            dim = Some(val);
                                            break;
                                        }
                                    }
                                }
                                return self.emit(func, IROp::Sum { dim }, vec![receiver_id], IRType::Tensor(vec![]));
                            }
                            "mean" => {
                                let mut dim = None;
                                for arg in &c.args {
                                    if arg.name.is_none() || arg.name.as_deref() == Some("dim") {
                                        if let Some(val) = extract_int_arg(&arg.value) {
                                            dim = Some(val);
                                            break;
                                        }
                                    }
                                }
                                return self.emit(func, IROp::Mean { dim }, vec![receiver_id], IRType::Tensor(vec![]));
                            }
                            "reshape" => {
                                let shape_dims: Vec<i64> = c.args.iter().filter_map(|a| {
                                    extract_int_arg(&a.value)
                                }).collect();
                                return self.emit(func, IROp::Reshape(shape_dims), vec![receiver_id], IRType::Tensor(vec![]));
                            }
                            "transpose" => {
                                let dim0 = c.args.get(0).and_then(|a| extract_int_arg(&a.value)).unwrap_or(0) as usize;
                                let dim1 = c.args.get(1).and_then(|a| extract_int_arg(&a.value)).unwrap_or(1) as usize;
                                return self.emit(func, IROp::Transpose(dim0, dim1), vec![receiver_id], IRType::Tensor(vec![]));
                            }
                            "matmul" => {
                                let rhs_id = self.lower_expr(func, &c.args[0].value);
                                return self.emit(func, IROp::MatMul, vec![receiver_id, rhs_id], IRType::Tensor(vec![]));
                            }
                            _ => {
                                arg_ids.insert(0, receiver_id);
                                let mut method_name = format!("{}_{}", "obj", d.field);
                                let arg_names: Vec<String> = c.args.iter()
                                    .filter_map(|arg| arg.name.clone())
                                    .collect();
                                if !arg_names.is_empty() {
                                    method_name = format!("{}:{}", method_name, arg_names.join(","));
                                }
                                method_name
                            }
                        }
                    }
                    _ => "__call__".to_string(),
                };
                self.emit(func, IROp::Call { function: callee_name }, arg_ids, IRType::Any)
            }
            Expr::Dot(d) => {
                let obj = self.lower_expr(func, &d.obj);
                self.emit(func, IROp::Load { name: d.field.clone() }, vec![obj], IRType::Any)
            }
            Expr::Index(idx) => {
                let obj = self.lower_expr(func, &idx.obj);
                let has_slice = idx.indices.iter().any(|item| matches!(item, IndexItem::Slice { .. } | IndexItem::Full));
                if has_slice {
                    let mut input_ids = vec![obj];
                    let mut specs = Vec::new();
                    for item in &idx.indices {
                        match item {
                            IndexItem::Full => specs.push(SliceSpec::default()),
                            IndexItem::Slice { start, end } => {
                                let (s_const, s_dyn) = match start {
                                    Some(e) => {
                                        if let Some(c) = extract_int_arg(e) {
                                            (Some(c), false)
                                        } else {
                                            let id = self.lower_expr(func, e);
                                            input_ids.push(id);
                                            (None, true)
                                        }
                                    }
                                    None => (None, false),
                                };
                                let (e_const, e_dyn) = match end {
                                    Some(e) => {
                                        if let Some(c) = extract_int_arg(e) {
                                            (Some(c), false)
                                        } else {
                                            let id = self.lower_expr(func, e);
                                            input_ids.push(id);
                                            (None, true)
                                        }
                                    }
                                    None => (None, false),
                                };
                                specs.push(SliceSpec {
                                    start: s_const,
                                    end: e_const,
                                    step: None,
                                    dynamic_start: s_dyn,
                                    dynamic_end: e_dyn,
                                    is_single_index: false,
                                });
                            }
                            IndexItem::Expr(e) => {
                                if let Some(i) = extract_int_arg(e) {
                                    specs.push(SliceSpec {
                                        start: Some(i),
                                        end: Some(i + 1),
                                        step: None,
                                        dynamic_start: false,
                                        dynamic_end: false,
                                        is_single_index: false,
                                    });
                                } else {
                                    let id = self.lower_expr(func, e);
                                    input_ids.push(id);
                                    specs.push(SliceSpec {
                                        start: None,
                                        end: None,
                                        step: None,
                                        dynamic_start: true,
                                        dynamic_end: false,
                                        is_single_index: true,
                                    });
                                }
                            }
                        }
                    }
                    self.emit(func, IROp::Slice(specs), input_ids, IRType::Any)
                } else {
                    let mut index_ids = vec![obj];
                    for item in &idx.indices {
                        if let IndexItem::Expr(e) = item {
                            index_ids.push(self.lower_expr(func, e));
                        }
                    }
                    self.emit(func, IROp::Index, index_ids, IRType::Any)
                }
            }
            Expr::Grad(g) => {
                let expr_id = self.lower_expr(func, &g.expr);
                self.emit(func, IROp::Grad { wrt: g.wrt.clone() }, vec![expr_id], IRType::Tensor(vec![]))
            }
            Expr::Hessian(h) => {
                let expr_id = self.lower_expr(func, &h.expr);
                self.emit(func, IROp::Hessian { wrt: h.wrt.clone() }, vec![expr_id], IRType::Tensor(vec![]))
            }
            Expr::Hvp(h) => {
                let expr_id = self.lower_expr(func, &h.expr);
                let v_id = self.lower_expr(func, &h.v);
                self.emit(func, IROp::HVP { wrt: h.wrt.clone() }, vec![expr_id, v_id], IRType::Tensor(vec![]))
            }
            Expr::StopGrad(expr, _) => {
                let expr_id = self.lower_expr(func, expr);
                self.emit(func, IROp::StopGrad, vec![expr_id], IRType::Any)
            }
            Expr::Do(d) => {
                let mut ids = Vec::new();
                for (_, val) in &d.assignments {
                    ids.push(self.lower_expr(func, val));
                }
                self.emit(func, IROp::Intervene, ids, IRType::Causal(Box::new(IRType::Any), "intervened".into()))
            }
            Expr::Observe(o) => {
                let obj = self.lower_expr(func, &o.obj);
                self.emit(func, IROp::Observe, vec![obj], IRType::Causal(Box::new(IRType::Any), "observed".into()))
            }
            Expr::Explain(e) => {
                let expr_id = self.lower_expr(func, &e.expr);
                self.emit(func, IROp::Explain, vec![expr_id], IRType::Tuple(vec![IRType::Any, IRType::Any]))
            }
            Expr::Merge(m) => {
                let left = self.lower_expr(func, &m.left);
                let right = self.lower_expr(func, &m.right);
                let strat = m.strategy.as_ref().map(|_| "TIES").unwrap_or("TaskVector");
                self.emit(func, IROp::MergeModels { strategy: strat.to_string() }, vec![left, right], IRType::Any)
            }
            Expr::Forget(f) => {
                let obj = self.lower_expr(func, &f.obj);
                let mut inputs = vec![obj];
                let mut method = "TaskNegation".to_string();
                let mut strength = 1.0;

                if !f.args.is_empty() {
                    // Positional first argument is task_data
                    let td_id = self.lower_expr(func, &f.args[0].value);
                    inputs.push(td_id);

                    // Look at remaining positional arguments
                    if f.args.len() > 1 {
                        if let Expr::StringLit(val, _) = &f.args[1].value {
                            method = val.clone();
                        }
                    }
                    if f.args.len() > 2 {
                        if let Expr::FloatLit(val, _) = &f.args[2].value {
                            strength = *val;
                        } else if let Expr::IntLit(val, _) = &f.args[2].value {
                            strength = *val as f64;
                        }
                    }

                    // Named arguments override positional
                    for arg in &f.args {
                        if let Some(ref name) = arg.name {
                            match name.as_str() {
                                "method" => {
                                    if let Expr::StringLit(val, _) = &arg.value {
                                        method = val.clone();
                                    }
                                }
                                "strength" => {
                                    if let Expr::FloatLit(val, _) = &arg.value {
                                        strength = *val;
                                    } else if let Expr::IntLit(val, _) = &arg.value {
                                        strength = *val as f64;
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }

                self.emit(func, IROp::ForgetTask { method, strength }, inputs, IRType::Any)
            }
            Expr::List(elems, _) => {
                let ids: Vec<ValueId> = elems.iter().map(|e| self.lower_expr(func, e)).collect();
                self.emit(func, IROp::Nop, ids, IRType::List(Box::new(IRType::Any)))
            }
            Expr::ListComp(lc) => {
                let iter_id = self.lower_expr(func, &lc.iter);
                let comp_id = self.fresh_id();
                let acc_var = format!("$comp_acc_{}", comp_id);
                let list_var = format!("$comp_list_{}", comp_id);
                let idx_var = format!("$comp_idx_{}", comp_id);

                let empty_list = self.emit(func, IROp::Nop, vec![], IRType::List(Box::new(IRType::Any)));
                self.emit(func, IROp::Store { name: acc_var.clone() }, vec![empty_list], IRType::Void);
                self.emit(func, IROp::Store { name: list_var.clone() }, vec![iter_id], IRType::Void);
                let zero_id = self.emit(func, IROp::Const(IRConst::Int(0)), vec![], IRType::I64);
                self.emit(func, IROp::Store { name: idx_var.clone() }, vec![zero_id], IRType::Void);

                let cond_block = self.new_block();
                let body_block = self.new_block();
                let exit_block = self.new_block();

                self.terminate(Terminator::Jump(cond_block));

                self.current_block_id = Some(cond_block);
                let cur_idx = self.emit(func, IROp::Load { name: idx_var.clone() }, vec![], IRType::I64);
                let cur_list = self.emit(func, IROp::Load { name: list_var.clone() }, vec![], IRType::Any);
                let list_len = self.emit(func, IROp::ListLen, vec![cur_list], IRType::I64);
                let is_less = self.emit(func, IROp::Lt, vec![cur_idx, list_len], IRType::Bool);
                self.terminate(Terminator::Branch {
                    cond: is_less,
                    true_block: body_block,
                    false_block: exit_block,
                });

                self.current_block_id = Some(body_block);
                let elem_id = self.emit(func, IROp::Index, vec![cur_list, cur_idx], IRType::Any);
                self.push_scope();
                self.define(&lc.var, elem_id);
                self.emit(func, IROp::Store { name: lc.var.clone() }, vec![elem_id], IRType::Void);
                let item_id = self.lower_expr(func, &lc.expr);
                self.pop_scope();

                let cur_acc = self.emit(func, IROp::Load { name: acc_var.clone() }, vec![], IRType::List(Box::new(IRType::Any)));
                let next_acc = self.emit(func, IROp::ListAppend, vec![cur_acc, item_id], IRType::List(Box::new(IRType::Any)));
                self.emit(func, IROp::Store { name: acc_var.clone() }, vec![next_acc], IRType::Void);

                let cur_idx_incr = self.emit(func, IROp::Load { name: idx_var.clone() }, vec![], IRType::I64);
                let one_id = self.emit(func, IROp::Const(IRConst::Int(1)), vec![], IRType::I64);
                let next_idx = self.emit(func, IROp::Add, vec![cur_idx_incr, one_id], IRType::I64);
                self.emit(func, IROp::Store { name: idx_var }, vec![next_idx], IRType::Void);
                self.terminate(Terminator::Jump(cond_block));

                self.current_block_id = Some(exit_block);
                self.emit(func, IROp::Load { name: acc_var }, vec![], IRType::List(Box::new(IRType::Any)))
            }
            Expr::Tuple(elems, _) => {
                let ids: Vec<ValueId> = elems.iter().map(|e| self.lower_expr(func, e)).collect();
                let types: Vec<IRType> = ids.iter().map(|_| IRType::Any).collect();
                self.emit(func, IROp::Nop, ids, IRType::Tuple(types))
            }
            Expr::Dict(entries, _) => {
                let mut ids = Vec::with_capacity(entries.len() * 2);
                for (k, v) in entries {
                    ids.push(self.lower_expr(func, k));
                    ids.push(self.lower_expr(func, v));
                }
                self.emit(func, IROp::DictNew, ids, IRType::Dict)
            }
            Expr::Lambda { params, return_type, body, .. } => {
                let mut bound: std::collections::HashSet<String> = params.iter().map(|p| p.name.clone()).collect();
                let mut free_vars = Vec::new();
                Self::collect_expr_free_vars(body, &mut bound, &mut free_vars);
                let mut captures: Vec<(String, ValueId)> = Vec::new();
                for name in free_vars {
                    if let Some(vid) = self.lookup(&name) {
                        captures.push((name, vid));
                    }
                }

                let lambda_name = format!("__lambda_{}", self.fresh_id());
                let mut lambda_fn = IRFunction::new(&lambda_name);
                lambda_fn.is_differentiable = true;
                lambda_fn.return_type = return_type.as_ref().map(|t| self.lower_type(t)).unwrap_or(IRType::Any);

                let saved_env = std::mem::replace(&mut self.env, vec![std::collections::HashMap::new()]);
                for (cap_name, _) in &captures {
                    let id = self.fresh_id();
                    lambda_fn.params.push(IRParam {
                        name: cap_name.clone(),
                        ty: IRType::Any,
                        id,
                    });
                    self.define(cap_name, id);
                }
                for p in params {
                    let id = self.fresh_id();
                    lambda_fn.params.push(IRParam {
                        name: p.name.clone(),
                        ty: p.type_ann.as_ref().map(|t| self.lower_type(t)).unwrap_or(IRType::Any),
                        id,
                    });
                    self.define(&p.name, id);
                }

                let saved_blocks = std::mem::take(&mut self.current_blocks);
                let saved_block_id = self.current_block_id;
                self.current_blocks = Vec::new();
                let entry = self.new_block();
                self.current_block_id = Some(entry);

                let ret_id = self.lower_expr(&mut lambda_fn, body);
                if self.current_block_id.is_some() {
                    self.terminate(Terminator::Return(Some(ret_id)));
                }
                lambda_fn.blocks = std::mem::take(&mut self.current_blocks);
                lambda_fn.entry = entry;

                self.current_blocks = saved_blocks;
                self.current_block_id = saved_block_id;
                self.env = saved_env;

                self.program.functions.push(lambda_fn);

                let capture_ids: Vec<ValueId> = captures.into_iter().map(|(_, vid)| vid).collect();
                self.emit(func, IROp::MakeClosure { function: lambda_name }, capture_ids, IRType::Any)
            }
            Expr::SearchExpr(s) => {
                let space = self.lower_expr(func, &s.space);
                let eval = self.lower_expr(func, &s.evaluate);
                self.emit(func, IROp::Search { strategy: "MCTS".into(), max_iter: 1000 }, vec![space, eval], IRType::Any)
            }
            Expr::RecallExpr(r) => {
                let mem = self.lower_expr(func, &r.memory);
                let query = self.lower_expr(func, &r.query);
                let k = r.k.as_ref().map(|e| {
                    if let Expr::IntLit(v, _) = e { *v } else { 10 }
                }).unwrap_or(10);
                self.emit(func, IROp::MemoryRecall { k }, vec![mem, query], IRType::List(Box::new(IRType::Any)))
            }
            Expr::StoreExpr(s) => {
                let mem = self.lower_expr(func, &s.memory);
                let item = self.lower_expr(func, &s.item);
                self.emit(func, IROp::MemoryStore, vec![mem, item], IRType::Void)
            }
        }
    }

    #[allow(dead_code)]
    fn extract_shape_args(&self, args: &[CallArg]) -> Vec<i64> {
        args.iter().filter_map(|a| {
            if let Expr::IntLit(v, _) = &a.value { Some(*v) } else { None }
        }).collect()
    }

    fn extract_optimizer(&mut self, expr: &Expr, func: &mut IRFunction, target: String) -> (IROp, Option<ValueId>) {
        if let Expr::FnCall(c) = expr {
            let name = match &c.callee {
                Expr::Ident(n, _) => n.as_str(),
                _ => "adam",
            };
            let lr = c.args.iter().find(|a| a.name.as_deref() == Some("lr")).and_then(|a| {
                if let Expr::FloatLit(v, _) = &a.value { Some(*v) } else { None }
            }).unwrap_or(1e-3);
            // Find grad(loss) in args
            let loss_id = c.args.iter().find_map(|a| {
                if let Expr::Grad(g) = &a.value {
                    Some(self.lower_expr(func, &g.expr))
                } else { None }
            });
            let op = match name {
                "sgd" => IROp::SGD { target, lr, momentum: 0.0 },
                "adamw" => IROp::AdamW { target, lr, weight_decay: 0.01 },
                _ => IROp::Adam { target, lr, beta1: 0.9, beta2: 0.999 },
            };
            (op, loss_id)
        } else {
            (IROp::Adam { target, lr: 1e-3, beta1: 0.9, beta2: 0.999 }, None)
        }
    }

    fn lower_type(&self, te: &TypeExpr) -> IRType {
        match te {
            TypeExpr::Base(name, _) => match name.as_str() {
                "Int" => IRType::I64,
                "Float" => IRType::F64,
                "Bool" => IRType::Bool,
                "String" => IRType::String,
                _ => IRType::Any,
            },
            TypeExpr::Tensor(dims, _) => {
                let shape: Vec<i64> = dims.iter().map(|d| match d {
                    DimExpr::Static(v) => *v,
                    _ => -1,
                }).collect();
                IRType::Tensor(shape)
            }
            TypeExpr::Uncertain(inner, _) => IRType::Uncertain(Box::new(self.lower_type(inner))),
            TypeExpr::Random(inner, _) => IRType::Random(Box::new(self.lower_type(inner))),
            TypeExpr::Temporal(inner, dir, _) => IRType::Temporal(Box::new(self.lower_type(inner)), dir.to_string()),
            TypeExpr::Causal(inner, mode, _) => IRType::Causal(Box::new(self.lower_type(inner)), mode.clone()),
            TypeExpr::ListType(inner, _) => IRType::List(Box::new(self.lower_type(inner))),
            _ => IRType::Any,
        }
    }

    fn collect_modified_vars(&self, stmts: &[Stmt], vars: &mut std::collections::HashSet<String>) {
        for stmt in stmts {
            match stmt {
                Stmt::Let(l) => {
                    vars.insert(l.name.clone());
                }
                Stmt::Assign(a) => {
                    match &a.target {
                        AssignTarget::Var(name) => { vars.insert(name.clone()); }
                        AssignTarget::Field { obj, field } => { vars.insert(format!("{}.{}", obj, field)); }
                        AssignTarget::Index { target, .. } => { vars.insert(target.clone()); }
                    }
                }
                Stmt::Update(u) => {
                    vars.insert(u.target.clone());
                }
                Stmt::For(f) => {
                    vars.insert(f.var.clone());
                    self.collect_modified_vars(&f.body, vars);
                }
                Stmt::While(w) => {
                    self.collect_modified_vars(&w.body, vars);
                }
                Stmt::If(i) => {
                    self.collect_modified_vars(&i.then_body, vars);
                    self.collect_modified_vars(&i.else_body, vars);
                }
                _ => {}
            }
        }
    }

    /// Collect free identifier references in an expression that are not in `bound`.
    fn collect_expr_free_vars(
        expr: &Expr,
        bound: &mut std::collections::HashSet<String>,
        out: &mut Vec<String>,
    ) {
        match expr {
            Expr::Ident(name, _) => {
                if !bound.contains(name) && !out.contains(name) {
                    out.push(name.clone());
                }
            }
            Expr::BinOp(b) => {
                Self::collect_expr_free_vars(&b.left, bound, out);
                Self::collect_expr_free_vars(&b.right, bound, out);
            }
            Expr::UnaryOp(u) => Self::collect_expr_free_vars(&u.operand, bound, out),
            Expr::FnCall(c) => {
                Self::collect_expr_free_vars(&c.callee, bound, out);
                for arg in &c.args {
                    Self::collect_expr_free_vars(&arg.value, bound, out);
                }
            }
            Expr::Index(idx) => {
                Self::collect_expr_free_vars(&idx.obj, bound, out);
                for item in &idx.indices {
                    match item {
                        IndexItem::Expr(e) => Self::collect_expr_free_vars(e, bound, out),
                        IndexItem::Slice { start, end } => {
                            if let Some(s) = start { Self::collect_expr_free_vars(s, bound, out); }
                            if let Some(e) = end { Self::collect_expr_free_vars(e, bound, out); }
                        }
                        IndexItem::Full => {}
                    }
                }
            }
            Expr::Dot(d) => Self::collect_expr_free_vars(&d.obj, bound, out),
            Expr::Grad(g) => Self::collect_expr_free_vars(&g.expr, bound, out),
            Expr::StopGrad(inner, _) => Self::collect_expr_free_vars(inner, bound, out),
            Expr::Hessian(h) => Self::collect_expr_free_vars(&h.expr, bound, out),
            Expr::Hvp(h) => {
                Self::collect_expr_free_vars(&h.expr, bound, out);
                Self::collect_expr_free_vars(&h.v, bound, out);
            }
            Expr::Do(d) => {
                for (_, val) in &d.assignments {
                    Self::collect_expr_free_vars(val, bound, out);
                }
            }
            Expr::Observe(o) => {
                Self::collect_expr_free_vars(&o.obj, bound, out);
                for (_, val) in &o.assignments {
                    Self::collect_expr_free_vars(val, bound, out);
                }
            }
            Expr::Explain(e) => Self::collect_expr_free_vars(&e.expr, bound, out),
            Expr::Merge(m) => {
                Self::collect_expr_free_vars(&m.left, bound, out);
                Self::collect_expr_free_vars(&m.right, bound, out);
                if let Some(ref s) = m.strategy { Self::collect_expr_free_vars(s, bound, out); }
            }
            Expr::Forget(f) => {
                Self::collect_expr_free_vars(&f.obj, bound, out);
                for a in &f.args { Self::collect_expr_free_vars(&a.value, bound, out); }
            }
            Expr::List(items, _) | Expr::Tuple(items, _) => {
                for e in items { Self::collect_expr_free_vars(e, bound, out); }
            }
            Expr::Dict(entries, _) => {
                for (k, v) in entries {
                    Self::collect_expr_free_vars(k, bound, out);
                    Self::collect_expr_free_vars(v, bound, out);
                }
            }
            Expr::ListComp(lc) => {
                Self::collect_expr_free_vars(&lc.iter, bound, out);
                let inserted = bound.insert(lc.var.clone());
                Self::collect_expr_free_vars(&lc.expr, bound, out);
                if inserted { bound.remove(&lc.var); }
            }
            Expr::Lambda { params, body, .. } => {
                let mut added = Vec::new();
                for p in params {
                    if bound.insert(p.name.clone()) {
                        added.push(p.name.clone());
                    }
                }
                Self::collect_expr_free_vars(body, bound, out);
                for name in added { bound.remove(&name); }
            }
            Expr::SearchExpr(s) => {
                Self::collect_expr_free_vars(&s.space, bound, out);
                Self::collect_expr_free_vars(&s.evaluate, bound, out);
                if let Some(ref st) = s.strategy { Self::collect_expr_free_vars(st, bound, out); }
            }
            Expr::RecallExpr(r) => {
                Self::collect_expr_free_vars(&r.memory, bound, out);
                Self::collect_expr_free_vars(&r.query, bound, out);
                if let Some(ref k) = r.k { Self::collect_expr_free_vars(k, bound, out); }
            }
            Expr::StoreExpr(s) => {
                Self::collect_expr_free_vars(&s.memory, bound, out);
                Self::collect_expr_free_vars(&s.item, bound, out);
            }
            Expr::IntLit(_, _) | Expr::FloatLit(_, _) | Expr::BoolLit(_, _)
            | Expr::StringLit(_, _) | Expr::Self_(_) => {}
        }
    }

    /// Extract the root identifier from a potentially nested dot expression.
    /// e.g., `np.random` → Some("np"), `np` → Some("np"), `foo.bar.baz` → Some("foo")
    fn extract_python_root(expr: &Expr) -> Option<String> {
        match expr {
            Expr::Ident(name, _) => Some(name.clone()),
            Expr::Dot(d) => Self::extract_python_root(&d.obj),
            _ => None,
        }
    }

    /// Extract the full dotted path from an expression.
    /// e.g., `np.random.randn` → "np.random.randn", `np.zeros` → "np.zeros"
    fn extract_dot_path(expr: &Expr) -> String {
        match expr {
            Expr::Ident(name, _) => name.clone(),
            Expr::Dot(d) => format!("{}.{}", Self::extract_dot_path(&d.obj), d.field),
            _ => "__unknown__".to_string(),
        }
    }
}
