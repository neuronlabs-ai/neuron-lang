/// JIT Helper Functions
///
/// These are the runtime support functions used by transpiled (JIT-compiled) NEURON code.
/// By living in the runtime crate, they are compiled once and shared across all JIT invocations,
/// eliminating the need to recompile them for every property test or JIT build.

use crate::tensor::{Tensor, tensor_add};
use crate::vm::{Value, VM};
use std::collections::HashMap;

// ── Arithmetic ──────────────────────────────────────────────────────────────

pub fn jit_add(vm: &mut VM, a: &Value, b: &Value) -> Value {
    match (a, b) {
        (Value::Tensor(ta), Value::Tensor(tb)) => Value::Tensor(vm.tape.add(ta, tb)),
        (Value::Tensor(ta), Value::Int(y)) => {
            let mut tb = Tensor::full(&ta.shape, *y as f64);
            tb.id = vm.tape.alloc_id();
            Value::Tensor(vm.tape.add(ta, &tb))
        }
        (Value::Tensor(ta), Value::Float(y)) => {
            let mut tb = Tensor::full(&ta.shape, *y);
            tb.id = vm.tape.alloc_id();
            Value::Tensor(vm.tape.add(ta, &tb))
        }
        (Value::Int(x), Value::Tensor(tb)) => {
            let mut ta = Tensor::full(&tb.shape, *x as f64);
            ta.id = vm.tape.alloc_id();
            Value::Tensor(vm.tape.add(&ta, tb))
        }
        (Value::Float(x), Value::Tensor(tb)) => {
            let mut ta = Tensor::full(&tb.shape, *x);
            ta.id = vm.tape.alloc_id();
            Value::Tensor(vm.tape.add(&ta, tb))
        }
        (Value::Int(x), Value::Int(y)) => Value::Int(x + y),
        (Value::Float(x), Value::Float(y)) => Value::Float(x + y),
        _ => Value::Float(a.as_float() + b.as_float()),
    }
}

pub fn jit_sub(vm: &mut VM, a: &Value, b: &Value) -> Value {
    match (a, b) {
        (Value::Tensor(ta), Value::Tensor(tb)) => Value::Tensor(vm.tape.sub(ta, tb)),
        (Value::Tensor(ta), Value::Int(y)) => {
            let mut tb = Tensor::full(&ta.shape, *y as f64);
            tb.id = vm.tape.alloc_id();
            Value::Tensor(vm.tape.sub(ta, &tb))
        }
        (Value::Tensor(ta), Value::Float(y)) => {
            let mut tb = Tensor::full(&ta.shape, *y);
            tb.id = vm.tape.alloc_id();
            Value::Tensor(vm.tape.sub(ta, &tb))
        }
        (Value::Int(x), Value::Tensor(tb)) => {
            let mut ta = Tensor::full(&tb.shape, *x as f64);
            ta.id = vm.tape.alloc_id();
            Value::Tensor(vm.tape.sub(&ta, tb))
        }
        (Value::Float(x), Value::Tensor(tb)) => {
            let mut ta = Tensor::full(&tb.shape, *x);
            ta.id = vm.tape.alloc_id();
            Value::Tensor(vm.tape.sub(&ta, tb))
        }
        (Value::Int(x), Value::Int(y)) => Value::Int(x - y),
        (Value::Float(x), Value::Float(y)) => Value::Float(x - y),
        _ => Value::Float(a.as_float() - b.as_float()),
    }
}

pub fn jit_mul(vm: &mut VM, a: &Value, b: &Value) -> Value {
    match (a, b) {
        (Value::Tensor(ta), Value::Tensor(tb)) => Value::Tensor(vm.tape.mul(ta, tb)),
        (Value::Tensor(ta), Value::Int(y)) => {
            let mut tb = Tensor::full(&ta.shape, *y as f64);
            tb.id = vm.tape.alloc_id();
            Value::Tensor(vm.tape.mul(ta, &tb))
        }
        (Value::Tensor(ta), Value::Float(y)) => {
            let mut tb = Tensor::full(&ta.shape, *y);
            tb.id = vm.tape.alloc_id();
            Value::Tensor(vm.tape.mul(ta, &tb))
        }
        (Value::Int(x), Value::Tensor(tb)) => {
            let mut ta = Tensor::full(&tb.shape, *x as f64);
            ta.id = vm.tape.alloc_id();
            Value::Tensor(vm.tape.mul(&ta, tb))
        }
        (Value::Float(x), Value::Tensor(tb)) => {
            let mut ta = Tensor::full(&tb.shape, *x);
            ta.id = vm.tape.alloc_id();
            Value::Tensor(vm.tape.mul(&ta, tb))
        }
        (Value::Int(x), Value::Int(y)) => Value::Int(x * y),
        (Value::Float(x), Value::Float(y)) => Value::Float(x * y),
        _ => Value::Float(a.as_float() * b.as_float()),
    }
}

pub fn jit_div(vm: &mut VM, a: &Value, b: &Value) -> Value {
    match (a, b) {
        (Value::Tensor(ta), Value::Tensor(tb)) => Value::Tensor(vm.tape.div(ta, tb)),
        (Value::Tensor(ta), Value::Int(y)) => {
            let mut tb = Tensor::full(&ta.shape, *y as f64);
            tb.id = vm.tape.alloc_id();
            Value::Tensor(vm.tape.div(ta, &tb))
        }
        (Value::Tensor(ta), Value::Float(y)) => {
            let mut tb = Tensor::full(&ta.shape, *y);
            tb.id = vm.tape.alloc_id();
            Value::Tensor(vm.tape.div(ta, &tb))
        }
        (Value::Int(x), Value::Tensor(tb)) => {
            let mut ta = Tensor::full(&tb.shape, *x as f64);
            ta.id = vm.tape.alloc_id();
            Value::Tensor(vm.tape.div(&ta, tb))
        }
        (Value::Float(x), Value::Tensor(tb)) => {
            let mut ta = Tensor::full(&tb.shape, *x);
            ta.id = vm.tape.alloc_id();
            Value::Tensor(vm.tape.div(&ta, tb))
        }
        (Value::Int(x), Value::Int(y)) => Value::Int(x / y),
        (Value::Float(x), Value::Float(y)) => Value::Float(x / y),
        _ => Value::Float(a.as_float() / b.as_float()),
    }
}

pub fn jit_pow(vm: &mut VM, a: &Value, b: &Value) -> Value {
    match (a, b) {
        (Value::Tensor(ta), Value::Int(y)) => {
            let exp_f = *y as f64;
            let mut res = ta.clone();
            for x in res.data.iter_mut() {
                *x = x.powf(exp_f);
            }
            res.id = vm.tape.alloc_id();
            Value::Tensor(res)
        }
        (Value::Tensor(ta), Value::Float(y)) => {
            let exp_f = *y;
            let mut res = ta.clone();
            for x in res.data.iter_mut() {
                *x = x.powf(exp_f);
            }
            res.id = vm.tape.alloc_id();
            Value::Tensor(res)
        }
        (Value::Int(x), Value::Int(y)) => {
            if *y >= 0 && *y <= 64 {
                match x.checked_pow(*y as u32) {
                    Some(p) => Value::Int(p),
                    None => Value::Float((*x as f64).powf(*y as f64)),
                }
            } else {
                Value::Float((*x as f64).powf(*y as f64))
            }
        }
        (Value::Float(x), Value::Float(y)) => Value::Float(x.powf(*y)),
        (Value::Float(x), Value::Int(y)) => Value::Float(x.powi(*y as i32)),
        (Value::Int(x), Value::Float(y)) => Value::Float((*x as f64).powf(*y)),
        _ => Value::Float(a.as_float().powf(b.as_float())),
    }
}

pub fn jit_exp(vm: &mut VM, a: &Value) -> Value {
    if let Value::Tensor(t) = a {
        let mut res = t.clone();
        for x in res.data.iter_mut() {
            *x = x.exp();
        }
        res.id = vm.tape.alloc_id();
        Value::Tensor(res)
    } else {
        Value::Float(a.as_float().exp())
    }
}

pub fn jit_log(vm: &mut VM, a: &Value) -> Value {
    if let Value::Tensor(t) = a {
        let mut res = t.clone();
        for x in res.data.iter_mut() {
            *x = x.ln();
        }
        res.id = vm.tape.alloc_id();
        Value::Tensor(res)
    } else {
        Value::Float(a.as_float().ln())
    }
}

pub fn jit_abs(vm: &mut VM, a: &Value) -> Value {
    match a {
        Value::Tensor(t) => {
            let mut res = t.clone();
            for x in res.data.iter_mut() {
                *x = x.abs();
            }
            res.id = vm.tape.alloc_id();
            Value::Tensor(res)
        }
        Value::Int(i) => Value::Int(i.abs()),
        _ => Value::Float(a.as_float().abs()),
    }
}

pub fn jit_neg(vm: &mut VM, a: &Value) -> Value {
    match a {
        Value::Tensor(ta) => Value::Tensor(vm.tape.neg(ta)),
        _ => Value::Float(-a.as_float()),
    }
}

// ── Activations ─────────────────────────────────────────────────────────────

pub fn jit_gelu(vm: &mut VM, a: &Value) -> Value {
    match a {
        Value::Tensor(ta) => Value::Tensor(vm.tape.gelu(ta)),
        _ => a.clone(),
    }
}

pub fn jit_causal_mask(vm: &mut VM, a: &Value) -> Value {
    match a {
        Value::Tensor(ta) => Value::Tensor(vm.tape.causal_mask(ta)),
        _ => a.clone(),
    }
}

pub fn jit_relu(vm: &mut VM, a: &Value) -> Value {
    match a {
        Value::Tensor(ta) => Value::Tensor(vm.tape.relu(ta)),
        _ => Value::Float(a.as_float().max(0.0)),
    }
}

pub fn jit_sigmoid(vm: &mut VM, a: &Value) -> Value {
    match a {
        Value::Tensor(ta) => Value::Tensor(vm.tape.sigmoid(ta)),
        _ => Value::Float(1.0 / (1.0 + (-a.as_float()).exp())),
    }
}

pub fn jit_tanh(vm: &mut VM, a: &Value) -> Value {
    match a {
        Value::Tensor(ta) => Value::Tensor(vm.tape.tanh(ta)),
        _ => Value::Float(a.as_float().tanh()),
    }
}

// ── Tensor constructors ─────────────────────────────────────────────────────

pub fn jit_zeros(vm: &mut VM, shape: Vec<usize>) -> Value {
    let mut t = Tensor::zeros(&shape);
    t.id = vm.tape.alloc_id();
    Value::Tensor(t)
}

pub fn jit_ones(vm: &mut VM, shape: Vec<usize>) -> Value {
    let mut t = Tensor::ones(&shape);
    t.id = vm.tape.alloc_id();
    Value::Tensor(t)
}

pub fn jit_randn(vm: &mut VM, shape: Vec<usize>) -> Value {
    let mut t = Tensor::randn(&shape);
    t.id = vm.tape.alloc_id();
    Value::Tensor(t)
}

pub fn jit_glorot(vm: &mut VM, shape: Vec<usize>) -> Value {
    let mut t = Tensor::glorot(&shape);
    t.id = vm.tape.alloc_id();
    Value::Tensor(t)
}

// ── Linear algebra ──────────────────────────────────────────────────────────

pub fn jit_matmul(vm: &mut VM, a: &Value, b: &Value) -> Value {
    match (a, b) {
        (Value::Tensor(ta), Value::Tensor(tb)) => {
            if ta.ndim() < 2 || tb.ndim() < 2 {
                panic!("Runtime Error: MatMul requires 2D tensors, got {}D and {}D", ta.ndim(), tb.ndim());
            }
            let lhs_cols = ta.shape[ta.shape.len() - 1];
            let rhs_rows = tb.shape[tb.shape.len() - 2];
            if lhs_cols != rhs_rows {
                panic!("Runtime Error: Shape mismatch in MatMul: cannot multiply shape {:?} by {:?}", ta.shape, tb.shape);
            }
            Value::Tensor(vm.tape.matmul(ta, tb))
        }
        _ => panic!("JIT matmul requires tensor operands"),
    }
}

pub fn jit_matmul_add(vm: &mut VM, a: &Value, b: &Value, bias: &Value) -> Value {
    match (a, b) {
        (Value::Tensor(ta), Value::Tensor(tb)) => {
            let mut r = vm.tape.matmul(ta, tb);
            if let Value::Tensor(tbias) = bias {
                r = tensor_add(&r, tbias);
            } else if let Value::Float(fbias) = bias {
                r = r.map(|x| x + fbias);
            }
            Value::Tensor(r)
        }
        _ => panic!("JIT matmul_add requires tensor operands"),
    }
}

pub fn jit_matmul_relu(vm: &mut VM, a: &Value, b: &Value) -> Value {
    match (a, b) {
        (Value::Tensor(ta), Value::Tensor(tb)) => {
            let r = vm.tape.matmul(ta, tb);
            Value::Tensor(vm.tape.relu(&r))
        }
        _ => panic!("JIT matmul_relu requires tensor operands"),
    }
}

pub fn jit_matmul_add_relu(vm: &mut VM, a: &Value, b: &Value, bias: &Value) -> Value {
    match (a, b) {
        (Value::Tensor(ta), Value::Tensor(tb)) => {
            let mut r = vm.tape.matmul(ta, tb);
            if let Value::Tensor(tbias) = bias {
                r = tensor_add(&r, tbias);
            } else if let Value::Float(fbias) = bias {
                r = r.map(|x| x + fbias);
            }
            Value::Tensor(vm.tape.relu(&r))
        }
        _ => panic!("JIT matmul_add_relu requires tensor operands"),
    }
}

// ── Loss functions ──────────────────────────────────────────────────────────

pub fn jit_mse_loss(vm: &mut VM, a: &Value, b: &Value) -> Value {
    match (a, b) {
        (Value::Tensor(ta), Value::Tensor(tb)) => {
            if ta.shape != tb.shape {
                panic!("Runtime Error: MSELoss shape mismatch: pred {:?} vs target {:?}", ta.shape, tb.shape);
            }
            Value::Tensor(vm.tape.mse(ta, tb))
        }
        _ => panic!("JIT mse_loss requires tensor operands"),
    }
}

pub fn jit_cross_entropy(vm: &mut VM, a: &Value, b: &Value) -> Value {
    match (a, b) {
        (Value::Tensor(ta), Value::Tensor(tb)) => {
            if ta.shape != tb.shape {
                panic!("Runtime Error: CrossEntropy shape mismatch: pred {:?} vs target {:?}", ta.shape, tb.shape);
            }
            Value::Tensor(vm.tape.cross_entropy(ta, tb))
        }
        _ => panic!("JIT cross_entropy requires tensor operands"),
    }
}

// ── Autograd ────────────────────────────────────────────────────────────────

pub fn jit_apply_optimizer(vm: &mut VM, method: &str, target_name: &str, _grad_val: &Value, args: HashMap<String, f64>) {
    let lr = args.get("lr").cloned().unwrap_or(0.01);
    let _ = vm.apply_optimizer(target_name, lr, method);
}

pub fn jit_grad(vm: &mut VM, loss_val: &Value) -> Value {
    let loss_id = match loss_val {
        Value::Tensor(t) => t.id,
        _ => return Value::Void,
    };
    vm.tape.backward(loss_id);
    Value::Void
}

pub fn jit_backward(vm: &mut VM, loss_val: &Value, _param_names: Vec<&str>) -> Value {
    let loss_id = match loss_val {
        Value::Tensor(t) => t.id,
        _ => return Value::Void,
    };
    vm.tape.backward(loss_id);
    Value::Void
}

pub fn jit_stop_grad(vm: &mut VM, a: &Value) -> Value {
    match a {
        Value::Tensor(ta) => {
            let mut t = ta.clone();
            t.id = vm.tape.alloc_id();
            vm.tape.detach(ta.id);
            Value::Tensor(t)
        }
        _ => a.clone(),
    }
}

// ── Comparisons ─────────────────────────────────────────────────────────────

pub fn jit_lt(a: &Value, b: &Value) -> Value {
    Value::Bool(a.as_float() < b.as_float())
}

pub fn jit_lte(a: &Value, b: &Value) -> Value {
    Value::Bool(a.as_float() <= b.as_float())
}

pub fn jit_gt(a: &Value, b: &Value) -> Value {
    Value::Bool(a.as_float() > b.as_float())
}

pub fn jit_gte(a: &Value, b: &Value) -> Value {
    Value::Bool(a.as_float() >= b.as_float())
}

pub fn jit_eq(a: &Value, b: &Value) -> Value {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => Value::Bool(x == y),
        (Value::Bool(x), Value::Bool(y)) => Value::Bool(x == y),
        (Value::Str(x), Value::Str(y)) => Value::Bool(x == y),
        _ => Value::Bool(a.as_float() == b.as_float()),
    }
}

pub fn jit_neq(a: &Value, b: &Value) -> Value {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => Value::Bool(x != y),
        (Value::Bool(x), Value::Bool(y)) => Value::Bool(x != y),
        (Value::Str(x), Value::Str(y)) => Value::Bool(x != y),
        _ => Value::Bool(a.as_float() != b.as_float()),
    }
}

// ── Collections ─────────────────────────────────────────────────────────────

pub fn jit_list_len(a: &Value) -> Value {
    if let Value::List(ref l) = a {
        Value::Int(l.len() as i64)
    } else { Value::Int(0) }
}

pub fn jit_index(a: &Value, idx: &Value) -> Value {
    let idx_val = idx.as_int();
    if idx_val < 0 {
        panic!("Runtime Error: Negative index {} is not allowed", idx_val);
    }
    let i = idx_val as usize;
    match a {
        Value::List(items) => {
            items.get(i).cloned().unwrap_or(Value::Void)
        }
        Value::Tensor(t) => {
            if t.ndim() == 2 {
                let cols = t.shape[1];
                let start = i * cols;
                let end = start + cols;
                if end <= t.data.len() {
                    let row_data = t.data[start..end].to_vec();
                    return Value::Tensor(Tensor::new(row_data, vec![1, cols]));
                }
            } else if t.ndim() == 1 {
                if i < t.data.len() {
                    return Value::Float(t.data[i]);
                }
            }
            Value::Void
        }
        _ => Value::Void,
    }
}

pub fn jit_index_nd(a: &Value, indices: &[Value]) -> Value {
    match a {
        Value::Tensor(t) => {
            let num_indices = indices.len();
            if num_indices == 0 || num_indices > t.ndim() {
                panic!("Indexing with {} indices not supported for {}-dimensional tensor", num_indices, t.ndim());
            }
            let mut offset = 0usize;
            for (ax, idx) in indices.iter().enumerate() {
                let raw = idx.as_int();
                let dim = t.shape[ax];
                let resolved = if raw < 0 {
                    let pos = dim as i64 + raw;
                    if pos < 0 || pos >= dim as i64 {
                        panic!("Index {} out of bounds for axis {} of size {}", raw, ax, dim);
                    }
                    pos as usize
                } else {
                    let u = raw as usize;
                    if u >= dim {
                        panic!("Index {} out of bounds for axis {} of size {}", raw, ax, dim);
                    }
                    u
                };
                offset += resolved * t.strides[ax];
            }
            if num_indices == t.ndim() {
                Value::Float(t.data[offset])
            } else if t.ndim() == 2 && num_indices == 1 {
                let cols = t.shape[1];
                Value::Tensor(Tensor::new(t.data[offset..offset + cols].to_vec(), vec![1, cols]))
            } else {
                let rem_shape = t.shape[num_indices..].to_vec();
                let count: usize = rem_shape.iter().product();
                Value::Tensor(Tensor::new(t.data[offset..offset + count].to_vec(), rem_shape))
            }
        }
        _ => Value::Void,
    }
}

pub fn jit_index_2d(a: &Value, row_idx: &Value, col_idx: &Value) -> Value {
    let r_val = row_idx.as_int();
    let c_val = col_idx.as_int();
    if r_val < 0 || c_val < 0 {
        panic!("Runtime Error: Negative index is not allowed");
    }
    match a {
        Value::Tensor(t) if t.ndim() == 2 => {
            let (rows, cols) = (t.shape[0], t.shape[1]);
            let (r, c) = (r_val as usize, c_val as usize);
            if r < rows && c < cols {
                Value::Float(t.data[r * cols + c])
            } else {
                panic!("Index out of bounds for tensor of shape [{}, {}]", rows, cols);
            }
        }
        _ => Value::Void,
    }
}

fn resolve_slice_range(start_opt: Option<i64>, end_opt: Option<i64>, len: usize) -> (usize, usize) {
    let len_i = len as i64;
    let start = match start_opt {
        Some(s) if s < 0 => (len_i + s).max(0) as usize,
        Some(s) => s.clamp(0, len_i) as usize,
        None => 0,
    };
    let end = match end_opt {
        Some(e) if e < 0 => (len_i + e).max(0) as usize,
        Some(e) => e.clamp(0, len_i) as usize,
        None => len,
    };
    if start <= end { (start, end) } else { (start, start) }
}

pub fn jit_slice(a: &Value, s0: Option<i64>, e0: Option<i64>, s1: Option<i64>, e1: Option<i64>) -> Value {
    match a {
        Value::List(items) => {
            let (start, end) = resolve_slice_range(s0, e0, items.len());
            Value::List(items[start..end].to_vec())
        }
        Value::Tensor(t) => {
            if t.ndim() == 1 {
                let (start, end) = resolve_slice_range(s0, e0, t.shape[0]);
                let sliced_data = t.data[start..end].to_vec();
                let new_len = end.saturating_sub(start);
                Value::Tensor(Tensor::new(sliced_data, vec![new_len]))
            } else if t.ndim() == 2 {
                let rows = t.shape[0];
                let cols = t.shape[1];
                let (r_start, r_end) = resolve_slice_range(s0, e0, rows);
                let (c_start, c_end) = resolve_slice_range(s1, e1, cols);
                let new_rows = r_end.saturating_sub(r_start);
                let new_cols = c_end.saturating_sub(c_start);
                let mut new_data = Vec::with_capacity(new_rows * new_cols);
                for r in r_start..r_end {
                    let row_offset = r * cols;
                    for c in c_start..c_end {
                        new_data.push(t.data[row_offset + c]);
                    }
                }
                Value::Tensor(Tensor::new(new_data, vec![new_rows, new_cols]))
            } else if t.ndim() == 3 {
                let batches = t.shape[0];
                let (b_start, b_end) = resolve_slice_range(s0, e0, batches);
                let new_b = b_end.saturating_sub(b_start);
                let inner_size = t.shape[1] * t.shape[2];
                let start_idx = b_start * inner_size;
                let end_idx = b_end * inner_size;
                let new_data = t.data[start_idx..end_idx].to_vec();
                Value::Tensor(Tensor::new(new_data, vec![new_b, t.shape[1], t.shape[2]]))
            } else {
                Value::Void
            }
        }
        _ => Value::Void,
    }
}

pub fn jit_sum(vm: &mut VM, a: &Value, dim: Option<i64>) -> Value {
    if let Value::Tensor(t) = a {
        let dim_usize = if let Some(d) = dim {
            let ndim = t.ndim() as i64;
            let d_resolved = if d < 0 { ndim + d } else { d };
            if d_resolved < 0 || d_resolved >= ndim {
                panic!("Runtime Error: Sum dimension {} out of bounds for tensor of rank {}", d, ndim);
            }
            Some(d_resolved as usize)
        } else {
            None
        };
        Value::Tensor(vm.tape.sum(t, dim_usize))
    } else {
        a.clone()
    }
}

pub fn jit_mean(vm: &mut VM, a: &Value, dim: Option<i64>) -> Value {
    if let Value::Tensor(t) = a {
        let dim_usize = if let Some(d) = dim {
            let ndim = t.ndim() as i64;
            let d_resolved = if d < 0 { ndim + d } else { d };
            if d_resolved < 0 || d_resolved >= ndim {
                panic!("Runtime Error: Mean dimension {} out of bounds for tensor of rank {}", d, ndim);
            }
            Some(d_resolved as usize)
        } else {
            None
        };
        Value::Tensor(vm.tape.mean(t, dim_usize))
    } else {
        a.clone()
    }
}

pub fn jit_sqrt(vm: &mut VM, a: &Value) -> Value {
    if let Value::Tensor(t) = a {
        Value::Tensor(vm.tape.sqrt(t))
    } else {
        match a {
            Value::Float(f) => Value::Float(f.sqrt()),
            Value::Int(i) => Value::Float((*i as f64).sqrt()),
            _ => a.clone(),
        }
    }
}

pub fn jit_concat(_vm: &mut VM, a: &Value, _dim: i64) -> Value {
    if let Value::List(items) = a {
        let tensors: Vec<&Tensor> = items.iter().filter_map(|v| v.as_tensor()).collect();

        if !tensors.is_empty() {
            let all_2d = tensors.iter().all(|t| t.ndim() == 2);
            let same_batch = all_2d && {
                let b = tensors[0].shape[0];
                tensors.iter().all(|t| t.shape[0] == b)
            };
            if same_batch {
                let b = tensors[0].shape[0];
                let d_total: usize = tensors.iter().map(|t| t.shape[1]).sum();
                let total_elements = b.checked_mul(d_total).expect("Runtime Error: Concat shape size overflow");
                if total_elements > 10_000_000 {
                    panic!("Runtime Error: Tensor size too large in Concat: {} elements", total_elements);
                }
                let mut data = vec![0.0; b * d_total];
                for row in 0..b {
                    let mut col_offset = 0;
                    for t in &tensors {
                        let t_cols = t.shape[1];
                        let start = row * t_cols;
                        let end = start + t_cols;
                        let dest_start = row * d_total + col_offset;
                        data[dest_start..dest_start + t_cols].copy_from_slice(&t.data[start..end]);
                        col_offset += t_cols;
                    }
                }
                return Value::Tensor(Tensor::new(data, vec![b, d_total]));
            } else {
                let total_len: usize = tensors.iter().map(|t| t.numel()).sum();
                if total_len > 10_000_000 {
                    panic!("Runtime Error: Tensor size too large in Concat: {} elements", total_len);
                }
                let mut data = Vec::with_capacity(total_len);
                for t in &tensors { data.extend_from_slice(&t.data); }
                return Value::Tensor(Tensor::new(data, vec![total_len]));
            }
        }
    }
    Value::Tensor(Tensor::zeros(&[0]))
}

pub fn jit_update_row(_vm: &mut VM, a: &Value, idx: &Value, row: &Value) -> Value {
    if let (Value::Tensor(t), Value::Tensor(r)) = (a, row) {
        let idx_val = idx.as_int();
        if idx_val < 0 {
            panic!("Runtime Error: Negative index {} is not allowed in UpdateRow", idx_val);
        }
        let i = idx_val as usize;
        let row_len = r.numel();
        if t.shape.len() >= 2 && row_len != t.shape[1] {
            panic!("Runtime Error: Row width mismatch in UpdateRow: expected {}, got {}", t.shape[1], row_len);
        }
        let mut new_data = t.data.clone();
        let start = i * row_len;
        if start + row_len <= new_data.len() {
            new_data[start..start + row_len].copy_from_slice(&r.data[..row_len]);
            Value::Tensor(Tensor::new(new_data, t.shape.clone()))
        } else {
            panic!("Runtime Error: Index {} out of bounds for UpdateRow on tensor of size {}", i, t.shape[0]);
        }
    } else {
        a.clone()
    }
}

pub fn jit_validate_shape(shape_i64: Vec<i64>) -> Vec<usize> {
    let mut shape = Vec::new();
    let mut product: usize = 1;
    for val in shape_i64 {
        if val < 0 {
            panic!("Runtime Error: Negative dimension size: {}", val);
        }
        let dim = val as usize;
        if dim > 1_000_000 {
            panic!("Runtime Error: Dimension size too large: {}", dim);
        }
        product = product.checked_mul(dim).expect("Runtime Error: Shape size overflow");
        shape.push(dim);
    }
    if product > 100_000_000 {
        panic!("Runtime Error: Tensor size too large: {} elements", product);
    }
    shape
}

pub fn jit_validate_shape_from_values(values: &[&Value]) -> Vec<usize> {
    if values.len() == 1 {
        match values[0].unwrap_ref() {
            Value::List(items) => {
                let dims: Vec<i64> = items.iter().map(|item| item.as_int()).collect();
                return jit_validate_shape(dims);
            }
            Value::Tuple(items) => {
                let dims: Vec<i64> = items.iter().map(|item| item.as_int()).collect();
                return jit_validate_shape(dims);
            }
            _ => {}
        }
    }
    let dims: Vec<i64> = values.iter().map(|v| v.as_int()).collect();
    jit_validate_shape(dims)
}

pub fn jit_mod(_vm: &mut VM, a: &Value, b: &Value) -> Value {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => {
            if *y == 0 {
                panic!("Runtime Error: Division by zero in modulo operation");
            }
            Value::Int(x % y)
        }
        _ => {
            let y_val = b.as_float();
            if y_val == 0.0 {
                panic!("Runtime Error: Division by zero in modulo operation");
            }
            Value::Float(a.as_float() % y_val)
        }
    }
}

pub fn jit_and(a: &Value, b: &Value) -> Value {
    Value::Bool(a.as_bool() && b.as_bool())
}

pub fn jit_or(a: &Value, b: &Value) -> Value {
    Value::Bool(a.as_bool() || b.as_bool())
}

pub fn jit_not(a: &Value) -> Value {
    Value::Bool(!a.as_bool())
}

pub fn jit_transpose(vm: &mut VM, a: &Value, dim0: i64, dim1: i64) -> Value {
    if let Value::Tensor(t) = a {
        let ndim = t.ndim() as i64;
        let d0 = if dim0 < 0 { ndim + dim0 } else { dim0 };
        let d1 = if dim1 < 0 { ndim + dim1 } else { dim1 };
        if d0 < 0 || d0 >= ndim || d1 < 0 || d1 >= ndim {
            panic!("Runtime Error: Transpose dimensions ({}, {}) out of bounds for tensor of rank {}", dim0, dim1, ndim);
        }
        Value::Tensor(vm.tape.transpose(t, d0 as usize, d1 as usize))
    } else {
        a.clone()
    }
}

pub fn jit_reshape(vm: &mut VM, a: &Value, new_shape: &[i64]) -> Value {
    if let Value::Tensor(t) = a {
        let mut neg_idx = None;
        let mut known_prod: usize = 1;
        let mut shape_dims = Vec::with_capacity(new_shape.len());
        for (i, &x) in new_shape.iter().enumerate() {
            if x == -1 {
                if neg_idx.is_some() {
                    panic!("Runtime Error: Only one dimension can be inferred (-1) in reshape");
                }
                neg_idx = Some(i);
                shape_dims.push(0);
            } else if x <= 0 {
                panic!("Runtime Error: Reshape dimension must be positive or -1, got {}", x);
            } else {
                let x_u = x as usize;
                known_prod = known_prod.checked_mul(x_u).expect("Reshape dimension product overflow");
                shape_dims.push(x_u);
            }
        }
        if let Some(idx) = neg_idx {
            if known_prod == 0 || t.numel() % known_prod != 0 {
                panic!("Runtime Error: Cannot infer dimension -1 for size {} with product {}", t.numel(), known_prod);
            }
            shape_dims[idx] = t.numel() / known_prod;
        } else if t.numel() != known_prod {
            panic!("Runtime Error: Cannot reshape tensor of size {} to shape {:?}", t.numel(), shape_dims);
        }
        Value::Tensor(vm.tape.reshape(t, &shape_dims))
    } else {
        a.clone()
    }
}
