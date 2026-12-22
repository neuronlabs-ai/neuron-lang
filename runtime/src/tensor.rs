/// NEURON Tensor Engine — owns all tensor storage and operations.
///
/// Contiguous f32/f64 buffer with shape, strides. Supports gradient tracking.
/// No PyTorch, no NumPy — pure Rust.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use crate::buffer::Buffer;

/// Global seed counter — ensures every tensor initialization gets a unique seed.
/// Starts from system time hash for cross-run variation, then increments atomically.
static SEED_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Get a unique seed for tensor initialization.
/// Combines a global atomic counter with a time-based base to ensure
/// uniqueness both within a run and across runs.
fn next_seed() -> u64 {
    let counter = SEED_COUNTER.fetch_add(1, Ordering::Relaxed);
    // Mix counter with a time-based value on first call
    if counter == 0 {
        #[cfg(not(target_arch = "wasm32"))]
        let time_seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(42);
        #[cfg(target_arch = "wasm32")]
        let time_seed = 0x9E3779B97F4A7C15u64;
        SEED_COUNTER.store(time_seed, Ordering::Relaxed);
        return time_seed;
    }
    counter
}

/// Unique tensor identifier for the autograd tape.
pub type TensorId = usize;

/// Data type for tensor elements.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DType {
    F32,
    F64,
    I64,
    Bool,
}

/// A NEURON tensor — contiguous memory with shape and optional gradient.
#[derive(Clone)]
pub struct Tensor {
    pub id: TensorId,
    pub data: Buffer,
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
    pub requires_grad: bool,
    pub grad: Option<Box<Tensor>>,
    /// Index into the autograd tape (if this tensor was produced by a tracked op)
    pub tape_entry: Option<usize>,
}

impl Tensor {
    /// Ensure the tensor has a valid VRAM device pointer.
    pub fn ensure_vram(&mut self) -> u64 {
        self.data.ensure_vram()
    }

    /// Create a new tensor from data and shape.
    pub fn new<B: Into<Buffer>>(data: B, shape: Vec<usize>) -> Self {
        let data = data.into();
        let strides = compute_strides(&shape);
        let mut expected_len: usize = 1;
        for &dim in &shape {
            expected_len = expected_len.checked_mul(dim)
                .expect("Tensor shape size overflowed");
        }
        assert_eq!(data.len(), expected_len,
            "Data length {} doesn't match shape {:?} (expected {})",
            data.len(), shape, expected_len);
        Self {
            id: 0,
            data,
            shape,
            strides,
            requires_grad: false,
            grad: None,
            tape_entry: None,
        }
    }

    /// Create a zeros tensor.
    pub fn zeros(shape: &[usize]) -> Self {
        let n: usize = shape.iter().product();
        Self::new(Buffer::new(n), shape.to_vec())
    }

    /// Create a ones tensor.
    pub fn ones(shape: &[usize]) -> Self {
        let n: usize = shape.iter().product();
        let mut buf = Buffer::new(n);
        for x in buf.iter_mut() { *x = 1.0; }
        Self::new(buf, shape.to_vec())
    }

    /// Create a tensor filled with a value.
    pub fn full(shape: &[usize], val: f64) -> Self {
        let n: usize = shape.iter().product();
        let mut buf = Buffer::new(n);
        for x in buf.iter_mut() { *x = val; }
        Self::new(buf, shape.to_vec())
    }

    /// Create a scalar tensor.
    pub fn scalar(val: f64) -> Self {
        let mut buf = Buffer::new(1);
        buf[0] = val;
        Self::new(buf, vec![1])
    }

    /// Glorot (Xavier) uniform initialization.
    /// Uses a globally unique seed per call to ensure different tensors
    /// get different initial values.
    pub fn glorot(shape: &[usize]) -> Self {
        let n: usize = shape.iter().product();
        let fan_in = if shape.len() >= 2 { shape[shape.len() - 2] } else { shape[0] };
        let fan_out = if shape.len() >= 2 { shape[shape.len() - 1] } else { shape[0] };
        let limit = (6.0 / (fan_in + fan_out) as f64).sqrt();
        let mut data = Buffer::new(n);
        // PCG-style LCG with unique seed per tensor allocation
        let mut state: u64 = next_seed();
        for i in 0..n {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = (state >> 33) as f64 / (1u64 << 31) as f64; // 0..1
            data[i] = u * 2.0 * limit - limit;
        }
        Self::new(data, shape.to_vec())
    }

    /// Random normal initialization (Box-Muller transform).
    /// Uses a globally unique seed per call.
    pub fn randn(shape: &[usize]) -> Self {
        let n: usize = shape.iter().product();
        let mut data = Buffer::new(n);
        let mut state: u64 = next_seed();
        for i in 0..n {
            // Box-Muller transform: converts uniform samples to normal distribution
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u1 = (state >> 33) as f64 / (1u64 << 31) as f64;
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u2 = (state >> 33) as f64 / (1u64 << 31) as f64;
            let u1 = u1.max(1e-10);
            let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            data[i] = z;
        }
        Self::new(data, shape.to_vec())
    }

    /// Number of elements.
    pub fn numel(&self) -> usize { self.data.len() }

    /// Number of dimensions.
    pub fn ndim(&self) -> usize { self.shape.len() }

    /// Get element at flat index.
    pub fn get_flat(&self, idx: usize) -> f64 { self.data[idx] }

    /// Get element at multi-dimensional index.
    pub fn get(&self, indices: &[usize]) -> f64 {
        let flat = indices.iter().zip(self.strides.iter()).map(|(i, s)| i * s).sum::<usize>();
        self.data[flat]
    }

    /// Set element at multi-dimensional index.
    pub fn set(&mut self, indices: &[usize], val: f64) {
        let flat = indices.iter().zip(self.strides.iter()).map(|(i, s)| i * s).sum::<usize>();
        self.data[flat] = val;
    }

    /// Enable gradient tracking.
    pub fn with_grad(mut self) -> Self {
        self.requires_grad = true;
        self
    }

    /// Retrieve the GPU device pointer (works for both VRAM and UVM storage).
    /// Returns 0 for Host-only buffers.
    pub fn device_ptr(&self) -> u64 {
        self.data.device_ptr()
    }

    /// Retrieve raw Unified Memory pointer address (legacy, use device_ptr() instead).
    pub fn uvm_device_ptr(&self) -> u64 {
        match &self.data.storage {
            crate::buffer::BufferStorage::Uvm { device_ptr, .. } => *device_ptr,
            crate::buffer::BufferStorage::Vram { device_ptr, .. } => *device_ptr,
            _ => 0,
        }
    }


    /// Reshape the tensor (view — no data copy if contiguous).
    pub fn reshape(&self, new_shape: &[usize]) -> Tensor {
        let new_n: usize = new_shape.iter().product();
        assert_eq!(self.numel(), new_n, "Cannot reshape {:?} to {:?}", self.shape, new_shape);
        Tensor::new(self.data.clone(), new_shape.to_vec())
    }

    /// Transpose (swap two axes).
    pub fn transpose(&self, dim0: usize, dim1: usize) -> Tensor {
        let ndim = self.ndim();
        assert!(dim0 < ndim && dim1 < ndim);
        let mut new_shape = self.shape.clone();
        new_shape.swap(dim0, dim1);
        
        let n = self.numel();
        let mut new_data = Buffer::new(n);
        
        if ndim == 2 {
            let rows = self.shape[0];
            let cols = self.shape[1];
            let src = &self.data;
            let dest = &mut new_data;
            if (dim0 == 0 && dim1 == 1) || (dim0 == 1 && dim1 == 0) {
                for r in 0..rows {
                    let r_offset = r * cols;
                    for c in 0..cols {
                        dest[c * rows + r] = src[r_offset + c];
                    }
                }
                return Tensor::new(new_data, new_shape);
            }
        }
        
        let mut new_strides = self.strides.clone();
        new_strides.swap(dim0, dim1);
        let mut old_indices = vec![0usize; ndim];
        for flat in 0..n {
            let mut rem = flat;
            for d in 0..ndim {
                old_indices[d] = rem / self.strides[d];
                rem %= self.strides[d];
            }
            let mut new_indices = old_indices.clone();
            new_indices.swap(dim0, dim1);
            let new_flat = new_indices.iter().zip(compute_strides(&new_shape).iter())
                .map(|(i, s)| i * s).sum::<usize>();
            new_data[new_flat] = self.data[flat];
        }
        Tensor::new(new_data, new_shape)
    }

    /// Sum all elements.
    pub fn sum_all(&self) -> f64 {
        self.data.iter().sum()
    }

    /// Mean of all elements.
    pub fn mean_all(&self) -> f64 {
        self.sum_all() / self.numel() as f64
    }

    /// Sum elements globally or along a dimension.
    pub fn sum(&self, dim: Option<usize>) -> Tensor {
        match dim {
            None => {
                let s = self.data.iter().sum::<f64>();
                Tensor::new(vec![s], vec![1])
            }
            Some(d) => {
                assert!(d < self.ndim(), "Dimension out of bounds: {} for ndim {}", d, self.ndim());
                let mut new_shape = self.shape.clone();
                new_shape[d] = 1;
                let mut out_data = vec![0.0; new_shape.iter().product()];
                let n = self.numel();
                for i in 0..n {
                    let mut coords = vec![0; self.ndim()];
                    let mut temp = i;
                    for j in 0..self.ndim() {
                        coords[j] = temp / self.strides[j];
                        temp %= self.strides[j];
                    }
                    let mut out_coords = coords.clone();
                    out_coords[d] = 0;
                    
                    let mut out_strides = vec![1; new_shape.len()];
                    for j in (0..new_shape.len().saturating_sub(1)).rev() {
                        out_strides[j] = out_strides[j + 1] * new_shape[j + 1];
                    }
                    let out_idx: usize = out_coords.iter().zip(out_strides.iter()).map(|(c, s)| c * s).sum();
                    out_data[out_idx] += self.data[i];
                }
                Tensor::new(out_data, new_shape)
            }
        }
    }

    /// Mean of elements globally or along a dimension.
    pub fn mean(&self, dim: Option<usize>) -> Tensor {
        let sum_tensor = self.sum(dim);
        match dim {
            None => {
                let n = self.numel() as f64;
                sum_tensor.map(|x| if n > 0.0 { x / n } else { 0.0 })
            }
            Some(d) => {
                let count = self.shape[d] as f64;
                sum_tensor.map(|x| if count > 0.0 { x / count } else { 0.0 })
            }
        }
    }

    /// Broadcast tensor to a target shape.
    pub fn broadcast_to(&self, target_shape: &[usize]) -> Tensor {
        if self.shape == target_shape {
            return self.clone();
        }
        
        let mut out_data = vec![0.0; target_shape.iter().product()];
        let ndim = target_shape.len();
        let self_ndim = self.ndim();
        
        let mut target_strides = vec![1; ndim];
        for i in (0..ndim.saturating_sub(1)).rev() {
            target_strides[i] = target_strides[i + 1] * target_shape[i + 1];
        }
        
        let mut padded_shape = vec![1; ndim];
        let offset = ndim.saturating_sub(self_ndim);
        for i in 0..self_ndim {
            padded_shape[i + offset] = self.shape[i];
        }
        
        let mut padded_strides = vec![1; ndim];
        let mut acc = 1;
        for j in (0..self_ndim).rev() {
            padded_strides[j + offset] = acc;
            acc *= self.shape[j];
        }
        for j in 0..offset {
            padded_strides[j] = 0;
        }
        
        for i in 0..out_data.len() {
            let mut coords = vec![0; ndim];
            let mut temp = i;
            for j in 0..ndim {
                coords[j] = temp / target_strides[j];
                temp %= target_strides[j];
            }
            
            let mut src_idx = 0;
            for j in 0..ndim {
                let c = if padded_shape[j] == 1 { 0 } else { coords[j] };
                src_idx += c * padded_strides[j];
            }
            
            out_data[i] = self.data[src_idx];
        }
        
        Tensor::new(out_data, target_shape.to_vec())
    }

    /// Element-wise apply.
    pub fn map<F: Fn(f64) -> f64 + Send + Sync>(&self, f: F) -> Tensor {
        let mut data = Buffer::new(self.data.len());
        if self.data.len() > 65536 {
            use rayon::prelude::*;
            data.par_iter_mut().zip(self.data.par_iter()).for_each(|(d, &x)| {
                *d = f(x);
            });
        } else {
            for (d, &x) in data.iter_mut().zip(self.data.iter()) {
                *d = f(x);
            }
        }
        Tensor::new(data, self.shape.clone())
    }

    /// Euclidean norm (L2 norm) of the tensor elements.
    pub fn norm(&self) -> f64 {
        self.data.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    /// Accumulate gradient.
    pub fn accumulate_grad(&mut self, grad: &Tensor) {
        if let Some(ref mut existing) = self.grad {
            if existing.data.len() > 65536 {
                use rayon::prelude::*;
                existing.data.par_iter_mut().zip(grad.data.par_iter()).for_each(|(a, b)| {
                    *a += b;
                });
            } else {
                for (a, b) in existing.data.iter_mut().zip(grad.data.iter()) {
                    *a += b;
                }
            }
        } else {
            self.grad = Some(Box::new(grad.clone()));
        }
    }

    /// Zero the gradient.
    pub fn zero_grad(&mut self) {
        self.grad = None;
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Tensor(shape={:?}, data=[", self.shape)?;
        let max_show = 6;
        for (i, &v) in self.data.iter().take(max_show).enumerate() {
            if i > 0 { write!(f, ", ")?; }
            write!(f, "{:.4}", v)?;
        }
        if self.data.len() > max_show { write!(f, ", ...")?; }
        write!(f, "])")
    }
}

impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.ndim() == 0 || (self.ndim() == 1 && self.shape[0] == 1) {
            write!(f, "{:.6}", self.data[0])
        } else if self.ndim() == 1 {
            write!(f, "[")?;
            for (i, &v) in self.data.iter().enumerate() {
                if i > 0 { write!(f, ", ")?; }
                write!(f, "{:.4}", v)?;
            }
            write!(f, "]")
        } else if self.ndim() == 2 && self.shape[0] == 1 {
            write!(f, "[")?;
            for (i, &v) in self.data.iter().enumerate() {
                if i > 0 { write!(f, ", ")?; }
                write!(f, "{:.4}", v)?;
            }
            write!(f, "]")
        } else {
            write!(f, "Tensor{:?}", self.shape)
        }
    }
}

/// Compute C-contiguous strides from shape.
fn compute_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

// ═══════════════════════════════════════════
//  Tensor operations (forward only — backward in autograd.rs)
// ═══════════════════════════════════════════

/// Helper to find the broadcasted shape of two inputs.
pub fn broadcast_shapes(a: &[usize], b: &[usize]) -> Result<Vec<usize>, String> {
    let ndim = a.len().max(b.len());
    let mut result = vec![0; ndim];
    let offset_a = ndim - a.len();
    let offset_b = ndim - b.len();
    for i in 0..ndim {
        let size_a = if i >= offset_a { a[i - offset_a] } else { 1 };
        let size_b = if i >= offset_b { b[i - offset_b] } else { 1 };
        if size_a == size_b {
            result[i] = size_a;
        } else if size_a == 1 {
            result[i] = size_b;
        } else if size_b == 1 {
            result[i] = size_a;
        } else {
            return Err(format!("Shapes are not compatible for broadcasting: {:?} vs {:?}", a, b));
        }
    }
    Ok(result)
}

/// Element-wise add with shape identity fast-path to prevent broadcast buffer allocations.
pub fn tensor_add(a: &Tensor, b: &Tensor) -> Tensor {
    if a.shape == b.shape {
        let mut data = Buffer::new(a.data.len());
        if a.data.len() > 65536 {
            use rayon::prelude::*;
            data.par_iter_mut().zip(a.data.par_iter().zip(b.data.par_iter())).for_each(|(d, (x, y))| {
                *d = x + y;
            });
        } else {
            for (d, (x, y)) in data.iter_mut().zip(a.data.iter().zip(b.data.iter())) {
                *d = x + y;
            }
        }
        return Tensor::new(data, a.shape.clone());
    }
    let common_shape = broadcast_shapes(&a.shape, &b.shape).expect("Broadcasting failed in add");
    let a_bc = a.broadcast_to(&common_shape);
    let b_bc = b.broadcast_to(&common_shape);
    let mut data = Buffer::new(a_bc.data.len());
    if a_bc.data.len() > 65536 {
        use rayon::prelude::*;
        data.par_iter_mut().zip(a_bc.data.par_iter().zip(b_bc.data.par_iter())).for_each(|(d, (x, y))| {
            *d = x + y;
        });
    } else {
        for (d, (x, y)) in data.iter_mut().zip(a_bc.data.iter().zip(b_bc.data.iter())) {
            *d = x + y;
        }
    }
    Tensor::new(data, common_shape)
}

/// Element-wise add a scalar directly without materializing broadcast tensor buffers.
pub fn tensor_add_scalar(a: &Tensor, scalar: f64) -> Tensor {
    let mut data = Buffer::new(a.data.len());
    if a.data.len() > 65536 {
        use rayon::prelude::*;
        data.par_iter_mut().zip(a.data.par_iter()).for_each(|(d, x)| {
            *d = x + scalar;
        });
    } else {
        for (d, x) in data.iter_mut().zip(a.data.iter()) {
            *d = x + scalar;
        }
    }
    Tensor::new(data, a.shape.clone())
}

/// Element-wise subtract with shape identity fast-path.
pub fn tensor_sub(a: &Tensor, b: &Tensor) -> Tensor {
    if a.shape == b.shape {
        let mut data = Buffer::new(a.data.len());
        if a.data.len() > 65536 {
            use rayon::prelude::*;
            data.par_iter_mut().zip(a.data.par_iter().zip(b.data.par_iter())).for_each(|(d, (x, y))| {
                *d = x - y;
            });
        } else {
            for (d, (x, y)) in data.iter_mut().zip(a.data.iter().zip(b.data.iter())) {
                *d = x - y;
            }
        }
        return Tensor::new(data, a.shape.clone());
    }
    let common_shape = broadcast_shapes(&a.shape, &b.shape).expect("Broadcasting failed in sub");
    let a_bc = a.broadcast_to(&common_shape);
    let b_bc = b.broadcast_to(&common_shape);
    let mut data = Buffer::new(a_bc.data.len());
    if a_bc.data.len() > 65536 {
        use rayon::prelude::*;
        data.par_iter_mut().zip(a_bc.data.par_iter().zip(b_bc.data.par_iter())).for_each(|(d, (x, y))| {
            *d = x - y;
        });
    } else {
        for (d, (x, y)) in data.iter_mut().zip(a_bc.data.iter().zip(b_bc.data.iter())) {
            *d = x - y;
        }
    }
    Tensor::new(data, common_shape)
}

/// Element-wise subtract a scalar: tensor - scalar.
pub fn tensor_sub_scalar(a: &Tensor, scalar: f64) -> Tensor {
    tensor_add_scalar(a, -scalar)
}

/// Element-wise subtract from a scalar: scalar - tensor.
pub fn tensor_rsub_scalar(scalar: f64, b: &Tensor) -> Tensor {
    let mut data = Buffer::new(b.data.len());
    if b.data.len() > 65536 {
        use rayon::prelude::*;
        data.par_iter_mut().zip(b.data.par_iter()).for_each(|(d, y)| {
            *d = scalar - y;
        });
    } else {
        for (d, y) in data.iter_mut().zip(b.data.iter()) {
            *d = scalar - y;
        }
    }
    Tensor::new(data, b.shape.clone())
}

/// Element-wise multiply with shape identity fast-path.
pub fn tensor_mul(a: &Tensor, b: &Tensor) -> Tensor {
    if a.shape == b.shape {
        let mut data = Buffer::new(a.data.len());
        if a.data.len() > 65536 {
            use rayon::prelude::*;
            data.par_iter_mut().zip(a.data.par_iter().zip(b.data.par_iter())).for_each(|(d, (x, y))| {
                *d = x * y;
            });
        } else {
            for (d, (x, y)) in data.iter_mut().zip(a.data.iter().zip(b.data.iter())) {
                *d = x * y;
            }
        }
        return Tensor::new(data, a.shape.clone());
    }
    let common_shape = broadcast_shapes(&a.shape, &b.shape).expect("Broadcasting failed in mul");
    let a_bc = a.broadcast_to(&common_shape);
    let b_bc = b.broadcast_to(&common_shape);
    let mut data = Buffer::new(a_bc.data.len());
    if a_bc.data.len() > 65536 {
        use rayon::prelude::*;
        data.par_iter_mut().zip(a_bc.data.par_iter().zip(b_bc.data.par_iter())).for_each(|(d, (x, y))| {
            *d = x * y;
        });
    } else {
        for (d, (x, y)) in data.iter_mut().zip(a_bc.data.iter().zip(b_bc.data.iter())) {
            *d = x * y;
        }
    }
    Tensor::new(data, common_shape)
}

/// Element-wise multiply a tensor by a scalar directly.
pub fn tensor_mul_scalar(a: &Tensor, scalar: f64) -> Tensor {
    let mut data = Buffer::new(a.data.len());
    if a.data.len() > 65536 {
        use rayon::prelude::*;
        data.par_iter_mut().zip(a.data.par_iter()).for_each(|(d, x)| {
            *d = x * scalar;
        });
    } else {
        for (d, x) in data.iter_mut().zip(a.data.iter()) {
            *d = x * scalar;
        }
    }
    Tensor::new(data, a.shape.clone())
}

/// Element-wise divide with shape identity fast-path.
pub fn tensor_div(a: &Tensor, b: &Tensor) -> Tensor {
    if a.shape == b.shape {
        let mut data = Buffer::new(a.data.len());
        if a.data.len() > 65536 {
            use rayon::prelude::*;
            data.par_iter_mut().zip(a.data.par_iter().zip(b.data.par_iter())).for_each(|(d, (x, y))| {
                *d = x / y;
            });
        } else {
            for (d, (x, y)) in data.iter_mut().zip(a.data.iter().zip(b.data.iter())) {
                *d = x / y;
            }
        }
        return Tensor::new(data, a.shape.clone());
    }
    let common_shape = broadcast_shapes(&a.shape, &b.shape).expect("Broadcasting failed in div");
    let a_bc = a.broadcast_to(&common_shape);
    let b_bc = b.broadcast_to(&common_shape);
    let mut data = Buffer::new(a_bc.data.len());
    if a_bc.data.len() > 65536 {
        use rayon::prelude::*;
        data.par_iter_mut().zip(a_bc.data.par_iter().zip(b_bc.data.par_iter())).for_each(|(d, (x, y))| {
            *d = x / y;
        });
    } else {
        for (d, (x, y)) in data.iter_mut().zip(a_bc.data.iter().zip(b_bc.data.iter())) {
            *d = x / y;
        }
    }
    Tensor::new(data, common_shape)
}

/// Element-wise divide a tensor by a scalar: tensor / scalar.
pub fn tensor_div_scalar(a: &Tensor, scalar: f64) -> Tensor {
    tensor_mul_scalar(a, 1.0 / scalar)
}

/// Element-wise divide a scalar by a tensor: scalar / tensor.
pub fn tensor_rdiv_scalar(scalar: f64, b: &Tensor) -> Tensor {
    let mut data = Buffer::new(b.data.len());
    if b.data.len() > 65536 {
        use rayon::prelude::*;
        data.par_iter_mut().zip(b.data.par_iter()).for_each(|(d, y)| {
            *d = scalar / y;
        });
    } else {
        for (d, y) in data.iter_mut().zip(b.data.iter()) {
            *d = scalar / y;
        }
    }
    Tensor::new(data, b.shape.clone())
}

/// Element-wise power: a ^ b
pub fn tensor_pow(a: &Tensor, b: &Tensor) -> Tensor {
    let common_shape = broadcast_shapes(&a.shape, &b.shape).expect("Broadcasting failed in pow");
    let a_bc = a.broadcast_to(&common_shape);
    let b_bc = b.broadcast_to(&common_shape);
    let mut data = Buffer::new(a_bc.data.len());
    if a_bc.data.len() > 65536 {
        use rayon::prelude::*;
        data.par_iter_mut().zip(a_bc.data.par_iter().zip(b_bc.data.par_iter())).for_each(|(d, (x, y))| {
            *d = x.powf(*y);
        });
    } else {
        for (d, (x, y)) in data.iter_mut().zip(a_bc.data.iter().zip(b_bc.data.iter())) {
            *d = x.powf(*y);
        }
    }
    Tensor::new(data, common_shape)
}

/// Element-wise exponential.
pub fn tensor_exp(a: &Tensor) -> Tensor {
    a.map(|x| x.exp())
}

/// Element-wise natural logarithm.
pub fn tensor_log(a: &Tensor) -> Tensor {
    a.map(|x| x.ln())
}

/// Negate.
pub fn tensor_neg(a: &Tensor) -> Tensor {
    a.map(|x| -x)
}

/// Matrix multiply. Supports batched matmul with NumPy-style batch broadcasting.
/// A: [..., M, K], B: [..., K, N] → [..., M, N]
///
/// When a CUDA GPU with cuBLAS is available and the matrix is large enough,
/// this automatically routes through cublasDgemm_v2 on device memory.
pub fn tensor_matmul(a: &Tensor, b: &Tensor) -> Tensor {
    assert!(a.ndim() >= 2 && b.ndim() >= 2, "matmul requires at least 2D tensors");
    let m = a.shape[a.ndim() - 2];
    let k_a = a.shape[a.ndim() - 1];
    let k_b = b.shape[b.ndim() - 2];
    let n = b.shape[b.ndim() - 1];
    assert_eq!(k_a, k_b, "matmul inner dimensions mismatch: {} vs {}", k_a, k_b);

    // Compute and broadcast batch dimensions independently for A and B
    let batch_dims_a = &a.shape[..a.ndim() - 2];
    let batch_dims_b = &b.shape[..b.ndim() - 2];
    let batch_shape = broadcast_shapes(batch_dims_a, batch_dims_b)
        .expect("matmul batch dimensions are not compatible for broadcasting");
    let batch_size: usize = batch_shape.iter().product::<usize>().max(1);

    let mut result_shape = batch_shape.clone();
    result_shape.push(m);
    result_shape.push(n);

    // Try GPU path for non-batched, large-enough matrices
    if batch_size == 1 && m * k_a * n >= 4096 {
        if let Some(gpu_result) = cublas_matmul(m, k_a, n, &a.data, &b.data) {
            return Tensor::new(gpu_result, result_shape);
        }
    }

    let mut result = Buffer::new(batch_size * m * n);
    let a_stride = m * k_a;
    let b_stride = k_b * n;
    let c_stride = m * n;

    if batch_size > 1 {
        let batch_ndim = batch_shape.len();
        let mut a_batch_padded = vec![1usize; batch_ndim];
        let mut b_batch_padded = vec![1usize; batch_ndim];
        let off_a = batch_ndim - batch_dims_a.len();
        let off_b = batch_ndim - batch_dims_b.len();
        a_batch_padded[off_a..].copy_from_slice(batch_dims_a);
        b_batch_padded[off_b..].copy_from_slice(batch_dims_b);

        let mut a_batch_strides = vec![0usize; batch_ndim];
        let mut b_batch_strides = vec![0usize; batch_ndim];
        let mut out_batch_strides = vec![1usize; batch_ndim];
        let mut acc_a = 1usize;
        let mut acc_b = 1usize;
        for d in (0..batch_ndim).rev() {
            if d + 1 < batch_ndim {
                out_batch_strides[d] = out_batch_strides[d + 1] * batch_shape[d + 1];
            }
            a_batch_strides[d] = if a_batch_padded[d] == 1 { 0 } else { acc_a };
            b_batch_strides[d] = if b_batch_padded[d] == 1 { 0 } else { acc_b };
            acc_a *= a_batch_padded[d];
            acc_b *= b_batch_padded[d];
        }

        use rayon::prelude::*;
        result.par_chunks_mut(c_stride).enumerate().for_each(|(batch, c_slice)| {
            let mut rem = batch;
            let mut batch_idx_a = 0usize;
            let mut batch_idx_b = 0usize;
            for d in 0..batch_ndim {
                let coord = rem / out_batch_strides[d];
                rem %= out_batch_strides[d];
                batch_idx_a += coord * a_batch_strides[d];
                batch_idx_b += coord * b_batch_strides[d];
            }
            let a_ptr = unsafe { a.data.as_ptr().add(batch_idx_a * a_stride) };
            let b_ptr = unsafe { b.data.as_ptr().add(batch_idx_b * b_stride) };
            let c_ptr = c_slice.as_mut_ptr();
            unsafe {
                matrixmultiply::dgemm(
                    m, k_a, n,
                    1.0,
                    a_ptr, k_a as isize, 1,
                    b_ptr, n as isize, 1,
                    0.0,
                    c_ptr, n as isize, 1,
                );
            }
        });
    } else if m >= 64 && m * k_a * n >= 4096 {
        use rayon::prelude::*;
        let num_threads = rayon::current_num_threads().max(1);
        let rows_per_chunk = (m + num_threads - 1) / num_threads;
        let chunk_size = rows_per_chunk * n;
        
        result.par_chunks_mut(chunk_size).enumerate().for_each(|(chunk_idx, c_slice)| {
            let start_row = chunk_idx * rows_per_chunk;
            let current_rows = (m - start_row).min(rows_per_chunk);
            if current_rows > 0 {
                let a_ptr = unsafe { a.data.as_ptr().add(start_row * k_a) };
                let b_ptr = b.data.as_ptr();
                let c_ptr = c_slice.as_mut_ptr();
                unsafe {
                    matrixmultiply::dgemm(
                        current_rows, k_a, n,
                        1.0,
                        a_ptr, k_a as isize, 1,
                        b_ptr, n as isize, 1,
                        0.0,
                        c_ptr, n as isize, 1,
                    );
                }
            }
        });
    } else {
        let a_ptr = a.data.as_ptr();
        let b_ptr = b.data.as_ptr();
        let c_ptr = result.as_mut_ptr();
        unsafe {
            matrixmultiply::dgemm(
                m, k_a, n,
                1.0,
                a_ptr, k_a as isize, 1,
                b_ptr, n as isize, 1,
                0.0,
                c_ptr, n as isize, 1,
            );
        }
    }

    Tensor::new(result, result_shape)
}

/// Attempt GPU matmul via cuBLAS. Returns None if GPU is unavailable.
///
/// Row-major trick: for C[M,N] = A[M,K] × B[K,N] in row-major,
/// we call cublasDgemm with swapped operands:
///   cublasDgemm(N, M, K, 1.0, B_dev, N, A_dev, K, 0.0, C_dev, N)
/// because cuBLAS is column-major, and C_col = B^T × A^T gives us
/// the row-major result directly.
fn cublas_matmul(m: usize, k: usize, n: usize, a_data: &[f64], b_data: &[f64]) -> Option<Buffer> {
    use crate::device::{get_cuda_context, is_simulate_cuda};

    // Don't use GPU for simulated CUDA (no real hardware)
    if is_simulate_cuda() {
        return None;
    }

    let ctx = get_cuda_context()?;
    let cublas = ctx.cublas.as_ref()?;
    if ctx.cublas_handle.is_null() {
        return None;
    }

    let a_bytes = m * k * std::mem::size_of::<f64>();
    let b_bytes = k * n * std::mem::size_of::<f64>();
    let c_bytes = m * n * std::mem::size_of::<f64>();

    unsafe {
        // Allocate device memory
        let mut d_a: u64 = 0;
        let mut d_b: u64 = 0;
        let mut d_c: u64 = 0;

        if (ctx.cuda.cuMemAlloc_v2)(&mut d_a, a_bytes) != 0 { return None; }
        if (ctx.cuda.cuMemAlloc_v2)(&mut d_b, b_bytes) != 0 {
            (ctx.cuda.cuMemFree_v2)(d_a);
            return None;
        }
        if (ctx.cuda.cuMemAlloc_v2)(&mut d_c, c_bytes) != 0 {
            (ctx.cuda.cuMemFree_v2)(d_a);
            (ctx.cuda.cuMemFree_v2)(d_b);
            return None;
        }

        // Copy host → device
        (ctx.cuda.cuMemcpyHtoD_v2)(d_a, a_data.as_ptr() as *const std::ffi::c_void, a_bytes);
        (ctx.cuda.cuMemcpyHtoD_v2)(d_b, b_data.as_ptr() as *const std::ffi::c_void, b_bytes);

        // cuBLAS dgemm: row-major trick — swap A and B
        // C[M,N] = A[M,K] * B[K,N] in row-major
        // → cublasDgemm(CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, 1.0, B, N, A, K, 0.0, C, N)
        let alpha: f64 = 1.0;
        let beta: f64 = 0.0;
        let cublas_op_n: u32 = 0; // CUBLAS_OP_N (no transpose)

        let status = (cublas.cublasDgemm_v2)(
            ctx.cublas_handle,
            cublas_op_n, cublas_op_n,
            n as i32, m as i32, k as i32,
            &alpha,
            d_b as *const f64, n as i32,
            d_a as *const f64, k as i32,
            &beta,
            d_c as *mut f64, n as i32,
        );

        if status != 0 {
            (ctx.cuda.cuMemFree_v2)(d_a);
            (ctx.cuda.cuMemFree_v2)(d_b);
            (ctx.cuda.cuMemFree_v2)(d_c);
            return None;
        }

        // Synchronize
        (ctx.cuda.cuCtxSynchronize)();

        // Copy device → host
        let mut result = Buffer::new(m * n);
        (ctx.cuda.cuMemcpyDtoH_v2)(
            result.as_mut_ptr() as *mut std::ffi::c_void,
            d_c,
            c_bytes,
        );

        // Free device memory
        (ctx.cuda.cuMemFree_v2)(d_a);
        (ctx.cuda.cuMemFree_v2)(d_b);
        (ctx.cuda.cuMemFree_v2)(d_c);

        Some(result)
    }
}

/// ReLU activation: max(0, x)
pub fn tensor_relu(a: &Tensor) -> Tensor {
    a.map(|x| if x > 0.0 { x } else { 0.0 })
}

/// GeLU activation: x * Φ(x)
pub fn tensor_gelu(a: &Tensor) -> Tensor {
    a.map(|x| {
        let cdf = 0.5 * (1.0 + erf(x / std::f64::consts::SQRT_2));
        x * cdf
    })
}

/// Sigmoid: 1 / (1 + exp(-x))
pub fn tensor_sigmoid(a: &Tensor) -> Tensor {
    a.map(|x| 1.0 / (1.0 + (-x).exp()))
}

/// Tanh
pub fn tensor_tanh(a: &Tensor) -> Tensor {
    a.map(|x| x.tanh())
}

/// Softmax along last dimension.
pub fn tensor_softmax(a: &Tensor) -> Tensor {
    let ndim = a.ndim();
    if ndim == 0 { return Tensor::scalar(1.0); }
    let last_dim = a.shape[ndim - 1];
    let outer: usize = a.numel() / last_dim;
    let mut result = a.data.clone();

    for i in 0..outer {
        let start = i * last_dim;
        let end = start + last_dim;
        let slice = &result[start..end];
        let max_val = slice.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.0;
        for j in start..end {
            result[j] = (result[j] - max_val).exp();
            sum += result[j];
        }
        for j in start..end {
            result[j] /= sum;
        }
    }

    Tensor::new(result, a.shape.clone())
}

/// Apply strict lower-triangular causal attention mask over last two dims (set col > row to -1e9).
pub fn tensor_causal_mask(a: &Tensor) -> Tensor {
    let ndim = a.ndim();
    if ndim < 2 {
        return a.clone();
    }
    let rows = a.shape[ndim - 2];
    let cols = a.shape[ndim - 1];
    let mat_size = rows * cols;
    let batch = if mat_size > 0 { a.numel() / mat_size } else { 0 };
    let mut out = a.data.clone();
    for b in 0..batch {
        let base = b * mat_size;
        for r in 0..rows {
            for c in (r + 1)..cols {
                out[base + r * cols + c] = -1e9;
            }
        }
    }
    Tensor::new(out, a.shape.clone())
}

/// Cross-entropy loss.
pub fn tensor_cross_entropy(pred: &Tensor, target: &Tensor) -> Tensor {
    let sm = tensor_softmax(pred);
    let n = sm.numel();
    let mut loss = 0.0;
    for i in 0..n {
        let p = sm.data[i].max(1e-12);
        let t = target.data[i].max(0.0);
        loss -= t * p.ln();
    }
    loss /= (pred.shape[0]) as f64;
    Tensor::scalar(loss.max(0.0))
}

/// MSE loss.
pub fn tensor_mse(pred: &Tensor, target: &Tensor) -> Tensor {
    assert_eq!(pred.shape, target.shape);
    let n = pred.numel() as f64;
    let loss: f64 = pred.data.iter().zip(target.data.iter())
        .map(|(p, t)| (p - t).powi(2))
        .sum::<f64>() / n;
    Tensor::scalar(loss)
}

/// Approximate error function (for GeLU).
fn erf(x: f64) -> f64 {
    // Abramowitz and Stegun approximation
    let sign = if x >= 0.0 { 1.0 } else { -1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-x * x).exp();
    sign * y
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zeros() {
        let t = Tensor::zeros(&[2, 3]);
        assert_eq!(t.shape, vec![2, 3]);
        assert_eq!(t.numel(), 6);
        assert!(t.data.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn test_ones() {
        let t = Tensor::ones(&[3, 4]);
        assert_eq!(t.numel(), 12);
        assert!(t.data.iter().all(|&x| x == 1.0));
    }

    #[test]
    fn test_add() {
        let a = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        let b = Tensor::new(vec![5.0, 6.0, 7.0, 8.0], vec![2, 2]);
        let c = tensor_add(&a, &b);
        assert_eq!(c.data, vec![6.0, 8.0, 10.0, 12.0]);
    }

    #[test]
    fn test_matmul() {
        // [2,3] @ [3,2] = [2,2]
        let a = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let b = Tensor::new(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], vec![3, 2]);
        let c = tensor_matmul(&a, &b);
        assert_eq!(c.shape, vec![2, 2]);
        assert_eq!(c.data[0], 1.0*7.0 + 2.0*9.0 + 3.0*11.0);   // 58
        assert_eq!(c.data[1], 1.0*8.0 + 2.0*10.0 + 3.0*12.0);  // 64
        assert_eq!(c.data[2], 4.0*7.0 + 5.0*9.0 + 6.0*11.0);   // 139
        assert_eq!(c.data[3], 4.0*8.0 + 5.0*10.0 + 6.0*12.0);  // 154
    }

    #[test]
    fn test_relu() {
        let a = Tensor::new(vec![-1.0, 0.0, 1.0, 2.0], vec![4]);
        let b = tensor_relu(&a);
        assert_eq!(b.data, vec![0.0, 0.0, 1.0, 2.0]);
    }

    #[test]
    fn test_softmax() {
        let a = Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]);
        let s = tensor_softmax(&a);
        let sum: f64 = s.data.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "softmax should sum to 1, got {}", sum);
        assert!(s.data[0] < s.data[1] && s.data[1] < s.data[2]);
    }

    #[test]
    fn test_glorot() {
        let t = Tensor::glorot(&[128, 64]);
        assert_eq!(t.shape, vec![128, 64]);
        let limit = (6.0 / 192.0_f64).sqrt();
        assert!(t.data.iter().all(|&x| x >= -limit && x <= limit));
    }

    #[test]
    fn test_reshape() {
        let a = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let b = a.reshape(&[3, 2]);
        assert_eq!(b.shape, vec![3, 2]);
        assert_eq!(b.data, a.data);
    }

    #[test]
    fn test_mse() {
        let pred = Tensor::new(vec![1.0, 2.0, 3.0], vec![3]);
        let target = Tensor::new(vec![1.0, 2.0, 3.0], vec![3]);
        let loss = tensor_mse(&pred, &target);
        assert!((loss.data[0]).abs() < 1e-10, "MSE of identical tensors should be 0");
    }
}
