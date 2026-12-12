/// NEURON Compiler error types.
///
/// All diagnostics — errors and warnings — are collected into a `CompileResult`.

use crate::token::Span;
use std::fmt;

// ═══════════════════════════════════════════
//  Error / Warning codes
// ═══════════════════════════════════════════

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorCode {
    // Lexer
    UnexpectedChar,
    UnterminatedString,
    TabIndent,
    InconsistentIndent,
    // Parser
    ParseError,
    // Type checker
    ShapeMismatch,
    TemporalLeak,
    CausalTypeMismatch,
    UncertaintyMismatch,
    EffectUndeclared,
    TypeMismatch,
    UndefinedVariable,
    DuplicateDefinition,
    InvalidOperation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WarningCode {
    DynamicDim,
    UncertaintyIgnored,
    UnusedVariable,
    ImportWarning,
}

// ═══════════════════════════════════════════
//  Error / Warning structs
// ═══════════════════════════════════════════

#[derive(Debug, Clone)]
pub struct NeuronError {
    pub code: ErrorCode,
    pub message: String,
    pub span: Span,
    pub filename: Option<String>,
    pub expected: Option<String>,
    pub actual: Option<String>,
    pub notes: Vec<String>,
    pub fix: Option<String>,
}

impl NeuronError {
    pub fn new(code: ErrorCode, message: impl Into<String>, span: Span) -> Self {
        Self {
            code,
            message: message.into(),
            span,
            filename: None,
            expected: None,
            actual: None,
            notes: Vec::new(),
            fix: None,
        }
    }

    pub fn with_expected(mut self, expected: impl Into<String>) -> Self {
        self.expected = Some(expected.into());
        self
    }

    pub fn with_actual(mut self, actual: impl Into<String>) -> Self {
        self.actual = Some(actual.into());
        self
    }

    pub fn with_fix(mut self, fix: impl Into<String>) -> Self {
        self.fix = Some(fix.into());
        self
    }

    pub fn with_note(mut self, note: impl Into<String>) -> Self {
        self.notes.push(note.into());
        self
    }

    /// Format this error using an optional in-memory source string (for WASM / IDE buffers).
    pub fn format_with_source(&self, source: Option<&str>) -> String {
        let mut out = String::new();
        out.push_str(&format!("\x1b[1;31merror\x1b[0m\x1b[1m[{:?}]: {}\x1b[0m\n", self.code, self.message));
        format_location_and_snippet(&mut out, self.filename.as_deref(), &self.span, source, "\x1b[1;31m");
        if let Some(ref exp) = self.expected {
            out.push_str(&format!("  \x1b[1;32mexpected:\x1b[0m {}\n", exp));
        }
        if let Some(ref act) = self.actual {
            out.push_str(&format!("  \x1b[1;31mgot:\x1b[0m      {}\n", act));
        }
        for note in &self.notes {
            out.push_str(&format!("  \x1b[1;36mnote:\x1b[0m {}\n", note));
        }
        if let Some(ref fix) = self.fix {
            out.push_str(&format!("  \x1b[1;32mhelp:\x1b[0m {}\n", fix));
        }
        out
    }
}

fn format_location_and_snippet(
    out: &mut String,
    filename: Option<&str>,
    span: &Span,
    source: Option<&str>,
    caret_ansi: &str,
) {
    if let Some(fname) = filename {
        out.push_str(&format!("\x1b[1;36m  --> \x1b[0m\x1b[34m{}:{}:{}\x1b[0m\n", fname, span.line, span.col));
        let owned;
        let content = match source {
            Some(s) => Some(s),
            None => {
                owned = std::fs::read_to_string(fname).ok();
                owned.as_deref()
            }
        };
        if let Some(text) = content {
            let lines: Vec<&str> = text.lines().collect();
            if span.line > 0 && span.line <= lines.len() {
                let line_text = lines[span.line - 1];
                let line_num_str = format!(" {} | ", span.line);
                let padding = " ".repeat(line_num_str.len());
                out.push_str(&format!("\x1b[1;34m{} | \x1b[0m{}\n", span.line, line_text));
                let col = span.col.saturating_sub(1);
                let underline_spaces = " ".repeat(col);
                let underline_carets = "^".repeat(span.len.max(1));
                out.push_str(&format!("{}{}{}{}\x1b[0m\n", padding, underline_spaces, caret_ansi, underline_carets));
            }
        }
    } else {
        out.push_str(&format!("  at {}:{}\n", span.line, span.col));
    }
}

impl fmt::Display for NeuronError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format_with_source(None))
    }
}

#[derive(Debug, Clone)]
pub struct NeuronWarning {
    pub code: WarningCode,
    pub message: String,
    pub span: Span,
    pub filename: Option<String>,
    pub notes: Vec<String>,
    pub fix: Option<String>,
}

impl NeuronWarning {
    pub fn new(code: WarningCode, message: impl Into<String>, span: Span) -> Self {
        Self {
            code,
            message: message.into(),
            span,
            filename: None,
            notes: Vec::new(),
            fix: None,
        }
    }

    pub fn with_fix(mut self, fix: impl Into<String>) -> Self {
        self.fix = Some(fix.into());
        self
    }

    /// Format this warning using an optional in-memory source string (for WASM / IDE buffers).
    pub fn format_with_source(&self, source: Option<&str>) -> String {
        let mut out = String::new();
        out.push_str(&format!("\x1b[1;33mwarning\x1b[0m\x1b[1m[{:?}]: {}\x1b[0m\n", self.code, self.message));
        format_location_and_snippet(&mut out, self.filename.as_deref(), &self.span, source, "\x1b[1;33m");
        for note in &self.notes {
            out.push_str(&format!("  \x1b[1;36mnote:\x1b[0m {}\n", note));
        }
        if let Some(ref fix) = self.fix {
            out.push_str(&format!("  \x1b[1;32mhelp:\x1b[0m {}\n", fix));
        }
        out
    }
}

impl fmt::Display for NeuronWarning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format_with_source(None))
    }
}

// ═══════════════════════════════════════════
//  CompileResult
// ═══════════════════════════════════════════

#[derive(Debug, Clone)]
pub struct CompileResult {
    pub filename: String,
    pub errors: Vec<NeuronError>,
    pub warnings: Vec<NeuronWarning>,
}

impl CompileResult {
    pub fn new(filename: impl Into<String>) -> Self {
        Self {
            filename: filename.into(),
            errors: Vec::new(),
            warnings: Vec::new(),
        }
    }

    pub fn has_errors(&self) -> bool {
        !self.errors.is_empty()
    }

    pub fn has_warnings(&self) -> bool {
        !self.warnings.is_empty()
    }

    pub fn add_error(&mut self, mut err: NeuronError) {
        if err.filename.is_none() {
            err.filename = Some(self.filename.clone());
        }
        self.errors.push(err);
    }

    pub fn add_warning(&mut self, mut warn: NeuronWarning) {
        if warn.filename.is_none() {
            warn.filename = Some(self.filename.clone());
        }
        self.warnings.push(warn);
    }
}

// ═══════════════════════════════════════════
//  Convenience constructors
// ═══════════════════════════════════════════

pub fn shape_mismatch_error(span: Span, expected: &str, actual: &str, context: &str) -> NeuronError {
    NeuronError::new(ErrorCode::ShapeMismatch, format!("Tensor shape mismatch in {}", context), span)
        .with_expected(expected)
        .with_actual(actual)
        .with_fix("Ensure tensor dimensions are compatible for this operation")
}

pub fn temporal_leak_error(span: Span, found_dir: &str, expected_dir: &str) -> NeuronError {
    NeuronError::new(
        ErrorCode::TemporalLeak,
        format!(
            "Temporal direction violation: data flows {} but context expects {} — lookahead bias detected",
            found_dir, expected_dir
        ),
        span,
    )
    .with_expected(expected_dir)
    .with_actual(found_dir)
    .with_fix("Use .before(t) to restrict temporal data to the past, or .snapshot(at=t) to remove temporal ordering")
}

pub fn temporal_offset_leak_error(span: Span, found_offset: i64, expected_offset_max: i64) -> NeuronError {
    let leak_steps = found_offset - expected_offset_max;
    NeuronError::new(
        ErrorCode::TemporalLeak,
        format!(
            "Temporal offset violation: data has future offset +{} (crosses {} step(s) into future), but context requires offset <= {}",
            found_offset, leak_steps, expected_offset_max
        ),
        span,
    )
    .with_expected(&format!("offset <= {}", expected_offset_max))
    .with_actual(&format!("offset +{}", found_offset))
    .with_fix(format!("Use .lag({}) or .shift(-{}) to restrict temporal data to the past", leak_steps, leak_steps))
}


pub fn causal_type_mismatch_error(span: Span, mode_a: &str, mode_b: &str) -> NeuronError {
    NeuronError::new(
        ErrorCode::CausalTypeMismatch,
        format!("Cannot combine {} and {} causal values — causal type mismatch", mode_a, mode_b),
        span,
    )
    .with_fix("Use only observed or only intervened data in the same expression. To compare, use a causal estimator.")
}

pub fn uncertainty_mismatch_error(span: Span, kind_a: &str, kind_b: &str) -> NeuronError {
    NeuronError::new(
        ErrorCode::UncertaintyMismatch,
        format!("Cannot combine {}[T] with {}[T] — epistemic and aleatoric uncertainty are distinct", kind_a, kind_b),
        span,
    )
    .with_fix("Convert to the same uncertainty type, or use separate processing paths")
}

pub fn effect_undeclared_error(span: Span, fn_name: &str, missing: &[String]) -> NeuronError {
    NeuronError::new(
        ErrorCode::EffectUndeclared,
        format!("Function '{}' performs effects not declared in its signature: {}", fn_name, missing.join(", ")),
        span,
    )
    .with_fix(format!("Add [Effect[{}]] to the function signature", missing.join(", ")))
}

pub fn dynamic_dim_warning(span: Span) -> NeuronWarning {
    NeuronWarning::new(
        WarningCode::DynamicDim,
        "Dynamic dimension '?' bypasses compile-time shape checking",
        span,
    )
    .with_fix("Use a symbolic dimension name (e.g., B) for compile-time verification")
}

pub fn uncertainty_ignored_warning(span: Span, var_name: &str) -> NeuronWarning {
    NeuronWarning::new(
        WarningCode::UncertaintyIgnored,
        format!("Uncertain value '{}' accessed without checking .confidence — uncertainty may be silently ignored", var_name),
        span,
    )
    .with_fix(format!("Check {}.confidence before using {}.value", var_name, var_name))
}
