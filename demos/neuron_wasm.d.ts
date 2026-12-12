/* tslint:disable */
/* eslint-disable */

/**
 * Clear all user-registered virtual modules (embedded stdlib remains active).
 */
export function clear_virtual_modules(): void;

/**
 * Compile NEURON source code to optimized IR representation (JSON).
 */
export function compile_to_ir(source: string): string;

/**
 * Generate fused OpenAI Triton `@triton.jit` GPU kernels from compiled NEURON IR (JSON).
 */
export function compile_to_triton(source: string): string;

/**
 * Return NEURON WASM compiler/runtime engine metadata and supported capabilities.
 */
export function engine_info(): string;

/**
 * Evaluate NEURON source code in the VM with default f64 precision and return JSON output.
 */
export function eval_neuron(source: string): string;

/**
 * Evaluate NEURON source code in the VM with explicit tensor precision ("f64" or "f32").
 */
export function eval_neuron_with_precision(source: string, precision: string): string;

/**
 * Generate reply for a prompt using the loaded WASM LLM model.
 */
export function generate_llm_reply(prompt: string): string;

/**
 * Run Tian-Pearl / Shpitser-Pearl complete causal identification (`ID` / `IDC`) inside WASM.
 * Inputs are JSON arrays:
 * - `nodes_json`: `["X", "M", "Y"]`
 * - `directed_edges_json`: `[["X", "M"], ["M", "Y"]]`
 * - `bidirected_edges_json`: `[["X", "Y"]]`
 * - `outcomes_json`: `["Y"]`
 * - `treatments_json`: `["X"]`
 * - `conditions_json`: `[]` (empty for unconditional `ID`, non-empty for conditional `IDC`)
 */
export function identify_causal_effect(nodes_json: string, directed_edges_json: string, bidirected_edges_json: string, outcomes_json: string, treatments_json: string, conditions_json: string): string;

/**
 * Load a GGUF model from a Uint8Array into WASM memory.
 */
export function init_llm_gguf(model_bytes: Uint8Array): string;

/**
 * List all embedded NEURON standard library modules available in WASM.
 */
export function list_stdlib_modules(): string;

/**
 * Register a virtual module for subsequent compile/eval calls inside WASM.
 */
export function register_virtual_module(name: string, source: string): string;

/**
 * Transpile NEURON source code into PyTorch Python script (JSON).
 */
export function transpile_to_python(source: string): string;

/**
 * Type-check NEURON source code (with embedded 17-module stdlib) and return JSON diagnostics.
 */
export function type_check(source: string): string;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly compile_to_ir: (a: number, b: number) => [number, number];
    readonly compile_to_triton: (a: number, b: number) => [number, number];
    readonly engine_info: () => [number, number];
    readonly eval_neuron: (a: number, b: number) => [number, number];
    readonly eval_neuron_with_precision: (a: number, b: number, c: number, d: number) => [number, number];
    readonly generate_llm_reply: (a: number, b: number) => [number, number];
    readonly identify_causal_effect: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number) => [number, number];
    readonly init_llm_gguf: (a: number, b: number) => [number, number];
    readonly list_stdlib_modules: () => [number, number];
    readonly register_virtual_module: (a: number, b: number, c: number, d: number) => [number, number];
    readonly transpile_to_python: (a: number, b: number) => [number, number];
    readonly type_check: (a: number, b: number) => [number, number];
    readonly clear_virtual_modules: () => void;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
