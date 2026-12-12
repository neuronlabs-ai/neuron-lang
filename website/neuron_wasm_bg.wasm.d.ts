/* tslint:disable */
/* eslint-disable */
export const memory: WebAssembly.Memory;
export const compile_to_ir: (a: number, b: number) => [number, number];
export const compile_to_triton: (a: number, b: number) => [number, number];
export const engine_info: () => [number, number];
export const eval_neuron: (a: number, b: number) => [number, number];
export const eval_neuron_with_precision: (a: number, b: number, c: number, d: number) => [number, number];
export const generate_llm_reply: (a: number, b: number) => [number, number];
export const identify_causal_effect: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number) => [number, number];
export const init_llm_gguf: (a: number, b: number) => [number, number];
export const list_stdlib_modules: () => [number, number];
export const register_virtual_module: (a: number, b: number, c: number, d: number) => [number, number];
export const transpile_to_python: (a: number, b: number) => [number, number];
export const type_check: (a: number, b: number) => [number, number];
export const clear_virtual_modules: () => void;
export const __wbindgen_externrefs: WebAssembly.Table;
export const __wbindgen_malloc: (a: number, b: number) => number;
export const __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
export const __wbindgen_free: (a: number, b: number, c: number) => void;
export const __wbindgen_start: () => void;
