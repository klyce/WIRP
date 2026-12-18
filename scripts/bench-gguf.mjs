/**
 * WIRP CLI Benchmark & Real-GGUF Smoke Test.
 *
 * Usage:
 *   node scripts/bench-gguf.mjs <path-or-hf-shorthand> [--prompt "..."] [--tokens 64] [--backend wasm-simd|wasm-scalar]
 */

import { readFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { createWirpEngine, ggmlTypeName, parseGGUFHeader, extractModelConfig } from '../dist/wirp.js';

const args = process.argv.slice(2);
const modelArg = args[0] ?? 'klyce-ai/Klyce-300M-Instruct:Klyce-300M-Instruct-Q4_K_M.gguf';
const getFlag = (name, fallback) => {
  const idx = args.indexOf(name);
  return idx >= 0 && args[idx + 1] ? args[idx + 1] : fallback;
};

const prompt = getFlag('--prompt', 'Explain in two short sentences what a CPU is.');
const maxTokens = parseInt(getFlag('--tokens', '48'), 10);
const backend = getFlag('--backend', 'wasm-simd');
const temperature = parseFloat(getFlag('--temp', '0'));

console.log(`\n⚡ WIRP Real-GGUF Benchmark`);
console.log(`Model:   ${modelArg}`);
console.log(`Backend: ${backend}`);

let source = modelArg;
if (existsSync(modelArg)) {
  const buf = await readFile(modelArg);
  source = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);

  // Print GGUF header inspection
  const header = parseGGUFHeader(source);
  const cfg = extractModelConfig(header);
  const typeCounts = {};
  for (const t of header.tensors) {
    const name = ggmlTypeName(t.type);
    typeCounts[name] = (typeCounts[name] ?? 0) + 1;
  }
  console.log(`\n--- GGUF Header ---`);
  console.log(`Version:      v${header.version}`);
  console.log(`Name:         ${cfg.name}`);
  console.log(`Arch:         ${cfg.architecture} (ropeNeox=${cfg.ropeNeox}, ropeBase=${cfg.ropeFreqBase})`);
  console.log(`Dims:         ${cfg.nLayers}L, hidden=${cfg.hiddenSize}, ffn=${cfg.intermediateSize}, heads=${cfg.nHeads}/${cfg.nKvHeads}, headDim=${cfg.headDim}, vocab=${cfg.vocabSize}`);
  console.log(`Tokenizer:    model=${header.metadata['tokenizer.ggml.model']} bos=${cfg.bosTokenId} eos=${cfg.eosTokenId} addBos=${cfg.addBosToken}`);
  console.log(`ChatTpl:      ${cfg.chatTemplate ? cfg.chatTemplate.slice(0, 120).replace(/\n/g, '\\n') + '...' : '(none)'}`);
  console.log(`Tensor Types:`, typeCounts);
}

const engine = createWirpEngine();
const loadStats = await engine.loadModel(source, {
  backend,
  maxContextLength: 1024,
});

console.log(`\n--- Loaded ---`);
console.log(`Backend:   ${loadStats.deviceLabel}`);
console.log(`Format:    ${engine.activeChatFormat}`);
console.log(`Tensors:   ${loadStats.tensorCount}`);
console.log(`Load time: ${(loadStats.loadMs / 1000).toFixed(2)}s`);

console.log(`\n--- Prompt ---\n${prompt}\n\n--- Response ---`);
const res = await engine.chat(
  [
    { role: 'system', content: 'You are a helpful, concise assistant.' },
    { role: 'user', content: prompt },
  ],
  {
    maxTokens,
    temperature,
    onToken(piece) {
      process.stdout.write(piece);
    },
  },
);

console.log(`\n\n--- Benchmark Stats ---`);
console.log(`Prompt tokens:    ${res.stats.promptTokens}`);
console.log(`Generated tokens: ${res.stats.generatedTokens}`);
console.log(`Prefill speed:    ${res.stats.prefillTokPerSec.toFixed(2)} tok/s (${res.stats.prefillMs.toFixed(0)} ms)`);
console.log(`TTFT:             ${res.stats.ttftMs.toFixed(0)} ms`);
console.log(`Decode speed:     ${res.stats.decodeTokPerSec.toFixed(2)} tok/s (${res.stats.decodeMs.toFixed(0)} ms)`);
console.log(`Total time:       ${(res.stats.totalMs / 1000).toFixed(2)}s`);

engine.dispose();
