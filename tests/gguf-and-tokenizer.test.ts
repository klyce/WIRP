import { describe, it, expect } from 'vitest';
import {
  extractModelConfig,
  GGMLType,
  GGUFTokenizer,
  parseGGUFHeader,
  resolveModelUrl,
  formatChatPrompt,
  detectChatFormat,
} from '../src/index';
import { GGUF_MAGIC, GGUFValueType } from '../src/gguf/types';
import { GGUFWriter } from './helpers';

describe('GGUF v3 Parser & Hugging Face Resolver', () => {
  it('resolves Hugging Face shorthands and direct URLs', () => {
    expect(
      resolveModelUrl('bartowski/SmolLM2-360M-Instruct-GGUF:SmolLM2-360M-Instruct-Q4_K_M.gguf'),
    ).toBe(
      'https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/resolve/main/SmolLM2-360M-Instruct-Q4_K_M.gguf',
    );
    expect(resolveModelUrl('hf://Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5.gguf')).toBe(
      'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5.gguf',
    );
    expect(resolveModelUrl('https://example.com/model.gguf')).toBe('https://example.com/model.gguf');
  });

  it('parses GGUF v3 metadata, tensor infos, and extracts Qwen2/Llama config', () => {
    const w = new GGUFWriter();
    w.u32(GGUF_MAGIC);
    w.u32(3); // version 3
    w.u64(1); // 1 tensor
    w.u64(9); // 9 KV entries

    // 1. general.architecture
    w.str('general.architecture');
    w.u32(GGUFValueType.STRING);
    w.str('qwen2');
    // 2. general.name
    w.str('general.name');
    w.u32(GGUFValueType.STRING);
    w.str('Test-Qwen2-Tiny');
    // 3..8. model hyperparams
    const nums: Array<[string, number, GGUFValueType]> = [
      ['qwen2.embedding_length', 256, GGUFValueType.UINT32],
      ['qwen2.feed_forward_length', 512, GGUFValueType.UINT32],
      ['qwen2.block_count', 2, GGUFValueType.UINT32],
      ['qwen2.attention.head_count', 4, GGUFValueType.UINT32],
      ['qwen2.attention.head_count_kv', 2, GGUFValueType.UINT32],
      ['qwen2.context_length', 2048, GGUFValueType.UINT32],
    ];
    for (const [k, v, t] of nums) {
      w.str(k);
      w.u32(t);
      w.u32(v);
    }
    // 9. tokens array
    w.str('tokenizer.ggml.tokens');
    w.u32(GGUFValueType.ARRAY);
    w.u32(GGUFValueType.STRING);
    w.u64(4);
    for (const tok of ['<|endoftext|>', '<|im_start|>', '<|im_end|>', 'hello']) {
      w.str(tok);
    }

    // 1 tensor: token_embd.weight [256, 4] Q4_K
    w.str('token_embd.weight');
    w.u32(2);
    w.u64(256);
    w.u64(4);
    w.u32(GGMLType.Q4_K);
    w.u64(0);

    w.padTo(32);
    w.bytes(new Uint8Array(4 * 144));

    const header = parseGGUFHeader(w.build());
    expect(header.version).toBe(3);
    expect(header.tensors.length).toBe(1);
    expect(header.tensors[0].byteLength).toBe(4 * 144);

    const cfg = extractModelConfig(header);
    expect(cfg.architecture).toBe('qwen2');
    expect(cfg.ropeNeox).toBe(true);
    expect(cfg.hiddenSize).toBe(256);
    expect(cfg.nKvHeads).toBe(2);
    expect(cfg.vocabSize).toBe(4);
  });
});

describe('GGUF Tokenizer (GPT-2 BPE & SentencePiece) & Chat Templates', () => {
  it('encodes & decodes GPT-2 BPE with merges, special tokens, and streaming emojis', () => {
    const vocab = [
      '<|endoftext|>',
      '<|im_start|>',
      '<|im_end|>',
      'h',
      'e',
      'l',
      'o',
      'he',
      'll',
      'hello',
      '\u0120', // GPT-2 space byte 0x20
      'w',
      'r',
      'd',
      '\u0120world',
      '\u010a', // newline
      // Raw UTF-8 bytes for 🚀 (F0 9F 9A 80 -> GPT-2 unicode chars: 0xF0=240, 0x9F=321, 0x9A=316, 0x80=290)
      String.fromCharCode(0xf0),
      String.fromCharCode(321), // 0x9F
      String.fromCharCode(316), // 0x9A
      String.fromCharCode(290), // 0x80
    ];
    const merges = ['h e', 'l l', 'he ll', 'hell o'];
    const tok = new GGUFTokenizer({
      'tokenizer.ggml.model': 'gpt2',
      'tokenizer.ggml.tokens': vocab,
      'tokenizer.ggml.merges': merges,
      'tokenizer.ggml.bos_token_id': 0,
      'tokenizer.ggml.eos_token_id': 0,
      'tokenizer.ggml.add_bos_token': false,
    });

    const ids = tok.encode('<|im_start|>hello world<|im_end|>');
    expect(ids).toEqual([1, 9, 14, 2]);
    expect(tok.decode(ids, true)).toBe('hello world');

    // Multi-byte UTF-8 emoji streamed across 4 single-byte tokens without corruption
    const stream = tok.createStreamDecoder(true);
    const streamed = stream.push(16) + stream.push(17) + stream.push(18) + stream.push(19) + stream.flush();
    expect(streamed).toBe('🚀');
  });

  it('encodes & decodes SentencePiece with leading ▁ and byte fallback', () => {
    const vocab = ['<unk>', '<s>', '</s>', '\u2581', 'h', 'i', '\u2581h', '\u2581hi', '<0x21>'];
    const scores = [0, 0, 0, -1, -2, -2, -0.5, -0.1, -10];
    const tok = new GGUFTokenizer({
      'tokenizer.ggml.model': 'llama',
      'tokenizer.ggml.tokens': vocab,
      'tokenizer.ggml.scores': scores,
      'tokenizer.ggml.bos_token_id': 1,
      'tokenizer.ggml.eos_token_id': 2,
      'tokenizer.ggml.add_bos_token': true,
    });

    const ids = tok.encode('hi!');
    expect(ids).toEqual([1, 7, 8]); // <s>, ▁hi, <0x21>
    expect(tok.decode(ids, true).trim()).toBe('hi!');
  });

  it('formats ChatML and Llama-3 prompts cleanly', () => {
    const msgs = [
      { role: 'system' as const, content: 'Be brief.' },
      { role: 'user' as const, content: 'Hi' },
    ];
    expect(formatChatPrompt(msgs, 'chatml')).toBe(
      '<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n',
    );
    expect(formatChatPrompt(msgs, 'llama3')).toContain('<|start_header_id|>assistant<|end_header_id|>');

    const dummyTok = new GGUFTokenizer({
      'tokenizer.ggml.tokens': ['a', '<|im_start|>', '<|im_end|>'],
    });
    expect(
      detectChatFormat(
        {
          architecture: 'llama',
          name: 'SmolLM2',
          vocabSize: 3,
          hiddenSize: 256,
          intermediateSize: 256,
          nLayers: 1,
          nHeads: 4,
          nKvHeads: 2,
          headDim: 64,
          rotaryDim: 64,
          contextLength: 512,
          rmsNormEps: 1e-5,
          ropeFreqBase: 10000,
          ropeNeox: false,
          bosTokenId: 0,
          eosTokenId: 2,
          addBosToken: false,
        },
        dummyTok,
      ),
    ).toBe('chatml');
  });
});
