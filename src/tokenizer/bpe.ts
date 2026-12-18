/**
 * Pure-TypeScript GGUF Tokenizer supporting:
 * 1. GPT-2 Byte-Level BPE (Qwen2 / Qwen2.5 / Qwen3 / SmolLM2 / Llama-3)
 * 2. SentencePiece / Llama BPE-Score (Llama-1/2 / TinyLlama / Mistral)
 *
 * Driven 100% by GGUF `tokenizer.ggml.*` metadata — zero external tokenizer files needed!
 */

const utf8Encoder = new TextEncoder();
const utf8Decoder = new TextDecoder('utf-8', { fatal: false });

/** Build exact GPT-2 byte <-> unicode character bijection tables. */
function buildGpt2ByteTables(): { byteToChar: string[]; charToByte: Map<string, number> } {
  const bs: number[] = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);

  const cs = [...bs];
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }

  const byteToChar = new Array<string>(256);
  const charToByte = new Map<string, number>();
  for (let i = 0; i < bs.length; i++) {
    const ch = String.fromCharCode(cs[i]);
    byteToChar[bs[i]] = ch;
    charToByte.set(ch, bs[i]);
  }
  return { byteToChar, charToByte };
}

const { byteToChar: GPT2_BYTE_TO_CHAR, charToByte: GPT2_CHAR_TO_BYTE } = buildGpt2ByteTables();

// Standard Llama-3 / Qwen2 / GPT-4 style pre-tokenization pattern
const GPT2_PRETOKENIZE_RE =
  /(?:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;

export type TokenizerMode = 'gpt2' | 'spm';

export class GGUFTokenizer {
  public readonly mode: TokenizerMode;
  public readonly vocab: string[];
  public readonly bosId: number;
  public readonly eosId: number;
  public readonly addBos: boolean;
  public readonly specialTokens = new Map<string, number>();
  public readonly stopTokenIds = new Set<number>();

  private readonly tokenToId = new Map<string, number>();
  private readonly mergeRanks = new Map<string, number>();
  private readonly scores: Float32Array | null;
  private readonly specialTokenRegex: RegExp | null;
  private readonly byteFallbackIds = new Int32Array(256).fill(-1);

  constructor(metadata: Record<string, unknown>) {
    const rawTokens = metadata['tokenizer.ggml.tokens'];
    if (!Array.isArray(rawTokens) || rawTokens.length === 0) {
      throw new Error('GGUF metadata missing tokenizer.ggml.tokens');
    }
    this.vocab = rawTokens as string[];

    const modelType = String(metadata['tokenizer.ggml.model'] ?? 'gpt2').toLowerCase();
    const rawMerges = metadata['tokenizer.ggml.merges'];
    this.mode = modelType === 'llama' && !Array.isArray(rawMerges) ? 'spm' : 'gpt2';

    this.bosId =
      typeof metadata['tokenizer.ggml.bos_token_id'] === 'number'
        ? (metadata['tokenizer.ggml.bos_token_id'] as number)
        : 1;
    this.eosId =
      typeof metadata['tokenizer.ggml.eos_token_id'] === 'number'
        ? (metadata['tokenizer.ggml.eos_token_id'] as number)
        : 2;
    this.addBos =
      typeof metadata['tokenizer.ggml.add_bos_token'] === 'boolean'
        ? (metadata['tokenizer.ggml.add_bos_token'] as boolean)
        : this.mode === 'spm';

    this.stopTokenIds.add(this.eosId);
    if (typeof metadata['tokenizer.ggml.eot_token_id'] === 'number') {
      this.stopTokenIds.add(metadata['tokenizer.ggml.eot_token_id'] as number);
    }

    const tokenTypes = metadata['tokenizer.ggml.token_type'] as Int32Array | number[] | undefined;
    const rawScores = metadata['tokenizer.ggml.scores'];
    this.scores =
      rawScores instanceof Float32Array
        ? rawScores
        : Array.isArray(rawScores)
          ? Float32Array.from(rawScores as number[])
          : null;

    const specialPieces: string[] = [];

    for (let id = 0; id < this.vocab.length; id++) {
      const piece = this.vocab[id];
      this.tokenToId.set(piece, id);

      // Register SentencePiece `<0xXX>` byte fallback tokens
      if (piece.length === 6 && piece.startsWith('<0x') && piece.endsWith('>')) {
        const hex = parseInt(piece.slice(3, 5), 16);
        if (!Number.isNaN(hex) && hex >= 0 && hex < 256) {
          this.byteFallbackIds[hex] = id;
        }
      }

      // Token type 3 = CONTROL, 4 = USER_DEFINED
      const ttype = tokenTypes ? tokenTypes[id] : 1;
      const looksSpecial =
        ttype === 3 ||
        ttype === 4 ||
        (piece.startsWith('<|') && piece.endsWith('|>')) ||
        piece === '<s>' ||
        piece === '</s>';

      if (looksSpecial && piece.length >= 3) {
        this.specialTokens.set(piece, id);
        specialPieces.push(piece);
        if (
          piece === '<|im_end|>' ||
          piece === '<|eot_id|>' ||
          piece === '<|endoftext|>' ||
          piece === '<|end|>' ||
          piece === '</s>'
        ) {
          this.stopTokenIds.add(id);
        }
      }
    }

    if (Array.isArray(rawMerges)) {
      for (let rank = 0; rank < rawMerges.length; rank++) {
        this.mergeRanks.set(rawMerges[rank] as string, rank);
      }
    }

    if (specialPieces.length > 0) {
      // Longest-first regex so `<|im_start|>` matches before shorter substrings
      specialPieces.sort((a, b) => b.length - a.length);
      const escaped = specialPieces.map((s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
      this.specialTokenRegex = new RegExp(`(${escaped.join('|')})`, 'g');
    } else {
      this.specialTokenRegex = null;
    }
  }

  public get vocabSize(): number {
    return this.vocab.length;
  }

  public tokenId(piece: string): number | undefined {
    return this.tokenToId.get(piece);
  }

  /** Encode text into GGUF token IDs. */
  public encode(text: string, options?: { addBos?: boolean }): number[] {
    const ids: number[] = [];
    const shouldAddBos = options?.addBos ?? this.addBos;
    if (shouldAddBos && this.bosId >= 0 && this.bosId < this.vocab.length) {
      ids.push(this.bosId);
    }
    if (!text) return ids;

    // Split around special tokens so chat templates stay intact
    const segments = this.specialTokenRegex ? text.split(this.specialTokenRegex) : [text];
    let isFirstText = true;

    for (const seg of segments) {
      if (!seg) continue;
      const specialId = this.specialTokens.get(seg);
      if (specialId !== undefined) {
        ids.push(specialId);
        continue;
      }

      if (this.mode === 'gpt2') {
        this.encodeGpt2Segment(seg, ids);
      } else {
        this.encodeSpmSegment(seg, isFirstText, ids);
      }
      isFirstText = false;
    }

    return ids;
  }

  private encodeGpt2Segment(text: string, out: number[]): void {
    const chunks = text.match(GPT2_PRETOKENIZE_RE) ?? [text];
    for (const chunk of chunks) {
      const bytes = utf8Encoder.encode(chunk);
      let word: string[] = new Array(bytes.length);
      for (let i = 0; i < bytes.length; i++) {
        word[i] = GPT2_BYTE_TO_CHAR[bytes[i]];
      }

      // Fast path: entire chunk is directly in vocab (very common!)
      const joined = word.join('');
      const direct = this.tokenToId.get(joined);
      if (direct !== undefined) {
        out.push(direct);
        continue;
      }

      // Standard BPE merge loop using merge ranks
      if (this.mergeRanks.size > 0) {
        while (word.length > 1) {
          let bestRank = Infinity;
          let bestIdx = -1;
          for (let i = 0; i < word.length - 1; i++) {
            const rank = this.mergeRanks.get(`${word[i]} ${word[i + 1]}`);
            if (rank !== undefined && rank < bestRank) {
              bestRank = rank;
              bestIdx = i;
            }
          }
          if (bestIdx === -1) break;
          const merged = word[bestIdx] + word[bestIdx + 1];
          word.splice(bestIdx, 2, merged);
        }
      }

      for (const piece of word) {
        const id = this.tokenToId.get(piece);
        if (id !== undefined) {
          out.push(id);
        }
      }
    }
  }

  private encodeSpmSegment(text: string, prependSpace: boolean, out: number[]): void {
    const normalized = (prependSpace ? '\u2581' : '') + text.replace(/ /g, '\u2581');
    const symbols = Array.from(normalized);

    // Greedy highest-score adjacent pair merging (matches llama.cpp SPM BPE)
    while (symbols.length > 1) {
      let bestScore = -Infinity;
      let bestIdx = -1;
      for (let i = 0; i < symbols.length - 1; i++) {
        const merged = symbols[i] + symbols[i + 1];
        const id = this.tokenToId.get(merged);
        if (id !== undefined) {
          const score = this.scores ? this.scores[id] : -id;
          if (score > bestScore) {
            bestScore = score;
            bestIdx = i;
          }
        }
      }
      if (bestIdx === -1) break;
      symbols.splice(bestIdx, 2, symbols[bestIdx] + symbols[bestIdx + 1]);
    }

    for (const sym of symbols) {
      const id = this.tokenToId.get(sym);
      if (id !== undefined) {
        out.push(id);
      } else {
        // UTF-8 byte fallback `<0xXX>`
        const bytes = utf8Encoder.encode(sym);
        for (const b of bytes) {
          const fb = this.byteFallbackIds[b];
          if (fb >= 0) out.push(fb);
        }
      }
    }
  }

  /** Convert token IDs back into raw UTF-8 bytes. */
  public decodeToBytes(ids: number[], skipSpecial = true): Uint8Array {
    const byteChunks: number[] = [];

    for (const id of ids) {
      if (id < 0 || id >= this.vocab.length) continue;
      const piece = this.vocab[id];
      if (skipSpecial && this.specialTokens.has(piece)) continue;

      if (this.mode === 'gpt2') {
        for (let i = 0; i < piece.length; i++) {
          const b = GPT2_CHAR_TO_BYTE.get(piece[i]);
          if (b !== undefined) {
            byteChunks.push(b);
          } else {
            const enc = utf8Encoder.encode(piece[i]);
            for (const eb of enc) byteChunks.push(eb);
          }
        }
      } else {
        // SentencePiece `<0xXX>` byte token
        if (piece.length === 6 && piece.startsWith('<0x') && piece.endsWith('>')) {
          const hex = parseInt(piece.slice(3, 5), 16);
          if (!Number.isNaN(hex)) {
            byteChunks.push(hex);
            continue;
          }
        }
        const replaced = piece.replace(/\u2581/g, ' ');
        const enc = utf8Encoder.encode(replaced);
        for (const eb of enc) byteChunks.push(eb);
      }
    }

    return Uint8Array.from(byteChunks);
  }

  public decode(ids: number[], skipSpecial = true): string {
    return utf8Decoder.decode(this.decodeToBytes(ids, skipSpecial));
  }

  /**
   * Stateful streaming decoder so multi-byte UTF-8 characters (like emojis)
   * split across consecutive tokens never produce replacement chars (``).
   */
  public createStreamDecoder(skipSpecial = true): {
    push(tokenId: number): string;
    flush(): string;
  } {
    const decoder = new TextDecoder('utf-8', { fatal: false });
    let isFirst = true;
    return {
      push: (tokenId: number): string => {
        const bytes = this.decodeToBytes([tokenId], skipSpecial);
        if (bytes.length === 0) return '';
        let text = decoder.decode(bytes, { stream: true });
        if (isFirst && this.mode === 'spm' && text.startsWith(' ')) {
          text = text.slice(1);
        }
        isFirst = false;
        return text;
      },
      flush: (): string => decoder.decode(),
    };
  }
}
