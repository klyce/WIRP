/**
 * Pure-TypeScript GGUF Tokenizer supporting:
 * 1. GPT-2 Byte-Level BPE (Qwen2 / Qwen2.5 / Qwen3 / SmolLM2 / Llama-3)
 * 2. SentencePiece / Llama BPE-Score (Llama-1/2 / TinyLlama / Mistral)
 *
 * Driven 100% by GGUF `tokenizer.ggml.*` metadata — zero external tokenizer files needed!
 */
export type TokenizerMode = 'gpt2' | 'spm';
export declare class GGUFTokenizer {
    readonly mode: TokenizerMode;
    readonly vocab: string[];
    readonly bosId: number;
    readonly eosId: number;
    readonly addBos: boolean;
    readonly specialTokens: Map<string, number>;
    readonly stopTokenIds: Set<number>;
    private readonly tokenToId;
    private readonly mergeRanks;
    private readonly scores;
    private readonly specialTokenRegex;
    private readonly byteFallbackIds;
    constructor(metadata: Record<string, unknown>);
    get vocabSize(): number;
    tokenId(piece: string): number | undefined;
    /** Encode text into GGUF token IDs. */
    encode(text: string, options?: {
        addBos?: boolean;
    }): number[];
    private encodeGpt2Segment;
    private encodeSpmSegment;
    /** Convert token IDs back into raw UTF-8 bytes. */
    decodeToBytes(ids: number[], skipSpecial?: boolean): Uint8Array;
    decode(ids: number[], skipSpecial?: boolean): string;
    /**
     * Stateful streaming decoder so multi-byte UTF-8 characters (like emojis)
     * split across consecutive tokens never produce replacement chars (``).
     */
    createStreamDecoder(skipSpecial?: boolean): {
        push(tokenId: number): string;
        flush(): string;
    };
}
