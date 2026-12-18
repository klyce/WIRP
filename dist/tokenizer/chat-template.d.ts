/**
 * Automatic chat prompt formatting from GGUF metadata / special tokens.
 * Supports ChatML (SmolLM2, Qwen2, Qwen2.5, Qwen3), Llama-3, Zephyr/TinyLlama, and Mistral.
 */
import { ModelArchConfig } from '../gguf/types';
import { GGUFTokenizer } from './bpe';
export interface ChatMessage {
    role: 'system' | 'user' | 'assistant';
    content: string;
}
export type ChatFormat = 'chatml' | 'llama3' | 'zephyr' | 'mistral' | 'plain';
export declare function detectChatFormat(config: ModelArchConfig, tokenizer: GGUFTokenizer): ChatFormat;
export declare function formatChatPrompt(messages: ChatMessage[], format: ChatFormat, addGenerationPrompt?: boolean): string;
