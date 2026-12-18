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

export function detectChatFormat(config: ModelArchConfig, tokenizer: GGUFTokenizer): ChatFormat {
  const tpl = config.chatTemplate ?? '';

  if (
    tpl.includes('<|im_start|>') ||
    tokenizer.tokenId('<|im_start|>') !== undefined ||
    config.architecture === 'qwen2' ||
    config.architecture === 'qwen3'
  ) {
    return 'chatml';
  }
  if (tpl.includes('<|start_header_id|>') || tokenizer.tokenId('<|start_header_id|>') !== undefined) {
    return 'llama3';
  }
  if (tpl.includes('<|user|>') || tokenizer.tokenId('<|user|>') !== undefined) {
    return 'zephyr';
  }
  if (tpl.includes('[INST]')) {
    return 'mistral';
  }
  return 'plain';
}

export function formatChatPrompt(
  messages: ChatMessage[],
  format: ChatFormat,
  addGenerationPrompt = true,
): string {
  switch (format) {
    case 'chatml': {
      let out = '';
      for (const m of messages) {
        out += `<|im_start|>${m.role}\n${m.content}<|im_end|>\n`;
      }
      if (addGenerationPrompt) {
        out += '<|im_start|>assistant\n';
      }
      return out;
    }
    case 'llama3': {
      let out = '';
      for (const m of messages) {
        out += `<|start_header_id|>${m.role}<|end_header_id|>\n\n${m.content}<|eot_id|>`;
      }
      if (addGenerationPrompt) {
        out += '<|start_header_id|>assistant<|end_header_id|>\n\n';
      }
      return out;
    }
    case 'zephyr': {
      let out = '';
      for (const m of messages) {
        out += `<|${m.role}|>\n${m.content}</s>\n`;
      }
      if (addGenerationPrompt) {
        out += '<|assistant|>\n';
      }
      return out;
    }
    case 'mistral': {
      let out = '';
      let systemPrefix = '';
      for (const m of messages) {
        if (m.role === 'system') {
          systemPrefix = `${m.content}\n\n`;
        } else if (m.role === 'user') {
          out += `[INST] ${systemPrefix}${m.content} [/INST]`;
          systemPrefix = '';
        } else {
          out += ` ${m.content}</s>`;
        }
      }
      return out;
    }
    default: {
      let out = '';
      for (const m of messages) {
        out += `${m.role}: ${m.content}\n`;
      }
      if (addGenerationPrompt) {
        out += 'assistant: ';
      }
      return out;
    }
  }
}
