/**
 * Performance & telemetry tracking for WIRP benchmarks and chat UI.
 */

import { BackendKind } from './capabilities';

export interface GenerationStats {
  backend: BackendKind;
  deviceLabel: string;
  promptTokens: number;
  generatedTokens: number;
  prefillMs: number;
  prefillTokPerSec: number;
  ttftMs: number;
  decodeMs: number;
  decodeTokPerSec: number;
  totalMs: number;
}

export interface ModelLoadStats {
  modelName: string;
  architecture: string;
  totalBytes: number;
  tensorCount: number;
  loadMs: number;
  fromCache: boolean;
  backend: BackendKind;
  deviceLabel: string;
}

export function nowMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}
