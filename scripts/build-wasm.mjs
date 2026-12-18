import { execFileSync } from 'node:child_process';
import { copyFileSync, mkdirSync, statSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const root = resolve(__dirname, '..');
const crateDir = resolve(root, 'crates/wirp-wasm');
const outDirs = [
  resolve(root, 'public/wasm'),
  resolve(root, 'dist/wasm'),
];

for (const dir of outDirs) {
  mkdirSync(dir, { recursive: true });
}

function buildVariant(name, rustflags, targetSubdir) {
  console.log(`\n[WIRP] Building ${name} (${rustflags || 'scalar'})...`);
  const env = {
    ...process.env,
    RUSTFLAGS: rustflags,
    CARGO_TARGET_DIR: resolve(crateDir, 'target', targetSubdir),
  };

  execFileSync(
    'cargo',
    ['build', '--release', '--target', 'wasm32-unknown-unknown'],
    {
      cwd: crateDir,
      env,
      stdio: 'inherit',
    },
  );

  const built = resolve(
    crateDir,
    'target',
    targetSubdir,
    'wasm32-unknown-unknown/release/wirp_wasm.wasm',
  );
  const sizeKb = (statSync(built).size / 1024).toFixed(1);

  for (const dir of outDirs) {
    copyFileSync(built, resolve(dir, `${name}.wasm`));
  }
  console.log(`[WIRP] Built ${name}.wasm (${sizeKb} KB)`);
}

// 1. High-performance WASM SIMD128 + relaxed/bulk-memory build
buildVariant(
  'wirp_simd',
  '-C target-feature=+simd128,+bulk-memory,+nontrapping-fptoint',
  'wasm-simd',
);

// 2. Maximum-compatibility scalar WASM build for 8-year-old mobile browsers without SIMD
buildVariant(
  'wirp_scalar',
  '-C target-feature=+bulk-memory',
  'wasm-scalar',
);

console.log('\n[WIRP] All WASM builds ready!');
