import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';

/**
 * Encrypts a JSON payload file into an opaque AES-256-GCM + PBKDF2-SHA256 vault envelope.
 * Usage:
 *   node scripts/encrypt-vault.mjs --in <payload.json> --out <vault/archive-01.enc.json> [--pass <passphrase>]
 * Passphrase can also be supplied via VAULT_PASSPHRASE environment variable.
 * If neither is supplied, a strong random passphrase is generated and printed once to stdout.
 */
function parseArgs(argv) {
  const args = {};
  for (let i = 2; i < argv.length; i++) {
    const k = argv[i];
    if (k.startsWith('--') && i + 1 < argv.length) {
      args[k.slice(2)] = argv[++i];
    }
  }
  return args;
}

function generatePassphrase() {
  const alphabet = 'ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz23456789';
  const bytes = crypto.randomBytes(20);
  let chars = '';
  for (let i = 0; i < 20; i++) {
    chars += alphabet[bytes[i] % alphabet.length];
  }
  return `LM-${chars.slice(0, 5)}-${chars.slice(5, 10)}-${chars.slice(10, 15)}-${chars.slice(15, 20)}`;
}

export function encryptBuffer(plainBuf, passphrase, iterations = 600000) {
  const salt = crypto.randomBytes(16);
  const iv = crypto.randomBytes(12);
  const key = crypto.pbkdf2Sync(passphrase, salt, iterations, 32, 'sha256');
  const cipher = crypto.createCipheriv('aes-256-gcm', key, iv);
  const encrypted = Buffer.concat([cipher.update(plainBuf), cipher.final()]);
  const tag = cipher.getAuthTag();
  // Web Crypto AES-GCM expects ciphertext || 16-byte authTag concatenated.
  const combined = Buffer.concat([encrypted, tag]);
  return {
    v: 1,
    alg: 'AES-256-GCM',
    kdf: 'PBKDF2-SHA256',
    iter: iterations,
    salt: salt.toString('base64'),
    iv: iv.toString('base64'),
    ct: combined.toString('base64')
  };
}

export function decryptEnvelope(envelope, passphrase) {
  if (!envelope || envelope.v !== 1 || envelope.alg !== 'AES-256-GCM' || envelope.kdf !== 'PBKDF2-SHA256') {
    throw new Error('Unsupported vault envelope format');
  }
  const salt = Buffer.from(envelope.salt, 'base64');
  const iv = Buffer.from(envelope.iv, 'base64');
  const combined = Buffer.from(envelope.ct, 'base64');
  const ciphertext = combined.subarray(0, combined.length - 16);
  const tag = combined.subarray(combined.length - 16);
  const key = crypto.pbkdf2Sync(passphrase, salt, envelope.iter, 32, 'sha256');
  const decipher = crypto.createDecipheriv('aes-256-gcm', key, iv);
  decipher.setAuthTag(tag);
  return Buffer.concat([decipher.update(ciphertext), decipher.final()]);
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === path.resolve(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'));

if (isMain) {
  const args = parseArgs(process.argv);
  if (!args.in || !args.out) {
    console.error('Usage: node scripts/encrypt-vault.mjs --in <payload.json> --out <vault/archive-01.enc.json> [--pass <passphrase>]');
    process.exit(1);
  }
  const generated = !args.pass && !process.env.VAULT_PASSPHRASE;
  const passphrase = args.pass || process.env.VAULT_PASSPHRASE || generatePassphrase();
  const plainBuf = fs.readFileSync(args.in);
  const envelope = encryptBuffer(plainBuf, passphrase);
  fs.mkdirSync(path.dirname(path.resolve(args.out)), { recursive: true });
  fs.writeFileSync(args.out, JSON.stringify(envelope) + '\n', 'utf8');

  // Immediate round-trip sanity check
  const checkBuf = decryptEnvelope(envelope, passphrase);
  if (!checkBuf.equals(plainBuf)) {
    throw new Error('Round-trip decryption verification failed');
  }
  console.log(`Encrypted ${plainBuf.length} bytes -> ${args.out} (${fs.statSync(args.out).size} bytes)`);
  if (generated) {
    console.log(`GENERATED_PASSPHRASE=${passphrase}`);
  }
}
