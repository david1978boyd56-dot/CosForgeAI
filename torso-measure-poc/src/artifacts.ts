/** Read/write the per-stage JSON artifacts under out/<subject>/. */

import fs from 'node:fs';
import path from 'node:path';
import { PATHS } from './config.ts';
import type { ArtifactHeader, Flag } from './types.ts';

export function outDir(subject: string): string {
  const d = path.join(PATHS.out, subject);
  fs.mkdirSync(d, { recursive: true });
  return d;
}

export function artifactPath(subject: string, name: string): string {
  return path.join(outDir(subject), name);
}

/** Returns null when the artifact is missing, unparseable, or was written with ok:false. */
export function readArtifact<T extends ArtifactHeader>(subject: string, name: string): T | null {
  const p = artifactPath(subject, name);
  if (!fs.existsSync(p)) return null;
  try {
    const parsed = JSON.parse(fs.readFileSync(p, 'utf8')) as T;
    return parsed.ok ? parsed : null;
  } catch {
    return null;
  }
}

export function writeArtifact(subject: string, name: string, data: unknown): string {
  const p = artifactPath(subject, name);
  fs.writeFileSync(p, JSON.stringify(data, null, 2) + '\n', 'utf8');
  return p;
}

/** True when a good artifact already exists and --force was not passed. */
export function shouldSkip(subject: string, name: string, force: boolean): boolean {
  if (force) return false;
  return readArtifact(subject, name) !== null;
}

export function stamp(schema: string, stage: string, ok: boolean, error?: string): ArtifactHeader {
  return { schema, stage, created_at: new Date().toISOString(), ok, error: error ?? null };
}

export function flag(code: string, severity: Flag['severity'], message: string): Flag {
  return { code, severity, message };
}

/**
 * Throws on any fatal flag. Fatal failure modes must halt rather than emit a plausible-looking
 * number — a silently wrong measurement is the worst outcome for this prototype.
 */
export function assertNoFatal(flags: Flag[]): void {
  const fatal = flags.filter((f) => f.severity === 'fatal');
  if (fatal.length > 0) {
    throw new Error(`FATAL failure mode(s):\n${fatal.map((f) => `  [${f.code}] ${f.message}`).join('\n')}`);
  }
}

export async function download(url: string, dest: string): Promise<void> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`download failed ${res.status} ${res.statusText}: ${url}`);
  const buf = Buffer.from(await res.arrayBuffer());
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  fs.writeFileSync(dest, buf);
}
