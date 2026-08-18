/**
 * Stage 2 - SAM 3D Body mesh reconstruction via fal.ai.
 *
 * Endpoint: fal-ai/sam-3/3d-body   (NOT "fal-ai/sam-3d-body", which does not exist - fal's
 * OpenAPI service returns literal null for that ID). ~$0.02 per call.
 *
 * The model is MHR-based (Meta's Momentum Human Rig), NOT SMPL/SMPL-X: there are no betas /
 * body_pose / global_orient / transl fields anywhere in the response, and no raw vertex arrays -
 * you get file URLs and must parse the GLB yourself.
 */

import fs from 'node:fs';
import path from 'node:path';
import { fal } from '@fal-ai/client';
import { ARTIFACT, FAL_ENDPOINT, parseCli, PATHS } from './config.ts';
import { artifactPath, download, flag, outDir, readArtifact, shouldSkip, stamp, writeArtifact } from './artifacts.ts';
import type { Flag, LandmarksArtifact, Sam3dArtifact, Sam3dBodyInputWide, Sam3dOutputWide } from './types.ts';

export async function runSam3d(opts: {
  photoPath: string;
  subject: string;
  force?: boolean;
}): Promise<Sam3dArtifact> {
  const { photoPath, subject, force = false } = opts;

  if (shouldSkip(subject, ARTIFACT.sam3d, force)) {
    const existing = readArtifact<Sam3dArtifact>(subject, ARTIFACT.sam3d)!;
    console.log(`[stage2] skip (exists): ${artifactPath(subject, ARTIFACT.sam3d)}  — use --force to redo`);
    return existing;
  }

  if (!process.env.FAL_KEY) {
    throw new Error(
      'FAL_KEY is not set. Copy .env.example to .env and add your key from https://fal.ai/dashboard/keys\n' +
        '(scripts are launched with `node --env-file-if-exists=.env`, so .env is picked up automatically)',
    );
  }
  if (!fs.existsSync(photoPath)) throw new Error(`photo not found: ${photoPath}`);

  const flags: Flag[] = [];
  const dir = outDir(subject);

  const input: Sam3dBodyInputWide = {
    // The client's transformInput auto-uploads a Blob, so we never hand-roll the HTTP request -
    // which also sidesteps the one auth detail that stayed unverified (the literal Authorization
    // header prefix). FAL_KEY is read from the environment by the library itself.
    image_url: await fs.openAsBlob(photoPath),
    export_meshes: true,
    // MUST be false (FM-14). It defaults to TRUE upstream, and when true SAM 3D Body injects
    // keypoint marker spheres into the GLB. Those spheres get cut by every cross-section plane
    // and silently inflate the convex hull perimeter.
    include_3d_keypoints: false,
    include_mhr_params: true,
  };

  console.log(`[stage2] POST ${FAL_ENDPOINT}  (~$0.02)`);
  const started = Date.now();

  // The shipped TS types for this endpoint are stale (they omit include_mhr_params and ~10
  // metadata fields), so the input is cast and the output is re-typed through our wide interfaces.
  const result = await fal.subscribe(FAL_ENDPOINT, {
    input: input as never,
    logs: true,
    onQueueUpdate: (update) => {
      if (update.status === 'IN_PROGRESS') {
        for (const log of update.logs ?? []) console.log(`  [fal] ${log.message}`);
      } else {
        console.log(`  [fal] ${update.status}`);
      }
    },
  });

  const elapsed = Date.now() - started;
  const data = result.data as unknown as Sam3dOutputWide;
  const meta = data.metadata;

  // FM-12: more than one person means we could silently measure a reflection or a bystander.
  if (!meta || typeof meta.num_people !== 'number') {
    flags.push(flag('FM-02', 'fatal', 'response had no usable metadata block'));
  } else if (meta.num_people !== 1) {
    flags.push(flag('FM-12', 'fatal', `SAM 3D Body found ${meta.num_people} people; expected exactly 1`));
  }

  const glbLocal = path.join(dir, ARTIFACT.mesh);
  await download(data.model_glb.url, glbLocal);
  console.log(`[stage2] mesh -> ${glbLocal} (${fs.statSync(glbLocal).size} bytes)`);

  let vizLocal: string | null = null;
  if (data.visualization?.url) {
    vizLocal = path.join(dir, ARTIFACT.viz);
    try {
      await download(data.visualization.url, vizLocal);
    } catch {
      vizLocal = null;
    }
  }

  const meshes: Array<{ url: string; local: string }> = [];
  for (const [i, f] of (data.meshes ?? []).entries()) {
    const local = path.join(dir, `02_person_${i}.ply`);
    try {
      await download(f.url, local);
      meshes.push({ url: f.url, local: path.relative(PATHS.root, local) });
    } catch {
      /* per-person PLYs are a bonus; the combined GLB is what we measure */
    }
  }

  const p0 = meta?.people?.[0] ?? null;

  const artifact: Sam3dArtifact = {
    ...stamp('sam3d/v1', '02-sam3d', !flags.some((f) => f.severity === 'fatal')),
    request: {
      endpoint: FAL_ENDPOINT,
      request_id: result.requestId ?? null,
      elapsed_ms: elapsed,
      input: {
        image_url: `<Blob auto-uploaded: ${path.basename(photoPath)}>`,
        export_meshes: input.export_meshes,
        include_3d_keypoints: input.include_3d_keypoints,
        include_mhr_params: input.include_mhr_params,
      },
    },
    files: {
      model_glb_url: data.model_glb.url,
      model_glb_local: path.relative(PATHS.root, glbLocal),
      visualization_url: data.visualization?.url ?? null,
      visualization_local: vizLocal ? path.relative(PATHS.root, vizLocal) : null,
      meshes,
    },
    // Stored verbatim and complete. This dump is what resolves the open schema questions
    // (keypoint frame, focal_length units) from real data rather than assumption.
    metadata_raw: meta,
    person0_summary: p0
      ? {
          person_id: p0.person_id,
          bbox: p0.bbox,
          focal_length: p0.focal_length,
          focal_length_units: 'UNVERIFIED: pixels or NDC - upstream code is ambiguous',
          pred_cam_t: p0.pred_cam_t,
        }
      : null,
    flags,
  };

  writeArtifact(subject, ARTIFACT.sam3d, artifact);
  console.log(`[stage2] ${elapsed} ms, request ${result.requestId ?? 'n/a'}`);
  console.log(`[stage2] people: ${meta?.num_people ?? '?'}, keypoint_names: ${meta?.keypoint_names?.length ?? 0}`);
  for (const f of flags) console.log(`  [${f.code}] ${f.severity.toUpperCase()}: ${f.message}`);
  console.log(`[stage2] wrote ${artifactPath(subject, ARTIFACT.sam3d)}`);
  return artifact;
}

if (import.meta.filename === process.argv[1]) {
  const args = parseCli();
  const lm = readArtifact<LandmarksArtifact>(args.subject, ARTIFACT.landmarks);
  const photo = args.photo
    ? path.resolve(PATHS.root, args.photo)
    : lm
      ? path.resolve(PATHS.root, lm.image.path)
      : null;
  if (!photo) {
    console.error('need --photo <path> (or run stage 1 first)');
    process.exit(1);
  }
  try {
    await runSam3d({ photoPath: photo, subject: args.subject, force: args.force });
  } catch (err) {
    // A missing key or a bad photo path is normal operator error, not a crash worth a stack trace.
    console.error(`\n[stage2] ${(err as Error).message}`);
    process.exit(1);
  }
}
