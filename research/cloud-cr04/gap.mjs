/** Execute existing native comparators and Stage 18 AMR on the same blind gap. */
import assert from 'node:assert/strict'
import {readFile, writeFile} from 'node:fs/promises'
import {join, resolve} from 'node:path'
import {gzipSync} from 'node:zlib'
import {deliver, distinct, lines, read, setup, sha} from './navigation.mjs'

const [scratch, split, pythonArg, only] = process.argv.slice(2)
const root = resolve(scratch)
const python = resolve(pythonArg)
for (const task of await read(join(root, split + '-tasks.json'))) {
  if (only && task.case !== only) continue
  const directory = join(root, 'bundle', task.case)
  const output = join(root, 'gap', task.case)
  const planPath = join(output, 'plan.json')
  const plan = await read(planPath).catch(error => {
    if (error.code === 'ENOENT') return null
    throw error
  })
  if (!plan) continue
  const dacf = await read(join(output, 'dacf.json'))
  const config = {root, directory, python, video: task.source, output,
    bindingSha: sha(await readFile(join(directory, 'binding.json'))), mode: 'D'}
  assert.equal(plan.sha256, task.source_sha256)
  const base = await setup({...config, agentSuffix: '-gap'})
  const study = await setup({...config, planPath, agentSuffix: '-amr'})
  for (const tool of [base, study]) {
    assert.equal((await tool.call('video_open', {path: task.source})).video_sha256, task.source_sha256)
    await tool.call('observation_goal', {goal: task.question})
  }
  assert.equal(base.available('amr_refine'), false)
  const [lo, hi] = dacf.scope
  const times = new Map(plan.clock.map(row => [row.pts, row.seconds]))
  const {call} = study
  const direct = await deliver(base.call, [lo, hi])
  const dense = await base.call('source_resample', {start: times.get(lo), end: times.get(hi),
    count: 7, reason: 'Check the same unresolved interval with fixed equally spaced native reads.'})
  const densePts = distinct(lines(dense.envelope))
  // Fixed-span comparison starts at the same real endpoint and uses the nearest native PTS to +0.4s.
  const inner = plan.clock.filter(r => lo < r.pts && r.pts <= hi)
  const fixedB = inner.reduce((best, row) => Math.abs(row.seconds - times.get(lo) - .4) <
    Math.abs(best.seconds - times.get(lo) - .4) ? row : best).pts
  const fixed = await base.call('visual_compare', {pts_a: lo, pts_b: fixedB})
  const catalogue = await base.call('catalog_search', {start: times.get(lo), end: times.get(hi), page_size: 12})
  await base.call('change_search', {start: times.get(lo), end: times.get(hi), page_size: 6})
  const triggers = await base.call('change_triggers', {start: times.get(lo), end: times.get(hi), page_size: 6})
  const dacfPts = distinct([lo, dacf.selected?.pts, hi].filter(Number.isSafeInteger))
  const dacfImages = await deliver(base.call, dacfPts)
  const inspected = await call('amr_query', {node_id: 'investigation', detail: 'proof'})
  assert.deepEqual(inspected.bounds_pts, [lo, hi])
  const refine = {node_id: 'investigation', mode: 'time', reason: 'Test an interior native sample within a computed gap.'}
  const time = await call('amr_refine', refine)
  const repeatTime = await call('amr_refine', refine)
  const spaceArgs = {node_id: 'investigation', mode: 'space', native_xywh: dacf.native_roi,
    pts: [lo, hi], reason: 'Test measured geometry at the responding local spatial scope.'}
  const space = await call('amr_refine', spaceArgs)
  const repeatSpace = await call('amr_refine', spaceArgs)
  const child = await call('amr_query', {node_id: space.summary.children[0].id, detail: 'proof'})
  assert.equal(study.attachments(), 0)
  assert.equal(time.images.length + space.images.length + repeatTime.images.length + repeatSpace.images.length, 0)
  assert.deepEqual(time.summary.pts, repeatTime.summary.pts)
  assert.deepEqual(space.summary.pts, repeatSpace.summary.pts)
  const timeImages = await deliver(call, time.summary.pts)
  for (const p of [lo, hi]) assert.equal(timeImages[p], direct[p])
  const result = {source_sha256: task.source_sha256, time_base: plan.time_base,
    scope: [lo, hi], range_seconds: [times.get(lo), times.get(hi)], roi: dacf.native_roi,
    direct, densePts, fixedPts: [lo, fixedB], fixed, catalogPts: lines(catalogue.frames),
    triggers: {status: triggers.status, total: triggers.total, ref: triggers.result_ref},
    dacfPts, dacfImages, time: time.summary, repeatTime: repeatTime.summary,
    space: space.summary, repeatSpace: repeatSpace.summary, firstSpaceChild: child, timeImages,
    metadata_attachments: 0, calls: {base: base.calls, amr: study.calls}}
  await writeFile(join(output, 'result.json.gz'), gzipSync(JSON.stringify(result), {level: 9}))
  console.log(task.case, 'AMR', time.summary.host_status, space.summary.host_status,
    time.summary.scoped_calculations.length, space.summary.scoped_calculations.length)
}
