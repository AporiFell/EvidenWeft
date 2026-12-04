/** Build CR-05 projections and execute the existing read-only VisuReach route tools. */
import assert from 'node:assert/strict'
import {mkdir, readFile, writeFile} from 'node:fs/promises'
import {join, resolve} from 'node:path'
import {gzipSync, gunzipSync} from 'node:zlib'
import {boundConfig} from '../cloud-cr05/runtime.mjs'
import {catalogueViews, ptsFromId, rotate} from '../cloud-cr05/views.mjs'
import {deliver, distinct, points, read, setup} from '../cloud-cr04/navigation.mjs'

const [workArg, pythonArg, command = 'query'] = process.argv.slice(2)
const work = resolve(workArg), python = resolve(pythonArg)
const study = await read(new URL('./study.json', import.meta.url))
const here = join(work, 'host')
const tasks = await read(join(work, 'input.json'))
const gzipRead = async path => JSON.parse(gunzipSync(await readFile(path)))
const write = async (file, value) => writeFile(file, gzipSync(JSON.stringify(value), {level: 6}))

function projection(doc) {
  const nominations = new Map()
  for (const rows of Object.values(doc.nominations)) {
    for (const row of rows) {
      const p = ptsFromId(row.frame_id)
      if (!nominations.has(p)) nominations.set(p, [])
      nominations.get(p).push(row)
    }
  }
  const frames = doc.clock.filter(p => nominations.has(p)).map(pts => ({
    pts, t: doc.native[pts].clock[1], nominations: nominations.get(pts)}))
  const catalogue = {frames, coordinate_contract: {analysis_size: doc.shape}}
  const manifest = {start: doc.native[doc.clock[0]].clock[1], end: doc.native[doc.clock.at(-1)].clock[1]}
  return catalogueViews(catalogue, manifest)
}

async function opened(task, suffix) {
  const config = await boundConfig(task.root, here, task, python)
  const tool = await setup({...config, mode: 'D', agentSuffix: suffix})
  const value = await tool.call('video_open', {path: task.source})
  assert.equal(value.video_sha256, task.source_sha256)
  await tool.call('observation_goal', {goal: study.query})
  return {tool, config}
}

function compactLinks(response) {
  return (response.items ?? []).map(item => ({
    pts: item.pts ?? [],
    id: item.id ?? item.route_id ?? item.sequence_id ?? null,
    root: item.root ?? null,
    roots: item.roots ?? item.root_ids ?? item.evidence_root_ids ?? [],
    validation: item.validation_status ?? item.verification ?? item.status ?? null,
    channel: item.channel ?? item.arm ?? null,
    scope: item.scope ?? item.applicable_region ?? null,
  }))
}

async function query(task) {
  const packed = await gzipRead(task.measurement)
  const doc = packed.origins ?? packed
  const projected = projection(doc)
  const result = {source_sha256: doc.sha256, time_base: doc.time_base, anchor_pts: task.anchor_pts,
    views: projected.raw, view_stats: {
      root_groups: projected.multi_address_root_count, endpoint_groups: projected.endpoint_groups},
    linked_pts: [], routes: {}, host_tested: false, amr: null}
  if (study.host.includes(task.case)) {
    const {tool, config} = await opened(task, '-cr07')
    const [catalog, manifest] = await Promise.all([read(join(config.directory, 'catalog.json')),
                                                  read(join(config.directory, 'manifest.json'))])
    const original = catalogueViews(catalog, manifest)
    assert.deepEqual(original.candidateInventory, projected.candidateInventory)
    result.views = original.raw
    result.view_stats.root_groups = original.multi_address_root_count
    result.view_stats.endpoint_groups = original.endpoint_groups
    const anchor = task.anchor_pts
    const fig2 = await tool.call('relation_figure2', {pts: anchor})
    const why = await tool.call('evidence_search', {nomination_pts: anchor, page_size: 5})
    for (const channel of ['graph', 'local_relation', 'relation_evolution']) {
      const args = {channel, anchor_pts: anchor, page_size: 16, ...(channel === 'graph' ? {hops: 1} : {})}
      const value = await tool.call('evidence_routes', args)
      result.routes[channel] = {total: value.total, rows: compactLinks(value)}
    }
    const root = why.page_distinct_root_ids?.[0]
    if (root) {
      const value = await tool.call('evidence_routes', {root, page_size: 16})
      result.routes.root = {root, total: value.total, rows: compactLinks(value)}
    }
    result.linked_pts = rotate(Object.values(result.routes).map(o => points({items: o.rows}))).filter(p => p !== anchor)
    assert.ok(result.linked_pts.every(p => doc.clock.includes(p)))
    result.figure = {status: fig2.status, result_ref: fig2.result_ref ?? null}
    assert.equal(tool.attachments(), 0)
    result.host_tested = true
    result.binding_sha256 = config.bindingSha
    result.calls = tool.calls
  }
  if (study.dacf_amr.includes(task.case)) {
    const base = join(task.root, 'gap', task.case)
    const [bound, receipt] = await Promise.all([read(join(base, 'dacf.json')),
                                               gzipRead(join(base, 'result.json.gz'))])
    assert.equal(bound.source_sha256, doc.sha256)
    assert.equal(receipt.source_sha256, doc.sha256)
    assert.equal(receipt.metadata_attachments, 0)
    const legal = new Set(doc.clock)
    const candidates = distinct([...(receipt.time.pts ?? []).filter(p => !bound.scope.includes(p)),
      bound.selected?.pts, ...bound.scope].filter(p => legal.has(p)))
    result.amr = {candidate_pts: candidates, source_scan_sha256: bound.scan_sha256,
      dacf: {scope: bound.scope, native_roi: bound.native_roi, measured_gap: bound.selected,
        cumulative_raw_mad: bound.total_cumulative_raw_mad, fallback_to_time: bound.fallback_to_time},
      time: receipt.time, space: receipt.space, metadata_attachments: 0,
      calls: receipt.calls.amr.filter(c => c.tool.startsWith('amr_')),
      source_png_sha256: receipt.timeImages}
  }
  assert.ok(!result.calls?.some(c => c.attachments))
  await write(join(here, task.case + '.json.gz'), result)
}

async function confirm(task) {
  const {tool, config} = await opened(task, '-cr07-delivery')
  const planned = await gzipRead(join(work, 'plans', task.case + '.json.gz'))
  assert.equal(planned.source_sha256, task.source_sha256)
  const result = await gzipRead(join(here, task.case + '.json.gz'))
  const manifest = await read(join(config.directory, 'manifest.json'))
  const offCatalogue = manifest.pool.find(row => !row.in_catalog)?.pts ?? null
  const pts = distinct([...planned.plan.known,
    ...Object.values(planned.plan.arms).flatMap(a => a.requested), ...(offCatalogue === null ? [] : [offCatalogue])])
  const metadata = tool.calls.reduce((n, call) => n + call.attachments, 0)
  assert.equal(metadata, 0)
  const images = await deliver(tool.call, pts)
  assert.equal(Object.keys(images).length, pts.length)
  await write(join(here, task.case + '-delivery.json.gz'),
    {source_sha256: task.source_sha256, time_base: manifest.time_base, pts, images,
      off_catalogue: offCatalogue, metadata_attachments: 0,
      requested_per_arm: Object.fromEntries(Object.entries(planned.plan.arms).map(([k,v]) => [k,v.requested])),
      calls: tool.calls})
}

await mkdir(here, {recursive: true})
if (command === 'query') {
  for (const task of tasks) await query(task)
} else if (command === 'delivery') {
  for (const task of tasks.filter(t => study.host.includes(t.case))) await confirm(task)
} else throw new Error('Expected query or delivery')
