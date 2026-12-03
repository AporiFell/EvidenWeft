/** Stage 18 A–D route comparison and orthogonal capability-disclosure check. */
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {mkdir, readFile, writeFile} from 'node:fs/promises'
import {join, resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import {gzipSync} from 'node:zlib'

export const sha = data => createHash('sha256').update(data).digest('hex')
export const read = async path => JSON.parse(await readFile(path, 'utf8'))
export const distinct = rows => [...new Set(rows)]
export const lines = text => [...(text ?? '').matchAll(/\bpts=(-?\d+)\b/g)].map(m => Number(m[1]))
export const points = value => distinct((value.items ?? []).flatMap(row => row.pts ?? []))
const dimensions = ['D1', 'D2', 'D3', 'D4', 'D5', 'D6']
const reason = 'Check exact native source samples independently of catalogue metadata.'

export function quantiles(rows, count) {
  return rows.length <= count ? [...rows] : Array.from({length: count},
    (_, i) => rows[Math.round(i * (rows.length - 1) / Math.max(1, count - 1))])
}

function roundRobin(lists, count = 12) {
  const found = new Set()
  for (let i = 0; i < Math.max(0, ...lists.map(list => list.length)); i++) {
    for (const list of lists) {
      if (i < list.length) found.add(list[i])
      if (found.size >= count) return [...found]
    }
  }
  return [...found]
}

export async function setup({root, python, directory, video, bindingSha, mode, output, disclosure, planPath, agentSuffix = ''}) {
  const toolkit = join(root, 'plugin', 'research')
  const path = disclosure ? 'capability_directory/index.mjs' : 'stage18/index.mjs'
  const {apply} = await import(pathToFileURL(join(toolkit, path)))
  const tools = new Map()
  const scoped = new Map()
  const calls = []
  let attachments = 0
  const services = {
    llm: {resolveModelInfo: async () => ({inputModalities: ['image']})},
    attachments: {saveImage: async ({data, mediaType}) => {
      attachments++
      return {attachmentId: 'sha256:' + sha(data), mediaType, bytes: data.length,
              width: data.readUInt32BE(16), height: data.readUInt32BE(20)}
    }},
  }
  const session = {requestHeader: () => ({config: {provider: 'engineering', model: 'engineering'}})}
  const id = mode + '-' + (disclosure ?? 'stage18') + agentSuffix
  const exec = {agent: {id, session, ctx: {tools: {register: t => scoped.set(t.name, t)}}}}
  apply({effect: f => f(), tools: {register: t => tools.set(t.name, t)}, get: key => services[key]}, {
    navigationMode: mode, authorizedSource: video, studyBundle: {directory, bindingSha},
    pythonPath: python, processLocks: false, cacheDir: join(output, id),
    controlLog: join(output, id + '-control.jsonl'),
    amrEnabled: Boolean(planPath), planPath,
    ...(disclosure ? {disclosureMode: disclosure === 'fallback' ? 'dynamic' : disclosure,
                       supportsDynamicRegistration: disclosure !== 'fallback'} : {}),
  })
  const available = name => tools.has(name) || scoped.has(name)
  const call = async (name, args) => {
    const tool = tools.get(name) ?? scoped.get(name)
    assert.ok(tool, 'Tool unavailable: ' + name)
    const before = attachments
    const started = performance.now()
    try {
      const value = await tool.execute(args, exec)
      const blocks = tool.output.render(args, value)
      assert.ok(Array.isArray(blocks))
      calls.push({tool: name, args, value, attachments: attachments - before,
        rendered_bytes: Buffer.byteLength(JSON.stringify(blocks)), milliseconds: performance.now() - started})
      return value
    } catch (error) {
      calls.push({tool: name, args, error: error.message, attachments: attachments - before})
      throw error
    }
  }
  return {call, calls, available,
    descriptionBytes: () => [...tools.values(), ...scoped.values()].reduce((n, t) => n + Buffer.byteLength(t.description), 0),
    toolNames: () => distinct([...tools.keys(), ...scoped.keys()]).sort(),
    attachments: () => attachments}
}

async function current(tool, goal, video, source) {
  const opened = await tool.call('video_open', {path: video})
  assert.equal(opened.video_sha256, source)
  await tool.call('observation_goal', {goal})
  return opened
}

export async function deliver(call, pts) {
  const found = {}
  for (let i = 0; i < pts.length; i += 8) {
    const batch = pts.slice(i, i + 8)
    const result = await call('delivery_request', {pts: batch, reason})
    assert.equal(result.delivered, batch.length)
    const addresses = lines(result.envelope)
    assert.equal(addresses.length, batch.length)
    assert.deepEqual([...addresses].sort((a,b) => a-b), [...batch].sort((a,b) => a-b))
    addresses.forEach((p, n) => { found[p] = result.images[n].attachmentId })
  }
  return found
}

async function runMode(config, mode, task) {
  const tool = await setup({...config, mode})
  const {call} = tool
  const opened = await current(tool, task.question, task.source, task.source_sha256)
  const candidate = await call('catalog_search', {mode: 'overview', page_size: 12})
  const routes = {time: lines(candidate.frames)}
  const temporal = [routes.time[0], routes.time.at(-1)]
  if (tool.available('evidence_search')) {
    await call('observer_guide', {})
    const reasons = []
    const wave = await call('wave_query', {page_size: 8})
    for (const dimension of dimensions) {
      const d = await call('catalog_search', {dimension, mode: 'overview', page_size: 6})
      reasons.push(lines(d.frames))
      const sample = reasons.at(-1)[Math.floor(reasons.at(-1).length / 2)]
      if (sample !== undefined) await call('evidence_search', {dimension, nomination_pts: sample, page_size: 3})
    }
    routes.reasons = roundRobin(reasons)
    // The raw wave response is retained for range inspection; its time brackets
    // alone do not constitute nominated or delivered source addresses.
    assert.ok(typeof wave === 'object')
  }
  if (mode === 'C' || mode === 'D') {
    const local = []
    for (const anchor_pts of quantiles(routes.time, 4)) {
      const measurement = await call('evidence_routes', {channel: 'local_measurement', anchor_pts, page_size: 4})
      const relation = await call('evidence_routes', {channel: 'local_relation', anchor_pts, page_size: 4})
      local.push(points(relation), points(measurement))
    }
    if (routes.time.length) {
      const figure = await call('relation_figure2', {pts: routes.time[Math.floor(routes.time.length / 2)]})
      if (figure.result_ref) {
        for (const path of [['figure1','scoped_observations','count'], ['figure2','scoped_relationships','count']]) {
          await call('evidence_detail', {result_ref: figure.result_ref, path})
        }
      }
    }
    const changed = await call('change_search', {page_size: 8})
    routes.change = points(changed).slice(0, 12)
    routes.local = roundRobin(local)
  }
  if (mode === 'D') {
    const transit = await call('evidence_routes', {channel: 'relation_evolution', page_size: 12})
    routes.evolution = points(transit).slice(0, 12)
  }
  assert.equal(tool.attachments(), 0)
  const receipts = await deliver(call, distinct([...temporal, ...Object.values(routes).flat()]))
  return {opened: opened.video_sha256, catalog_count: opened.catalog_frames,
    tools: tool.toolNames(), metadata_attachments: 0, routes, receipts, calls: tool.calls}
}

async function disclosureCheck(config, task, reference) {
  const result = {}
  for (const disclosure of ['static', 'dynamic', 'fallback']) {
    const tool = await setup({...config, mode: 'D', disclosure})
    const initial = {tools: tool.toolNames(), descriptions: tool.descriptionBytes()}
    await current(tool, task.question, task.source, task.source_sha256)
    await tool.call('observer_guide', {})
    const available_before_branch = tool.available('evidence_routes')
    const branch = await tool.call('observer_guide', {capability: 'spatial_relation_evidence'})
    await tool.call('observer_guide', {capability: 'spatial_relation_evidence.discrete_relation_evolution'})
    const selected = await tool.call('evidence_routes', {channel: 'relation_evolution', page_size: 12})
    assert.deepEqual(points(selected).slice(0, 12), reference)
    const routeRoots = (selected.items ?? []).flatMap(row => row.roots)
    assert.equal(tool.attachments(), 0)
    result[disclosure] = {initial, after: {tools: tool.toolNames(), descriptions: tool.descriptionBytes()},
      available_before_branch, branch_status: branch.disclosure_mode ?? null, routeRoots, pts: reference, calls: tool.calls}
  }
  assert.deepEqual(result.static.routeRoots, result.dynamic.routeRoots)
  assert.deepEqual(result.static.routeRoots, result.fallback.routeRoots)
  assert.equal(result.dynamic.available_before_branch, false)
  return result
}

async function run(root, split, python, only) {
  for (const task of await read(join(root, split + '-tasks.json'))) {
    if (only && task.case !== only) continue
    assert.equal(sha(await readFile(task.source)), task.source_sha256)
    const directory = join(root, 'bundle', task.case)
    const bindingSha = sha(await readFile(join(directory, 'binding.json')))
    const output = join(root, 'query', task.case)
    await mkdir(output, {recursive: true})
    const config = {directory, bindingSha, root, python, output, video: task.source}
    const modes = {}
    for (const mode of ['A', 'B', 'C', 'D']) modes[mode] = await runMode(config, mode, task)
    const baseline = modes.A
    for (const mode of ['B', 'C', 'D']) {
      const trial = modes[mode]
      assert.equal(baseline.opened, trial.opened)
      assert.equal(baseline.catalog_count, trial.catalog_count)
      assert.deepEqual(trial.routes.time, baseline.routes.time)
      for (const p of trial.routes.time) assert.equal(trial.receipts[p], baseline.receipts[p])
    }
    const discovery = await disclosureCheck(config, task, modes.D.routes.evolution)
    await writeFile(join(output, 'result.json.gz'), gzipSync(JSON.stringify({
      task: task.question, source_sha256: task.source_sha256, bindingSha, modes, discovery}), {level: 9}))
    console.log(task.case, 'A–D same source and time catalogue, E same route roots')
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  const [root, split, python, only] = process.argv.slice(2)
  await run(resolve(root), split, resolve(python), only)
}
