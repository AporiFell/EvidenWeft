/** Development-only diagnostic of temporal ordering and a measured relation filter. */
import assert from 'node:assert/strict'
import {mkdir, readFile, writeFile} from 'node:fs/promises'
import {join, resolve} from 'node:path'
import {gzipSync} from 'node:zlib'
import {deliver, distinct, points, quantiles, read, setup, sha} from './navigation.mjs'

const [scratch, pythonArg] = process.argv.slice(2)
const root = resolve(scratch)
const python = resolve(pythonArg)
const selected = new Set(['repeated','matched-joint','matched-split','relay','negative','parallax'])
for (const task of await read(join(root, 'development-tasks.json'))) {
  if (!selected.has(task.case.slice(7))) continue
  const directory = join(root, 'bundle', task.case)
  const output = join(root, 'route-replay', task.case)
  await mkdir(output, {recursive: true})
  const bindingSha = sha(await readFile(join(directory, 'binding.json')))
  const tool = await setup({root, python, directory, video: task.source, bindingSha,
                            mode: 'D', output, agentSuffix: '-distribution'})
  const {call} = tool
  await call('video_open', {path: task.source})
  await call('observation_goal', {goal: task.question})
  const channel = 'relation_evolution'
  const first = await call('evidence_routes', {channel, page_size: 1})
  const ranks = quantiles(Array.from({length: first.total}, (_, i) => i), 4)
  const distributed = []
  for (const cursor of ranks) {
    const page = cursor === 0 ? first : await call('evidence_routes', {channel, cursor, page_size: 1})
    distributed.push(...(page.items ?? []))
  }
  const filtered = await call('evidence_routes', {channel, relation: 'comotion', page_size: 4})
  assert.equal(tool.attachments(), 0)
  const one = points({items: distributed}).slice(0, 12)
  const two = points(filtered).slice(0, 12)
  const native = await deliver(call, distinct([...one, ...two]))
  await writeFile(join(output, 'result.json.gz'), gzipSync(JSON.stringify({
    source_sha256: task.source_sha256, bindingSha, distributed, filtered: filtered.items,
    filteredTotal: filtered.total, ranks, distributed_pts: one, filtered_pts: two, native, calls: tool.calls,
  }), {level: 9}))
  console.log(task.case, 'distributed', one.length, 'comotion', filtered.total)
}
