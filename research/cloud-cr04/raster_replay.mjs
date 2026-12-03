/** Replay the missing Stage 18 checkpoint mount with identical query arguments. */
import assert from 'node:assert/strict'
import {mkdir, readFile, realpath, symlink, writeFile} from 'node:fs/promises'
import {join, relative, resolve} from 'node:path'
import {gzipSync, gunzipSync} from 'node:zlib'
import {read, setup, sha} from './navigation.mjs'

const [scratch, pythonArg, split = 'development'] = process.argv.slice(2)
const root = resolve(scratch)
const python = resolve(pythonArg)
assert.ok(['development', 'holdout'].includes(split))
for (const task of await read(join(root, split + '-tasks.json'))) {
  const origin = join(root, 'bundle', task.case)
  const output = join(root, 'raster-replay', task.case)
  const directory = join(output, 'bundle')
  await mkdir(directory, {recursive: true})
  async function link(source, name) {
    const target = join(directory, name)
    await symlink(relative(directory, source), target).catch(error => {
      if (error.code !== 'EEXIST') throw error
    })
    assert.equal(await realpath(target), await realpath(source))
  }
  const products = ['binding.json', 'manifest.json', 'catalog.json', 'index.json', 'wave.json', 'routes.json']
  for (const name of products) await link(join(origin, name), name)
  await link(join(root, 'predictions', task.case, 'C', 'checkpoints'), 'checkpoints')
  const bindingSha = sha(await readFile(join(directory, 'binding.json')))
  const failedQuery = JSON.parse(gunzipSync(await readFile(join(root, 'query', task.case, 'result.json.gz'))))
  const gap = await readFile(join(root, 'gap', task.case, 'result.json.gz')).catch(error => {
    if (error.code !== 'ENOENT') throw error
    return null
  })
  const before = [failedQuery.modes.D.calls.find(r => r.tool === 'relation_figure2')]
  if (gap) before.push(JSON.parse(gunzipSync(gap)).calls.base.find(r => r.tool === 'change_triggers'))
  const tool = await setup({root, python, directory, video: task.source, bindingSha,
                            mode: 'D', output, agentSuffix: '-raster-replay'})
  await tool.call('video_open', {path: task.source})
  await tool.call('observation_goal', {goal: task.question})
  const after = []
  for (const trial of before) {
    const value = await tool.call(trial.tool, trial.args)
    after.push({tool: trial.tool, args: trial.args, value})
  }
  assert.equal(tool.attachments(), 0)
  await writeFile(join(output, 'result.json.gz'), gzipSync(JSON.stringify({
    source_sha256: task.source_sha256, bindingSha, before, after, metadata_attachments: 0,
    checkpoints: 'existing verified Stage 14 dense-run checkpoints',
  }), {level: 9}))
  console.log(task.case, before.map(x => x.value.status), after.map(x => x.value.status))
}
