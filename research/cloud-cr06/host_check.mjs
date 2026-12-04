/** Read-only proof of independent native access through the actual VisuReach profiles. */
import assert from 'node:assert/strict'
import {readFile,writeFile,mkdir} from 'node:fs/promises'
import {join,resolve} from 'node:path'
import {gunzipSync} from 'node:zlib'
import {read,setup,deliver} from '../cloud-cr04/navigation.mjs'
import {boundConfig} from '../cloud-cr05/runtime.mjs'

const [legacyArg,workArg,pythonArg] = process.argv.slice(2)
const legacy=resolve(legacyArg), work=resolve(workArg), python=resolve(pythonArg)
const output=join(work,'host')
await mkdir(output,{recursive:true})
const results={}
for (const task of (await read(join(legacy,'development-tasks.json'))).filter(t=>['cr04-d-micro','cr04-d-parallax'].includes(t.case))) {
  const config=await boundConfig(legacy,output,task,python)
  const manifest=await read(join(config.directory,'manifest.json'))
  const scores=JSON.parse(gunzipSync(await readFile(join(work,'scored',task.case+'.json.gz'))))
  const allow=manifest.pool.map(f=>f.pts)
  const prior=manifest.pool.find(row=>!row.in_catalog)
  const chosen=[...new Set([prior?.pts,...scores.matched.S4.selected.slice(0,2)].filter(v=>v!==undefined))]
  assert.ok(chosen.every(p=>allow.includes(p)))
  const modes={}
  for (const mode of ['A','D']) {
    const tool=await setup({...config,mode,agentSuffix:'-cr06'})
    await tool.call('video_open',{path:task.source})
    await tool.call('observation_goal',{goal:task.question})
    if (mode==='D') {
      await tool.call('observer_guide',{})
      await tool.call('evidence_search',{page_size:3,dimension:'D2'})
    } else {
      await tool.call('catalog_search',{mode:'overview',page_size:3})
    }
    assert.equal(tool.attachments(),0)
    modes[mode]={explicit:await deliver(tool.call,chosen), calls:tool.calls}
  }
  assert.deepEqual(modes.A.explicit,modes.D.explicit)
  results[task.case]={source_sha256:task.source_sha256,binding_sha256:config.bindingSha,
    time_base:manifest.time_base,off_catalogue_pts:prior?.pts ?? null,originals:chosen,automatic_attachments:0,modes}
}
await writeFile(join(output,'result.json'),JSON.stringify(results,null,2)+'\n')
console.log(Object.keys(results).length,'actual host profiles compared at legal native PTS')
