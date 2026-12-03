/** Compare independently sourced brackets; hand only selected exact domains to existing AMR. */
import assert from 'node:assert/strict'
import {mkdir, readFile, writeFile} from 'node:fs/promises'
import {join, resolve} from 'node:path'
import {gzipSync,gunzipSync} from 'node:zlib'
import {deliver, distinct, read, setup} from '../cloud-cr04/navigation.mjs'
import {evolutionFeatures, ptsFromId, sequence} from './views.mjs'
import {boundConfig,mountNative} from './runtime.mjs'

const [scratch, output, cohort, pythonPath, only] = process.argv.slice(2)
const root = resolve(scratch)
const out = resolve(output)
const python = resolve(pythonPath)
const perform = new Set(['cr04-d-micro','cr04-d-flash','cr04-d-boundary','cr05-h-crossed-pulses','cr05-h-limit-then-shift'])
const gzipRead = async path => JSON.parse(gunzipSync(await readFile(path)))

function pad(box, width, height) {
  const [x,y,w,h] = box
  const px = Math.max(0, Math.floor(x-4)), py = Math.max(0,Math.floor(y-4))
  return [px,py,Math.min(width,Math.ceil(x+w+4))-px,Math.min(height,Math.ceil(y+h+4))-py]
}

function prepareShape(catalog,manifest,sidecar,routes) {
  const clock = manifest.pool.map(({pts,seconds,source_frame})=>({pts,seconds,frame:source_frame}))
  const rank = new Map(clock.map((r,i)=>[r.pts,i]))
  const [width,height] = ['width','height'].map(k=>manifest.probe[k])
  const clip = (n,min,max)=>Math.max(min,Math.min(max,n))
  function scoped(name,pts,roots,roi=null,details={}) {
    pts = distinct(pts).sort(sequence)
    if (pts.length<2 || pts.some(p=>!rank.has(p))) return null
    let a = rank.get(pts[0]), b = rank.get(pts.at(-1))
    if (b-a<3) {
      a = clip(a-2,0,clock.length-1)
      b = clip(b+2,0,clock.length-1)
    }
    return {name, original_pts:pts, bounds_pts:[clock[a].pts,clock[b].pts],
      range_seconds:[clock[a].seconds,clock[b].seconds], roots, native_xywh:roi,...details}
  }
  const measuring = catalog.frames.flatMap(r=>r.nominations.map(n=>({...n,at:r.pts})))
  const regional = measuring.filter(n=>n.dimension_id==='D2' && n.applicable_region?.length===4)
  const area = r=>r.applicable_region[2]*r.applicable_region[3]
  const priority = n=>n.priority_within_dimension ?? 0
  const chosen = [...regional].sort((a,b)=>area(a)-area(b) || priority(b)-priority(a) || a.at-b.at)[0]
  const gap = measuring.find(n=>n.dimension_id==='D5' && n.gap_source_frame_ids?.length &&
    n.comparison_frame_ids?.length>1) ??
    measuring.find(n=>n.dimension_id==='D5' && n.comparison_frame_ids?.length>1)
  const e = evolutionFeatures(sidecar,routes).sort((a,b)=>b.shared-a.shared || a.pts[0]-b.pts[0])[0]
  const addresses = x=>x.comparison_frame_ids.map(ptsFromId)
  const scopes = {
    narrow_D2:chosen ? scoped('narrow_D2',addresses(chosen),chosen.evidence_root_ids,
                              pad(chosen.applicable_region,width,height),{locus:chosen.applicable_region}) : null,
    D5_gap:gap ? scoped('D5_gap',addresses(gap),gap.evidence_root_ids,gap.applicable_region ?
                         pad(gap.applicable_region,width,height) : null,{hint:gap.role}) : null,
    evolution:e ? scoped('evolution',e.pts,e.roots,e.actualBox ? pad(e.actualBox,width,height):null,
                          {shared:e.shared,sequence_id:e.sequence_id}) : null,
  }
  return {clock,scopes, width,height,scoped}
}

async function run(task) {
  const config = await boundConfig(root,out,task,python)
  const [manifest,catalog,sidecar,routes] = await Promise.all([
    read(join(config.directory,'manifest.json')),read(join(config.directory,'catalog.json')),
    gzipRead(join(root,'bundle',task.case,'measurements.json.gz')),read(join(config.directory,'routes.json'))])
  const {clock,scopes,width,height,scoped} = prepareShape(catalog,manifest,sidecar,routes)
  const prior = await read(join(root,'gap',task.case,'dacf.json')).catch(error=>{
    if (error.code==='ENOENT') return null
    throw error
  })
  const scan = await read(join(root,'predictions',task.case,'scan.json')).catch(error=>{
    if (error.code==='ENOENT') return null
    throw error
  })
  if (scan) {
    const peak = scan.edges.reduce((a,b)=>Math.max(...b.tile_mad)>Math.max(...a.tile_mad) ? b:a)
    scopes.highest_tile = scoped('highest_tile',peak.pts,[],null,{actual_scan_peak:peak})
  }
  if (prior) scopes.CR04_DACF = scoped('CR04_DACF',prior.scope,[],prior.native_roi,
    {original_probe:prior.selected?.pts ?? null,source_scan_sha256:prior.scan_sha256})
  const output = {source_sha256:task.source_sha256,bindingSha:config.bindingSha,clock_base:manifest.time_base,
    scopes,amr:null}
  if (perform.has(task.case) && scopes.narrow_D2) {
    const scope = scopes.narrow_D2
    const [lo,hi] = scope.bounds_pts
    const frameTimes = new Map(clock.map(r=>[r.pts,r.seconds]))
    const node = (id,parent,a,b,children)=>({id,parent_id:parent,kind:id==='source'?'source':'scoped_comparison',
      bounds_pts:[a,b],start:frameTimes.get(a),end:frameTimes.get(b),known_pts:[a,b],children,nominees:[],stops:{}})
    const plan = {sha256:task.source_sha256,width,height,time_base:manifest.time_base,clock,edges:[],
      nodes:[node('source',null,clock[0].pts,clock.at(-1).pts,['response']),
        node('response','source',lo,hi,[])]}
    const planPath = join(config.output,'scope-plan.json')
    await writeFile(planPath,JSON.stringify(plan))
    await mountNative(config,'D',{agentSuffix:'-scope'})
    const tool = await setup({...config,mode:'D',planPath,agentSuffix:'-scope'})
    const {call} = tool
    await call('video_open',{path:task.source})
    await call('observation_goal',{goal:task.question})
    const nodeRead = await call('amr_query',{node_id:'response',detail:'proof'})
    assert.deepEqual(nodeRead.bounds_pts,[lo,hi])
    const time = await call('amr_refine',{node_id:'response',mode:'time',reason:'Investigate the exact interval of an existing local response.'})
    const space = await call('amr_refine',{node_id:'response',mode:'space',pts:[lo,hi],native_xywh:scope.native_xywh,
      reason:'Evaluate the native support domain of the existing local response.'})
    assert.equal(tool.attachments(),0)
    assert.equal(time.images.length+space.images.length,0)
    const originals = await deliver(call,time.summary.pts)
    output.amr = {time:time.summary,space:space.summary,originals,calls:tool.calls,metadata_attachments:0}
  }
  await writeFile(join(config.output,'scopes.json.gz'),gzipSync(JSON.stringify(output),{level:6}))
  console.log(task.case,'independent scope proposals',Object.keys(scopes),output.amr?.time.host_status ?? '')
}

await mkdir(out,{recursive:true})
for (const task of await read(join(root,cohort+'-tasks.json'))) {
  if (!only || task.case===only) await run(task)
}
