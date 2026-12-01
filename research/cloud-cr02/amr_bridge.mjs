import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { resolve, join } from 'node:path'
import { pathToFileURL } from 'node:url'

const [plugin, requestPath, out, pythonPath] = process.argv.slice(2).map(p => resolve(p))
const { apply } = await import(pathToFileURL(join(plugin, 'research/amr/index.mjs')))
const input = JSON.parse(await readFile(requestPath, 'utf8'))
const { source_sha256: sha, source_path: video, width, height, time_base, clock,
  pts, native_roi: bounded, bounds_seconds: times, comparison_root: root } = input
assert.equal(sha, createHash('sha256').update(await readFile(video)).digest('hex'))
await mkdir(out, {recursive:true})
const planPath = join(out, 'plan.json')
const node = {id:'relation',kind:'measured_relation_scope',parent_id:'source',bounds_pts:pts,
  start:times[0],end:times[1],known_pts:pts,nominees:[],children:[],stops:{}}
const initial = { ...node, id:'source', kind:'source', parent_id:null, children:['relation'],
  bounds_pts:[clock[0].pts,clock.at(-1).pts], start:clock[0].seconds,end:clock.at(-1).seconds }
await writeFile(planPath, JSON.stringify({sha256:sha,width,height,time_base,clock,nodes:[initial,node],edges:[]}))
let attachments = 0
function bind(arm) {
  const tools = new Map()
  const config = {arm, authorizedSource:video, planPath, cacheDir:join(out,'cache'),
    pythonPath, controlLog:join(out, 'calls.jsonl')}
  const ctx = {effect:fn=>fn(),tools:{register:tool=>tools.set(tool.name,tool)},get(name) {
    if (name === 'llm') return {resolveModelInfo:async()=>({inputModalities:['image']})}
    if (name === 'attachments') return {saveImage:async({data,mediaType})=>{
      attachments++
      return {attachmentId:'sha256:'+createHash('sha256').update(data).digest('hex'),
        mediaType,width:data.readUInt32BE(16),height:data.readUInt32BE(20),bytes:data.length}
    }}
  }}
  apply(ctx,config)
  const exec = {agent:{id:input.case+'-'+arm,session:{requestHeader:()=>({config:{provider:'engineering',model:'stub'}})}}}
  return {tools,call:(name,args)=>tools.get(name).execute(args,exec)}
}
const active=bind('A2')
await active.call('video_open',{path:video})
await active.call('observation_goal',{goal:'Inspect independent image-plane supports and exact source addresses.'})
const geometry = async box => {
  try {
    const R=await active.call('compare_object_views',{mode:'direct',prototypes:[{pts:pts[0],native_xywh:box}],
      samples:[{pts:pts[1],native_xywh:box}]})
    return {scope:box,ref:R.result_ref??null,state:R.status??'unknown'}
  } catch(error) {
    return {scope:box,ref:null,state:'unresolved',reason:String(error.message)}
  }
}
const [x,y,w,h]=bounded
const center = [x+w/2,y+h/2]
const gx=Math.min(3,Math.floor(center[0]/(width/4))),gy=Math.min(3,Math.floor(center[1]/(height/4)))
const grid=[Math.floor(gx*width/4),Math.floor(gy*height/4),Math.floor((gx+1)*width/4)-Math.floor(gx*width/4),
            Math.floor((gy+1)*height/4)-Math.floor(gy*height/4)]
const fixed=await geometry(grid)
const direct=await geometry(bounded)
const reason='Investigate scoped alternative motion without claiming an object identity.'
const time = await active.call('amr_refine',{node_id:'relation',mode:'time',reason})
assert.equal(time.images.length,0)
const spatial = await active.call('amr_refine',{node_id:'relation',mode:'space',pts,native_xywh:bounded,reason})
assert.equal(spatial.images.length,0)
const cells = await Promise.all(spatial.summary.children.map(async ({id})=>{
  const data=await active.call('amr_query',{node_id:id,detail:'proof'})
  return {id,native_roi:data.native_roi}
}))
const child = cells[0]
const scoped = await active.call('amr_refine',{node_id:child.id,mode:'time',reason})
assert.equal(scoped.images.length,0)
assert.ok(scoped.summary.scoped_calculations.every(r=>JSON.stringify(r.domain.native_xywh) === JSON.stringify(child.native_roi)))
assert.equal(attachments,0)
const ref=direct.ref ?? spatial.summary?.scoped_calculations[0]?.result_ref
const detail=ref ? await active.call('evidence_detail',{result_ref:ref,path:['rows']}) : null
const subproof = async ref => {
  if (!ref) return null
  const path=['rows','0','comparisons','0']
  const residual=await active.call('evidence_detail',{result_ref:ref,path:[...path,'residual']})
  const geometry=await active.call('evidence_detail',{result_ref:ref,path:[...path,'excluded_context','state']})
  const fields=Object.fromEntries((residual.entries??[]).filter(x=>Object.hasOwn(x,'value')).map(x=>[x.key,x.value]))
  return {context_state:geometry.value,residual:fields}
}
fixed.geometry=await subproof(fixed.ref)
direct.geometry=await subproof(direct.ref)
const scopedProofs=await Promise.all(scoped.summary.scoped_calculations.map(async proof=>({
  ...proof, geometry:await subproof(proof.result_ref)
})))
const baseline=bind('A0')
assert.ok(!baseline.tools.has('amr_refine'))
await baseline.call('video_open',{path:video})
await baseline.call('observation_goal',{goal:'Verify original frame access with refinement disabled.'})
const midpoint=time.summary.pts[1]
const args={pts:[midpoint],reason:'Compare the evidence midpoint with the original pixels.'}
const shown=await active.call('delivery_request',args)
const off=await baseline.call('delivery_request',args)
assert.equal(shown.images.length,1)
assert.equal(off.images.length,1)
assert.equal(shown.images[0].attachmentId,off.images[0].attachmentId)
assert.equal(cells.reduce((n,{native_roi:r})=>n+r[2]*r[3],0),w*h)
await writeFile(join(out,'report.json'),JSON.stringify({case:input.case,sha,time_base,root,pts,
  fixed_grid:fixed,direct_scope:direct,spatial_child_count:cells.length,child_cells:cells,
  temporal:{pts:time.summary.pts,refs:time.summary.scoped_calculations},
  scoped_time:{roi:child.native_roi,refs:scopedProofs,faults:scoped.summary.faults},
  ref_reopened:!!detail,explicit_original_attachment:shown.images[0].attachmentId,
  automatic_attachments:0,amr_disabled_same_source:true,model_calls:0}))
