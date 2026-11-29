import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {readFile,writeFile} from 'node:fs/promises'
import {join,resolve} from 'node:path'
import {performance} from 'node:perf_hooks'
import {apply} from '../dacf_round6/persistent.mjs'

const out=resolve(process.argv[2])
const spec=JSON.parse(await readFile(join(out,'request.json'),'utf8'))
const cache=join(out,'cache')
const attachments=new Map()
const sha=data=>createHash('sha256').update(data).digest('hex')
const services={
  llm:{resolveModelInfo:async()=>({inputModalities:['image']})},
  attachments:{saveImage:async({data,mediaType})=>{
    const id=sha(data)
    attachments.set(id,data)
    return {attachmentId:'sha256:'+id,mediaType,width:data.readUInt32BE(16),
      height:data.readUInt32BE(20),bytes:data.length}
  }}
}

function install() {
  const tools=new Map()
  const exec={agent:{id:'stage10-adaptive-'+spec.case,session:{
    requestHeader:()=>({config:{provider:'engineering-test',model:'engineering-test'}})
  }}}
  apply({effect:f=>f(),tools:{register:t=>tools.set(t.name,t)},get:k=>services[k]},{
    arm:'A2',automaticPolicy:'S0',authorizedSource:resolve(spec.source),planPath:join(out,'plan.json'),
    cacheDir:cache,pythonPath:resolve('.venv/Scripts/python.exe'),controlLog:join(out,'calls.jsonl')})
  return (key,args)=>tools.get(key).execute(args,exec)
}

const call=install()
const start=performance.now()
await call('video_open',{path:resolve(spec.source)})
await call('observation_goal',{goal:'Verify reusable original-image support domains and documented spatial limits.'})
const measurements=[]
for(const job of spec.jobs) {
  const stepStart=performance.now()
  const result=await call('amr_refine',{mode:'space',node_id:job.node,pts:job.pts,
    native_xywh:job.native_roi,crop_pts:measurements.length?undefined:job.pts.at(-1),
    reason:'An actual held-out parent projection leaves this comparison under-covered.'})
  assert.equal(result.summary.children.length,4)
  const proofs=[]
  for(const n of result.summary.children) {
    const proof=await call('amr_query',{node_id:n.id,detail:'proof'})
    assert.equal(proof.parent_id,job.node)
    proofs.push(proof)
  }
  measurements.push({job,result:result.summary,proofs,attachments:result.images,ms:performance.now()-stepStart})
}
const later=install()
await later('video_open',{path:resolve(spec.source)})
let persisted=false
if(measurements.length) {
  const child=measurements[0].proofs[0]
  const again=await later('amr_query',{node_id:child.id,detail:'proof'})
  assert.deepEqual(again.native_roi,child.native_roi)
  assert.deepEqual(again.original_receipt_ids,child.original_receipt_ids)
  persisted=true
}
for(const [key,data] of attachments) await writeFile(join(out,key+'.png'),data,{flag:'wx'})
await writeFile(join(out,'reply.json'),JSON.stringify({measurements,restored:persisted,
  unique_attachment_payloads:attachments.size,elapsed_ms:performance.now()-start},null,2),{flag:'wx'})
