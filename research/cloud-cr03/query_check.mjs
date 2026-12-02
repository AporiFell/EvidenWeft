import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { mkdir, mkdtemp, readFile, writeFile } from 'node:fs/promises'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

const [runtime, sidecar, output, pythonPath] = process.argv.slice(2).map(p=>resolve(p))
const {apply}=await import(pathToFileURL(join(runtime,'index.js')))
const read=async p=>JSON.parse(await readFile(p,'utf8'))
const save=async (p,v)=>writeFile(p,JSON.stringify(v))
const request=await read(join(sidecar,'request.json'))
const {source_path:source,source_sha256:sha,transition_pts:addresses,comparison_roots:roots}=request
const root=roots[0]
const source_hash=createHash('sha256').update(await readFile(source)).digest('hex')
assert.equal(source_hash,sha)
await mkdir(output,{recursive:true})
const cache=await mkdtemp(join(output,'cache-'))
let attachments=0
const bind=(id)=>{
  const tools=new Map()
  apply({effect:fn=>fn(),tools:{register:t=>tools.set(t.name,t)},get(key){
    if (key==='llm') return {resolveModelInfo:async()=>({inputModalities:['image']})}
    if (key==='attachments') return {saveImage:async({data,mediaType})=>{
      attachments++
      return {attachmentId:'sha256:'+createHash('sha256').update(data).digest('hex'),
        mediaType,width:data.readUInt32BE(16),height:data.readUInt32BE(20),bytes:data.length}
    }}
  }},{cacheDir:cache,pythonPath,compactEvidence:false})
  const exec={agent:{id,session:{requestHeader:()=>({config:{provider:'engineering',model:'stub'}})}}}
  return (name,args)=>tools.get(name).execute(args,exec)
}
const off=bind('cr03-baseline')
await off('video_open',{path:source})
await off('observation_goal',{goal:'Compare same source address with and without optional evolution metadata.'})
const search={root,dimension:'D3',role:'scoped_evolution',page_size:30}
assert.equal((await off('evidence_search',search)).items.length,0)
const manifestPath=join(cache,'observer-index-v5',sha+'-fps5-analysis','manifest.json')
const manifest=await read(manifestPath)
const catalog=await read(manifest.catalog_path)
const research=await read(join(sidecar,'catalog.json'))
assert.equal(research.source.sha256,sha)
const existing=new Map(catalog.frames.map(x=>[x.pts,JSON.stringify(x.nominations)]))
const base=new Map(catalog.frames.map(frame=>[frame.pts,frame]))
const pool=new Map(manifest.pool.map(frame=>[frame.pts,frame]))
for (const row of research.frames){
  const existing=base.get(row.pts)
  if (existing){
    existing.nominations.push(...row.nominations)
    existing.observations.push(...row.observations)
  }else{
    base.set(row.pts,row)
  }
  pool.set(row.pts,{...pool.get(row.pts),frame_id:row.frame_id,pts:row.pts,
    source_frame:row.source_frame,seconds:row.t,in_catalog:true})
}
for (const [p,rows] of existing) assert.deepEqual(base.get(p).nominations.slice(0,JSON.parse(rows).length),JSON.parse(rows))
catalog.frames=[...base.values()].sort((a,b)=>a.pts-b.pts)
manifest.pool=[...pool.values()].sort((a,b)=>a.pts-b.pts)
manifest.catalog_frame_count=base.size
await save(manifest.catalog_path,catalog)
await save(manifestPath,manifest)

const on=bind('cr03-research')
await on('video_open',{path:source})
await on('observation_goal',{goal:'Read source-bound research routes independently from visual attachments.'})
const hits=await on('evidence_search',search)
assert.deepEqual(hits.items.map(r=>r.pts),addresses)
assert.ok(hits.items.every(r=>r.evidence.every(o=>o.evidence_root_ids.includes(root))))
const catalogResult=await on('catalog_search',{dimension:'D3',mode:'earliest',page_size:30})
assert.ok(addresses.every(p=>catalogResult.frames.includes('pts='+p+' ')))
const graph=await on('evidence_graph',{frame_id:research.frames[1].frame_id,page_size:30})
assert.ok(graph.items?.length || graph.edges?.length)
assert.equal(attachments,0)
const args={pts:[addresses[1]],reason:'Review the actual shared source observation separately from relation metadata.'}
const enabled=await on('delivery_request',args)
const disabled=await off('delivery_request',args)
assert.equal(enabled.images.length,1)
assert.equal(disabled.images.length,1)
assert.equal(enabled.images[0].attachmentId,disabled.images[0].attachmentId)
assert.equal(attachments,2)
const f=await read(join(sidecar,'figure-contract.json'))
assert.equal(f.figure1.R, f.figure2.distinct_pairs)
await save(join(output,'report.json'),{source_sha256:sha,pts:addresses,roots,
  evidence_search_hits:hits.items.map(x=>x.pts),catalog_search_contains_every_endpoint:true,
  evidence_graph_routes:graph.items?.length ?? graph.edges.length,
  figure1_regions:f.figure1.I,figure2_pairs:f.figure2.distinct_pairs,existing_reasons_preserved:true,
  query_attachments:0,independent_original_same_sha:enabled.images[0].attachmentId,
  unknown_continuity:f.unknown_between_observations,configuration:'isolated research-catalog fixture via unchanged release'});
