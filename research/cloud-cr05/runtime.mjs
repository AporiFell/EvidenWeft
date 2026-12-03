/** Execute the frozen VisuReach tools and compare optional ordering projections. */
import assert from 'node:assert/strict'
import {mkdir, readFile, realpath, rename, symlink, writeFile} from 'node:fs/promises'
import {join, relative, resolve} from 'node:path'
import {gzipSync, gunzipSync} from 'node:zlib'
import {setup, read, sha, lines, points, distinct, deliver, quantiles} from '../cloud-cr04/navigation.mjs'
import {catalogueViews, evolutionFeatures, evolutionOrders, intervals, rotate, spread, take, sequence} from './views.mjs'

const MODES = ['A','B','C','D']
const condition = {A:'catalog_search', B:'evidence_search', C:'evidence_routes', D:'evidence_routes'}
const caseFile = 'result.json.gz'

const gzipRead = async path => JSON.parse(gunzipSync(await readFile(path)))
const emit = async (path,value) => {
  const tmp = path + '.tmp'
  await writeFile(tmp,gzipSync(JSON.stringify(value),{level:6}))
  await rename(tmp,path)
}

export async function boundConfig(root,out,task,python) {
  const original = join(root,'bundle',task.case)
  const output = join(out,task.case)
  const directory = join(output,'bundle')
  await mkdir(directory,{recursive:true})
  const proof = await read(join(original,'binding.json'))
  async function mount(source,name) {
    const target = join(directory,name)
    await symlink(relative(directory,source),target).catch(error => {
      if (error.code !== 'EEXIST') throw error
    })
    assert.equal(await realpath(target),await realpath(source))
  }
  for (const [name,hash] of Object.entries(proof.files)) {
    assert.equal(sha(await readFile(join(original,name))),hash)
    await mount(join(original,name),name)
  }
  await mount(join(original,'binding.json'),'binding.json')
  await mount(join(root,'predictions',task.case,'C','checkpoints'),'checkpoints')
  assert.equal(proof.source_sha256,task.source_sha256)
  assert.equal(sha(await readFile(task.source)),task.source_sha256)
  const bindingSha = sha(await readFile(join(original,'binding.json')))
  return {root,output,directory,python,bindingSha,video:task.source}
}

export async function mountNative(config, mode, options) {
  const native = join(config.output,'source-native')
  const cache = join(config.output, mode + '-' + (options.disclosure ?? 'stage18') + (options.agentSuffix ?? ''))
  await mkdir(cache,{recursive:true})
  await symlink(relative(cache,native),join(cache,'research-native')).catch(async error => {
    if (error.code!=='EEXIST') throw error
    assert.equal(await realpath(join(cache,'research-native')),await realpath(native))
  })
}

async function start(config,task,mode,options={}) {
  await mountNative(config,mode,options)
  const tool = await setup({...config,...options,mode})
  const opened = await tool.call('video_open',{path:task.source})
  assert.equal(opened.video_sha256,task.source_sha256)
  await tool.call('observation_goal',{goal:task.question})
  return {tool,opened}
}

function selectB(page) {
  const byDimension = new Map()
  for (const row of page.items ?? []) for (const why of row.evidence ?? []) {
    if (!byDimension.has(why.dimension_id)) byDimension.set(why.dimension_id,[])
    byDimension.get(why.dimension_id).push(row.pts)
  }
  return rotate([...byDimension.entries()].sort(([a],[b]) => a.localeCompare(b))
    .map(([,v])=>spread(distinct(v))))
}

async function matched(config,task,manifest) {
  const results = {}
  let shared, windowInventory
  const candidates = new Set(manifest.pool.filter(row=>row.in_catalog).map(row=>row.pts))
  const checkPts = manifest.pool.find(r=>!r.in_catalog)?.pts ?? manifest.pool[0].pts
  for (const mode of MODES) {
    const {tool,opened} = await start(config,task,mode,{agentSuffix:'-matched'})
    const {call} = tool
    const common = await call('catalog_search',{mode:'overview',page_size:24})
    const base = lines(common.frames)
    if (windowInventory) assert.deepEqual(windowInventory,base)
    windowInventory = base
    const primary = []
    for (const range of intervals(manifest,3)) {
      const args = {...range,page_size:18}
      if (mode === 'A') args.mode = 'overview'
      if (mode === 'C' || mode === 'D') args.channel = mode === 'C' ? 'local_relation' : 'relation_evolution'
      const value = await call(condition[mode],args)
      primary.push(mode === 'A' ? spread(lines(value.frames)) : mode === 'B' ? selectB(value) : points(value))
    }
    assert.equal(tool.attachments(),0)
    const preferred = rotate(primary).filter(p=>candidates.has(p))
    const chosen = take(preferred,spread(base),6)
    assert.equal(chosen.length,6)
    const native = await deliver(call,chosen)
    const accessCheck = await deliver(call,[checkPts])
    if (shared) assert.deepEqual(accessCheck,shared)
    shared = accessCheck
    results[mode] = {images:chosen,native,preferred,accessCheck,access_check_outside_catalogue:!candidates.has(checkPts),
      catalogue_count:opened.catalog_frames, matched_query_calls:4, calls:tool.calls}
  }
  const hashes = new Map()
  for (const row of Object.values(results)) for (const [p,h] of Object.entries(row.native)) {
    if (hashes.has(p)) assert.equal(hashes.get(p),h)
    hashes.set(p,h)
  }
  return results
}

function near(anchor,rows) {
  return [...rows].sort((a,b)=>Math.abs(a-anchor)-Math.abs(b-anchor) || a-b)
}

async function retrace(call,anchor,fallback) {
  const graph = await call('evidence_routes',{channel:'graph',anchor_pts:anchor,hops:1,page_size:24})
  const local = await call('evidence_routes',{channel:'local_relation',anchor_pts:anchor,page_size:24})
  const e = await call('evidence_routes',{channel:'relation_evolution',anchor_pts:anchor,page_size:24})
  const figure = await call('relation_figure2',{pts:anchor})
  const why = await call('evidence_search',{nomination_pts:anchor,page_size:8})
  const root = why.page_distinct_root_ids?.[0]
  const rooted = root ? await call('evidence_routes',{root,page_size:20}) : {items:[]}
  const ordered = rotate([points(graph),points(local),points(e),points(rooted)])
  const other = ordered.find(p=>p!==anchor) ?? fallback.find(p=>p!==anchor)
  const diff = await call('evidence_routes',{anchor_pts:anchor,compare_to_pts:other,page_size:2})
  assert.equal(diff.nomination_comparison.comparison_pts,other)
  const families = {time:near(anchor,fallback), graph:points(graph), local:points(local),
    evolution:points(e), rooted:points(rooted), combined:ordered}
  return {anchor, figure_status:figure.status, figure_ref:figure.result_ref, root, compared:other,
    raw:Object.fromEntries(Object.entries(families).map(([key,val])=>[key,distinct(val).filter(p=>p!==anchor)])),
    filled:Object.fromEntries(Object.entries(families).map(([key,val])=>[key,take(val,near(anchor,fallback),4,[anchor])]))}
}

async function evolutionStudy(call,manifest,raw) {
  const channel = 'relation_evolution'
  const first = await call('evidence_routes',{channel,page_size:12})
  assert.equal(first.total,raw.length)
  const rankPages = []
  for (const cursor of quantiles(Array.from({length:first.total},(_,i)=>i),4)) {
    const p = await call('evidence_routes',{channel,cursor,page_size:1})
    rankPages.push(...p.items)
  }
  const thirds = []
  for (const range of intervals(manifest,3)) {
    const p = await call('evidence_routes',{channel,...range,page_size:4})
    thirds.push(p.items)
  }
  const members = new Map(raw.map(x=>[x.sequence_id,x]))
  const groups = evolutionOrders(raw)
  const fromRows = s => s.map(r=>members.get(r.sequence_id))
  const views = {host_first:fromRows(first.items), distributed:fromRows(rankPages),
    query_ranges:fromRows(rotate(thirds)),...groups.orders}
  const result = {}
  for (const [name,rows] of Object.entries(views)) {
    assert.ok(rows.every(Boolean))
    const pairs = []
    const emitted = new Set()
    for (const row of new Map(rows.map(r=>[r.sequence_id,r])).values()) {
      const added = row.pts.filter(p=>!emitted.has(p))
      row.pts.forEach(p=>emitted.add(p))
      pairs.push(row.sequence_id)
      if (emitted.size>=8) break
    }
    result[name] = {ids:pairs, all_unique:distinct(rows.flatMap(row=>row.pts)).length, preferred:[...emitted].slice(0,8)}
  }
  return {...groups,orders:result, inventories:raw}
}

async function disclosure(config,task,reference) {
  const output = {}
  for (const mode of ['static','dynamic','fallback']) {
    const {tool} = await start(config,task,'D',{disclosure:mode,agentSuffix:'-disclosure'})
    const initial = tool.toolNames()
    const exists = tool.available('evidence_routes')
    await tool.call('observer_guide',{capability:'spatial_relation_evidence.discrete_relation_evolution'})
    const result = await tool.call('evidence_routes',{channel:'relation_evolution',page_size:12})
    assert.deepEqual(result.items,reference)
    assert.equal(tool.attachments(),0)
    output[mode] = {initial,exists,after:tool.toolNames(),metadata_bytes:tool.calls.reduce((a,v)=>a+v.rendered_bytes,0),
      sequence_ids:result.items.map(r=>r.sequence_id),calls:tool.calls}
  }
  assert.equal(output.dynamic.exists,false)
  return output
}

async function runCase(root,out,task,python) {
  const config = await boundConfig(root,out,task,python)
  const existing = await gzipRead(join(config.output,caseFile)).catch(error=>{
    if (error.code==='ENOENT') return null
    throw error
  })
  if (existing?.source_sha256===task.source_sha256 && existing?.binding_sha256===config.bindingSha) return
  const [manifest,catalogue,routes,sidecar] = await Promise.all([
    read(join(config.directory,'manifest.json')),read(join(config.directory,'catalog.json')),read(join(config.directory,'routes.json')),
    gzipRead(join(root,'bundle',task.case,'measurements.json.gz'))])
  assert.equal(sidecar.source_sha256,task.source_sha256)
  const matchedArms = await matched(config,task,manifest)
  const original = catalogueViews(catalogue,manifest)
  const {tool} = await start(config,task,'D',{agentSuffix:'-views'})
  const {call} = tool
  const viewFallback = original.raw.time
  const organizers = Object.fromEntries(Object.entries(original.raw).map(([k,v])=>[k,take(v,viewFallback,12)]))
  const knownPts = new Set(manifest.pool.map(r=>r.pts))
  const anchor = original.candidateInventory[Math.floor((original.candidateInventory.length-1)/3)]
  const anchorReceipt = await deliver(call,[anchor])
  const links = await retrace(call,anchor,viewFallback)
  const trueRows = evolutionFeatures(sidecar,routes)
  const e = await evolutionStudy(call,manifest,trueRows)
  const eViews = Object.fromEntries(Object.entries(e.orders).map(([k,v])=>[
    k,{...v,images:take(v.preferred,viewFallback,8)}]))
  assert.ok(tool.calls.every(c=>c.tool==='delivery_request' || c.attachments===0))
  const toRead = distinct([...Object.values(organizers).flat(),...Object.values(links.filled).flat(),
    ...Object.values(eViews).flatMap(r=>r.images)]).filter(p=>p!==anchor)
  assert.ok(toRead.every(p=>knownPts.has(p)))
  const native = {...anchorReceipt,...await deliver(call,toRead)}
  const first = tool.calls.find(c=>c.tool==='evidence_routes' && c.args.channel==='relation_evolution' && c.args.page_size===12)
  const capability = task.case.endsWith('-micro') || task.case.endsWith('-handover-a') ?
    await disclosure(config,task,first.value.items) : null
  await emit(join(config.output,caseFile),{source_sha256:task.source_sha256,binding_sha256:config.bindingSha,
    time_base:manifest.time_base,candidateInventory:original.candidateInventory,sourceInventory:manifest.pool.length,
    matched:matchedArms,organizations:organizers,organizationRawSizes:Object.fromEntries(Object.entries(original.raw).map(([k,v])=>[k,v.length])),
    organizationStats:{cell_count:original.cell_count,multi_address_root_count:original.multi_address_root_count,
      endpoint_groups:original.endpoint_groups},evolution:eViews,evolutionFeatures:e.inventories,
    endpointBundles:e.endpoint_bundles,domainMemberships:e.domain_memberships,follow:links,native,disclosure:capability,calls:tool.calls})
  console.log(task.case,'native metadata controls, organization, evolution and evidence links')
}

const cli = process.argv.slice(2)
if (cli.length>=4 && process.argv[1]?.endsWith('/runtime.mjs')) {
  const [scratch,output,cohort,pythonPath,only] = cli
  const root = resolve(scratch)
  const out = resolve(output)
  const python = resolve(pythonPath)
  const tasks = (await read(join(root,cohort+'-tasks.json'))).filter(x=>!only || x.case===only)
  for (const task of tasks) await runCase(root,out,task,python)
}
