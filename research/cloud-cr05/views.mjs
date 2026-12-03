/** Read-only orderings over existing catalogue rows and actual source links. */
import assert from 'node:assert/strict'
import {sha, distinct} from '../cloud-cr04/navigation.mjs'

export const sequence = (a, b) => a - b
export const ptsFromId = id => Number(id.split(':')[2])
export const imageBudgets = [4, 8, 12]

export function spread(input) {
  const rows = [...input]
  if (rows.length < 3) return rows
  const out = [rows[0], rows.at(-1)]
  for (const rank of midpointRanks(rows.length)) out.push(rows[rank])
  return out
}

function* midpointRanks(n) {
  const pending = [[0, n - 1]]
  for (const [lo, hi] of pending) {
    if (hi - lo < 2) continue
    const mid = Math.round((lo + hi) / 2)
    yield mid
    pending.push([lo, mid], [mid, hi])
  }
}

export function rotate(lists) {
  const result = new Set()
  for (let i = 0; i < Math.max(0, ...lists.map(list => list.length)); i++) {
    for (const list of lists) if (i < list.length) result.add(list[i])
  }
  return [...result]
}

function collect(map, key, row) {
  if (!map.has(key)) map.set(key, [])
  map.get(key).push(row)
}

function scopedCell(box, width, height) {
  if (!box || box.length !== 4) return null
  const [x, y, w, h] = box
  const col = Math.max(0, Math.min(2, Math.floor(3 * (x + w / 2) / width)))
  const row = Math.max(0, Math.min(1, Math.floor(2 * (y + h / 2) / height)))
  return row * 3 + col
}

export function catalogueViews(catalogue, manifest) {
  const [width, height] = catalogue.coordinate_contract.analysis_size ??
    [320, Math.round(manifest.probe.height * 320 / manifest.probe.width)]
  const rows = catalogue.frames
  const all = rows.map(f => f.pts)
  const temporal = new Map(), dims = new Map(), cells = new Map(), roots = new Map(), comparisons = new Map()
  for (const frame of rows) {
    const bin = Math.min(3, Math.floor(4 * (frame.t - manifest.start) / (manifest.end - manifest.start)))
    collect(temporal, bin, frame.pts)
    for (const n of frame.nominations) {
      collect(dims, n.dimension_id, frame.pts)
      const cell = scopedCell(n.applicable_region, width, height)
      if (cell != null) collect(cells, cell, frame.pts)
      for (const root of n.evidence_root_ids) collect(roots, root, frame.pts)
      const endpoints = distinct(n.comparison_frame_ids.map(ptsFromId)).sort(sequence)
      if (endpoints.length >= 2) {
        const key = endpoints.slice(0, 1).concat(endpoints.at(-1)).join('/')
        collect(comparisons, key, endpoints)
      }
    }
  }
  const orderedLists = [...comparisons.entries()].sort(([a],[b]) => (
    Number(a.split('/')[0]) - Number(b.split('/')[0])))
  const allowed = new Set(all)
  const scopedRoots = [...roots.values()].map(distinct).filter(a => a.length > 1)
  // Each root retains all its reasons in the source index. Earlier/later endpoints are an ordering signal.
  const byRoots = spread(scopedRoots).flatMap(x => [x[0], x.at(-1), ...spread(x)])
  const byEndpoints = spread(orderedLists).flatMap(([, s]) => {
    const row = s[0]
    return [row[0], row.at(-1), ...spread(row)]
  })
  const views = {time: spread(all), dimension: rotate([...dims.entries()].sort().map(([,s]) => spread(distinct(s)))),
    temporal_ranges: rotate([...temporal.values()].map(spread)), spatial: rotate([...cells.entries()].sort().map(([,s]) => spread(distinct(s)))),
    common_root: byRoots, endpoints: byEndpoints}
  views.combined = rotate([views.temporal_ranges, views.dimension, views.endpoints, views.spatial, views.common_root])
  return {names: Object.keys(views), raw: Object.fromEntries(Object.entries(views).map(([k,v]) => [k, distinct(v.filter(p => allowed.has(p)))])),
    candidateInventory: all, cell_count: cells.size, multi_address_root_count: scopedRoots.length, endpoint_groups: comparisons.size}
}

export function evolutionFeatures(sidecar, routes) {
  const byRoot = new Map(sidecar.comparisons.map(row => [row.root, row]))
  const byId = new Map()
  for (const [channel,data] of Object.entries(sidecar.evolution)) {
    for (const chain of [...data.chains, ...data.extended]) {
      const key = sha(JSON.stringify([channel, chain.pts, chain.roots, chain.keys]))
      const one = byRoot.get(chain.roots[0])
      const two = one?.arms[channel]?.[chain.keys[0]]
      const position = two?.geometry?.positions?.[0]
      const actualBox = position?.length === 2 ? [
        Math.min(position[0][0], position[1][0]), Math.min(position[0][1], position[1][1]),
        Math.abs(position[0][0]-position[1][0]), Math.abs(position[0][1]-position[1][1]),
      ] : null
      byId.set(key, {sequence_id: key, pts: chain.pts, roots: chain.roots, states: chain.states, channel,
        actualBox, shared: Math.min(...chain.shared_point_counts),
        domain: scopedCell(actualBox, ...sidecar.grid_size), reference: two?.reference ?? null})
    }
  }
  assert.equal(byId.size, routes.evolution.length)
  return routes.evolution.map(row => {
    const found = byId.get(row.id)
    assert.ok(found)
    return found
  })
}

export function evolutionOrders(runtimeRows) {
  const sequences = new Map(), spaces = new Map()
  for (const row of runtimeRows) {
    collect(sequences, JSON.stringify([row.pts,row.states]), row)
    collect(spaces, row.domain ?? 'unknown', row)
  }
  const orderedSequences = [...sequences.values()]
  const byDomain = rotate([...spaces.values()].map(spread))
  const byEvidence = [...runtimeRows].sort((a,b) => b.shared-a.shared || a.pts[0]-b.pts[0] ||
    a.sequence_id.localeCompare(b.sequence_id))
  return {orders: {endpoint_sequence: spread(orderedSequences).map(v => v[0]),
    support_domain: byDomain, recorded_support: byEvidence},
    endpoint_bundles: orderedSequences.map(group => group.map(row => row.sequence_id)),
    domain_memberships: [...spaces.entries()].map(([key, rows]) => [key, rows.map(v => v.sequence_id)])}
}

export function intervals(manifest, parts) {
  const duration = manifest.end - manifest.start
  return Array.from({length: parts}, (_, i) => ({
    start: manifest.start + duration * i / parts,
    end: manifest.start + duration * (i + 1) / parts,
  }))
}

export function take(primary, fallback, n, banned = []) {
  const ignored = new Set(banned)
  return distinct([...primary, ...fallback]).filter(p => !ignored.has(p)).slice(0, n)
}
