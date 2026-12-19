/** Cross-check mock prefix shape with paid *counters*. Never save a key, message, or hash of individual text. */
import {strict as assert} from 'node:assert'
import {readFileSync, writeFileSync} from 'node:fs'
import {plan, sha} from './live/plan.mjs'
const [mockFile,ledgerFile,destination]=process.argv.slice(2)
const nums=JSON.parse(readFileSync(new URL('./results/feedback_input.json',import.meta.url)))
const raw=readFileSync(ledgerFile)
assert.equal(sha(raw),nums.source)
const live=JSON.parse(raw)
const mock=JSON.parse(readFileSync(mockFile,'utf8').trim().split('\n').at(-1))
assert.equal(mock.mode,'mock')
assert.equal(mock.network,0)
assert.equal(mock.distinctSyntheticSessions,12)
const tasks=Object.keys(plan.tasks), arms=Object.keys(plan.arms)
assert.equal(mock.rows.length,12)
assert.equal(live.rows.length,12)
const seen=new Set()
let previous=0, additions=0, iterations=0
const result=mock.rows.map((row,i)=>{
  const real=live.rows[i], numbers=nums.rows[i]
  const task=tasks.indexOf(row.task), arm=arms.indexOf(row.arm)
  assert(task>=0 && arm>=0)
  assert(!seen.has(task*4+arm))
  seen.add(task*4+arm)
  assert.equal(task,numbers.task)
  assert.equal(arm,numbers.arm)
  assert.equal(real.task,row.task)
  assert.equal(real.arm,row.arm)
  assert.equal(row.wire.length,numbers.events.length)
  assert.equal(row.wire.length,real.events.length)
  const shape=row.wire.map((x,j)=>{
    assert(x.developerFirst)
    assert.equal(x.topLevelTools,0)
    if (j) {
      previous++
      assert(x.prefixRetained && x.firstRetained && x.toolListRetained)
    }
    if (j && x.additions>row.wire[j-1].additions) additions++
    return x.additions
  })
  // Full-system hash covers *all* developer items, including additions.
  // That hash cannot tell us if the first item changed in a real request.
  const paid=real.events.map((e,j)=>{
    const prior=real.events[j-1]
    const measured=numbers.events[j]
    iterations++
    assert.equal(e.cache,measured.cache)
    assert.equal(e.input,measured.cache+measured.fresh)
    const schemaChanged=prior ? prior.schemaHash!==e.schemaHash : null
    const systemSetChanged=prior ? prior.systemHash!==e.systemHash : null
    assert.equal(schemaChanged,j ? shape[j]>shape[j-1] : null)
    return {input:e.input,cache:e.cache,schemaChanged,systemSetChanged}
  })
  return {task,arm,paid,mockDeclarationGroups:shape}
})
assert.equal(previous,12)
assert.equal(additions,4)
assert.equal(iterations,24)
const out={
  mock:{network:0,distinctSessions:seen.size,firstDeveloper:iterations,fullPrefixUnchanged:previous,
    toolAppends:additions,rootDeclarations:0,implementation:'pinned SDK prepareResponsesPrompt with simulated replies'},
  paid:{source:nums.source,previousItemIdentityAvailable:false,sessionKeyRecorded:false},
  notes:'Mock compares serialized input items only. Paid columns are counters and change flags. No endpoint inference.',
  rows:result
}
console.log(JSON.stringify(out.mock))
writeFileSync(destination,JSON.stringify(out,null,2)+'\n',{flag:'wx'})
