/** Restrict the research payload to the predeclared synthetic conditions and integer telemetry. */
import {readFileSync, writeFileSync} from 'node:fs'
import {strict as assert} from 'node:assert'
import {plan, seal, sha, digest, grade} from './live/plan.mjs'
import {validate} from './live/run.mjs'
import {forecast} from './prior.mjs'

const source = readFileSync(process.argv[2])
const input = JSON.parse(source)
const locked = readFileSync(new URL('./results/lock.json', import.meta.url))
const definition = JSON.parse(locked)
assert.deepEqual(definition,forecast())
assert.equal(input.mode,'live')
assert.equal(input.codeHash,digest(['plan','guard','bridge','run'].map(name =>
  sha(readFileSync(new URL('./live/'+name+'.mjs', import.meta.url))))))
assert(input.complete && input.rows.length===12 && !input.pending && !input.stop)
const totals = validate(input,sha(locked))
assert(totals.unknown===0 && totals.net<=plan.limits.net)
const events = ['call','fresh','cache','write','out','ms','firstTokenMs','firstTextMs','bytes','maxOutput','inputReserve','spentBefore']
const arms = Object.keys(plan.arms), tasks=Object.keys(plan.tasks)
const rows=input.rows.map(row=>{
  assert(row.valid && row.bindings===1 && row.denied===0)
  assert(row.events.every(e=>e.sent && e.metered && e.piMatched && e.completion==='completed' &&
    e.capEcho===plan.limits.maxOutput && e.allowed && e.retries===0))
  for(const [k,v] of Object.entries(grade(row.task,row.answer,row.tools))) assert.equal(v,row[k])
  const prior=definition.predictions[row.task].byArm[row.arm]
  return {
    task:tasks.indexOf(row.task),arm:arms.indexOf(row.arm),
    strict:+row.strict,value:+row.value,format:+row.format,
    evidence:row.evidence===null?null:+row.evidence,ms:row.ms,
    events:row.events.map(e=>({...Object.fromEntries(events.map(k=>[k,e[k]])),readVisible:+e.names.includes('read')})),
    tools:row.tools.map(t=>({id:plan.tools.indexOf(t.name),call:t.call,ok:+t.success,retry:+t.retry,
      returned:t.seenAt,exposed:+t.exposed,expectedAbsent:+(t.error==='ENOENT')})),
    prior:{net:prior.net,firstInput:prior.firstInput,min:prior.min,max:prior.max,calls:prior.calls,
      tools:prior.tools,strict:+prior.strict}
  }
})
const out = {protocol:1,plan:seal,source:sha(source),code:input.codeHash,lock:input.lockHash,totals,rows}
writeFileSync(process.argv[3],JSON.stringify(out,null,2)+'\n',{flag:'wx',mode:0o600})
console.log(JSON.stringify({rows:rows.length,totals}))
