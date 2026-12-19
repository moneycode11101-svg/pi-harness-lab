import fs from 'node:fs'
import assert from 'node:assert/strict'
import {sha} from './probe.mjs'
import {preambles as previous} from './stage3.mjs'
export const preambles={...previous,checks:"Use relevant evidence across turns. Track identifiers, versions, units and state transitions. For quantitative tasks, verify the result against the original constraints and check for a better feasible answer. Follow the requested order and format."}
export function experiment(){
 const bytes=fs.readFileSync(new URL('../blind_stem/cases.json',import.meta.url))
 assert.equal(sha(bytes),'daaef800a884efada3036b7693a297e494ba6df222893d4b716d9ef673dbf9f0')
 const d=JSON.parse(bytes)
 assert.equal(d.length,8)
 const tasks=d.map(({kind,prompt,expected,difficulty},j)=>{
  assert(prompt.length<650&&/^[A-Z0-9/]+$/.test(expected))
  return {turn:j+1,kind,prompt,expected,sha256:sha(prompt),difficulty,allowed:[],added:0,active:0}
 })
 const order=['history-stem','native-stem','checks-stem','brief-stem']
 return {stage:4,order,model:'gpt-6.3-astra',effort:'low',preambles,arms:Object.fromEntries(order.map(k=>[k,{tasks}]))}
}
