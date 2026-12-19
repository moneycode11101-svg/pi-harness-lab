import assert from 'node:assert/strict'
import {make} from './stage7.mjs'
import {preambles} from './stage2.mjs'
import {sha} from './probe.mjs'
export function minimal(seed) {
 const a=make(seed,'annotated')
 a.policy='bare'
 for(const t of a.tasks) {
  if(t.turn>1&&t.added>0) {
   const b=t.prompt.replace(/^추가 기록 \(이전 기록도 유지\)\n/,'')
   assert.notEqual(b,t.prompt)
   t.prompt=b
   t.sha256=sha(b)
  }
 }
 return a
}
export function experiment(){
 const train=985641, hold=210789
 const arms={'native-retest':minimal(train),'native-bare':minimal(hold),'native-full':make(hold,'full')}
 return {stage:8,order:Object.keys(arms),model:'gpt-6.3-astra',effort:'low',preambles,arms}
}
