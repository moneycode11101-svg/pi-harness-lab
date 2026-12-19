import {plan,sha}from './probe.mjs'
import {preambles}from './stage2.mjs'
import assert from 'node:assert/strict'
export function annotate(set){
 const r=structuredClone(set)
 for(const t of r.tasks){
   if(t.turn===1||!t.added)continue
   const q=t.prompt.replace('Ledger rows:', 'Additional rows (keep earlier rows):')
   assert.notEqual(q,t.prompt)
   t.prompt=q;t.sha256=sha(q)
 }
 return r
}
export function experiment(){
 const seeds=[704963,832271]
 const [a,b]=seeds.map(s=>plan(s,'site'))
 const arms={'native-a0':a,'native-a1':annotate(a),'native-b1':annotate(b),'native-b0':b}
 return {stage:6,model:'gpt-6.3-astra',effort:'low',preambles,order:Object.keys(arms),arms}
}
