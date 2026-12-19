import {plan,fixture,select,sha,hash} from './probe.mjs'
import assert from 'node:assert/strict'
export const preambles={
 native:'You are a coding assistant running inside pi, a coding agent harness. Help users inspect files, run commands, and modify code.',
 history:'Use evidence from the entire conversation. Additional records extend earlier records unless explicitly replaced. Match each requested field to its identifier and version. Check order and format before replying.'
}
export function replay(seed,policy) {
 const p=plan(seed,'site')
 if(policy==='site')return p
 assert.equal(policy,'repeat')
 const {rows,qs}=fixture(seed)
 const tasks=p.tasks.map((t,i)=>{
  let {question,needed}=qs[i]
  const more=select('site',question,rows,new Set())
  assert(needed.every(unit=>more.some(row=>row[0]===unit)))
  const prompt=i?['Ledger rows:\n'+more.map(r=>r.join(',')).join('\n'),question].join('\n'):t.prompt
  return {...t,prompt,added:more.length,sha256:sha(prompt)}
 })
 return {seed,policy,tasks}
}
export function experiment(){
 const seed=832271
 const order=['history-repeat','native-site','history-site','native-repeat']
 const arms=Object.fromEntries(order.map(k=>[k,replay(seed,k.split('-')[1])]))
 return {stage:2,seed,model:'gpt-6.3-astra',effort:'low',preambles,order,arms}
}
