import {plan,sha} from './probe.mjs'
import {preambles} from './stage2.mjs'
import assert from 'node:assert/strict'
export function experiment(){
 const seed=531087
 const set=plan(seed,'site')
 const annotated=structuredClone(set)
 for (const t of annotated.tasks){
  if (!t.added||t.turn===1)continue
  const prompt=t.prompt.replace('Ledger rows:', 'Additional rows (keep earlier rows):')
  assert.notEqual(t.prompt,prompt)
  Object.assign(t,{prompt,sha256:sha(prompt)})
 }
 const order=['native-annotated','native-site','native-full','history-site']
 const arms={'native-annotated':annotated,'native-site':set,'native-full':plan(seed,'all'),'history-site':set}
 return {stage:5,seed,model:'gpt-6.3-astra',effort:'low',preambles,order,arms}
}
