/** Prospective estimates, not usage limits. This generator never inspects any answer. */
import fs from 'node:fs'
import { createHash } from 'node:crypto'
import { fileURLToPath } from 'node:url'
import { plan, seal } from './live/plan.mjs'

const fingerprint = buf => createHash('sha256').update(buf).digest('hex')
const src = fs.readFileSync(new URL('../numeric.json',import.meta.url))
const historical = JSON.parse(src).short
const first = (suite,arm) => historical[suite][arm][0].events[0][0]
const suites = ['bbh','files']
const avg = xs => Math.round(xs.reduce((a,b)=>a+b,0) / xs.length)
const core = avg(suites.map(k=>first(k,'base2')))
const tool = avg(suites.map(k=>(first(k,'base5')-first(k,'base2'))/3))
const checkTokens = Math.ceil(Buffer.byteLength(plan.checkLine)/4)

export function forecast() {
  const predictions = {}
  for (const task of Object.keys(plan.tasks)) {
    const needRead = task !== 'calc'
    const reads = task === 'revision' ? 2 : +needRead
    const plain = {}
    for (const [name,{defer,check}] of Object.entries(plan.arms)) {
      const load = +(defer && needRead)
      const firstInput = core - (defer ? tool : 0) + (check ? checkTokens : 0)
      // Estimated first subsequent input cost, never a claim about a provider boundary.
      const cold = needRead && firstInput < 1027 ? firstInput - 3 : 0
      const service = 112*reads + (tool+90)*load + 9 + (task==='revision'?28:0)
      const net = firstInput + cold + service
      plain[name] = {net, firstInput, min:Math.max(0,firstInput+service-350), max:net+450,
        calls:1+load+(reads>0?1:0), tools:reads+load, loads:load, reads,
        expectedMiss:task==='missing'?1:0, strict:true, evidence:needRead?true:null}
    }
    const rank=Object.keys(plain).sort((a,b)=>plain[a].net-plain[b].net)
    predictions[task]={byArm:plain,rank,nominal:rank[0],conservative:'base'}
  }
  return {seal,version:1,inputs:{archiveSHA256:fingerprint(src),
    generatorSHA256:fingerprint(fs.readFileSync(fileURLToPath(import.meta.url))),core,tool,checkTokens},
    estimand:'new input plus output, all calls of one independent synthetic task',
    caveat:'wide scenario band, not a confidence interval. Nominal winner for audit only. Keep base on overlap.',
    split:'development',predictions}
}
if(process.argv[1]===fileURLToPath(import.meta.url)) {
  const raw=JSON.stringify(forecast(),null,2)+'\n'
  if (process.argv[2]) fs.writeFileSync(process.argv[2],raw,{flag:'wx',mode:0o600})
  else process.stdout.write(raw)
}
