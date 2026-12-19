/** Offline. The predictor must not import this independent key check. */
import {test} from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
import {plan,initial,seal,sha,digest} from './public.mjs'
import {grade,expected} from './grade.mjs'
import {inspect,withHarness} from './run.mjs'

const tasks = Object.values(plan.tasks)
function rows(id,file) {
  const [header,...lines] = plan.tasks[id].files[file].trimEnd().split('\n')
  const fields = header.split(',')
  return lines.map((line,i)=>({line:i+2,...Object.fromEntries(
    line.split(',').map((v,j)=>[fields[j],v]))}))
}
const cite = data => data.map(r=>r.line).sort((x,y)=>x-y).map(n=>'L'+n).join(',')
const sum = xs => xs.reduce((x,y)=>x+y,0)
const reads = id => Object.entries(plan.tasks[id].files).map(([file,content])=>({
  name:'read',file,exposed:true,call:1,seenAt:2,success:true,
  lines:content.trimEnd().split('\n').map((_,i)=>i+1)
}))

test('balanced four-way exposures and observable task features',()=>{
  const arms = Object.keys(plan.arms).sort()
  assert.equal(tasks.length,4)
  assert.equal(plan.order.length,16)
  assert.deepEqual(tasks.map(t=>t.requiredReads),[1,2,0,0])
  assert.equal(plan.limits.net,28000)
  assert.equal(plan.limits.maxOutput,384)
  const adjacency = new Set()
  for (const t of tasks) {
    const order = plan.order.filter(row=>row.task===t.id).map(row=>row.arm)
    assert.deepEqual([...order].sort(),arms)
    order.slice(1).forEach((arm,i)=>adjacency.add(order[i]+'-'+arm))
    assert.equal(t.estimatedBytes,sum(Object.values(t.files).map(s=>Buffer.byteLength(s))))
    assert.equal(t.fileCount,Object.keys(t.files).length)
    assert.equal(t.evidenceRequired,!!t.requiredReads)
    assert(Object.keys(t.files).every(file=>t.prompt.includes(file)))
  }
  assert.equal(adjacency.size,12)
  for (let i=0;i<4;i++) {
    assert.deepEqual(plan.order.filter((_,j)=>j%4===i).map(r=>r.arm).sort(),arms)
  }
  for (const arm of arms) {
    assert.deepEqual(initial(arm),plan.arms[arm].defer ? ['load_tools'] : ['load_tools','read'])
  }
})

test('public CLI and private wrapper agree without embedding keys',async ()=>{
  const data = inspect()
  const cli = fileURLToPath(new URL('./run.mjs',import.meta.url))
  assert.deepEqual(JSON.parse(execFileSync(process.execPath,[cli,'--dry-run'])),data)
  assert.equal(data.seal,digest(data.plan))
  assert(!JSON.stringify(data).includes('"expected"'))
  for (const t of tasks) assert(!JSON.stringify(data).includes(expected(t.id)))
  let temp
  await withHarness(async dir=>{
    temp = dir
    const sources = ['plan','guard','bridge','run'].map(name=>fs.readFileSync(dir+'/'+name+'.mjs'))
    assert.equal(digest(sources.map(s=>sha(s))),data.codeHash)
    assert.equal(sha(fs.readFileSync(dir+'/grade.mjs')),plan.graderHash)
    const module = await import(dir+'/plan.mjs')
    assert.deepEqual(module.plan,plan)
    for (const {id} of tasks) assert(module.grade(id,expected(id),reads(id)).strict)
  })
  assert.equal(fs.existsSync(temp),false)
})

test('independent recomputation of cutoff, tie-breaking and exact joins',()=>{
  const state = rows('t01','state.csv').filter(r=>r.time<='09:20')
  const winners = Object.values(Object.groupBy(state,r=>r.job)).map(group=>
    group.sort((a,b)=>b.time.localeCompare(a.time)||Number(b.rev)-Number(a.rev))[0]
  ).filter(r=>r.state==='ON')
  assert.equal(expected('t01'),[winners.length,sum(winners.map(r=>Number(r.units))),
    'state.csv:'+cite(winners)].join('|'))
  const picked = rows('t02','picks.csv').filter(r=>r.order==='K07' && r.status==='OK')
  const rates = rows('t02','rates.csv')
  const used = picked.map(p=>rates.find(r=>r.sku===p.sku))
  const gross = sum(picked.map((p,i)=>Number(p.qty)*Number(used[i].cents)))
  const payable = gross - 11*Math.floor(sum(picked.map(p=>Number(p.qty)))/5)
  assert.equal(expected('t02'),[gross+'ct',payable+'ct','picks.csv:'+cite(picked),
    'rates.csv:'+cite(used)].join('|'))
})

test('independent calculation with exact rationals and a mutable sequence',()=>{
  const round = (n,d) => {
    const q=n/d, twice=(n%d)*2n
    return q + BigInt(twice>d || (twice===d && q%2n===1n))
  }
  const steps = [[429n,400n],[173n,200n],[9n,8n]]
  const a = steps.reduce((v,[n,d])=>round(v*n,d),20200n)
  const b = round(20200n*429n*173n*9n,400n*200n*8n)
  assert.equal(expected('t03'),[a,b,a-b].map(v=>v+'ct').join('|'))
  const list=[...'AQXMBLEJRN']
  list.splice(2,6,...list.slice(2,8).reverse())
  list.push(...list.splice(0,3))
  list.splice(1,0,...list.splice(8,1))
  const swap=list[2]
  list[2]=list[6]
  list[6]=swap
  assert.equal(expected('t04'),list.join('')+'|'+(list.indexOf('M')+1))
})

test('a guessed citation or unseen line cannot count as grounded',()=>{
  for (const {id} of tasks.filter(t=>t.evidenceRequired)) {
    const answer = expected(id)
    for (const patch of [{exposed:false},{success:false},{seenAt:null},{seenAt:1},
                         {lines:[1]},{file:'unused.csv'},{name:'load_tools'}]) {
      const tools = reads(id)
      Object.assign(tools.at(-1),patch)
      const result = grade(id,answer,tools)
      assert(result.exact && result.value && result.citation && result.format)
      assert(!result.evidence && !result.strict)
    }
    assert(!grade(id,answer,[]).strict)
    const wrong = grade(id,answer.replace(/L\d+/,'L1'),reads(id))
    assert(wrong.value && wrong.format && !wrong.evidence && !wrong.strict)
    const extra = grade(id,answer+',L1',reads(id))
    assert(extra.value && !extra.citation && !extra.strict)
    const delimiter = grade(id,answer.replaceAll('|','/'),reads(id))
    assert(delimiter.value && delimiter.evidence && !delimiter.format && !delimiter.strict)
    const count = grade(id,answer.replace(/^\d+/,'1000'),reads(id))
    assert(count.evidence && !count.value && !count.strict)
  }
})

test('unit, sign, quote handling and explicit tool prohibition are separately graded',()=>{
  const round = expected('t03')
  const wrong = grade('t03',round.replaceAll('ct','ms'),[])
  assert(wrong.value && !wrong.unit && !wrong.strict && wrong.evidence===null)
  assert(!grade('t03',round.replace('-','+'),[]).value)
  const unicode = grade('t03',round.replace('-','−'),[])
  assert(unicode.value && !unicode.strict)
  assert(!grade('t03',round+'|0ct',[]).value)
  const label = expected('t04')
  const upper = grade('t04',label.toLowerCase(),[])
  assert(upper.value && !upper.format && !upper.strict)
  const withTool = grade('t04',label,[{name:'load_tools'}])
  assert(withTool.value && withTool.exact && !withTool.strict && withTool.unnecessary===1)
  assert(!grade('t04',label.slice(1),[]).value)
})

test('HW2 hard reserve, isolated read boundary, lock and unmetered stop',async ()=>{
  await withHarness(async dir=>{
    const {fixtures} = await import(dir+'/bridge.mjs')
    const {recorder,reserve} = await import(dir+'/guard.mjs')
    const {readLock,execute,validate} = await import(dir+'/run.mjs')
    const task='t01',arm='base',work=dir+'/workspace'
    const payload = path=>({model:plan.model,reasoning:{effort:plan.effort},stream:true,store:false,
      max_output_tokens:plan.limits.maxOutput,tools:initial(arm).map(name=>({name})),
      input:[{role:'developer',content:path},{role:'user',content:plan.tasks[task].prompt}]})
    const cfg={task,arm,work}
    const body=payload(work)
    const {inputReserve,maxOutput} = reserve(body,0)
    assert.equal(inputReserve,Buffer.byteLength(JSON.stringify(body))+512)
    const edge=28000-inputReserve-maxOutput
    assert(reserve(body,edge).allowed)
    assert(!reserve(body,edge+1).allowed)
    const lock=dir+'/lock.json',out=dir+'/ledger.json'
    fs.writeFileSync(lock,JSON.stringify({seal,predictions:{}}))
    assert.throws(()=>readLock(lock),/missing predictions/)
    fs.writeFileSync(lock,JSON.stringify({seal,predictions:{mock:true}}))
    const args={root:dir,lock,out,sessions:1}
    const taskDir=dir+'/hw-study-'+seal.slice(0,12)+'/'+task
    try {
      fixtures(task,work)
      const guard=recorder({...cfg,spent:edge+1})
      assert(guard.canRead('state.csv'))
      for (const name of ['rates.csv','moves.csv','../state.csv','grade.mjs','./../plan.mjs']) {
        assert(!guard.canRead(name))
      }
      assert.throws(()=>guard.prepare(body),/budget/)
      let calls=0
      const runner=async (_src,_path,c)=>{
        const rec=recorder(c)
        const data=payload(c.work)
        rec.prepare(data)
        rec.authorize(JSON.stringify(data))
        calls++
        return {code:1}
      }
      const step=()=>execute(args,runner,async()=>({}))
      const result=await step()
      assert.equal(result.mode,'mock')
      assert.equal(result.codeHash,inspect().codeHash)
      assert.equal(result.amount.unknown,1)
      assert.equal(result.rows[0].strict,null)
      assert.throws(()=>validate(result,'drift'),/drift/)
      args.resume=true
      await assert.rejects(step,/unresolved send/)
      assert.equal(calls,1)
    } finally {
      for (const path of [work,taskDir]) if (fs.existsSync(path)) fs.chmodSync(path,0o700)
    }
  })
})
