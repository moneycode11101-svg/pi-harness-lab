import {test} from 'node:test'
import {fileURLToPath} from 'node:url'
import fs from 'node:fs'
import assert from 'node:assert/strict'
import {plan,seal,initial,grade} from './plan.mjs'
import {fixtures} from './bridge.mjs'
import {reserve,readUsage,recorder,checkFixtures} from './guard.mjs'
import {amount,readLock,execute,validate} from './run.mjs'

function sandbox(t) {
  const dir = fs.mkdtempSync(fileURLToPath(new URL('./.test-',import.meta.url)))
  t.after(()=>{
    for (const base of [dir,dir+'/hw-study-'+seal.slice(0,12)]) {
      for (const name of Object.keys(plan.tasks)) {
        if (fs.existsSync(base+'/'+name)) fs.chmodSync(base+'/'+name,0o700)
      }
    }
    fs.rmSync(dir,{recursive:true,force:true})
  })
  return dir
}
function context(dir,task='calc',arm='base') {
  const work = dir+'/'+task
  fixtures(task,work)
  const cfg = {work,task,arm,spent:0,pause:dir+'/pause'}
  const body = {model:plan.model,reasoning:{effort:plan.effort},stream:true,store:false,
    max_output_tokens:plan.limits.maxOutput,tools:initial(arm).map(name=>({name})),
    input:[{role:'developer',content:work+(plan.arms[arm].check ? plan.checkLine : '')},
      {role:'user',content:plan.tasks[task].prompt}]}
  return {cfg,body}
}

test('plan is paired, prompts are identical within each task',()=>{
  assert.equal(plan.order.length,12)
  for (const task of Object.keys(plan.tasks)) {
    const arms = plan.order.filter(r=>r.task===task).map(r=>r.arm)
    assert.deepEqual(arms.sort(),Object.keys(plan.arms).sort())
  }
  assert.deepEqual(initial('base'),initial('check'))
  assert.deepEqual(initial('both'),initial('defer'))
})

test('value, unit, format and exact delivered evidence are distinct',()=>{
  assert(grade('calc','-27.5ms',[]).strict)
  assert(grade('calc','-27.5000001 ms',[]).value)
  assert(!grade('calc','+27.5ms',[]).value)
  assert(!grade('calc','-27.5s',[]).unit)
  const exact = plan.tasks.revision.expected
  const tools = ['v1.csv','v2.csv'].map((file,i) => ({file,call:1,seenAt:2,name:'read',success:true,lines:[i+3]}))
  assert(!grade('revision',exact,[]).strict)
  assert(grade('revision',exact,tools).strict)
  const wrong = grade('revision',exact.replace('L4','L3'),tools)
  assert(wrong.value && wrong.format && !wrong.evidence && !wrong.strict)
  const delimiter = grade('revision',exact.replaceAll('|','/'),tools)
  assert(delimiter.value && delimiter.evidence && !delimiter.strict && !delimiter.format)
  tools[1].seenAt = null
  assert(!grade('revision',exact,tools).evidence)
  const missing = [{file:'R71.csv',name:'read',call:1,seenAt:2,error:'ENOENT',success:false}]
  assert(grade('missing','MISSING|R71.csv',missing).strict)
  assert(!grade('missing','MISSING|R71.csv',[]).strict)
  assert(grade('missing','33ms|R71.csv',missing).substituted)
  assert(!grade('missing','MISSING|R17.csv',missing).value)
})

test('reserve all UTF-8 bytes, framing and full output before sending, including retries',t=>{
  const {body,cfg} = context(sandbox(t))
  body.extra = '단위'
  const {inputReserve,maxOutput} = reserve(body,0)
  assert.equal(inputReserve,Buffer.byteLength(JSON.stringify(body))+512)
  const edge = plan.limits.net-inputReserve-maxOutput
  assert(reserve(body,edge).allowed)
  assert(!reserve(body,edge+1).allowed)
  assert(!reserve({...body,max_output_tokens:undefined},0).allowed)
  const denied = recorder({...cfg,spent:edge+1})
  assert.throws(()=>denied.prepare(body),/budget/)
  assert.equal(denied.state.events.length,0)
  const rec = recorder({...cfg,spent:edge})
  rec.prepare(body)
  rec.authorize(JSON.stringify(body))
  assert.throws(()=>rec.authorize(JSON.stringify(body)),/unexpected-send/)
  assert.equal(rec.state.events.length,1)
})

test('reject payload changes, unexpected tools, wrong cap, second call with missing usage, pause',t=>{
  const {body,cfg} = context(sandbox(t))
  assert.throws(()=>recorder(cfg).prepare({...body,max_output_tokens:128000}),/wire-mismatch/)
  assert.throws(()=>recorder(cfg).prepare({...body,tools:[{name:'bash'}]}),/context-mismatch/)
  let rec = recorder(cfg)
  rec.prepare(body)
  assert.throws(()=>rec.authorize(JSON.stringify({...body,store:true})),/unexpected-send/)
  rec = recorder(cfg)
  rec.prepare(body)
  rec.authorize(JSON.stringify(body))
  assert.throws(()=>rec.prepare(body),/unfinished-call/)
  fs.writeFileSync(cfg.pause,'')
  assert.throws(()=>recorder(cfg).prepare(body),/paused/)
})

test('restrict reads to this task, including intended missing file, and detect mutation',t=>{
  const {cfg} = context(sandbox(t),'missing')
  const rec = recorder(cfg)
  for (const file of ['R71.csv','./R17.csv',cfg.work+'/R71.csv']) assert(rec.canRead(file))
  for (const file of ['../R71.csv','R71.csv/..','/tmp/R71.csv','v2.csv','~','.',null]) assert(!rec.canRead(file))
  fs.chmodSync(cfg.work+'/R17.csv',0o600)
  assert(!checkFixtures('missing',cfg.work))
  assert(!rec.canRead('R17.csv'))
})

test('unknown cache writes stay null and fresh already includes measured writes',()=>{
  const raw = {input_tokens:100,output_tokens:12,total_tokens:112,input_tokens_details:{cached_tokens:60}}
  const u = readUsage(raw)
  assert.equal(u.write,null)
  assert.equal(u.net,52)
  raw.input_tokens_details.cache_write_tokens=7
  const measured = readUsage(raw)
  assert.equal(measured.write,7)
  assert.equal(measured.net,52)
  assert.equal(readUsage({...raw,total_tokens:111}),null)
  assert.equal(readUsage({...raw,input_tokens_details:{}}),null)
  const a = amount([u,measured].map(e=>({...e,metered:true,sent:true})))
  assert(a.write===null && a.net===104 && a.all===224)
})

test('terminal usage is required even if the SDK would default fields to zero',t=>{
  const {cfg,body} = context(sandbox(t))
  const rec = recorder(cfg)
  rec.prepare(body)
  rec.authorize(JSON.stringify(body))
  assert.throws(()=>rec.streamEvent({type:'response.completed',response:{}}),/missing-usage/)
  assert.equal(amount(rec.state.events).unknown,1)
  assert.throws(()=>rec.prepare(body),/missing-usage/)
})

test('one evidence ledger per study, no replay of an unmetered request',async t=>{
  const root = sandbox(t)
  const args = {root,lock:root+'/lock.json',out:root+'/ledger.json',sessions:2}
  fs.writeFileSync(args.lock,JSON.stringify({seal,predictions:[]}))
  assert.throws(()=>readLock(args.lock),/missing predictions/)
  fs.writeFileSync(args.lock,JSON.stringify({seal,predictions:[1]}))
  let n = 0
  const runner = async (src,dir,cfg) => {
    n++
    const {body} = context(root+'/hw-study-'+seal.slice(0,12))
    const rec = recorder(cfg)
    rec.prepare(body)
    rec.authorize(JSON.stringify(body))
    return {code:1}
  }
  const step = () => execute(args,runner,async()=>({}))
  const data = await step()
  assert.equal(data.amount.unknown,1)
  assert(!data.complete && data.stop==='unmetered')
  assert.throws(()=>validate(data,'changed'),/drift/)
  args.resume=true
  await assert.rejects(step,/unresolved send/)
  assert.equal(n,1)
})

function finish(rec, body, patch={}) {
  rec.prepare(body)
  rec.authorize(JSON.stringify(body))
  rec.streamEvent({type:'response.output_text.delta',delta:'x'})
  rec.streamEvent({type:'response.completed',response:{
    status:'completed',max_output_tokens:plan.limits.maxOutput,
    usage:{input_tokens:600,input_tokens_details:{cached_tokens:500},output_tokens:12,total_tokens:612},...patch}})
  rec.observe({type:'message_end',message:{role:'assistant',stopReason:'stop',content:[],
    usage:{input:100,output:12,cacheRead:500,cacheWrite:0}}})
}

test('a cache hit on the previous request never reduces the next input reserve',t=>{
  const {cfg,body} = context(sandbox(t))
  const {inputReserve,maxOutput} = reserve(body,0)
  const spent = plan.limits.net-inputReserve-maxOutput
  const rec = recorder({...cfg,spent})
  finish(rec,body)
  assert.equal(rec.state.events[0].net,112)
  assert.equal(rec.state.events[0].write,null)
  assert.throws(()=>rec.prepare(body),/budget/)
  assert.equal(rec.state.blocked.spentBefore,spent+112)
  assert.equal(rec.state.events.length,1)
})

test('conflicting output cap, missing or excessive usage blocks further sends',t=>{
  const {cfg,body} = context(sandbox(t))
  for (const patch of [{max_output_tokens:128000},
    {usage:{input_tokens:60000,input_tokens_details:{cached_tokens:60000},output_tokens:7,total_tokens:60007}},
    {usage:{input_tokens:10,input_tokens_details:{cached_tokens:0},output_tokens:385,total_tokens:395}}]) {
    const rec = recorder(cfg)
    assert.throws(()=>finish(rec,body,patch),/reserve-violation/)
    assert.throws(()=>rec.prepare(body),/reserve-violation/)
  }
})

test('reject changed instructions, wrong user context and a sixth provider request',t=>{
  const {cfg,body} = context(sandbox(t),'calc','both')
  assert.throws(()=>recorder(cfg).prepare({...body,input:[...body.input,body.input[1]]}),/context-mismatch/)
  assert.throws(()=>recorder(cfg).prepare({...body,input:[{role:'developer',content:cfg.work},body.input[1]]}),/context-mismatch/)
  const rec = recorder(cfg)
  for (let i=0;i<plan.limits.maxCalls;i++) finish(rec,body)
  assert.throws(()=>rec.prepare(body),/call-limit/)
  assert.equal(amount(rec.state.events).net,plan.limits.maxCalls*112)
})
