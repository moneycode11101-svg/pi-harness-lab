import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import {parseArgs} from 'node:util'
import {fileURLToPath} from 'node:url'
import {plan,seal,grade,initial,sha,digest} from './plan.mjs'
import {saveJSON} from './guard.mjs'
import {fixtures,live,sources} from './bridge.mjs'

const codeHash = () => digest(['plan','guard','bridge','run'].map(name =>
  sha(fs.readFileSync(new URL('./'+name+'.mjs',import.meta.url)))))
const now = () => new Date().toISOString()
const read = file => JSON.parse(fs.readFileSync(file))
const count = x => Number.isSafeInteger(x) && x >= 0
const scoreFields = ['strict','exact','value','format','unit','citation','evidence','substituted','unnecessary']

export function amount(events) {
  const sent = events.filter(e=>e.sent)
  const known = sent.filter(e=>e.metered)
  const sum = key => known.reduce((s,e)=>s+e[key],0)
  const fresh=sum('fresh'), cache=sum('cache'), out=sum('out')
  return {n:sent.length,unknown:sent.length-known.length,fresh,cache,out,net:fresh+out,all:fresh+cache+out,
    write:known.length && known.every(e=>e.write != null) ? sum('write') : null}
}
const phases = events => Object.fromEntries(['initial','followup'].map(phase => [
  phase,amount(events.filter(e => e.phase === phase))
]))

export function summarize(trace, result, resumed=false) {
  const {task,arm,events,tools,blocked,stopped} = trace
  const totals = amount(events), first = events[0], metrics = result.metrics
  const valid = !stopped && result.code === 0 && !result.reason && result.bindings === 1 &&
    result.instance === 1 && result.denied === 0 && totals.n > 0 && !totals.unknown &&
    events.every(e=>e.sent && e.piMatched && e.completion === 'completed') &&
    events.at(-1).stop === 'stop' && tools.every(t=>typeof t.success === 'boolean') &&
    metrics?.model === plan.model && metrics.compactions === 0 &&
    metrics.calls === totals.n && ['fresh','cache','out','net'].every(k=>metrics[k] === totals[k]) &&
    metrics.tools === tools.length && metrics.failures === tools.filter(t=>!t.success).length
  const answer = result.answer ?? ''
  return {task,arm,resumed,status:valid ? 'completed' : stopped ?? result.reason ??
      (totals.unknown ? 'unmetered' : events.at(-1)?.stop === 'length' ? 'truncated' : 'invalid'),
    valid,answer,replyHash:sha(answer),promptHash:sha(plan.tasks[task].prompt),
    ...(valid ? grade(task,answer,tools) : Object.fromEntries(scoreFields.map(k=>[k,null]))),
    calls:totals.n,...totals,byPhase:phases(events),initialCache:first?.cache ?? null,
    firstTokenMs:first?.firstTokenMs ?? null,ms:result.ms ?? null,events,tools,
    requests:tools.length,successes:tools.filter(t=>t.success).length,failures:tools.filter(t=>t.success===false).length,
    retries:tools.filter(t=>t.retry).length,metrics:metrics ?? null,bindings:result.bindings ?? 0,
    instance:result.instance ?? null,denied:result.denied ?? null,
    workerHash:result.workerHash,bridgeHash:result.bridgeHash,blocked}
}

export function validate(data,lockHash) {
  assert(data.seal === seal && data.lockHash === lockHash,'plan or prediction drift')
  assert(data.model === plan.model && data.effort === plan.effort && data.sdk === plan.sdk)
  assert(data.rows.length <= plan.order.length)
  let spent = 0
  for (const [i,row] of data.rows.entries()) {
    assert.deepEqual({task:row.task,arm:row.arm},plan.order[i])
    assert(row.promptHash === sha(plan.tasks[row.task].prompt) && row.replyHash === sha(row.answer))
    assert(row.events.length <= plan.limits.maxCalls)
    for (const [j,e] of row.events.entries()) {
      assert.equal(e.call,j+1)
      assert.equal(e.phase,j ? 'followup' : 'initial')
      const opened = row.tools.some(t=>t.call<e.call && t.name==='load_tools' && t.success)
      assert.deepEqual(e.names,opened ? plan.tools : initial(row.arm))
      assert.equal(e.spentBefore,spent)
      assert(count(e.bytes) && e.inputReserve === e.bytes+plan.limits.framing)
      assert(e.allowed && e.maxOutput === plan.limits.maxOutput && e.retries === 0)
      assert(spent+e.inputReserve+e.maxOutput <= plan.limits.net)
      if (!e.metered) { assert(!row.valid);continue }
      assert(e.sent && [e.input,e.fresh,e.cache,e.out,e.write ?? 0,e.ms].every(count))
      assert(e.input === e.cache+e.fresh && (e.write ?? 0) <= e.fresh && e.net === e.fresh+e.out)
      assert(e.out <= e.maxOutput && e.input <= e.inputReserve)
      spent += e.net
    }
    if (row.blocked) {
      assert.equal(row.blocked.spentBefore,spent)
      assert(spent+row.blocked.inputReserve+row.blocked.maxOutput > plan.limits.net)
    }
    for (const t of row.tools) {
      assert(t.call >= 1 && t.call <= row.events.length)
      assert.equal(t.exposed,row.events[t.call-1].names.includes(t.name))
      assert(t.seenAt === null || (t.seenAt > t.call && t.seenAt <= row.events.length))
    }
    const rebuilt = summarize({...row,stopped:row.valid ? null : row.status},{...row,code:row.valid ? 0 : 1},row.resumed)
    assert.deepEqual(JSON.parse(JSON.stringify(rebuilt)),row,'inconsistent session')
  }
  const events = data.rows.flatMap(r=>r.events)
  assert.deepEqual(data.amount,amount(events))
  assert.deepEqual(data.byPhase,phases(events))
  assert.equal(spent,data.amount.net)
  assert.equal(data.complete,data.rows.length === plan.order.length && data.rows.every(r=>r.valid))
  return data.amount
}

export function readLock(file) {
  const raw = fs.readFileSync(file)
  const {seal:expected,predictions} = JSON.parse(raw)
  assert.equal(expected,seal,'prediction seal')
  assert(predictions && typeof predictions === 'object' && Object.keys(predictions).length,'missing predictions')
  return sha(raw)
}

// A single private run directory binds a study to one ledger and one lock.
// A pending or unmetered send is never retried or treated as zero-cost.
export async function execute({root,lock,out,resume,sessions}, runner=live,loadSources=sources) {
  const lockHash = readLock(lock)
  const src = await loadSources(root)
  const base = root+'/hw-study-'+seal.slice(0,12)
  const pause = out+'.pause'
  const header = {seal,lockHash,codeHash:codeHash(),out}
  if (!resume) {
    assert(!fs.existsSync(out),'ledger exists; use --resume')
    fs.mkdirSync(base,{mode:0o700})
    fs.writeFileSync(base+'/study.json',JSON.stringify(header),{flag:'wx',mode:0o600})
  }
  assert.deepEqual(read(base+'/study.json'),header,'study path, predictions or implementation changed')
  const mutex = base+'/active'
  fs.writeFileSync(mutex,String(process.pid),{mode:0o600,flag:'wx'})
  const interrupt = () => { if (!fs.existsSync(pause)) fs.writeFileSync(pause,'stop\n',{mode:0o600,flag:'wx'}) }
  process.on('SIGINT',interrupt).on('SIGTERM',interrupt)
  try {
    const data = resume ? read(out) : {mode:runner === live ? 'live' : 'mock',seal,lockHash,codeHash:header.codeHash,model:plan.model,
      effort:plan.effort,sdk:plan.sdk,limits:plan.limits,started:now(),rows:[],amount:amount([]),
      byPhase:phases([]),complete:false,pending:null}
    validate(data,lockHash)
    assert.equal(data.codeHash,header.codeHash)
    assert(!data.pending && !data.amount.unknown,'unresolved send, no automatic replay')
    assert(!data.rows.some(r=>!r.valid && !['paused','call-limit','truncated'].includes(r.status)),
      'stopped on an invalid or unfunded call')
    const save = () => {
      const events = data.rows.flatMap(row=>row.events)
      data.amount = amount(events)
      data.byPhase = phases(events)
      data.complete = data.rows.length === plan.order.length && data.rows.every(r=>r.valid)
      data.updated = now()
      saveJSON(out,data)
    }
    let started = 0
    data.stop = null
    save()
    while (data.rows.length < plan.order.length && started < sessions) {
      if (fs.existsSync(pause)) {data.stop='paused';break}
      if (data.amount.net + plan.limits.framing + plan.limits.maxOutput >= plan.limits.net) {
        data.stop='budget';break
      }
      assert(readLock(lock) === lockHash && codeHash() === header.codeHash,'lock changed')
      const i = data.rows.length
      const {task,arm} = plan.order[i]
      const id = 'hw-'+seal.slice(0,12)+'-'+i
      const work = base+'/'+task
      fixtures(task,work)
      const dir = base+'/'+id
      fs.mkdirSync(dir,{mode:0o700})
      const cfg = {task,arm,work,spent:data.amount.net,file:dir+'/events.json',pause}
      data.pending = {task,arm,started:now()}
      save()
      started++
      let result
      try {
        result = await runner(src,dir,cfg,id)
      } catch (err) {
        if (runner !== live) throw err
        result = {reason:['bridge-refused','bridge-exit','bridge-timeout','paused'].includes(err.message) ?
          err.message : 'local-error'}
      }
      const trace = fs.existsSync(cfg.file) ? read(cfg.file) :
        {task,arm,events:[],tools:[],stopped:result.reason ?? 'no-trace'}
      const row = summarize(trace,result,!!resume && started === 1)
      data.rows.push(row)
      data.pending = null
      data.stop = row.valid ? null : row.status
      save()
      validate(read(out),lockHash)
      console.log(JSON.stringify({task,arm,status:row.status,calls:row.calls,net:row.net,total:data.amount.net}))
      if (!row.valid) break
    }
    if (!data.stop && started >= sessions && data.rows.length < plan.order.length) data.stop = 'session-limit'
    save()
    validate(read(out),lockHash)
    return data
  } finally {
    process.off('SIGINT',interrupt).off('SIGTERM',interrupt)
    fs.unlinkSync(mutex)
  }
}

async function main() {
  const flag={type:'boolean'},str={type:'string'}
  const {values:v} = parseArgs({options:{'dry-run':flag,live:flag,verify:flag,resume:flag,
    root:str,lock:str,out:str,sessions:str}})
  assert.equal([v['dry-run'],v.live,v.verify].filter(Boolean).length,1,'choose --dry-run, --verify or --live')
  if (v['dry-run']) {
    if (v.root) await sources(path.resolve(v.root))
    console.log(JSON.stringify({plan,seal,codeHash:codeHash()}))
    return
  }
  const lock=path.resolve(v.lock),out=path.resolve(v.out)
  if (v.verify) {
    const data = read(out)
    const totals = validate(data,readLock(lock))
    console.log(JSON.stringify({complete:data.complete,stop:data.stop,pending:data.pending,amount:totals,
      codeMatches:data.codeHash === codeHash()}))
    return
  }
  const sessions = Number(v.sessions ?? plan.order.length)
  assert(Number.isSafeInteger(sessions) && sessions > 0 && sessions <= plan.order.length)
  const result = await execute({root:path.resolve(v.root),lock,out,resume:v.resume,sessions})
  console.log(JSON.stringify({complete:result.complete,stop:result.stop,amount:result.amount}))
  if (!result.complete && result.stop !== 'session-limit') process.exitCode = 2
}

if (process.argv[1] && fileURLToPath(import.meta.url) === path.resolve(process.argv[1])) await main()
