/** Patch only private copies of the frozen study worker and bridge. */
import fs from 'node:fs'
import path from 'node:path'
import {createRequire} from 'node:module'
import {spawn} from 'node:child_process'
import assert from 'node:assert/strict'
import {once} from 'node:events'
import {initial, plan, sha} from './plan.mjs'
import {checkFixtures} from './guard.mjs'

const pin = (file, hash) => {
  const data = fs.readFileSync(file,'utf8')
  assert.equal(sha(data),hash,'frozen source changed: '+path.basename(file))
  return data
}

export async function sources(root) {
  assert(/^\/private\/tmp\/agy-tbench\.[a-zA-Z0-9]+$/.test(root) && fs.realpathSync(root) === root)
  const pins = plan.pins
  pin(root+'/paths.mjs', pins.paths)
  const p = await import(root+'/paths.mjs')
  assert(p.root === root && p.model === plan.model && p.effort === plan.effort)
  const ai = p.sdk+'/node_modules/@earendil-works/pi-ai/dist'
  pin(p.sdk+'/dist/core/sdk.js',pins.sdkEntry)
  pin(p.sdk+'/dist/core/model-runtime.js',pins.modelRuntime)
  pin(ai+'/api/openai-codex-responses.js',pins.adapter)
  pin(ai+'/api/openai-responses-shared.js',pins.renderer)
  pin(ai+'/api/simple-options.js',pins.options)
  const models = JSON.parse(pin(ai+'/providers/data/openai-codex.json',pins.models))
  const model = models['openai-codex-responses']['chat:'+plan.model]
  assert(model.maxTokens >= plan.limits.maxOutput && model.compat.supportsMaxOutputTokens !== false)
  assert.equal(JSON.parse(fs.readFileSync(p.sdk+'/package.json')).version,plan.sdk)
  const base = root+'/long/pi'
  return {p,ai,worker:pin(base+'/pi-worker.mjs',pins.worker),bridge:pin(base+'/pi-bridge.cjs',pins.bridge)}
}

const replace = (src, old, next) => {
  assert.equal(src.split(old).length,2,'isolated patch target missing or duplicated')
  return src.replace(old,() => next)
}

export function build(src, dir, cfg) {
  const workerFile = dir+'/pi-worker.mjs', bridgeFile = dir+'/pi-bridge.cjs'
  const settings = plan.arms[cfg.arm]
  let s = src.worker
  s = replace(s,'const groups = toolGroups(mode, !!mediaEntry, audio, modeTools, mediaRuntime?.official);',
    'const groups = {files:["read"]};')
  s = replace(s,'const router = routerDefinition(groups);\n  const deferred = deferredPrompt(groups);',
    'const router = {...routerDefinition(groups),description:'+JSON.stringify(plan.router)+'};\n  const deferred = deferredPrompt(groups);')
  s = replace(s,'for (const tool of [...modeTools, ...resources, memory.tool, ...mediaRuntime?.tools ?? []]) pi.registerTool(tool);','')
  s = replace(s,'active = sessionTools(groups, session.messages);','active = new Set('+JSON.stringify(initial(cfg.arm))+');')
  s = replace(s,'modeInstructions(plan)\n        ].filter(Boolean)',
    'modeInstructions(plan),'+JSON.stringify(settings.check ? plan.checkLine : '')+'\n        ].filter(Boolean)')
  s = replace(s,'mediaEntry = message.media;', 'mediaEntry = undefined;')
  s = replace(s,'if (!active.has(event.toolName)) return { block: true, reason: "Load the tool first." };',
    'if (!active.has(event.toolName) || !(event.toolName === "load_tools" || event.toolName === "read" && hw.canRead(event.input?.path))) return {block:true,reason:"Only the active synthetic fixture tools are permitted."};')
  s = replace(s,'const review = plan.reviewers && createReview(',
    'if (file || addDirs.length || clock || plan.reviewers) throw Error("workspace");\n  hw.bind(modelRuntime,id);\n  const review = plan.reviewers && createReview(')
  s = replace(s,'session.subscribe((event) => {','session.subscribe((event) => {\n      hw.observe(event);')
  s = replace(s,'transport: "auto", cacheWarming: "off"', 'transport: "sse", compaction: {enabled:false}, cacheWarming: "off"')
  s = 'import {recorder} from '+JSON.stringify(new URL('./guard.mjs',import.meta.url).href)+';\n'+
      'const hw = recorder('+JSON.stringify(cfg)+');\n'+s
  let b = replace(src.bridge,JSON.stringify(src.p.root+'/long/pi/pi-worker.mjs'),JSON.stringify(workerFile))
  b = replace(b,'if (!pi.sdk || !pi.node || !pi.media || !pi.ffmpeg) throw Error();',
    'if (pi.sdk !== '+JSON.stringify(src.p.sdk+'/dist/index.js')+' || !pi.node) throw Error();')
  // One provider binding per session. No other worker may reuse that session's reserve.
  b = replace(b,'instance++;\n      const child =','if (++instance !== 1) throw Error();\n      const child =')
  for (const [name,code] of [[workerFile,s],[bridgeFile,b]]) {
    fs.writeFileSync(name,code,{mode:0o400,flag:'wx'})
    pin(name,sha(code))
  }
  return {workerFile,bridgeFile,workerHash:sha(s),bridgeHash:sha(b)}
}

export function fixtures(task, dir) {
  if (!fs.existsSync(dir)) {
    fs.mkdirSync(dir,{mode:0o700})
    for (const [name,content] of Object.entries(plan.tasks[task].files)) {
      fs.writeFileSync(path.join(dir,name),content,{mode:0o400,flag:'wx'})
    }
    fs.chmodSync(dir,0o500)
  }
  assert(checkFixtures(task,dir),'fixture-integrity')
}

function wait(child, expected, ms) {
  return new Promise((resolve,reject) => {
    const end = (err,value) => {
      clearTimeout(timer)
      child.off('message',receive)
      child.off('exit',fail)
      child.off('error',fail)
      if (err) reject(Error(err))
      else resolve(value)
    }
    const fail = () => end('bridge-exit')
    function receive(m) {
      if (m.type === 'refused') return end('bridge-refused')
      if (m.type === expected) end(null,m)
    }
    const timer = setTimeout(() => end('bridge-timeout'),ms)
    child.on('message',receive).on('exit',fail).on('error',fail)
  })
}

// The parent receives only Pi metrics and text from this same isolated bridge.
// Worker checkpoints contain counters and fixture line numbers, never messages.
export async function live(src, dir, cfg, id) {
  const {p} = src
  const artifacts = build(src,dir,cfg)
  const scratch = p.dir(dir+'/ui')
  assert(!fs.existsSync(p.root+'/home/'+id),'workspace reused')
  const env = p.workspaceEnv(cfg.work,id)
  const electron = createRequire(p.root+'/paths.mjs')('electron')
  const child = spawn(electron,[artifacts.bridgeFile,'--user-data-dir='+scratch,'--disable-background-networking'],{
    cwd:scratch,env:{HOME:p.home,PATH:process.env.PATH,TMPDIR:process.env.TMPDIR,LANG:process.env.LANG},
    stdio:['ignore','ignore','ignore','ipc']
  })
  const result = {answer:'',ms:null,instance:null,bindings:0,denied:0,code:null,metrics:null,
    reason:null,workerHash:artifacts.workerHash,bridgeHash:artifacts.bridgeHash}
  child.on('error',()=>{})
  child.on('message',m => {
    if (m.type === 'permission_request') {
      result.denied++
      child.send({type:'answer',req:m.req,ok:false})
    }
    if (m.type === 'bound') {result.instance=m.instance;result.bindings++}
    if (m.type === 'text') result.answer += m.delta
    if (m.type === 'ended') result.reason = m.reason
    if (m.type === 'metrics') result.metrics = {calls:m.n,model:m.model,net:m.turnNet,
      fresh:m.stats.input+m.stats.cacheWrite,cache:m.stats.cacheRead,out:m.stats.output,
      tools:m.stats.toolCalls,failures:m.stats.toolErrors,compactions:m.stats.compactions}
  })
  try {
    assert.equal((await wait(child,'ready',30000)).version,plan.sdk)
    const prepared = wait(child,'prepared',35000)
    child.send({type:'prepare',env,model:plan.model,effort:plan.effort})
    await prepared
    pin(artifacts.workerFile,artifacts.workerHash)
    if (fs.existsSync(cfg.pause)) throw Error('paused')
    const start = performance.now()
    const done = wait(child,'done',plan.limits.timeoutMs)
    child.send({type:'send',prompt:plan.tasks[cfg.task].prompt})
    result.code = (await done).code
    result.ms = Math.round(performance.now()-start)
    assert(checkFixtures(cfg.task,cfg.work),'fixture-integrity')
    return result
  } finally {
    if (child.connected) child.send({type:'close'})
    if (child.exitCode === null && child.signalCode === null) {
      try { await once(child,'exit',{signal:AbortSignal.timeout(5000)}) }
      catch { child.kill() }
    }
  }
}
