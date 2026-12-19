/** Exercise the pinned Pi session, prompt renderer and read tool with canned messages only. */
import {randomUUID} from 'node:crypto'
import fs from 'node:fs'
import {execFileSync} from 'node:child_process'
import {zstdCompressSync} from 'node:zlib'
import assert from 'node:assert/strict'
import {plan, grade, seal} from './plan.mjs'
import {sources,build} from './bridge.mjs'
import {execute} from './run.mjs'
import {fileURLToPath} from 'node:url'

const root = process.argv[2]
const dir = fs.mkdtempSync(fileURLToPath(new URL('./.mock-',import.meta.url)))
let attempts = 0
globalThis.fetch = () => {attempts++;throw Error('offline')}
process.env.HOME = dir
process.env.PI_OFFLINE = '1'
process.env.PI_SKIP_VERSION_CHECK = '1'
process.env.PI_CODING_AGENT_DIR = dir+'/pi'

async function run() {
  const src = await sources(root)
  const sdk = await import(src.p.sdk+'/dist/index.js')
  const {createFauxCore,fauxAssistantMessage:msg,fauxToolCall} = await import(src.ai+'/index.js')
  const {prepareResponsesPrompt} = await import(src.ai+'/api/openai-responses-shared.js')
  const output = []
  // Local transcript audit. No message content or keys leave this process.
  const keys = new Set()
  const session = async (src, sub, cfg) => {
    const {task,arm} = cfg
    const {workerFile,bridgeFile} = build(src,sub,cfg)
    if (!output.length) execFileSync(process.execPath,['--check',bridgeFile])
    const w = await import(workerFile)
    const runtime = await sdk.ModelRuntime.create({
      credentials:{async read(){},async list(){return []}},modelsPath:null,allowModelNetwork:false,refreshOnCreate:false
    })
    runtime.getAuth = runtime.checkAuth = async () => ({auth:{apiKey:'mock-only'}})
    const fake = createFauxCore({tokensPerSecond:100000})
    let num = 0, fetches = 0
    const tool = (name,args) => fauxToolCall(name,args,{id:'call_'+ ++num+'|fc_'+num})
    const tools = (...calls) => msg(calls,{stopReason:'toolUse'})
    const replies = []
    let previousInput, previousTools, sessionKey
    const wire = []
    if (task !== 'calc' && plan.arms[arm].defer) replies.push(tools(tool('load_tools',{groups:['files']})))
    if (task === 'revision') replies.push(tools(tool('read',{path:'v1.csv'}),tool('read',{path:'v2.csv'})))
    if (task === 'missing') replies.push(tools(tool('read',{path:'R71.csv'})))
    replies.push(msg(plan.tasks[task].expected))
    fake.setResponses(replies)
    // The fake transport accepts only the same compressed bytes as the adapter.
    runtime.streamSimple = async (model,context,opts) => {
      assert.equal(opts.maxTokens,plan.limits.maxOutput)
      assert.equal(opts.maxRetries,0)
      assert.equal(opts.transport,'sse')
      const {input,requestTools} = prepareResponsesPrompt(model,context,new Set(['openai-codex']),{
        ...model.compat,toolOptions:{strict:null,supportsStrictMode:true,supportsOpenAIGrammarTools:true},
        configurationUpdateEffort:'low',effortBaseline:'initial'
      })
      const body = await opts.onPayload({input,tools:requestTools,model:model.id,store:false,stream:true,
        prompt_cache_key:opts.sessionId,tool_choice:'auto',parallel_tool_calls:true,text:{verbosity:'low'},
        include:['reasoning.encrypted_content'],reasoning:{effort:'low',summary:'auto'},
        max_output_tokens:opts.maxTokens},model)
      assert.equal(body.input[0]?.role,'developer')
      assert(!body.instructions)
      assert.equal(typeof opts.sessionId,'string')
      assert(opts.sessionId.length>0)
      if (sessionKey===undefined) {
        sessionKey=opts.sessionId
        assert(!keys.has(sessionKey),'reused mock session')
        keys.add(sessionKey)
      }
      assert.equal(opts.sessionId,sessionKey)
      const transcript=body.input.map(x=>JSON.stringify(x))
      const declarations=JSON.stringify(body.tools ?? [])
      const prefix=previousInput?.every((v,i)=>transcript[i]===v) ?? null
      wire.push({developerFirst:body.input[0]?.role==='developer',
        topLevelTools:body.tools?.length ?? 0,
        additions:body.input.filter(t=>t.type==='additional_tools').length,
        prefixRetained:prefix, firstRetained:previousInput ? transcript[0]===previousInput[0] : null,
        toolListRetained:previousInput ? declarations===previousTools : null})
      previousInput=transcript
      previousTools=declarations
      await opts.fetch('https://chatgpt.com/backend-api/codex/responses',
        {method:'POST',body:zstdCompressSync(Buffer.from(JSON.stringify(body)))})
      const stream = fake.streamSimple(model,context,opts)
      const response = await stream.result()
      const u = response.usage
      await opts.onProviderStreamEvent({type:'response.output_text.delta',delta:'mock'},model)
      await opts.onProviderStreamEvent({type:'response.completed',response:{status:'completed',
        max_output_tokens:opts.maxTokens,usage:{input_tokens:u.input+u.cacheRead+u.cacheWrite,
          input_tokens_details:{cached_tokens:u.cacheRead,cache_write_tokens:u.cacheWrite},
          output_tokens:u.output,total_tokens:u.totalTokens}}},model)
      return stream
    }
    const opt = {cwd:cfg.work,agentDir:sub+'/agent',dir:sub+'/sessions',id:randomUUID(),conversationId:'offline',
      mode:'accept-edits',modelId:plan.model,effort:plan.effort,addDirs:[]}
    fs.mkdirSync(opt.agentDir)
    fs.mkdirSync(opt.dir)
    const seen = []
    const chat = await w.openChat(sdk,runtime,opt,async()=>false,e=>seen.push(e))
    const guarded = runtime.streamSimple.bind(runtime)
    runtime.streamSimple = (m,c,o) => guarded(m,c,{...o,fetch:async () => {fetches++}})
    try {
      chat.begin([])
      await chat.session.prompt(plan.tasks[task].prompt)
      const last = chat.session.messages.at(-1)
      assert.equal(last.stopReason,'stop',last.errorMessage)
      assert.equal(seen.filter(e=>e.type === 'opened').length,1)
      const record = JSON.parse(fs.readFileSync(cfg.file))
      assert(!record.stopped,record.stopped)
      assert.equal(fetches,replies.length)
      assert.equal(record.events.length,replies.length)
      assert(record.events.every(e=>e.sent && e.piMatched))
      assert.equal(seen.filter(e=>e.type === 'metrics').at(-1).metrics.invocations,replies.length)
      const score = grade(task,last.content.find(c=>c.type==='text').text,record.tools)
      assert(score.strict,JSON.stringify(record.tools))
      output.push({task,arm,bytes:record.events.map(e=>e.bytes),tools:record.tools.map(t=>t.name),wire})
      const {model,invocations,lastTurnTokens,piStats:s} = seen.filter(e=>e.type === 'metrics').at(-1).metrics
      return {bindings:1,instance:1,denied:0,ms:1,code:0,answer:last.content.find(c=>c.type==='text').text,
        metrics:{calls:invocations,model,net:lastTurnTokens,fresh:s.input+s.cacheWrite,cache:s.cacheRead,
          out:s.output,tools:s.toolCalls,failures:s.toolErrors,compactions:s.compactions}}
    } finally {
      chat.session.dispose()
    }
  }
  const args = {root:dir,lock:dir+'/lock.json',out:dir+'/result.json',sessions:1}
  fs.writeFileSync(args.lock,JSON.stringify({seal,predictions:['mock-only']}))
  const step = () => execute(args,session,async () => src)
  assert.equal((await step()).stop,'session-limit')
  await assert.rejects(step,/ledger exists/)
  args.resume = true
  args.sessions = 11
  fs.writeFileSync(args.out+'.pause','')
  assert.equal((await step()).stop,'paused')
  fs.unlinkSync(args.out+'.pause')
  const completed = await step()
  assert(completed.complete && completed.rows.every(r=>r.valid && r.strict))
  assert.equal(completed.amount.n,24)
  assert.equal((await step()).rows.length,12)
  assert.equal(output.length,12)
  assert.equal(attempts,0)
  assert.equal(keys.size,12)
  console.log(JSON.stringify({mode:'mock',network:attempts,distinctSyntheticSessions:keys.size,rows:output}))
}
try { await run() }
finally {
  for (const name of Object.keys(plan.tasks)) {
    const work = dir+'/hw-study-'+seal.slice(0,12)+'/'+name
    if (fs.existsSync(work)) fs.chmodSync(work,0o700)
  }
  fs.rmSync(dir,{recursive:true,force:true})
}
