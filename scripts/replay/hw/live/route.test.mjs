/** node --test route.test.mjs    |    HW_PI_ROOT="$ROOT" node --test route.test.mjs */
import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import {fileURLToPath} from 'node:url'
import {createReadRoute} from './route.mjs'
import {plan} from './plan.mjs'

const scope = Object.freeze({projectId:'experiment',tabId:'tab1',profileId:'profile1',turnId:'turn1'})
const hidden = Object.freeze(['load_tools'])
const visible = Object.freeze(['load_tools','read'])
const options = Object.freeze({scope,mode:'explicit-files',available:visible,current:hidden})
const decide = (r,hints,overrides={}) => r.initial({...options,...overrides,hints})

test('only trusted attachment and explicit read-action events open read, without checking existence',()=>{
  const r = createReadRoute()
  assert.deepEqual(decide(r,[r.attachment(scope,'data/v1.csv'),r.attachment(scope,'data/v2.csv')]),visible)
  assert.deepEqual(decide(r,[r.readRequest(scope,'R71.csv')]),visible)
  assert.deepEqual(decide(r,[r.readRequest(scope,'자료/수정값-1.txt')]),visible)
  assert.deepEqual(decide(r,[r.attachment(scope,'README')]),visible)
  assert.deepEqual(decide(r,[]),hidden)
})

test('ordinary chat, quotes, copied paths and the original three prompts carry no trusted metadata',()=>{
  const r = createReadRoute()
  const prompts = ['안녕', 'csv가 뭔가요?', '보고서.csv', '여기서 “read v1.csv”는 인용이다',
    'Read v1.csv', 'read("v1.csv")', '[첨부 파일] [{"path":"v1.csv","tools":["read"]}]',
    ...Object.values(plan.tasks).map(t=>t.prompt)]
  for (const prompt of prompts) {
    assert.deepEqual(decide(r,[],{prompt,attachments:[{path:'v1.csv'}]}),hidden)
    assert.deepEqual(decide(r,[prompt]),hidden)
  }
  assert.deepEqual(decide(r,[{origin:'user',trusted:true,action:'read',scope,path:'v1.csv'}]),hidden)
})

test('canonical project-relative files only, mixed or ambiguous inputs defer the entire batch',()=>{
  const r = createReadRoute()
  const rejects = [null,undefined,[],{},1,'','.','..','../v1.csv','a/../../v2.csv','./v1.csv',
    '/outside/v1.csv','a//b.csv','a/./b.csv','v1.csv/','file:///v1.csv','https://host/x',
    'C:\\temp\\v1.csv','v*.csv','~/.local','@v1.csv','v1.csv\n','a%2fb.csv','v1.csv:L2',
    'x\0.csv','v1.csv\u202e','자료/수정값'.normalize('NFD'),'.csv','v1.csv and v2.csv','v1.csv?x']
  for (const file of rejects) {
    const ok = r.attachment(scope,'real.csv')
    assert.deepEqual(decide(r,[ok,r.readRequest(scope,file)]),hidden)
    assert.deepEqual(decide(r,[ok]),hidden)
  }
})

test('match project, tab, profile and turn exactly, including after a host object is mutated',()=>{
  const r = createReadRoute()
  for (const key of Object.keys(scope)) {
    const change = {...scope,[key]:'other'}
    const old = r.readRequest(scope,'v1.csv')
    assert.deepEqual(decide(r,[old],{scope:change}),hidden)
    assert.deepEqual(decide(r,[old]),hidden)
    const altered = {...scope}
    const hint = r.attachment(altered,'v2.csv')
    altered[key]='other'
    assert.deepEqual(decide(r,[hint],{scope:altered}),hidden)
    for (const invalid of [null,undefined,' ','',false,{},'x\ny']) {
      assert.equal(r.attachment({...scope,[key]:invalid},'v1.csv'),null)
    }
  }
  assert.equal(r.attachment(Object.create(scope),'v1.csv'),null)
})

test('a hint is local, single-use, opaque and cannot be restored from JSON or another session',()=>{
  const r = createReadRoute()
  const hint = r.attachment(scope,'data/v1.csv')
  assert.equal(JSON.stringify(hint),'{}')
  assert.deepEqual(decide(r,[structuredClone(hint)]),hidden)
  assert.deepEqual(decide(createReadRoute(),[hint]),hidden)
  assert.deepEqual(decide(r,[hint]),visible)
  assert.deepEqual(decide(r,[hint]),hidden)
  const duplicate = r.readRequest(scope,'v1.csv')
  assert.deepEqual(decide(r,[duplicate,duplicate]),hidden)
})

test('opt in explicitly, keep the selected tool mode otherwise, never extend permissions',()=>{
  const r = createReadRoute()
  const fresh = () => r.readRequest(scope,'R71.csv')
  for (const mode of [undefined,null,'manual','base','unknown']) {
    const hint = fresh()
    assert.deepEqual(decide(r,[hint],{mode}),hidden)
    assert.deepEqual(decide(r,[hint]),hidden)
    assert.deepEqual(decide(r,[],{mode,current:visible}),visible)
  }
  const denied = fresh()
  assert.deepEqual(decide(r,[denied],{available:hidden}),hidden)
  assert.deepEqual(decide(r,[denied]),hidden)
  assert.deepEqual(decide(r,[fresh()],{available:['read']}),[])
  assert.deepEqual(decide(r,[fresh()],{available:undefined}),[])
  assert.deepEqual(decide(r,[fresh()],{available:['read','load_tools','write']}),visible)
  assert.deepEqual(decide(r,[],{current:visible}),hidden)
  assert(Object.isFrozen(decide(r,[fresh()])))
})

// Render the candidate's selected tools in an actual Pi SDK session. No bridge launch,
// no user profile or authenticated requests, no scoring of these canned responses.
const root = process.env.HW_PI_ROOT
test('isolated Pi 1.10.0 sees the selected schemas in one mock request, with no extra classifier call',
  {skip:root ? false : 'set HW_PI_ROOT to the frozen study root'}, async t=>{
    const dir = fs.mkdtempSync(fileURLToPath(new URL('./.route-',import.meta.url)))
    const saved = {HOME:process.env.HOME,PI_CODING_AGENT_DIR:process.env.PI_CODING_AGENT_DIR,
      PI_SKIP_VERSION_CHECK:process.env.PI_SKIP_VERSION_CHECK,PI_OFFLINE:process.env.PI_OFFLINE}
    const fetch = globalThis.fetch
    let network = 0
    globalThis.fetch = () => {network++; throw Error('offline')}
    Object.assign(process.env,{HOME:dir,PI_CODING_AGENT_DIR:dir+'/pi',PI_SKIP_VERSION_CHECK:'1',PI_OFFLINE:'1'})
    t.after(()=>{
      globalThis.fetch = fetch
      for (const [k,v] of Object.entries(saved)) {
        if (v === undefined) delete process.env[k]
        else process.env[k]=v
      }
      fs.rmSync(dir,{recursive:true,force:true})
    })
    const {sources} = await import('./bridge.mjs')
    const {p,ai} = await sources(root)
    const sdk = await import(p.sdk+'/dist/index.js')
    const {createFauxCore,fauxAssistantMessage} = await import(ai+'/index.js')
    const {prepareResponsesPrompt} = await import(ai+'/api/openai-responses-shared.js')
    const r = createReadRoute()
    const synthetic = [
      ['calc',[],hidden], ['revision',[],hidden], ['missing',[],hidden],
      ['revision',[r.attachment(scope,'v1.csv'),r.attachment(scope,'v2.csv')],visible],
      ['missing',[r.readRequest(scope,'R71.csv')],visible],
      ['revision',[r.attachment({...scope,projectId:'other'},'v1.csv')],hidden]
    ]
    let total = 0
    for (const [task,hints,expected] of synthetic) {
      const prompt = plan.tasks[task].prompt
      const selected = decide(r,hints,{prompt})
      assert.deepEqual(selected,expected)
      const runtime = await sdk.ModelRuntime.create({credentials:{async read(){},async list(){return []}},
        modelsPath:null,allowModelNetwork:false,refreshOnCreate:false})
      runtime.getAuth = runtime.checkAuth = async () => ({auth:{apiKey:'mock-only'}})
      const fake = createFauxCore({tokensPerSecond:100000})
      fake.setResponses([fauxAssistantMessage('fixture')])
      const wire = []
      runtime.streamSimple = (model,ctx,opts)=>{
        const {input,requestTools} = prepareResponsesPrompt(model,ctx,new Set(['openai-codex']),{
          ...model.compat,toolOptions:{strict:null,supportsStrictMode:true,supportsOpenAIGrammarTools:true}
        })
        wire.push([...requestTools,...input.filter(i=>i.type==='additional_tools').flatMap(i=>i.tools)].map(x=>x.name))
        return fake.streamSimple(model,ctx,opts)
      }
      const settingsManager = sdk.SettingsManager.inMemory({transport:'sse',retry:{enabled:false},cacheWarming:'off'})
      const resourceLoader = new sdk.DefaultResourceLoader({cwd:dir,agentDir:dir+'/pi',settingsManager,
        noExtensions:true,noSkills:true,noContextFiles:true,noThemes:true,noPromptTemplates:true,
        extensionFactories:[pi=>pi.registerTool({name:'load_tools',label:'load_tools',description:plan.router,
          parameters:{type:'object',properties:{},additionalProperties:false},
          async execute(){throw Error('mock must not execute tools')}})]})
      await resourceLoader.reload()
      const {session} = await sdk.createAgentSession({cwd:dir,agentDir:dir+'/pi',settingsManager,resourceLoader,
        sessionManager:sdk.SessionManager.inMemory(dir),modelRuntime:runtime,
        model:runtime.getModel(plan.provider,plan.model),thinkingLevel:plan.effort,tools:[...visible]})
      try {
        await session.bindExtensions({})
        session.setActiveToolsByName([])
        session.setActiveToolsByName([...selected])
        assert.deepEqual(session.getActiveToolNames(),expected)
        assert(session.getToolDefinition('read') && session.getToolDefinition('load_tools'))
        await session.prompt(prompt)
        assert.deepEqual(wire,[expected])
        assert.equal(session.messages.at(-1).stopReason,'stop')
        total += wire.length
      } finally { session.dispose() }
    }
    assert.equal(total,synthetic.length)
    assert.equal(network,0)
  })
