/** Imported by the isolated worker. No fetch occurs until the actual JSON passes reserve(). */
import fs from 'node:fs'
import path from 'node:path'
import {zstdDecompressSync} from 'node:zlib'
import {plan, initial, digest, sha} from './plan.mjs'

const count = x => Number.isSafeInteger(x) && x >= 0
const elapsed = start => Math.max(0, Math.round(performance.now() - start))
const terminal = new Set(['response.completed','response.done','response.incomplete'])
const payloadOutputs = new Set(['function_call_output','custom_tool_call_output'])
const text = value => typeof value === 'string' ? value :
  Array.isArray(value) ? value.map(v => v.text ?? '').join('\n') : ''
const fileLines = (csv, content) => (csv ?? '').split('\n').flatMap((line,index) =>
  line && content.split('\n').includes(line) ? [index+1] : [])

export function saveJSON(file, value) {
  fs.writeFileSync(file+'.part', JSON.stringify(value)+'\n', {mode:0o600,flush:true})
  fs.renameSync(file+'.part',file)
}

export function reserve(body, spent) {
  const bytes = Buffer.byteLength(JSON.stringify(body))
  const inputReserve = bytes + plan.limits.framing
  const maxOutput = body.max_output_tokens
  return {bytes,inputReserve,maxOutput,spentBefore:spent,
    allowed: count(spent) && maxOutput === plan.limits.maxOutput &&
      spent + inputReserve + maxOutput <= plan.limits.net}
}

export function readUsage(usage) {
  const input = usage?.input_tokens, cache = usage?.input_tokens_details?.cached_tokens
  const write = usage?.input_tokens_details?.cache_write_tokens ?? null
  const out = usage?.output_tokens
  if (![input,cache,out].every(count) || input === 0 || !count(write ?? 0) ||
      cache + (write ?? 0) > input || usage.total_tokens !== input + out) return null
  // OpenAI input_tokens includes cache writes. Do not count them twice.
  return {input,fresh:input-cache,cache,write,out,net:input-cache+out}
}

export function checkFixtures(task, work) {
  const {files} = plan.tasks[task]
  const names = fs.readdirSync(work)
  if (fs.realpathSync(work) !== work || names.length !== Object.keys(files).length ||
      names.some(name => !Object.hasOwn(files,name))) return false
  return names.every(name => {
    const file = path.join(work,name)
    const st = fs.lstatSync(file)
    return st.isFile() && !(st.mode & 0o222) && fs.readFileSync(file,'utf8') === files[name]
  })
}

export function recorder({task, arm, spent, work, file, pause}) {
  const spec = plan.tasks[task], cfg = plan.arms[arm]
  const state = {task,arm,events:[],tools:[],stopped:null}
  const persist = () => { if (file) saveJSON(file,state) }
  const stop = (why, blocked) => {
    state.stopped ??= why
    if (blocked) state.blocked = blocked
    persist()
    throw Error(why)
  }
  const filename = raw => {
    if (typeof raw !== 'string') return null
    const names = [...Object.keys(spec.files),...spec.absent]
    return names.find(name => raw === name || raw === './'+name || raw === path.join(work,name)) ?? null
  }
  const canRead = raw => {
    try { return !!filename(raw) && checkFixtures(task,work) }
    catch { return false }
  }
  let start, active, bound = false
  const byId = new Map()
  const elapsedCall = () => elapsed(start)
  const markSeen = (item, call) => {
    const tool = byId.get(item.call_id)
    if (!tool || tool.seenAt || tool.call >= call) return
    const output = text(item.output)
    tool.seenAt = call
    if (tool.success && tool.file) tool.lines = fileLines(spec.files[tool.file],output)
    if (tool.error === 'ENOENT' && (!output.includes('ENOENT') || !output.includes(tool.file))) {
      tool.error = 'unverified'
    }
  }

  function prepare(body) {
    if (state.stopped) stop(state.stopped)
    if (active && (!active.metered || !active.piMatched || active.completion !== 'completed')) stop('unfinished-call')
    if (pause && fs.existsSync(pause)) stop('paused')
    if (state.events.length >= plan.limits.maxCalls) stop('call-limit')
    if (!checkFixtures(task,work)) stop('fixture-change')
    if (!Array.isArray(body?.input) || body.model !== plan.model || body.reasoning?.effort !== plan.effort ||
        body.max_output_tokens !== plan.limits.maxOutput || body.stream !== true || body.store !== false ||
        body.previous_response_id) stop('wire-mismatch')
    const messages = body.input
    const schemas = [...body.tools ?? [],...messages.filter(m => m.type === 'additional_tools').flatMap(m => m.tools)]
    const names = schemas.map(t => t.name)
    const expect = state.tools.some(t => t.name === 'load_tools' && t.success) ? plan.tools : initial(arm)
    const system = JSON.stringify([body.instructions ?? '',...messages.filter(m => ['developer','system'].includes(m.role))])
    const users = messages.filter(m => m.role === 'user')
    if (digest(names) !== digest(expect) || system.includes(plan.checkLine) !== cfg.check ||
        !system.includes(work) || users.length !== 1 || text(users[0].content) !== spec.prompt) stop('context-mismatch')
    const check = reserve(body,spent)
    if (!check.allowed) stop('budget',check)
    const call = state.events.length + 1
    const event = {call,phase:call === 1 ? 'initial' : 'followup',...check,names,
      schemaHash:digest(schemas),systemHash:sha(system),systemChars:system.length,
      added:names.filter(n => !active?.names.includes(n)),payloadHash:digest(body),
      firstTokenMs:null,firstTextMs:null,ms:null,sent:false,metered:false,piMatched:false,
      fresh:null,cache:null,out:null,write:null,retries:0}
    for (const item of messages.filter(m => payloadOutputs.has(m.type))) markSeen(item,call)
    active = event
    // The provider stream receives no state from an earlier request.
    state.events.push(event)
    persist()
    return body
  }

  function authorize(serialized) {
    if (!active || active.sent || state.stopped || sha(serialized) !== active.payloadHash) stop('unexpected-send')
    if (pause && fs.existsSync(pause)) stop('paused')
    active.sent = true
    persist()
    start = performance.now()
  }

  function streamEvent(event) {
    if (!active?.sent || active.metered) stop('unexpected-event')
    if (event.type === 'response.output_text.delta' && event.delta) active.firstTextMs ??= elapsedCall()
    if ((event.type.endsWith('.delta') && event.delta) ||
        (event.type === 'response.output_item.added' && ['function_call','custom_tool_call'].includes(event.item?.type))) {
      active.firstTokenMs ??= elapsedCall()
    }
    if (!terminal.has(event.type)) return
    const usage = readUsage(event.response?.usage)
    if (!usage) stop('missing-usage')
    const response = event.response
    Object.assign(active,usage,{ms:elapsedCall(),metered:true,completion:response.status,
      capEcho:response.max_output_tokens ?? null})
    spent += usage.net
    persist()
    if (usage.input > active.inputReserve || usage.out > active.maxOutput || spent > plan.limits.net ||
        (active.capEcho != null && active.capEcho !== active.maxOutput)) stop('reserve-violation')
  }

  function observe(event) {
    if (event.type !== 'message_end' || !active || (state.stopped && active.piMatched)) return
    const m = event.message
    if (m.role === 'assistant') {
      const u = m.usage
      active.stop = m.stopReason
      active.piMatched = active.metered && !!u && u.input + u.cacheWrite === active.fresh &&
        u.output === active.out && u.cacheRead === active.cache && u.cacheWrite === (active.write ?? 0)
      for (const block of m.content.filter(c => c.type === 'toolCall')) {
        const name = block.name
        const fileName = name === 'read' ? filename(block.arguments?.path) : null
        const retry = state.tools.some(t => t.name === name && t.file === fileName)
        const tool = {call:active.call,name,file:fileName,exposed:active.names.includes(name),
          success:null,retry,seenAt:null,lines:[],error:null}
        state.tools.push(tool)
        byId.set(block.id.split('|')[0],tool)
      }
    } else if (m.role === 'toolResult') {
      const tool = byId.get(m.toolCallId.split('|')[0])
      if (!tool) { state.stopped ??= 'unmatched-tool'; persist(); return }
      tool.success = !m.isError
      if (m.isError) {
        tool.error = spec.absent.includes(tool.file) && text(m.content).includes('ENOENT') ? 'ENOENT' : 'tool-error'
      }
    } else return
    persist()
  }

  // Pi's extension runner catches exceptions. Enforce the limit outside it, after
  // its payload transformation, and compare with the bytes about to leave the SDK.
  function bind(runtime, sessionId) {
    if (bound) stop('second-session')
    bound = true
    const original = runtime.streamSimple.bind(runtime)
    runtime.streamSimple = (model, context, opts) => {
      if (model.id !== plan.model || model.provider !== plan.provider || opts?.sessionId !== sessionId ||
          model.api !== 'openai-codex-responses' || model.compat?.supportsMaxOutputTokens === false) stop('model-mismatch')
      return original(model,context,{...opts,transport:plan.transport,maxRetries:plan.maxRetries,
        maxTokens:plan.limits.maxOutput,disableContinuation:true,
        onPayload: async (body, selected) => prepare(await opts.onPayload(body,selected) ?? body),
        onProviderStreamEvent: async (event, selected) => {
          streamEvent(event)
          await opts.onProviderStreamEvent?.(event,selected)
        },
        fetch: (url,options) => {
          if (url !== 'https://chatgpt.com/backend-api/codex/responses' || options.method !== 'POST') stop('route')
          const bytes = typeof options.body === 'string' ? options.body : zstdDecompressSync(options.body)
          authorize(bytes)
          return (opts.fetch ?? globalThis.fetch)(url,{...options,redirect:'error'})
        }
      })
    }
  }
  return {state,canRead,bind,observe,prepare,authorize,streamEvent}
}
