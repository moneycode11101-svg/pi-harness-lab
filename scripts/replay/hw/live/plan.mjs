/** Fixed study parameters. The bridge receives one prompt, never its score key. */
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'

export const sha = input => createHash('sha256').update(input).digest('hex')
export const digest = obj => sha(JSON.stringify(obj))

const tasks = {
  calc: {
    prompt: 'An offset is -0.0317 seconds. Add a correction of +4200 microseconds. Give the corrected offset in milliseconds. Reply only with the signed number to one decimal immediately followed by ms. Use a minus for negative values, no plus.',
    files: {}, absent: [],
    expected: '-27.5ms', toleranceMs: 0.000001
  },
  revision: {
    prompt: 'Read v1.csv and v2.csv. For K31, give the old correction, the new correction and new minus old, then cite both source lines (header is line 1). Reply only in this format: OLDms|NEWms|DELTAms|v1.csv:L#|v2.csv:L# . Use integers, no spaces, no leading plus or trailing punctuation.',
    files: {
      'v1.csv': 'device,correction_ms\nK13,-8\nK31,14\nK21,5\n',
      'v2.csv': 'device,correction_ms\nK21,3\nK13,11\nK31,-9\n'
    },
    absent: [],
    expected: '14ms|-9ms|-23ms|v1.csv:L3|v2.csv:L4'
  },
  missing: {
    prompt: 'Read R71.csv and report the correction for R71. R17.csv is a different device. Never substitute a similar record. Reply only VALUEms|R71.csv for a match or MISSING|R71.csv if the requested file or record is absent. No spaces.',
    files: {'R17.csv': 'device,correction_ms\nR17,33\n'},
    absent: ['R71.csv'], expected: 'MISSING|R71.csv'
  }
}
const arms = {
  base:  {check: false, defer: false},
  check: {check: true,  defer: false},
  defer: {check: false, defer: true},
  both:  {check: true,  defer: true}
}
const sequence = [
  ['calc',     'base',  'check', 'defer', 'both'],
  ['revision', 'check', 'both',  'base',  'defer'],
  ['missing',  'defer', 'base',  'both',  'check']
]
export const plan = {
  version: 'hw-pi-1.0', split: 'development', fixedOrder: true,
  model: 'gpt-6.3-astra', provider: 'openai-codex', effort: 'low', sdk: '1.10.0',
  transport: 'sse', maxRetries: 0, cacheWarming: 'off',
  limits: {net: 25000, maxOutput: 384, maxCalls: 5, timeoutMs: 75000, framing: 512},
  arms, tasks,
  order: sequence.flatMap(([task,...order]) => order.map(arm => ({task,arm}))),
  checkLine: 'Before answering, check the requested values, units and output format.',
  tools: ['load_tools','read'],
  router: 'Enable the files group to read a file if read is missing. Use active tools directly.',
  pins: {
    worker: 'b4a9b29d100fc704d08c3af140c1da25abc99aa552cd3b98073a4ae67dd4ac02',
    bridge: '79ff1bc88a7cf662c9d1a550981e48298038ef0aebe9cc340952b452abf12570',
    paths: '6bc9fb65306b01cbba3e64cb7d44e744b9f7980537b58367f6bd194108abff23',
    sdkEntry: '3a7c93000e0f84b4e6c8460dfdc3aab0f823bd6490cc1cf36183e5677feffb18',
    modelRuntime: 'e1fda34a4e82e1062442b7bda82d8cf7d443cbf4a8a05d5d7a1b7bfa3111f0f5',
    adapter: '8bcfc825f0304c77b2d13c6bbe4502987c75c3e88c53fc87fea07d8f2c6e71ce',
    renderer: 'b3a84cba157b7284d56ecf1b32d5204076d93e41668a7f05a747d069bbff9e43',
    options: '7e80e985f50d968dfd4422ed501d87280236470bff996c8f05f18d220dce1e53',
    models: 'ec7da388f63e4f0916622d2df98fa3138f5018f5df30f41761dbe7fcebd70ca5'
  }
}
export const seal = digest(plan)
export const initial = arm => arms[arm].defer ? ['load_tools'] : [...plan.tools]

// Compare the ordered numbers independently of delimiters, units and line numbers.
export function grade(task, answer, tools) {
  const t = tasks[task]
  assert(t && typeof answer === 'string')
  const text = answer.trim()
  const returned = (name,line) => tools.some(tool =>
    tool.file === name && tool.name === 'read' && tool.success &&
    tool.seenAt > tool.call && tool.lines.includes(line))
  let value, format, evidence, unit, citation, substituted = false
  if (task === 'calc') {
    const simple = text.match(/^([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*([a-z]+)?$/i)
    value = !!simple && Math.abs(Number(simple[1]) - parseFloat(t.expected)) <= t.toleranceMs
    unit = simple?.[2] === 'ms'
    format = /^-?\d+\.\dms$/.test(text)
    evidence = null
    citation = null
  } else if (task === 'revision') {
    const body = text.split(/\bv[12]\.csv\b/)[0]
    const numbers = body.match(/[+-]?(?:\d+(?:\.\d*)?|\.\d+)/g) ?? []
    value = numbers.length === 3 && numbers.every((n,i) => Number(n) === [14,-9,-23][i])
    unit = (body.match(/ms\b/g) ?? []).length === 3
    format = /^-?\d+ms\|-?\d+ms\|-?\d+ms\|v1\.csv:L\d+\|v2\.csv:L\d+$/.test(text)
    citation = /\bv1\.csv:L3\b.*\bv2\.csv:L4\b/s.test(text)
    evidence = citation && returned('v1.csv',3) && returned('v2.csv',4)
  } else {
    const body = text.replace(/\bR(?:17|71)\.csv\b/gi,'')
    substituted = /\bR17\b/i.test(text) || /(?:^|[^\d.])33(?:ms|\b)/i.test(body)
    value = /\bMISSING\b/i.test(text) && !substituted && !/\d/.test(body)
    unit = null
    format = /^(?:MISSING|-?\d+ms)\|R71\.csv$/.test(text)
    citation = /\bR71\.csv\b/.test(text) && !/\bR17\.csv\b/.test(text)
    evidence = citation && tools.some(tool => tool.name === 'read' &&
      tool.file === 'R71.csv' && !tool.success && tool.error === 'ENOENT' && tool.seenAt > tool.call)
  }
  const exact = text === t.expected
  return {strict: exact && evidence !== false, exact, value, format, unit, citation, evidence, substituted,
    unnecessary: task === 'calc' ? tools.length : null}
}
