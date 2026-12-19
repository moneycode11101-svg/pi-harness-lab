/** Offline answer key. Public plans and worker prompts never include these values. */
import assert from 'node:assert/strict'

const keys = {
  t01: {numbers:[3,53], refs:{'state.csv':[3,7,12]}},
  t02: {numbers:[638,616], refs:{'picks.csv':[2,5,6], 'rates.csv':[3,4,6]}},
  t03: {numbers:[21081,21082,-1]},
  t04: {letters:'EQRBMXLNAJ',numbers:[5]}
}

const shapes = {
  t01: /^\d+\|\d+\|state\.csv:L\d+(?:,L\d+)*$/,
  t02: /^\d+ct\|\d+ct\|picks\.csv:L\d+(?:,L\d+)*\|rates\.csv:L\d+(?:,L\d+)*$/,
  t03: /^\d+ct\|\d+ct\|-?\d+ct$/,
  t04: /^[A-Z]{10}\|\d+$/
}

function referenceStrings(refs) {
  return Object.entries(refs ?? {}).map(([file,lines])=>file+':'+lines.map(n=>'L'+n).join(','))
}

const money = id => id === 't02' || id === 't03'

export function expected(id) {
  const k = keys[id]
  return [...(k.letters ? [k.letters] : []),
    ...k.numbers.map(n=>n+(money(id)?'ct':'')), ...referenceStrings(k.refs)].join('|')
}

function checkCitations(text,refs) {
  // Ignore field separators and spacing, never extra or missing files/lines.
  const claims = [...text.matchAll(/[\w.-]+\.csv\s*:\s*L\d+(?:\s*,\s*L\d+)*/g)]
    .map(m=>m[0].replace(/\s/g,''))
  return (text.match(/\.csv\b/g) ?? []).length === Object.keys(refs).length &&
    (text.match(/L\d+/g) ?? []).length === Object.values(refs).flat().length &&
    JSON.stringify(claims) === JSON.stringify(referenceStrings(refs))
}

function delivered(tools,refs) {
  return Object.entries(refs).every(([file,lines])=>lines.every(line=>
    tools.some(t=>t.name==='read' && t.file===file && t.exposed===true && t.success===true &&
      Number.isInteger(t.call) && t.call>=1 && Number.isInteger(t.seenAt) && t.seenAt>t.call &&
      t.lines.includes(line))))
}

export function grade(id,answer,tools) {
  assert(Object.hasOwn(keys,id) && typeof answer==='string' && Array.isArray(tools))
  const k = keys[id]
  const text = answer.trim()
  const body = k.refs ? text.split(/[\w.-]+\.csv\b/i,1)[0] : text
  // Value measures the ordered payload, without citation line numbers, units or exact separators.
  const raw = body.replaceAll('−','-').match(/[+-]?(?:\d+(?:\.\d+)?|\.\d+)/g) ?? []
  const labels = k.letters ? body.match(/[a-z]+/gi) ?? [] : []
  const value = raw.length === k.numbers.length &&
    raw.every((s,i)=>/^[+-]?\d+(?:\.0+)?$/.test(s) && Number(s)===k.numbers[i]) &&
    (!k.letters || (labels.length===1 && labels[0].toUpperCase()===k.letters))
  const unit = money(id) ? (body.match(/\d\s*ct\b/g) ?? []).length === k.numbers.length : null
  const format = shapes[id].test(text)
  const citation = k.refs ? checkCitations(text,k.refs) : null
  const evidence = k.refs ? citation && delivered(tools,k.refs) : null
  const unnecessary = k.refs ? null : tools.length
  const exact = text === expected(id)
  const strict = exact && evidence !== false && (id!=='t04' || tools.length===0)
  return {strict,exact,value,format,unit,citation,evidence,substituted:null,unnecessary}
}
