/** Use the original isolated HW1 runner without editing its study or its modules. */
import fs from 'node:fs'
import assert from 'node:assert/strict'
import {plan,seal,initial,sha,digest} from './public.mjs'

const own = file => fs.readFileSync(new URL(file,import.meta.url),'utf8')
const hash = files => digest(['plan','guard','bridge','run'].map(name=>sha(files[name])))

function modules() {
  const files = Object.fromEntries(['plan','guard','bridge','run'].map(name=>
    [name,own('../../hw/live/'+name+'.mjs')]))
  assert.equal(hash(files),plan.hw1Hash,'HW1 sources changed')
  assert.equal(digest(plan),seal,'HW2 plan changed')
  // The relative imports remain valid for the worker subprocess. Neither the worker
  // nor --dry-run invokes the lazy grader. The code hash is independent of temp paths.
  files.plan = [
    '// HW2 wrapper '+sha(own('./run.mjs'))+' '+sha(own('./public.mjs')),
    "import {createHash} from 'node:crypto'",
    "import {createRequire} from 'node:module'",
    'const require = createRequire(import.meta.url)',
    'export const plan = '+JSON.stringify(plan),
    'export const seal = '+JSON.stringify(seal),
    'export const sha = '+sha,
    'export const digest = '+digest,
    'export const initial = '+initial,
    "export const grade = (...args) => require('./grade.mjs').grade(...args)",''
  ].join('\n')
  return files
}

export function inspect() {
  return {plan,seal,codeHash:hash(modules())}
}

export async function withHarness(fn) {
  const files = modules()
  const grader = own('./grade.mjs')
  assert.equal(sha(grader),plan.graderHash,'HW2 grading contract changed')
  const dir = fs.mkdtempSync('/private/tmp/hw2-run-')
  try {
    for (const [name,content] of Object.entries({...files,grade:grader})) {
      fs.writeFileSync(dir+'/'+name+'.mjs',content,{mode:0o400,flag:'wx'})
    }
    return await fn(dir)
  } finally {
    fs.rmSync(dir,{recursive:true,force:true})
  }
}

if (import.meta.main) {
  if (process.argv.length===3 && process.argv[2]==='--dry-run') {
    console.log(JSON.stringify(inspect()))
  } else {
    await withHarness(async dir=>{
      const previous = process.argv[1]
      process.argv[1] = dir+'/run.mjs'
      try { await import(process.argv[1]) }
      finally { process.argv[1] = previous }
    })
  }
}
