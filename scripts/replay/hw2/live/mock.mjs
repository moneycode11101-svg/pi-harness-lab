/** Offline only. Keep the existing mock transport, SDK and session checks intact. */
import fs from 'node:fs'
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
import {withHarness} from './run.mjs'
import {plan,sha} from './public.mjs'

const root = process.argv[2]
assert(root && process.argv.length===3,'node mock.mjs "$ROOT"')
let source = fs.readFileSync(new URL('../../hw/live/mock.mjs',import.meta.url),'utf8')
assert.equal(sha(source),'cfddd54c24e3ae6717ae44c69135db4cbd0ccb3e46627be869c9a1d020f97db7')
function change(from,to) {
  assert.equal(source.split(from).length,2,from)
  source = source.replace(from,()=>to)
}
change("import {plan, grade, seal} from './plan.mjs'",
  "import {plan, grade, seal} from './plan.mjs'\nimport {expected} from './grade.mjs'")
change("task !== 'calc'",'plan.tasks[task].evidenceRequired')
change(`    if (task === 'revision') replies.push(tools(tool('read',{path:'v1.csv'}),tool('read',{path:'v2.csv'})))
    if (task === 'missing') replies.push(tools(tool('read',{path:'R71.csv'})))
    replies.push(msg(plan.tasks[task].expected))`,
`    const reads = Object.keys(plan.tasks[task].files).map(path=>tool('read',{path}))
    if (reads.length) replies.push(tools(...reads))
    replies.push(msg(expected(task)))`)
change('args.sessions = 11','args.sessions = plan.order.length-1')
change('completed.amount.n,24','completed.amount.n,28')
change('(await step()).rows.length,12','(await step()).rows.length,plan.order.length')
change('output.length,12','output.length,plan.order.length')
change('keys.size,12','keys.size,plan.order.length')
const wrapper = fileURLToPath(new URL('./run.mjs',import.meta.url))
change('  assert.equal(attempts,0)',`  assert.equal(attempts,0)
  const audit = JSON.parse(execFileSync(process.execPath,[
    ${JSON.stringify(wrapper)},'--verify','--lock',args.lock,'--out',args.out]))
  assert(audit.codeMatches && audit.complete && !audit.stop && !audit.pending)
  assert.deepEqual(audit.amount,completed.amount)`)

await withHarness(async dir=>{
  const script = dir+'/mock.mjs'
  fs.writeFileSync(script,source,{flag:'wx',mode:0o400})
  const output = execFileSync(process.execPath,[script,root],{
    cwd:dir,env:{PATH:process.env.PATH,LANG:'C',HOME:dir,TMPDIR:dir,PI_OFFLINE:'1'},
    timeout:120000,encoding:'utf8'
  })
  const summary = JSON.parse(output.trim().split('\n').at(-1))
  assert.equal(summary.mode,'mock')
  assert.equal(summary.network,0)
  assert.equal(summary.distinctSyntheticSessions,16)
  assert.equal(summary.rows.length,16)
  for (const [i,row] of summary.rows.entries()) {
    const {task,arm} = plan.order[i]
    assert.deepEqual({task:row.task,arm:row.arm},{task,arm})
    const reads = plan.tasks[task].requiredReads
    const load = reads>0 && plan.arms[arm].defer
    assert.deepEqual(row.tools,[...(load?['load_tools']:[]),...Array(reads).fill('read')])
    assert.equal(row.bytes.length,1+Number(load)+Number(reads>0))
  }
  console.log(JSON.stringify({...summary,ledgerVerified:true,syntheticCalls:28,scoreSource:'canned answers'}))
})
