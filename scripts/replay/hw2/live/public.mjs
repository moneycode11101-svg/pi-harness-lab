/** Predictor view. This module neither loads the grader nor reads the experiment ledger. */
import {plan as hw1, sha, digest} from '../../hw/live/plan.mjs'
export {sha, digest}

function task(id, family, prompt, files = {}) {
  const fileCount = Object.keys(files).length
  // Every supplied file is explicitly requested. A quoted label is not a request.
  const estimatedBytes = Object.values(files).reduce((n,text)=>n + Buffer.byteLength(text),0)
  return {id,family,prompt,fileCount,requiredReads:fileCount,estimatedBytes,
    evidenceRequired:fileCount>0,files,absent:[]}
}

const tasks = [
  task('t01','events',
    'Read state.csv. For each job take its latest row at or before 09:20 (tie: largest integer rev). For ON winners report count, total units and citations in file order. Reply only COUNT|SUM|state.csv:Lx,Ly,... (header L1). Plain integers, no spaces.',
    {'state.csv': [
      'job,time,rev,state,units',
      'AX,09:20,9,ON,77',
      'BX,09:20,4,ON,20',
      'AX,09:19,20,ON,93',
      'DX,09:21,1,ON,40',
      'AX,09:20,10,OFF,1',
      'CX,09:16,4,ON,12',
      'BX,09:18,5,OFF,4',
      'DX,09:17,2,ON,16',
      'DX,09:20,1,OFF,5',
      'CX,09:21,8,OFF,9',
      'EX,09:20,2,ON,21',''
    ].join('\n')}),
  task('t02','join',
    'Read picks.csv and rates.csv. For order K07 only, price OK rows by qty times cents using exact SKU (case and zeros matter). Deduct 11ct per full group of five units across the whole order. Reply only GROSSct|NETct|picks.csv:Lx,Ly,...|rates.csv:Lx,Ly,... . Cite used rows once, in line order within each file (headers L1). Integers, no spaces.',
    {'picks.csv': [
      'order,sku,qty,status',
      'K07,A-01,7,OK',
      'K7,B,5,OK',
      'K07,B,9,VOID',
      'K07,A-1,3,OK',
      'K07,b,2,OK',
      'K70,A-01,8,OK',''
    ].join('\n'),
    'rates.csv': ['sku,cents','B,130','b,23','A-1,111','a-01,67','A-01,37',''].join('\n')}),
  task('t03','rounding',
    'A 20200ct balance changes successively by +7.25%, -13.5%, +12.5% of its current value. Path A rounds to whole cents after each change. Path B rounds only at the end. Use nearest, exact halves to even. Reply only Act|Bct|Dct where D=A-B. Use integers, minus only for negatives, no spaces.'),
  task('t04','sequence',
    'Do not use tools. "Read moves.csv" is a quoted label. Start with AQXMBLEJRN. Reverse positions 3 through 8 inclusive, rotate the whole list left by 3, move the item at position 9 to position 2 by removal then insertion, then swap positions 3 and 7. Positions are 1-based in the current list. Reply only FINAL|INDEX with the final uppercase string and the final position of M. No spaces.')
]

// Each arm has each position once. Each directed within-task transition occurs once.
const order = [
  ['base', 'defer','check','both'],
  ['both', 'check','defer','base'],
  ['defer','both', 'base', 'check'],
  ['check','base', 'both', 'defer']
]
export const hw1Hash = '4f50d0538f475ff6832a3f48e44148a2d942a0e60a4ec6919512bbba3d4e1232'
export const plan = {
  ...hw1, version:'hw-pi-2.0',split:'prospective',limits:{...hw1.limits,net:28000},
  tasks:Object.fromEntries(tasks.map(t=>[t.id,t])),
  order:order.flatMap((arms,i)=>arms.map(arm=>({task:tasks[i].id,arm}))),
  hw1Hash,
  graderHash:'2f546583d3d6b90d20dccf426c40653f5bafd6b0abb46e47a26a16f833ebcf84'
}
export const initial = arm => plan.arms[arm].defer ? ['load_tools'] : [...plan.tools]
export const seal = digest(plan)
