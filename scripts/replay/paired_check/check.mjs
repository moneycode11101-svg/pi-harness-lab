// Standard Node. Regenerate the frozen prompts; solve independently of task.expected.
import assert, {deepStrictEqual as eq} from 'node:assert/strict'
import {readFileSync, writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {fixture} from '../live/probe.mjs'
const hash = s => createHash('sha256').update(s).digest('hex')
const sum = (xs,f) => xs.reduce((a,b)=>a+Number(f(b)),0)
const range = n => Array.from({length:n},(_,i)=>i)
const keys = ['exact','matched','fields','valid','calls','tools','fresh','cache','out','write','ms','first']
function aggregate(rows) {
  const a = Object.fromEntries(keys.map(k=>[k,sum(rows,r=>r[k])]))
  const net=a.fresh+a.out
  return {turns:rows.length,...a,net,gross:net+a.cache+a.write}
}

// Enumerate integer starts in precedence order. The workload requires at least eight ticks.
function robots() {
  const durations=[3,2,4,3,2,2], deps=[[],[],[],[0],[0,1],[3,4]]
  for(let limit=8;limit<=16;limit++) {
    const load=range(limit).fill(0), start=[], solutions=[]
    function search(j) {
      if(j===6){ solutions.push(start.slice()); return }
      const slots=range(durations[j])
      for(let t=Math.max(0,...deps[j].map(k=>start[k]+durations[k]));t+durations[j]<=limit;t++) {
        if(slots.some(k=>load[t+k]===2)) continue
        start[j]=t
        for(const k of slots) load[t+k]++
        search(j+1)
        for(const k of slots) load[t+k]--
      }
    }
    search(0)
    if(solutions.length) return [limit,[...'ABCDEF'].filter((_,i)=>solutions.every(s=>!s[i])).join('')]
  }
}
function stem() {
  const support=t=>new Set([0,2,4].flatMap(i=>[0,3,6].map(k=>2*(t-i)-k)).filter(x=>x>=0))
  const a=support(5),b=support(6)
  let liters=4, pump=0, added=0
  for(let i=0;i<7;i++){
    liters=Math.max(0,liters-3)+5*pump
    added+=pump
    pump=liters<=2?1:liters>=8?0:pump
  }
  const x=[3,8,5,12,7,2,9], y=[19,16,27,17,7], fits=[]
  for(const d of range(3)) for(const g of [1,2]) for(const offset of range(10)){
    const bad=range(5).filter(i=>y[i]!==g*x[i+2-d]+offset)
    if(bad.length===1) fits.push([d,g,offset,bad[0]+2])
  }
  eq(fits.length,1)
  const error=(r,s)=>60*r/90+40*s/10, gap=error(9,4)-error(18,1)
  function cells(inPlace) {
    let v=[0,8,2,6,4,10]
    for(let i=0;i<2;i++){
      const w=inPlace?v:v.slice()
      for(let j=1;j<=4;j++) v[j]=Math.floor((w[j-1]+w[j+1])/2)
    }
    return v
  }
  const ref=cells(false), impl=cells(true), fixes=(24+83-89)/2
  return [[6*2*(5+1+5)+2*5],[[...a].filter(i=>b.has(i)).length,new Set([...a,...b]).size],
    [liters,added],fits[0],[gap>0?'N':'M',Math.abs(gap)],
    [[...'ABCD'].filter((_,i)=>ref[i+1]!==impl[i+1]).join('')],robots(),[fixes,24-fixes]]
}
const math=stem()
const indexed = lines => new Map(lines.map(line=>[line.split(/[ ,]/).slice(0,line.startsWith('M')?1:line.startsWith('U')?3:2).join(' '),line]))
const records = p => p.split('\n').filter(x=>/^(?:U\d+,|M\d+,L\d+,|[NSEW]-R\d+ )/.test(x))
const krSources=new Map()
function solver(stage,plan,all) {
  if(stage===4) return t=>math[t.turn-1]
  const korean=stage>=7, sensor=stage===3
  const source=korean?krSources.get(plan.seed):sensor?records(all.tasks[0].prompt):fixture(plan.seed).rows.map(r=>r.join(','))
  const original=indexed(source), seen=new Map()
  eq(original.size,korean?40:sensor?48:72)
  return (t,history)=>{
    const q=t.prompt.split('\n').at(-1), now=indexed(records(t.prompt)), before=new Set(seen.keys())
    eq(now.size,t.added)
    for(const [k,v] of now){ eq(v,original.get(k)); seen.set(k,v) }
    eq(seen.size,t.active)
    const read=k=>{assert(seen.has(k)); return seen.get(k).split(/[ ,]/)}
    if(korean){
      const ids=q.match(/M\d+/g)||[], line=q.match(/L\d+/)?.[0]
      const group=source.filter(s=>line && s.split(',')[1]===line).map(s=>s.split(',')[0]).sort()
      if(line) eq(group.length,4)
      const needs=[...new Set([...ids,...group])].filter(id=>id!=='M99')
      assert(!original.has('M99'))
      eq(needs.length,t.refs)
      const full=plan.policy==='full', repeat=plan.policy==='repeat'
      const picked=source.filter(s=>{
        const id=s.split(',')[0]
        return full?t.turn===1:needs.includes(id)&&(repeat||!before.has(id))
      })
      const intro='디지털 트윈 교정 기록. 각 행은 장치,라인,모의 지연,실측 지연,보정 전 편차,보정 후 편차 순서다. 이 대화의 기록만 써. 답은 요청 순서대로 값만 /로 구분해. 설명, 단위, 도구 없이 답해.'
      const heading=t.turn===1?'기록':!picked.length?'':repeat?'해당 기록':plan.policy==='bare'?'':'추가 기록 (이전 기록도 유지)'
      eq([t.turn===1?intro:'',heading,...picked,q].filter(Boolean).join('\n'),t.prompt)
      const past=needs.filter(k=>!now.has(k))
      for(const k of needs) read(k)
      history.push(past.length)
      const [a,b,c,d]=ids, v=(id,n)=>Number(read(id)[n])
      switch(t.turn){
        case 1:return [v(a,3),v(b,2)]
        case 2:return [v(a,3)-v(a,2),v(a,5)]
        case 3:return [v(a,4),v(b,3),v(c,2)]
        case 4:return group.map(id=>v(id,5))
        case 5:eq(b,'M99');return [v(a,2),'?',v(c,2)]
        case 6:return [v(a,5),v(b,4),v(c,2)]
        case 7:return group.reverse().map(id=>v(id,3))
        case 8:return [v(group.at(-1),2),v(a,3),v(b,5)]
        case 9:return [v(a,3)+v(b,3),v(c,4),v(d,3)]
      }
    }
    if(sensor) {
      const [a,b,c]=q.match(/[NSEW]-R\d+/g)
      const tag=(id,s='pre')=>read(id+' '+s)[2], n=(id,s='pre')=>+read(id+' '+s)[3]
      const post=id=>n(id,'post'), final=id=>tag(id,'post')
      switch(t.turn){
        case 1:return [n(a),n(b)]
        case 2:return [final(a),post(a)-n(a)]
        case 3:return [final(a),tag(b),n(c)]
        case 4:return [n(a),post(b),tag(c)]
        case 5:return [n(b)-post(a),final(c)]
        case 6:assert(!original.has(b+' pre'));return [tag(a),'?',tag(c)]
        case 7:return [post(a),post(b),post(c)]
        case 8:return [final(b),tag(a)]
        case 9:return [final(c),n(b),post(a)]
        case 10:return [tag(a),final(b),n(c)]
      }
    }
    const [a,b,c]=q.match(/U\d+/g)||[], site=q.match(/site (\w+)/)?.[1]
    const rows=source.map(s=>s.split(',')), byID=new Map(rows.map(r=>[r[0],r[1]]))
    const unit=[...byID].filter(([id,s])=>s===site).map(([id])=>id).sort()
    const row=(id,v)=>read([id,byID.get(id),v].join(' ')), z=(id,v)=>row(id,v)[3], n=(id,v)=>+row(id,v)[4]
    if(site){eq(unit.length,3);for(const id of unit) row(id,1)}
    switch(t.turn) {
      case 1:return [z(a,1),n(b,2)]
      case 2:return [z(a,1),z(a,2),n(a,2)-n(a,1)]
      case 3:return [z(a,2),n(b,1),z(c,1)]
      case 4:return unit.map(id=>z(id,1))
      case 5:assert(!byID.has(b));return [z(a,2),'?',z(c,2)]
      case 6:return [n(a,2),n(b,1),z(c,1)]
      case 7:return unit.reverse().map(id=>n(id,2))
      case 8:return [z(unit[0],2),n(a,1)]
    }
  }
}
const stages={}, allRows=[], sets={}, schemas=new Set()
for(let i=1;i<=8;i++){
  const d=JSON.parse(readFileSync(new URL('../live/stage'+i+'.json',import.meta.url)))
  const ex=(await import('../live/'+(i===1?'probe':'stage'+i)+'.mjs')).experiment()
  eq(d.complete,true);eq(+d.stage,i);eq(d.order,ex.order);eq(d.model,ex.model);eq(d.effort,ex.effort)
  eq(hash(JSON.stringify(ex)),d.seal)
  const full=ex.arms['native-full']
  if(i>=7) krSources.set(full.seed,records(full.tasks[0].prompt))
  const arms={}, rows=d.rows, a=aggregate(rows), limits=d.additionalReserve?.limits??d.limits
  eq(d.amount,{n:a.calls,net:a.net,all:a.gross})
  assert(a.calls<=limits.modelCalls && a.gross<=limits.combinedGross && a.net<=limits.combinedNewOutput)
  let pos=0
  for(const arm of d.order){
    const plan=ex.arms[arm], solve=solver(i,plan,full), past=[], rs=[], wrong=[]
    for(const t of plan.tasks){
      const r=rows[pos++], fields=solve(t,past), answer=fields.join('/')
      eq(answer,t.expected);eq(hash(t.prompt),r.promptHash);eq(hash(answer)===r.replyHash,r.exact)
      for(const k of ['turn','kind','added','active'])eq(r[k],t[k])
      eq(r.arm,arm);eq(fields.length,r.fields);eq(r.matched===r.fields,r.exact)
      if(!r.exact) wrong.push(r.turn)
      for(const k of keys.slice(1).filter(k=>k!=='valid')) assert(Number.isInteger(r[k])&&r[k]>=0)
      assert(r.valid&&r.matched<=r.fields&&r.first<=r.ms&&r.ms<=limits.perTurnMs)
      assert(r.calls>=1&&r.calls<=limits.callsPerTurn&&r.tools<=limits.toolCallsPerTurn&&r.out<=limits.turnOutput)
      if(i>1){assert(r.config.entry&&r.config.cwd); schemas.add(r.config.schema)}
      rs.push(r)
    }
    sets[i+' '+arm]=rs
    const s=aggregate(rs)
    assert(s.out<=limits.perSubjectOutput)
    arms[arm]={...s,wrong,...(i>=7?{past}:{} )}
  }
  eq(pos,rows.length)
  const elapsed=Date.parse(d.end)-Date.parse(d.start)
  stages[i]={...a,elapsed,unassignedMs:elapsed-a.ms,arms}
  if(d.additionalReserve){
    const r=d.additionalReserve
    eq(r.previous,d.limits)
    stages[i].reserve={afterCalls:r.previousCalls,netBefore:d.limits.combinedNewOutput,
      grossBefore:d.limits.combinedGross,netAfter:limits.combinedNewOutput,grossAfter:limits.combinedGross}
  }
  allRows.push(...rows)
}
function pair(x,y){
  const l=sets[x],r=sets[y], a=aggregate(l), b=aggregate(r)
  eq(l.length,r.length)
  const onlyLeft=[],onlyRight=[],samePrompt=[],sameReply=[]
  for(const [j,s] of l.entries()){
    const t=r[j];eq(s.kind,t.kind)
    if(s.exact!==t.exact) (s.exact?onlyLeft:onlyRight).push(j+1)
    if(s.promptHash===t.promptHash) samePrompt.push(j+1)
    if(s.replyHash===t.replyHash) sameReply.push(j+1)
  }
  return {onlyLeft,onlyRight,samePrompt,sameReply,delta:Object.fromEntries(
    ['fresh','cache','out','net','gross','ms'].map(k=>[k,a[k]-b[k]]))}
}
const pairs=Object.fromEntries([
  ['1 pi-unit','1 pi-site'],['1 cli-all','1 pi-all'],['6 native-a0','1 pi-site'],
  ['6 native-b0','2 native-site'],['2 native-repeat','2 native-site'],
  ['2 history-site','2 native-site'],['2 history-repeat','2 history-site'],
  ['5 native-annotated','5 native-site'],['6 native-a1','6 native-a0'],['6 native-b1','6 native-b0'],
  ['7 native-annotated','7 native-full'],['7 native-repeat','7 native-annotated'],
  ['7 native-annotated','8 native-retest'],['8 native-bare','8 native-full']
].map(([x,y])=>[x+' - '+y,pair(x,y)]))
const totals=aggregate(allRows)
const checks={stages:8,prompts:allRows.length,answers:allRows.length,extraCalls:totals.calls-allRows.length,
  noConfig:allRows.filter(r=>!r.config).length,schemas:schemas.size,unassignedMs:sum(Object.values(stages),s=>s.unassignedMs)}
const km=sets['7 native-annotated'],kb=sets['8 native-retest']
const korean={...aggregate(Object.entries(sets).filter(([k])=>/^[78] /.test(k)).flatMap(([,rows])=>rows)),freshGap:km.map((r,i)=>r.fresh-kb[i].fresh),
  cacheGap:km.map((r,i)=>r.cache-kb[i].cache)}
const report={totals,checks,korean,stages,pairs}
writeFileSync(new URL('numbers.json',import.meta.url),JSON.stringify(report,null,2)+'\n')
console.log({totals,checks})
