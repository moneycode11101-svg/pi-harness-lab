import assert from 'node:assert/strict'
import {sha} from './probe.mjs'
import {preambles} from './stage2.mjs'
export function prepare(seed){
 let n=0
 const pick=m=>parseInt(sha('align.'+seed+'.'+n++).slice(0,9),16)%m
 const keys=Array.from({length:40},(_,i)=>'M'+(20+i))
 for(let i=keys.length-1;i>0;i--){let j=pick(i+1);[keys[i],keys[j]]=[keys[j],keys[i]]}
 const rows=keys.map((id,i)=>({id,line:'L'+(1+Math.floor(i/4)),old:20+pick(81),now:12+pick(70),offset:1+pick(17),after:1+pick(17)}))
 const [a,b,c,d,e,f,g,h,i,j]=[1,17,6,36,9,13,26,33,12,22].map(x=>rows[x])
 const group=l=>rows.filter(r=>r.line===l).sort((x,y)=>x.id.localeCompare(y.id))
 const s=group('L6'),q=group('L10')
 const ask=(kind,question,need,expected)=>({kind,question,need:need.map(r=>r.id),expected:expected.join('/')})
 const questions=[
  ask('cross',a.id+'의 실측 지연과 '+b.id+'의 모의 지연을 순서대로 줘.',[a,b],[a.now,b.old]),
  ask('delta',c.id+'의 실측 지연에서 모의 지연을 뺀 값과 보정 후 편차는? 양수의 +는 생략해.',[c],[c.now-c.old,c.after]),
  ask('carry',a.id+' 보정 전 편차, '+d.id+' 실측 지연, '+c.id+' 모의 지연 순서로.',[a,d,c],[a.offset,d.now,c.old]),
  ask('group','L6 소속 장치 4대의 보정 후 편차를 장치 번호 오름차순으로 줘.',s,s.map(r=>r.after)),
  ask('absent',e.id+', M99, '+f.id+' 각각의 모의 지연은? 없는 장치는 ?로 표시해.',[e,f],[e.old,'?',f.old]),
  ask('mix',g.id+' 보정 후 편차, '+b.id+' 보정 전 편차, '+a.id+' 모의 지연을 줘.',[g,b,a],[g.after,b.offset,a.old]),
  ask('group2','L10 소속 네 장치의 실측 지연을 장치 번호 내림차순으로 줘.',q,q.slice().reverse().map(x=>x.now)),
  ask('two_lines','L6에서 장치 번호가 가장 큰 장치의 모의 지연, '+h.id+'의 실측 지연, '+i.id+'의 보정 후 편차는?',[...s,h,i],[s.at(-1).old,h.now,i.after]),
  ask('sum',j.id+'와 '+d.id+'의 실측 지연 합, 그 다음 '+e.id+'의 보정 전 편차와 '+b.id+'의 실측 지연을 줘.',[j,d,e,b],[j.now+d.now,e.offset,b.now])
 ]
 return {rows:rows.sort((a,b)=>a.id.localeCompare(b.id)),questions}
}
export function choose(rows,text,mode,seen){
 const ids=new Set(text.match(/(?:M|L)[0-9]+/g)??[])
 if(!ids.size||mode==='full')return rows.filter(r=>!seen.has(r.id))
 return rows.filter(r=>(mode==='repeat'||!seen.has(r.id))&&(ids.has(r.id)||ids.has(r.line)))
}
export function pack(r){return [r.id,r.line,r.old,r.now,r.offset,r.after].join(',')}
const intro='디지털 트윈 교정 기록. 각 행은 장치,라인,모의 지연,실측 지연,보정 전 편차,보정 후 편차 순서다. 이 대화의 기록만 써. 답은 요청 순서대로 값만 /로 구분해. 설명, 단위, 도구 없이 답해.'
export function make(seed,policy){
 const {rows,questions}=prepare(seed),seen=new Set()
 const tasks=questions.map(({kind,question,need,expected},i)=>{
  const more=choose(rows,question,policy,seen)
  for(const r of more)seen.add(r.id)
  assert(need.every(k=>seen.has(k)))
  if(policy==='repeat')assert(need.every(k=>more.some(r=>r.id===k)))
  const prompt=[i?'':intro,more.length?(!i?'기록':policy==='repeat'?'해당 기록':'추가 기록 (이전 기록도 유지)')+'\n'+more.map(pack).join('\n'):'',question].filter(Boolean).join('\n')
  return {turn:i+1,kind,prompt,expected,sha256:sha(prompt),added:more.length,active:seen.size,refs:need.length,allowed:[]}
 })
 return {seed,policy,tasks}
}
export function experiment(){
 const seed=985641
 const order=['native-repeat','native-full','native-annotated']
 return {stage:7,order,seed,model:'gpt-6.3-astra',effort:'low',preambles,arms:Object.fromEntries(order.map(k=>[k,make(seed,k.split('-')[1])]))}
}
