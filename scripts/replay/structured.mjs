/** A deliberately narrow offline prototype. Only the app's typed selection can
 * declare an exhaustive key set. A language model or keyword match cannot. */
import assert from 'node:assert/strict'
import fs from 'node:fs'
import {fileURLToPath} from 'node:url'
import {resolve} from 'node:path'
import {prepare,pack,choose} from './live/stage7.mjs'
const typedClient=Symbol('closed client selection')
const fields=['profile','epoch','project','tab','job','version','slot']
function scopeKey(s){
 const parts=fields.map(k=>s[k])
 if(parts.some(v=>typeof v!=='string'||v.length===0))throw new Error('incomplete scope')
 return JSON.stringify(parts)
}
function apply(archive,handle,selection,received,visible,room){
 // Keep user text, test labels and the expected answer out of this interface.
 if(scopeKey(handle)!==archive.scope||visible.scope!==archive.scope)return {status:'stale',rows:[]}
 if(!archive.complete)return {status:'unavailable',rows:[]}
 const rows=archive.records
 if(new Set(rows.map(r=>r.id)).size!==rows.length)return {status:'duplicate',rows:[]}
 if([...visible.rows].some(([id,body])=>!rows.some(r=>r.id===id&&pack(r)===body)))return {status:'stale',rows:[]}
 const typed=selection?.source===typedClient&&selection.closed===true&&Array.isArray(selection.keys)&&selection.keys.length>0&&selection.keys.every(k=>/^(M|L)[0-9]+$/.test(k))
 const keys=new Set(typed?selection.keys:[])
 const absent=[...keys].filter(k=>!rows.some(r=>k===r.id||k===r.line))
 const canonical=rows.filter(r=>!visible.rows.has(r.id)&&(!typed||keys.has(r.id)||keys.has(r.line)))
 const right=Array.isArray(received)&&received.length===canonical.length&&canonical.every((r,j)=>received[j]?.scope===archive.scope&&pack(r)===pack(received[j]))
 const delivery=canonical.map(pack) // never include non-schema fields from an external result
 if(!Number.isSafeInteger(room)||room<0||delivery.length>room)return {status:'insufficient',rows:[]}
 return {status:typed?(right?'accepted':'reselected'):'all',rows:delivery,absent}
}
function archiveFor(scope,rows){return {scope:scopeKey(scope),complete:true,records:rows}}
const handle=Object.fromEntries(fields.map((k,i)=>[k,'S'+i]))
const view=scope=>({scope,rows:new Map()})
const readIDs=rows=>rows.map(row=>row.split(',')[0])
function evaluate(){
 const counts={explicit:0,visibleMiss:0,absent:0,corrupt:0,detected:0,wrongScope:0,blocked:0,ambiguous:0,keywordMiss:0,fallbackMiss:0,oversize:0,overconfidentMiss:0,queries:0}
 for(const seed of [985641,210789,...Array.from({length:32},(_,i)=>900000+i)]){
  const {rows,questions}=prepare(seed)
  const store=archiveFor(handle,rows)
  const visible=view(store.scope)
  for (const q of questions){
   // Simulate a structured client that supplies the literal keys. This requires a
   // closed schema. Independent gold labels stay exclusively in the grader.
   const typed={source:typedClient,closed:true,keys:q.question.match(/(?:M|L)\d+/g)}
   const candidate=choose(rows,q.question,'annotated',visible.rows).map(r=>({...r,scope:store.scope}))
   const good=apply(store,handle,typed,candidate,visible,40)
   assert.equal(good.status,'accepted')
   counts.explicit++
   counts.absent+=good.absent.length
   if(candidate.length){
    const other=rows.find(r=>!candidate.some(t=>t.id===r.id))
    const variations=[[],[{...other,scope:store.scope},...candidate.slice(1)],
       [{...candidate[0],now:candidate[0].now+1},...candidate.slice(1)],
       [...candidate,candidate[0]],[{...candidate[0],scope:'other'},...candidate.slice(1)]]
    for(const fake of variations){
     const got=apply(store,handle,typed,fake,visible,40)
     counts.corrupt++
     if(got.status==='reselected'&&JSON.stringify(got.rows)===JSON.stringify(good.rows))counts.detected++
    }
    assert.equal(apply(store,handle,typed,candidate,visible,candidate.length-1).status,'insufficient')
    counts.oversize++
   }
   for(const key of fields){
    const got=apply(store,{...handle,[key]:'changed'},typed,candidate,visible,40)
    counts.wrongScope++;if(got.status==='stale'&&got.rows.length===0)counts.blocked++
   }
   for(const line of good.rows)visible.rows.set(line.split(',')[0],line)
   if(q.need.some(key=>!visible.rows.has(key)))counts.visibleMiss++
  }
  // Hold out query families that refer beyond the literal key.
  const first=rows[0],last=rows.at(-1)
  const ambiguous=[
   [first.id+'와 같은 라인의 나머지 장치',rows.filter(r=>r.line===first.line&&r!==first)],
   [first.id+'부터 '+last.id+'까지의 보정 후 편차',rows],
   [last.id+'을 제외한 모든 기록',rows.slice(0,-1)],
   [first.line+' 외의 모든 장치',rows.filter(r=>r.line!==first.line)],
   [first.id+'의 지연과 지난번 장치의 모의 지연', [first,last]],
   ['아까 그 라인의 첫 장치',rows.filter(r=>r.line===last.line)]
  ]
  for(const [text,gold]of ambiguous){
   const offered=choose(rows,text,'annotated',new Set()).map(r=>({...r,scope:store.scope}))
   const typed={source:'model',closed:true,keys:text.match(/(?:M|L)\d+/g)||[]}
   const open=apply(store,handle,typed,offered,view(store.scope),40)
   assert.equal(apply(store,handle,{...typed,source:'app'},offered,view(store.scope),40).status,'all')
   const falseSource=apply(store,handle,{...typed,source:typedClient},offered,view(store.scope),40)
   counts.ambiguous++
   if(gold.some(t=>!offered.some(r=>r.id===t.id)))counts.keywordMiss++
   if(gold.some(t=>!readIDs(open.rows).includes(t.id)))counts.fallbackMiss++
   if(gold.some(t=>!readIDs(falseSource.rows).includes(t.id)))counts.overconfidentMiss++
   assert.equal(open.status,'all')
  }
  assert.equal(apply({...store,complete:false},handle,null,[],visible,40).status,'unavailable')
  assert.equal(apply({...store,records:rows.concat(rows[0])},handle,null,[],visible,40).status,'duplicate')
  assert.equal(apply(store,handle,null,[],{scope:store.scope,rows:new Map([[first.id,'old']])},40).status,'stale')
 }
 // Equal-size wrong delivery must be detected even if token counts cannot distinguish it.
 const pages=[2,752].map(id=>({id:'M'+String(id).padStart(3,'0'),line:'L1',old:30,now:80,offset:2,after:3}))
 const store=archiveFor(handle,pages)
 const got=apply(store,handle,{source:typedClient,closed:true,keys:['M752']},[{...pages[0],scope:store.scope}],view(store.scope),2)
 assert.equal(got.status,'reselected');assert.equal(got.rows[0],pack(pages[1]))
 counts.queries=counts.explicit+counts.ambiguous
 assert(!counts.visibleMiss&&!counts.fallbackMiss&&counts.corrupt===counts.detected&&counts.wrongScope===counts.blocked&&counts.keywordMiss>0&&counts.overconfidentMiss>0)
 return counts
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
 const result=evaluate()
 console.log(result)
 fs.writeFileSync(new URL('./structured.json',import.meta.url),JSON.stringify(result,null,2)+'\n')
}
export {evaluate}
