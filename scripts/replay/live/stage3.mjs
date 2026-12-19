import {sha} from './probe.mjs'
import {preambles as prior} from './stage2.mjs'
import assert from 'node:assert/strict'
export const preambles={...prior,brief:"Match evidence across turns by ID and version. Respect the requested order and format."}
export function suite(seed,full=false){
 let count=0
 const rng=n=>parseInt(sha('sensor-'+seed+':'+count++).slice(0,10),16)%n
 const names=['N','S','E','W']
 const items=[]
 for (const lab of names)for (let i=0;i<6;i++){
  const before=10+rng(70),after=before+(rng(9)+1)*(rng(2)===0?-1:1)
  const tag=()=>String.fromCharCode(65+rng(25))+String.fromCharCode(65+rng(25))
  const left=tag();let right=tag()
  if(left===right)right='ZZ'
  items.push({lab,run:'R'+(12+i),id:lab+'-R'+(12+i),before,after,left,right})
 }
 const [a,b,c,d,e,f,g,h,i,j]=[1,7,16,6,18,19,23,11,5,12].map(x=>items[x])
 const cases=[
  ['same_run',`Report baseline losses for ${a.id} and ${b.id} in that order. Format n/n.`,[a,b],[a.before,b.before]],
  ['update',`For ${c.id} return final sensor tag and signed loss change (final minus baseline), tag/number. No positive sign.`,[c],[c.right,c.after-c.before]],
  ['mix',`Return final tag for ${a.id}, initial tag for ${d.id} and baseline loss for ${c.id}. Format tag/tag/loss.`,[a,d,c],[a.right,d.left,c.before]],
  ['changed_key',`For ${e.id}, ${d.id} and ${f.id} give respectively baseline loss, final loss and initial tag. Format loss/loss/tag.`,[e,d,f],[e.before,d.after,f.left]],
  ['difference',`Subtract the final loss for ${b.id} from the baseline loss for ${f.id}. Then give the final tag for ${g.id}. Format number/tag. No positive sign.`,[b,f,g],[f.before-b.after,g.right]],
  ['absent',`For ${g.id}, S-R95 and ${h.id}, report the initial sensor tags. Format tag/tag/tag. Put ? for an absent run.`,[g,h],[g.left,'?',h.left]],
  ['three_labs',`For ${f.id}, ${b.id} and ${a.id} give their final losses in that order. Format loss/loss/loss.`,[f,b,a],[f.after,b.after,a.after]],
  ['inverse',`For ${i.id} and ${h.id}, report the final tag of the second, then initial tag of the first. Format tag/tag.`,[i,h],[h.right,i.left]],
  ['mixed_order',`From ${j.id}, ${a.id}, ${e.id}, take final tag of the third, baseline loss of the second and final loss of the first. Format tag/number/number.`,[j,a,e],[e.right,a.before,j.after]],
  ['end',`Return initial tag of ${c.id} and final tag of ${d.id}, then the baseline loss for ${j.id}. Format tag/tag/number.`,[c,d,j],[c.left,d.right,j.before]]
 ]
 const data=items.flatMap(x=>[x.id+' pre '+x.left+' '+x.before,x.id+' post '+x.right+' '+x.after])
 const read=new Set()
 const tasks=cases.map(([kind,q,needed,ans],i)=>{
  const ids=new Set(q.match(/\b[NSEW]-R\d+\b/g)??[])
  const extra=data.filter(x=>{
   const id=x.split(' ')[0];return !read.has(id)&&(full||ids.has(id))
  })
  for (const s of extra)read.add(s.split(' ')[0])
  assert(needed.every(r=>read.has(r.id)))
  const prompt=[i===0?'Calibration records use lab-run, stage (pre = initial baseline, post = final), sensor tag and integer loss. Same run numbers in different labs are independent. Use only these records. No tools. Give the requested fields only.':'',extra.length?'Records:\n'+extra.join('\n'):'',q].filter(Boolean).join('\n')
  return {turn:i+1,kind,prompt,sha256:sha(prompt),expected:ans.join('/'),active:read.size*2,added:extra.length,allowed:[]}
 })
 return {seed,tasks}
}
export function experiment(){
 const seed=429771
 const order=['native-facts','brief-facts','history-facts','native-full']
 return {stage:3,seed,model:'gpt-6.3-astra',effort:'low',preambles,order,arms:Object.fromEntries(order.map(k=>[k,suite(seed,k.endsWith('full'))]))}
}
