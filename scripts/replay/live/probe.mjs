/** Synthetic, auditable post-compaction state lookup. No external calls. */
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
export const sha=x=>createHash('sha256').update(x).digest('hex')
export const hash=x=>sha(JSON.stringify(x))
const by=(name,f)=>Object.fromEntries(name.map(k=>[k,f(k)]))
function draw(seed){
 let n=0
 return upper=>Number.parseInt(sha(seed+':'+n++).slice(0,10),16)%upper
}
const stations=['Fjord','Birch','Reed','Slate','Delta','Iris','Mist','Pine','Tide','Vale','Cove','Ash']
const header='Ledger rows have the format unit,site,version,zone,reading. Query only this ledger. If a required entry does not exist, return ? for its field. No tools and no explanation. Answer literally in the requested slash format, no extra text.'
export function fixture(seed){
 const rng=draw('recall-'+seed), rows=[],source=[]
 let ids=Array.from({length:36},(_,i)=>'U'+(101+i)),pool=ids.slice()
 for(let i=pool.length-1;i>0;i--){let j=rng(i+1);[pool[i],pool[j]]=[pool[j],pool[i]]}
 for(let i=0;i<ids.length;i++){
  const value=()=>[String.fromCharCode(65+rng(25))+String.fromCharCode(65+rng(25)),10+rng(80)]
  let first=value(),last=value()
  if(first[0]===last[0])last[0]='ZZ'
  if(first[1]===last[1])last[1]+=1
  const unit=pool[i],site=stations[Math.floor(i/3)]
  source.push({unit,site,first,last})
  rows.push([unit,site,1,...first],[unit,site,2,...last])
 }
 // Produce requests before any context-selection path runs.
 const pick=i=>source[i], [a,b,c,d,e,f,g]=[1,19,34,11,25,6,30].map(pick)
 const site=source[12].site
 const members=source.filter(x=>x.site===site).sort((x,y)=>x.unit.localeCompare(y.unit))
 const later=source.filter(x=>x.site===source[21].site).sort((x,y)=>x.unit.localeCompare(y.unit))
 const Q=(kind,question,needed,expected)=>({kind,question,needed:needed.map(x=>x.unit),expected:expected.join('/')})
 const qs=[
 Q('past',`For ${a.unit} and ${b.unit}, give the first unit's v1 zone, then the second unit's v2 reading. Format zone/reading.`,[a,b],[a.first[0],b.last[1]]),
 Q('delta',`For ${c.unit}, give its v1 zone, v2 zone and v2 reading minus v1 reading. Format old/new/difference, no leading plus.`,[c],[c.first[0],c.last[0],c.last[1]-c.first[1]]),
 Q('mix',`Give v2 zone of ${a.unit}, v1 reading of ${d.unit}, v1 zone of ${c.unit}. Format zone/reading/zone.`,[a,d,c],[a.last[0],d.first[1],c.first[0]]),
 Q('site',`At site ${site}, list the v1 zones of its three units in ascending unit ID order. Format zone/zone/zone.`,members,members.map(x=>x.first[0])),
 Q('missing',`Read the v2 zones of ${e.unit}, U918, ${f.unit}, in that order. Format zone/zone/zone. Use ? per missing entry.`,[e,f],[e.last[0],'?',f.last[0]]),
 Q('repeat',`For ${g.unit}, ${b.unit}, ${a.unit}, give the v2 reading of the first, v1 reading of the second and v1 zone of the third. Format reading/reading/zone.`,[g,b,a],[g.last[1],b.first[1],a.first[0]]),
 Q('site_revision',`At site ${source[21].site}, list the v2 readings of its three units in descending unit ID order. Format reading/reading/reading.`,later,later.slice().reverse().map(x=>x.last[1])),
 Q('combined',`At site ${site}, take the unit with the smallest ID. Return its v2 zone then v1 reading of ${g.unit}. Format zone/reading.`,[...members,g],[members[0].last[0],g.first[1]])]
 return {rows:rows.sort((x,y)=>x[2]-y[2]||x[0].localeCompare(y[0])),qs}
}
export function select(policy,question,rows,present){
 // The selector receives neither answers nor dependency labels, only the question and past ledger.
 const units=new Set(question.match(/\bU\d+\b/g)??[]),site=question.match(/\bsite ([A-Z][A-Za-z]+)\b/)?.[1]
 const scoped=Boolean(units.size || site)
 const all=policy==='all'||!scoped||(policy==='unit'&&(site||!units.size))
 return rows.filter(r=>!present.has(r[0])&&(all||units.has(r[0])||site===r[1]))
}
export function plan(seed,policy){
 const {rows,qs}=fixture(seed),present=new Set()
 const tasks=qs.map(({kind,question,expected,needed},i)=>{
  const more=select(policy,question,rows,present)
  for(const a of more)present.add(a[0])
  const missing=needed.filter(x=>!present.has(x))
  assert.equal(missing.length,0)
  const prompt=[i?'':header,more.length?'Ledger rows:\n'+more.map(r=>r.join(',')).join('\n'):'',question].filter(Boolean).join('\n')
  return {prompt,expected,kind,turn:i+1,sha256:sha(prompt),added:more.length,active:present.size*2,refs:needed.length,allowed:[]}
 })
 return {seed,policy,tasks}
}
export function experiment(){
 const seed=704963
 return {stage:1,seed,model:'gpt-6.3-astra',effort:'low',order:['pi-all','pi-site','cli-all','pi-unit'],
  arms:by(['pi-all','pi-unit','pi-site','cli-all'],id=>plan(seed,id.split('-')[1]))}
}
