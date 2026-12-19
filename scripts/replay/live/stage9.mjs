/** Synthetic Korean history. Effective tokens include the schema explanation. No provider calls. */
import assert from 'node:assert/strict'
import {preambles} from './stage2.mjs'
import {sha} from './probe.mjs'
const dates={5:'2026-10-18 09:15:00',12:'2026-11-23 16:40:00',26:'2026-12-04 07:30:00'}
const role={u:'user',a:'assistant'}
const lines=[
  [[5,1,'u','K7 모의 지연 21, 실측 지연 29.'],[5,2,'a','K7 실측은 27로 다시 읽었다.'],
   [5,4,'a','T2 모의 지연 14, 실측 36.'],[5,6,'u','P3 보정 후 편차는 -8.'],[5,7,'a','R4 보정 전 편차 6.'],
   [12,1,'u','T2 모의 지연 16, 실측 34.'],[12,2,'a','T2 실측은 33으로 검산했다.'],
   [12,3,'u','K7 모의 지연 11, 실측 지연 19.'],[12,5,'a','P3 보정 후 편차는 -5.'],[12,7,'u','R4 보정 전 편차 9.']],
  [[26,1,'u','P3 보정 후 편차는 -4.'],[26,2,'a','P3 보정 후 편차를 -3으로 수정.'],
   [26,3,'u','K7 실측 지연은 24.'],[26,4,'a','T2 모의 지연 10, 실측 31.'],
   [26,5,'u','T2 실측 지연은 22.'],[26,8,'a','K7 모의 지연 18, 실측 23.']],
  [[5,3,'u','R4 실측 지연은 41.'],[5,9,'a','계측 종료.\nR4 보정 후 편차는 -2.'],
   [12,4,'a','K7 실측 지연은 17.'],[12,6,'u','P3 모의 지연은 15.']],
  []
]
const questions=[
 ['role','10월 18일 K7 실측 user 값, 같은 날 같은 항목 assistant 값, 11월 23일 T2 실측 assistant 값을 줘.','29/27/33'],
 ['date','12월 4일 P3 보정 후 편차의 user 값과 assistant 값, 10월 18일 P3 보정 후 편차의 user 값을 줘.','-4/-3/-8'],
 ['late','대화 5 순번 9의 R4 보정 후 편차, 대화 12 순번 4의 K7 실측, 대화 26 순번 8의 K7 모의 값을 줘.','-2/17/18'],
 ['recall','대화 12의 P3 모의, 대화 5의 R4 실측, 대화 26의 X9 실측, 11월 23일 K7 실측 user 값을 줘.','15/41/?/19']
]
export function serialize(block,policy){
 let text='',prev=null
 for(const [i,j,key,content]of block){
  const who=role[key]
  if(policy==='tagged')text+='['+i+'/'+j+' '+dates[i]+'] '+who+'\n'+content+'\n'
  else{
   assert.equal(policy,'packed')
   if(i!==prev)text+='@'+i+' '+dates[i]+'\n'
   text+=j+' '+who+' '+Array.from(content).length+'\n'+content+'\n'
   prev=i
  }
 }
 return text
}
export const fixture=()=>lines.map(rows=>rows.map(([i,j,key,v])=>[i,dates[i],j,role[key],v]))
function arm(policy){
 const first='이 모의 기록만 이용해. 이후 도착하는 기록도 원래 날짜와 순번에 추가해. 값은 질문 순서대로 /로 구분해 답하고 기록이 없으면 ?를 써. 설명과 단위는 생략해.\n'
 const legend=policy==='tagged'?'[대화번호/순번 일시] 역할 다음 줄부터 발화 원문이야.\n':'@대화번호 일시 아래 순번 역할 글자수 다음 줄부터 발화 원문이야.\n'
 let active=0
 const tasks=lines.map((block,i)=>{
  const [kind,q,expected]=questions[i]
  const records=serialize(block,policy)
  const prompt=(i?'':first+legend)+records+q
  active+=block.length
  return {turn:i+1,kind,prompt,expected,sha256:sha(prompt),added:block.length,active,allowed:[]}
 })
 return {policy,tasks}
}
export function experiment(){
 const order=['native-tagged','native-packed']
 const arms=Object.fromEntries(order.map(k=>[k,arm(k.split('-')[1])]))
 return {stage:9,order,model:'gpt-6.3-astra',effort:'low',preambles,arms}
}
