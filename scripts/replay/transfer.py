"""단기 장부의 동일 문제 비교. 외부 의존성 없음."""
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import median
import json

ROOT=Path(__file__).resolve().parent
NAMES=dict(zip('bbh files A B Q D V Y Z T G J P R'.split(),
               '추론 파일 실무① 실무② 단문 혼합① 혼합② 혼합③ 혼합④ 재편성 판독① 판독② 검토① 검토②'.split()))
PROMPTS={'base':'기본','execution':'실행','context':'문맥','combined':'결합','trim':'축약'}
ALIASES={'cli':'외부 기준','pi':'기본형','lean':'간소형','routed':'분기형','review':'검토형',
         'focus':'집중형','combined':'결합형','review5':'검토형','visual':'시각형','rows':'행별형','proof':'검증형'}
def name(a):
    if a in ALIASES:return ALIASES[a]
    a=a.removeprefix('field')
    stem=a.rstrip('0123456789')
    return PROMPTS[stem]+'·'+a[len(stem):]

def summary(rows):
    events=[e for r in rows for e in r['events']]
    first=events[0][0]+events[0][2] if events else 0
    net=sum(f+o for f,c,o in events)
    return {'엄격':sum(r['strict'] for r in rows),'값':sum(r['value'] for r in rows),
            '비용':net,'첫호출':first,'이후':net-first,'도구호출':sum(r['tools'] for r in rows),
            '후속캐시영':sum(c==0 for f,c,o in events[1:])}
def winner(stats,candidates,score='엄격'):
    return min(candidates,key=lambda a:(-stats[a][score],stats[a]['비용'],name(a)))
def contrast(rows,x,y):
    a,b=summary(rows[x]),summary(rows[y])
    result={k:b[k]-a[k] for k in a}
    result.update({'시작':name(x),'대안':name(y),
                   '개선':sum(r['strict']<s['strict'] for r,s in zip(rows[x],rows[y])),
                   '악화':sum(r['strict']>s['strict'] for r,s in zip(rows[x],rows[y]))})
    assert result['개선']-result['악화']==result['엄격']
    assert result['첫호출']+result['이후']==result['비용']
    return result

def panel(rows,prefix,ps,ts):
    parts=[]
    for p in ps:
        for t in ts:
            if t!=5:parts.append(('도구',contrast(rows,prefix+p+'5',prefix+p+str(t))))
    for t in ts:
        for p in ps[1:]:
            parts.append(('지침',contrast(rows,prefix+'base'+str(t),prefix+p+str(t))))
    return [{'변경':k,**v} for k,v in parts]
def local(rows):
    stats={a:summary(rs) for a,rs in rows.items()}
    w=winner(stats,stats)
    counts=Counter()
    for i in range(len(rows[w])):
        reduced={a:summary(rs[:i]+rs[i+1:]) for a,rs in rows.items()}
        counts[name(winner(reduced,reduced))]+=1
    cheapest=min(stats,key=lambda a:stats[a]['비용'])
    small=min(stats,key=lambda a:(stats[a]['첫호출'],stats[a]['비용']))
    return {'문항':len(rows[w]),'비교수':len(stats),'최선':name(w),'최저비용':name(cheapest),
            '최소첫호출':name(small),'최소첫호출의엄격손실':stats[w]['엄격']-stats[small]['엄격'],
            '최소첫호출의추가비용':stats[small]['비용']-stats[w]['비용'],
            '한턴제외선택':dict(counts),'값우선':name(winner(stats,stats,'값')),
            '구성별':{name(k):v for k,v in stats.items()}}
def cross(s,train,test,pool,criterion='엄격'):
    def select(k):
        return winner({a:summary(s[k][a]) for a in pool},pool,criterion)
    a,b=select(train),select(test)
    dest=summary(s[test][a]);best=summary(s[test][b])
    return {'선택세트':NAMES[train],'적용세트':NAMES[test],'공통구성수':len(pool),'기준':criterion,
            '옮긴구성':name(a),'현지최선':name(b),'적용엄격':dest['엄격'],'현지엄격':best['엄격'],
            '엄격손실':best['엄격']-dest['엄격'],'값손실':best['값']-dest['값'],
            '적용비용':dest['비용'],'현지비용':best['비용'],'추가비용':dest['비용']-best['비용'],
            '추가율':round(100*(dest['비용']/best['비용']-1),2)}
def calculate(s):
    assert set(s)==set(NAMES)
    positions={};ledger=[]
    for k,g in s.items():
        orders={tuple(r['kind'] for r in rs) for rs in g.values()}
        assert len(orders)==1 and len({name(a) for a in g})==len(g)
        positions[k]=orders.pop()
        assert len(set(positions[k]))==len(positions[k])
        ledger.extend(r for rs in g.values() for r in rs)
    freq=Counter(i for seq in positions.values() for i in seq)
    repeated={k for k,v in freq.items() if v>1}
    overlaps=[{'첫세트':NAMES[x],'둘째세트':NAMES[y],'공유수':len(set(positions[x])&set(positions[y]))}
              for x,y in combinations(s,2) if set(positions[x])&set(positions[y])]
    clean={k:{a:[r for r in rs if r['kind'] not in repeated] for a,rs in g.items()} for k,g in s.items()}
    secondary={}
    for k,g in clean.items():
        if len(positions[k])==len(next(iter(g.values()))):continue
        secondary[NAMES[k]]=local(g) if next(iter(g.values())) else {'문항':0}
    ps=['base','execution','context','combined'];ts=[2,5,11]
    full=[p+str(t) for p in ps for t in ts]
    panels={NAMES[k]:panel(s[k],'',ps,ts) for k in ['bbh','files']}
    for k in ['A','B']:panels[NAMES[k]]=panel(s[k],'field',['base','combined'],[3,5,6])
    controls=[]
    for key,vals in panels.items():
        for mode in ('도구','지침'):
            subset=[r for r in vals if r['변경']==mode]
            controls.append({'세트':key,'변경':mode,'쌍수':len(subset),
                             '엄격증가':sum(v['엄격']>0 for v in subset),
                             '엄격감소':sum(v['엄격']<0 for v in subset),
                             '저렴':sum(v['비용']<0 for v in subset),
                             '비용차중앙':median(v['비용'] for v in subset)})
    checks=[]
    def both(x,y,pool):
        assert not set(positions[x])&set(positions[y])
        for a,b in ((x,y),(y,x)):
            checks.append(cross(s,a,b,pool))
    both('bbh','files',full)
    both('A','B',sorted(s['A']))
    for x in ['A','B']:both(x,'Q',sorted(set(s[x])&set(s['Q'])))
    for x,y in combinations(['V','Y','Z'],2):both(x,y,['pi','routed'])
    both('P','R',['proof','routed'])
    # 한쪽 요인을 먼저 고정한다.
    by_factor=[]
    for p in ps:
        for x,y in (('bbh','files'),('files','bbh')):
            by_factor.append({'고정':PROMPTS[p],**cross(s,x,y,[p+str(t) for t in ts])})
    for t in ts:
        for x,y in (('bbh','files'),('files','bbh')):
            by_factor.append({'고정':str(t)+'개',**cross(s,x,y,[p+str(t) for p in ps])})
    sensitivity=[cross(s,x,y,full,'값') for x,y in [('bbh','files'),('files','bbh')]]
    cost=summary(ledger)['비용']
    assert sum(e[0]+e[2] for row in ledger for e in row['events'])==cost
    return {'자료':{'세트수':len(s),'구성기록':sum(map(len,s.values())),'턴':len(ledger),'토큰':cost,
                  '세트별문항수합':sum(map(len,positions.values())),'고유번호수':len(freq),'중복번호수':len(repeated),
                  '빈도별번호수':dict(Counter(freq.values())),'공유':overlaps},
            '세트':{NAMES[k]:local(g) for k,g in s.items()},'공유문항전부제외':secondary,
            '통제비교':panels,'통제요약':controls,'교차적용':checks,'한요인고정교차':by_factor,'값기준교차':sensitivity}

def check(result):
    for r in result['교차적용']+result['한요인고정교차']:
        assert r['엄격손실']>=0
        if not r['엄격손실']:assert r['추가비용']>=0
    for group in result['세트'].values():
        assert group['문항']==sum(group['한턴제외선택'].values())
        assert group['최선'] in group['구성별']
    return result

def markdown(x):
    sets=x['세트'];d=x['자료']
    fwd,rev=x['교차적용'][:2]
    lines=['# 첫 요청을 줄인 구성이 다른 과제에서도 유리할까','',
      f"추론에서 고른 **{fwd['옮긴구성']}**를 파일 과제에 적용하면 엄격 정답은 10개로 같지만 그 과제에 맞춰 고른 구성보다 **{fwd['추가비용']:,}토큰({fwd['추가율']:.1f}%)** 더 든다. 반대로 파일에서 고른 **{rev['옮긴구성']}**를 추론에 쓰면 12개를 모두 맞히고 **{rev['추가비용']:,}토큰({rev['추가율']:.1f}%)** 더 든다. 두 영역 중 어느 쪽인지 모른다면 이 두 후보 중에서는 문맥·5가 관측된 최대 손해가 작다.",
      '', '## 비교 방법','',
      f"단기 실측 {d['세트수']}세트, 구성별 기록 {d['구성기록']}개, {d['턴']}턴의 신규 입력과 출력 {d['토큰']:,}토큰을 사용했다. 캐시 읽기와 금액은 비용에서 뺐다. 같은 세트 안의 모든 구성에서 문항 번호와 순서가 일치했다. ‘문맥·5’는 문맥 지침과 초기 도구 5개의 조합이고 ‘결합·2’는 실행·문맥을 결합한 지침과 초기 도구 2개의 조합이다. 기록에 남은 지침 이름과 도구 수로 구성을 분류했다. 지침 원문과 개별 도구의 실제 노출 여부는 이 숫자만으로 확인할 수 없다.",
      '',
      '먼저 엄격 채점 정답 수가 가장 많은 후보를 고르고 동률이면 비용이 낮은 쪽을 골랐다. 선택 세트와 적용 세트에서 공통으로 관측한 후보만 남겼다. 적용 세트의 사후 최선과 차이를 계산했으며, 선택에는 적용 세트의 정답과 비용을 쓰지 않았다. 자료를 보고 설계한 회고 비교이므로 독립적인 미래 시험의 성능을 보장하지 않는다.',
      '', '## 한쪽 조건만 바꾼 비교','',
      '추론과 파일은 지침 4종과 도구 수 3종의 12개 조합이 모두 있다. 실무 두 세트에는 지침 2종과 도구 수 3종이 모두 있다. 표의 숫자는 대안에서 출발 구성을 뺀 값이다. 도구 비교는 5개에서 출발하고 지침 비교는 기본에서 출발한다. 첫 호출 비용에는 그 호출의 출력도 포함한다.',
      '', '| 세트 | 출발 → 대안 | 엄격 정답 차이 | 첫 호출 | 이후 호출 | 전체 | 후속 캐시 0 횟수 차이 |',
      '|---|---|---:|---:|---:|---:|---:|']
    for k,rows in x['통제비교'].items():
        for r in rows:
            if (r['시작'],r['대안']) not in [('기본·5','기본·2'),('문맥·5','문맥·2'),('기본·5','문맥·5'),
                                            ('기본·5','기본·3'),('기본·3','결합·3')]:continue
            lines.append(f"| {k} | {r['시작']} → {r['대안']} | {r['엄격']:+} | {r['첫호출']:+,} | {r['이후']:+,} | {r['비용']:+,} | {r['후속캐시영']:+} |")
    lines+=['',
      '두 영역 모두 기본 지침에서 도구를 5개에서 2개로 줄이면 첫 호출은 373토큰 줄었다. 이후 비용은 두 영역 모두 증가했다. 파일에서는 첫 호출 이후 캐시가 0인 호출이 4회 더 있었다. 캐시 차이와 도구 사용 경로가 함께 달라졌으므로 어느 한쪽만의 인과 효과로 해석할 수 없다.',
      '',
      '파일에서 기본·5는 값 일치 10개, 엄격 일치 6개다. 문맥·5는 값과 엄격 일치가 모두 10개이고 76토큰 더 들었다. 값 일치만 채점하면 기본·5가 최저비용이다. 이 네 건은 원래 대조표에서 쉼표와 슬래시를 같은 구분자로 간주하면 통과한다. 형식이 필요한 과제는 엄격 판정을 유지한다.',
      '', '## 추론에서 고른 규칙을 파일에 적용한 결과','',
      '| 고정 조건 | 추론에서 선택 | 파일의 사후 최선 | 엄격 정답 손실 | 추가 토큰 |',
      '|---|---|---|---:|---:|']
    for r in x['한요인고정교차']:
        if r['선택세트']=='추론':
            lines.append(f"| {r['고정']} | {r['옮긴구성']} | {r['현지최선']} | {r['엄격손실']} | {r['추가비용']:+,} |")
    lines+=['',
      '추가 토큰이 음수인 행은 비용을 아끼면서 정답을 잃은 경우다. 문맥 지침을 고정한 채 도구 수만 고르면 4개를 덜 맞히고 1,783토큰을 더 썼다. 이 표의 일곱 비교는 같은 문항과 후보를 다시 사용했다.',
      '',
      '실무 두 세트에서는 공통 6개 중 기본·3이 모두 최선이었다. 단문과의 공통 3개만 남겨도 실무의 선택은 같다. 단문에서 기본·3은 결합·3과 똑같이 세 문제를 맞히면서 1,935토큰을 더 썼다. 실무 두 세트의 선택이 같아서 단문 검산은 한 건으로 센다.',
      '', '## 세트별 선택과 안정성','',
      '각 세트에서 관측한 모든 후보를 포함했다. 구성의 단순성은 장부에서 직접 측정할 수 없어 첫 호출 비용이 가장 낮은 구성을 비교 대상으로 삼았다. 유지 횟수는 문항 한 개씩을 모든 후보의 집계에서 뺐을 때 원래 선택이 유지된 횟수다. 뒤따르는 대화와 캐시 경로를 다시 실행하지 않았으므로 특정 턴에 대한 민감도만 보여 준다.',
      '', '| 세트 | 후보 수 | 우선 선택 | 엄격 정답 | 토큰 | 첫 호출 최소 | 정답 손실 | 추가 토큰 | 선택 유지 |',
      '|---|---:|---|---:|---:|---|---:|---:|---:|']
    for k,g in sets.items():
        w=g['최선'];r=g['구성별'][w]
        lines.append(f"| {k} | {g['비교수']} | {w} | {r['엄격']}/{g['문항']} | {r['비용']:,} | {g['최소첫호출']} | {g['최소첫호출의엄격손실']} | {g['최소첫호출의추가비용']:+,} | {g['한턴제외선택'].get(w,0)}/{g['문항']} |")
    lines+=['',
      '추론에서 결합·2와 문맥·2의 차이는 4토큰이다. 단 한 번의 비용 순위가 재실행에서도 유지된다고 보기 어렵다. 혼합·판독·검토 세트는 지침과 도구를 한쪽씩 고정한 조합이 부족하여 구성 전체로만 비교했다.',
      '', '## 중복과 적용 범위','',
      f"세트별 문항 수 합은 {d['세트별문항수합']}개이고 고유 번호는 {d['고유번호수']}개다. 이 중 11개가 두 번, 1개가 세 번 등장했다. 재편성 12개는 혼합③과 혼합④에서 각각 6개를 다시 썼다. 검토①에도 이 중 한 문항이 남아 있다. 번호가 달라도 의미가 같은 문제인지는 확인할 수 없다.",
      '',
      '공유한 문항을 모든 세트에서 제거하면 재편성은 남는 문항이 없고 혼합③과 혼합④는 각 2개, 검토①은 6개가 남는다. 세 세트의 선택은 각각 분기형, 분기형, 검증형으로 유지됐다. 추론·파일·실무·단문의 교차 비교는 공유 문항이 없다.',
      '',
      '한 구성당 한 번 관측한 결과다. 과제별 문항 수가 작고 같은 대화 안의 여러 턴은 서로 영향을 준다. 짧은 기록으로 장기 비용이나 다른 모델의 성능까지 추정하지 않았다. 새 과제에서는 엄격 채점 기준을 먼저 정한 뒤, 첫 호출과 이후 비용을 나눠 두 후보를 같은 문제로 다시 비교하는 편이 안전하다.']
    return '\n'.join(lines)+'\n'

if __name__=='__main__':
    result=check(calculate(json.loads((ROOT/'numeric.json').read_text())['short']))
    assert result['자료']['턴']==564 and result['자료']['고유번호수']==94
    assert [r['추가비용'] for r in result['교차적용'][:2]]==[1813,363]
    assert [r['엄격손실'] for r in result['한요인고정교차'][::2]]==[4,0,4,0,0,4,4]
    (ROOT/'transfer.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    (ROOT/'transfer.md').write_text(markdown(result))
