"""Retrospective local lookup. Selector sees only the next question and past answers."""
from collections import Counter
import re

# Grammar inferred from the first 80 turns. Never consult metadata or a future row.
REGISTER = re.compile(r'V(\d+) 키 ([A-Z]+), 기준 (\d+)')
LOOKUP = re.compile(r'^V(\d+)\..*? (R\d+)의 zone/units만')
REVISED = re.compile(r'^V(\d+) 표를 재발행.*? (R\d+)의 현재 zone/units증감')
ASK = re.compile(r'^V(\d+) 점검.*?V(\d+) 처음 키/V(\d+) 재발행 전 조회한 zone/현재 버전 기준값')
PAIR = re.compile(r'([A-Z]+)/(-?\d+)')


def select(stream):
    states, old, latest = {}, {}, {}
    current_state = current_zone = None
    counts = Counter()
    decisions = []
    for i,(q,response) in enumerate(stream,1):
        query = ASK.search(q)
        if query:
            here,first,before = map(int,query.groups())
            options = {
                'versioned':(states.get(first),old.get(before),states.get(here)),
                'replacedZone':(states.get(first),latest.get(before),states.get(here)),
                'currentOnly':(current_state,current_zone,current_state),
            }
            # Distinct source identities, not string equality. The current
            # version is assumed to remain in the uncompressed working block.
            requested = {('state',first),('lookup',before),('state',here)}
            past = sum(v!=here for _,v in requested)
            decisions.append((i,options,len(requested),past))
            continue
        m = REGISTER.search(q)
        if m:
            version,key,baseline=m.groups()
            current_state=(i,key,baseline)
            states.setdefault(int(version),current_state)
            counts['register']+=1
            continue
        m,n = LOOKUP.search(q),REVISED.search(q)
        if m or n:
            version=int((m or n)[1])
            parsed=PAIR.fullmatch(response.strip())
            counts['lookup' if m else 'revision']+=1
            if not parsed:
                counts['unparsedLookup' if m else 'unparsedRevision']+=1
                continue
            entry=(i,parsed[1],parsed[2])
            if m:
                old.setdefault(version,entry)
            latest[version]=current_zone=entry
    counts['stored']=len(states)+len(old)
    return decisions,counts
