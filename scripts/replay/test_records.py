"""Small deterministic regressions for journal tables. Never opens a session or calls a model."""
import unittest, json, re
from pathlib import Path
from transitions import check as decomposition, read
from mix import check as envelope
from transfer import check,calculate
from reachability import availability,valid_rows
from lookup import select
ROOT=Path(__file__).resolve().parents[2]
def file(key):return json.loads((ROOT/'data'/key).read_bytes())
class Checks(unittest.TestCase):
    def test_prices(self):
        x=envelope(read('numeric.json'))
        a=x['strict-sessions-0']
        self.assertEqual(a['eligible'],10)
        self.assertEqual([z['stop']for z in a['intervals']],['5/512','353/1152','1'])
        self.assertEqual(a['minimax'],'context5')
        self.assertEqual(x['value-sessions-0']['minimax'],'base5')
        for rows in x['tail'].values():
            f,t=rows['fixed'],rows['per_task']
            self.assertEqual(f['pass'],f['tasks'])
            self.assertEqual(t['pass'],t['tasks'])
            self.assertLessEqual(f['net'],t['net'])
    def test_costs(self):
        result=decomposition()
        z=file('archives.json')['집계']
        for name,arm in [('명령행','cli'),('기본형','pi')]:
            m=result['terminal'][arm];q=z['터미널']['구성'][name]
            for k,n in [('net','비용'),('tail','후속비용'),('calls','호출'),('read','캐시'),('tools','도구')]:
                self.assertEqual(m[k],q[n])
            self.assertEqual(q['점수'],9)
        self.assertEqual(result['paired']['cli']['tail']-result['paired']['pi']['tail'],368)
        self.assertEqual(result['original']['pi']['tail']-result['paired15']['pi']['tail'],6336)
        self.assertEqual(result['tinyref']['net']-result['tinytest']['net'],611)
    def test_validity(self):
        q=file('retrieval.json')
        self.assertEqual(q['all']['queries'],q['sessions']*10)
        self.assertEqual(q['all']['versionedSources'],90)
        self.assertEqual(q['all']['replacedZoneAnswer'],9)
        x=availability(valid_rows(),None)
        self.assertEqual(x['possible'],3465);self.assertEqual(x['absent'],27)
        self.assertEqual(x['source_gaps'],q['storage']['unparsedLookup'])
        self.assertEqual(x['earlier_absent'],17)
    def test_roundtrip(self):
        # Invented records exercise overwriting and missing values.
        p=[('V1 키 XYZ, 기준 3',''),('V1. 조회 R1의 zone/units만','AA/20'),
           ('V1 표를 재발행 R1의 현재 zone/units증감','BB/2'),
           ('V2 키 QRS, 기준 1',''),('V2 점검 V1 처음 키/V1 재발행 전 조회한 zone/현재 버전 기준값','')]
        d=select(p)[0][0][1]
        self.assertEqual(d['versioned'][1],(2,'AA','20'))
        self.assertEqual(d['replacedZone'][1],(3,'BB','2'))
        p[1]=(p[1][0],'미확인')
        self.assertIsNone(select(p)[0][0][1]['versioned'][1])
    def test_transfer(self):
        q=check(calculate(read('numeric.json')['short']))
        self.assertEqual([v['추가비용'] for v in q['교차적용'][:2]],[1813,363])
    def test_links(self):
        for md in ROOT.rglob('*.md'):
            for key in re.findall(r'\]\(([^)]*)\)',md.read_text()):
                if key.startswith(('https:','http:','#')):continue
                target=md.parent/key.split('#',1)[0]
                self.assertTrue(target.exists(),str(target))
if __name__=='__main__':unittest.main()
