# HW1 검산

[등록한 기준](../../../계획-HW1.md) · [새 구독 실측](../../../실측-HW1.md) · [기존 벤치마크](../../../실측-HW1-채점.md) · [가상 압축](../../../실측-HW1-장기.md) · [독립 조사](../../../조사-캐시.md)

작업 경로는 이 폴더다. 아래 검산은 계정을 사용하거나 원격으로 자료를 보내지 않는다. Python 3.11 이상, C++17 컴파일러, Node 24를 사용한다. 원래 숫자 장부와 공개 자료의 검산용 집계가 부모 폴더에 있다. 승인된 계정으로 신규 실측을 하는 명령은 여기서 실행하지 않는다.

```sh
python3 -I -B -m unittest discover -s . -p 'test_*.py'
node --test live/test.mjs live/route.test.mjs
python3 -B inner_verify.py results/t4/inner100.json
python3 -B inner_verify.py results/t4/inner1000.json
python3 -B robust_verify.py --jitter
python3 -I -B persistence.py
python3 -I -B feedback.py
python3 -I -B paths.py
python3 -I -B paired_terminal.py
python3 -I -B gold_memory.py | cmp - results/gold_memory.json
python3 -I -B retrospective.py | cmp - results/retro.json
python3 -I -B independent_context.py | cmp - results/independent.json
```

- [benchmarks.py](benchmarks.py)는 동일한 문항의 관측끼리만 연결한다. `--summary`는 요약, `--output 새파일`은 결과 저장이다. `source_audit` 항목만 로컬 원본을 요구한다. `HW_EVIDENCE_ROOT` 또는 `--evidence-root`로 과거 원본을 제공할 때는 [해시 일치](benchmarks_sources.py)가 필요하다. 장부 해시와 판정값을 보고 원문 정답까지 복원할 수는 없다.
- [paired_terminal.py](paired_terminal.py)는 난이도마다 문항 3개가 고정된 아홉 문제의 짝을 보존해 백분위 구간을 계산한다. [gold_memory.py](gold_memory.py)는 공개 장기 기억 실험의 기존 묶음과 필수 발화 판정만 읽는다.
- [paths.py](paths.py)는 100턴의 시간 순서를 지키며 직전 선택의 결과만 갱신하는 회고다. [retrospective.py](retrospective.py)는 과제군 사이의 중복과 부모 설정의 결측을 다룬다. 둘 다 처음 보는 대화의 품질을 예측했다고 간주하지 않는다.
- [extract.mjs](extract.mjs)는 로컬 전용 원문 실측 장부에서 계정·입출력 본문을 제거하고 계량과 성공 여부만 남긴다. [live](live/README.md)의 검증은 실측에 쓴 코드 해시를 요구한다. 연구용 원본과 같은 SDK가 있으면 `HW_PI_ROOT`로 모의 검증을 추가할 수 있다. [wire_audit.mjs](wire_audit.mjs)는 차례로 모의 실행 JSON, 검증한 비공개 장부, 새로운 출력 파일을 받는다. 모의 요청의 접두부와 실제 전송의 계량을 같은 증거로 취급하지 않는다.
- [feedback.py](feedback.py)는 세 과제 × 네 구성에서 관측한 조건부 비용을 정수로 재집계한다. [persistence.py](persistence.py)는 T4의 기존 결과만 읽어 압축 기준별 합계, 경로별 중앙값, 캐시 민감도를 분리한다. [test_release.py](test_release.py)는 Colab에 보낸 소스 식별자와 보관 결과, 실측 장부 사이의 일관성을 검사한다.

## T4와 CPU

[실행 정보](results/t4)는 상대 경로, 인수, 해시, 경과 시간과 결과 숫자를 담는다. 제출 환경의 장치 식별 정보나 계정 자료는 담지 않았다. 각 dispatch 파일의 경로 기준은 부모 폴더인 `scripts/replay`다. T4는 CuPy 14.0.1과 [replay.cu](../replay.cu)를 썼다. CPU는 같은 정수 커널을 C++로 컴파일한다. [별도의 비용 산식](large.py#L48-L128)과 비교하는 검사도 있다.

기존 결과 파일을 덮어쓰지 않는다. 새 폴더에 CPU로 하나를 재계산할 때의 예다. 전체 조건을 점검할 때는 고정한 수치와 비교하면 된다.

```sh
sample_dir=$(mktemp -d)
python3 -B inner.py --blocks 100 --out "$sample_dir/inner100.json"
python3 -B inner_verify.py results/t4/inner100.json --cpu "$sample_dir/inner100.json"
```

| 코드 | 입력과 출력 |
|---|---|
| [inner](inner.py) | 같은 시작점의 네 제안법 × 난수 20개. 학습 후 후보 해시를 고정하고 테스트·변화 일정에서 판정 |
| [robust](robust.py) | 처음 210턴의 관측만으로 원문 유지량과 압축 기준을 선택. 188K로 낮추는 경우와 240K 유지 |
| [cli_compare](cli_compare.py) | 같은 압축기를 쓴 CLI·Pi 투영과 실제 100턴 대조. 제품의 압축 동작은 미측정 |
| [large](large.py) | 272K와 400K 문맥, 6개 압축 기준, 요약 크기 2종. 한도만 바뀌었을 때 계량 불변 검사 |
| [robust_jitter](robust_jitter.py) | 같은 초반 기록 뒤 중단 일정만 바꾼 반례. 선택기 실패를 확인 |
| [independent_context](independent_context.py) | 새 GPU 호출 없이 별도 계산으로 기록 종류·최근 원문·캐시 조건 검산 |

실제 평가 예산과 계산 횟수를 섞지 않는다. 기존 자료 재계산과 독립 조사 비용은 새 12세션에 포함하지 않는다. 다시 측정할 때는 [등록 기준](../../../계획-HW1.md)과 분리할 수 있도록 새 출력과 계획을 사용한다.
