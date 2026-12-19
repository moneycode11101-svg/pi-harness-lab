# HW2 · Pi 지침과 도구 변경 시뮬레이터

[실측 결과](../../../실측-HW2.md) · [논문 대조](../../../조사-HW2.md) · [사전 기준](../../../계획-HW2.md) · [간단한 수치](results/summary.json)

Python 3.11 이상과 Node 24를 쓴다. 아래 명령은 이 폴더에서 실행한다. 추가 패키지, 모델, 인증, GPU 연결은 필요 없다. 실행기는 질문 원문과 사용자 파일을 받지 않는다. 계정 호출이 가능한 별도의 [실험 실행기](live/README.md)는 아래 검산에 쓰지 않는다.

## 직접 비교

```sh
python3 -B simulate.py --turn 240,1,213,1
python3 -B simulate.py --turn 330,0,0,0 --include-hw2
python3 -B simulate.py --preset short --turn 240,1,213 --turn 80,0,0
python3 -B simulate.py --preset field --turn 60,0,0 --turn 100,1,600 --turn 80,0,0 --lose-cache-on 2 --json
```

`--turn`은 입력 문장 UTF-8 바이트, 요구하는 자료 수, 해당 텍스트 자료의 총 바이트, 근거 요구 여부(선택, 0 또는 1) 순이다. 후자의 세 항목은 미상일 때 물음표로 둔다. 예를 들어 `--turn '180,1,?,1'`은 원본 크기를 모르는 자료 한 건이다. 무파일과 자료 존재 여부 미상을 구별한다. 여러 턴이면 차례대로 지정한다. 턴 예시는 합성 시나리오다.

| 구성군 | 바꿀 수 있는 요소 | 제한 |
|---|---|---|
| `reader` | 기본, 검증 한 문장, 읽기 지연, 두 변경 | 새 세션의 첫 과제 한 개. 기존 12건만 사용하며 `--include-hw2`로 개발 실측 16건을 더할 수 있다 |
| `short` | 기본, 실행 지침, 문맥 지침, 두 지침을 합친 구성과 도구 2·5·11개 | 12개 조합. 학습 길이는 최대 12턴 |
| `field` | 기본 또는 결합 지침과 도구 3·5·6개 | 6개 조합. 이름이 같은 도구도 초기 목록과 순서를 확인한다 |

`--lose-cache-on 2`는 두 번째 사용자 요청의 첫 호출에서 접두부가 전부 빗나가는 가정이다. 해당 요청의 전체 입력 길이는 유지한다. 원래의 노출 이력이나 대화 자체를 지우지 않는다. `--json`에는 시스템 지침 ID, 최초 도구, 예측 도구·모델 호출 수, 신규 입력과 출력, 캐시 읽기, 경계 가정별 결과가 나온다. 도구 수는 조건부 평균이어서 소수일 수 있다. 모델 요청은 경로를 만들기 위해 정수로 반올림한다.

- `lowest_expected_net`은 같은 구성으로 끝까지 갈 때 신규 입력과 출력 합계가 가장 작게 나온 실험 후보다. `lowest_worst_case_net`은 비교 경계를 960·1,024·1,088로 바꾸었을 때 가장 비싼 경우를 최소화한다. 세 경계는 민감도 확인용이며 신뢰구간이 아니다.
- `isolated_turn_rank`는 각 턴을 별개로 고른 진단이다. 중간에 시스템 지침을 바꾼 후의 경로와 같지 않다. `strict_index`는 관측에 완화를 적용한 미교정 지표다. 성능을 구분할 근거가 적어 `calibrated_success_probability`는 비워 둔다. `keep_for_deployment`는 기존 구성이다.
- 등록되지 않은 지침의 의미를 읽거나 실제 자유문장을 평가하지 않는다. 시험한 선택지 밖의 도구·지침은 거부한다. 동일 구성의 다른 작업을 빌린 경우나 아직 실측하지 않은 길이도 구별한다. 설치 앱·프로필에 쓰는 경로가 없다.

## 검산

```sh
python3 -IB archive.py --check
python3 -B forecast.py --verify
python3 -B transfer.py --verify
python3 -B evaluate.py --verify
python3 -IB -m unittest discover -s . -p 'test_*.py'
node --test live/test.mjs
```

- [자료 조립](archive.py)은 [기존 숫자 원장](../numeric.json), 실험 계획, 최초 도구 명세를 검증한다. `archive.py --check`는 저장한 숫자 내보내기를 검사한다. 완전한 원자료에서 재생성하는 `archive.py --source-root ...`만 별도의 로컬 연구 폴더가 필요하다. `extract.py`도 원 실행의 비공개 장부가 있을 때만 다시 돌린다. [공개 가능한 숫자 필드](results/measured.json)만 연구일지에 둔다.
- [기본 예측](world.py)은 동일 질문에서 측정된 변경 쌍에 가중치를 둔다. 숫자를 생성할 때 관측한 질문 수로 정규화한다. [동결](forecast.py)은 채점 전 알 수 있는 질문 정보와 프로그램 해시로 [예측](results/lock.json)을 재생성하고 바이트 단위로 비교한다. 여기에는 선행 실험의 등록 자료만 들어간다.
- [채점](prospective.py)과 [손실](score.py)은 신규 입력과 출력 합계, 읽기 비율, 엄격 통과·값·근거의 차이, 동률, 단순 정책과 사후 최선을 분리한다. WAPE는 절대오차 합을 실측 합으로 나눈 값이며 분모가 0이면 비워 둔다. 채점이 다른 경우에만 순위를 평가한다. 예측 동점의 가중치는 0.5다.
- [회고](backtest.py)에서는 동일 세션·관련 질문·과제군을 함께 가린다. [요청 분리](phase.py), [도구 반환량](structural.py), [외부 실험](transfer.py)은 사후 개발용이며 사전 결과에 덮어쓰지 않는다. [품질 진단](quality.py)은 외부 예시를 학습 대상에 섞지 않는다.
- [직전 길이 규칙](prefix.py)과 [세션 전개](session.py)를 구별한다. 후자는 학습 대화에서 요청별 전체 입력의 증가량을 복원하고, 평가할 대화는 예상 증가량으로만 다음 요청을 만든다. [세션별 비교](session_eval.py)에서는 배정된 한 설정으로 대화를 끝까지 유지한다. [시간순 보정](online.py)은 각 예측을 저장한 뒤에만 해당 관측을 넣는다.
- [전체 계산](evaluate.py)은 저장한 숫자와 다섯 묶음의 상세 결과, 요약을 대조한다. 고정한 예측과 성능이 검증된 정책을 구분한다. 결과는 [새 실측](results/prospective.json), [과제군](results/groups.json), [외부](results/transfer.json), [세션](results/sessions.json), [시간순·지침](results/diagnostics.json)에 있다. 재계산이나 시험은 구독 호출을 발생시키지 않는다.
