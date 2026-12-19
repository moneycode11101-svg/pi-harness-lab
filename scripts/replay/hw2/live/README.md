# HW2 합성 블라인드 평가

[HW1](../../hw/live/README.md)의 격리 Pi 브리지와 SDK 1.10.0을 쓴다. 독립된 네 문제를 네 조건에서 한 번씩 측정한다. 한 칸은 한 세션이다. 정답률과 비용의 표본 단위는 문제 4개다.

## 예측 입력

Node 24.19에서 이 폴더를 기준으로 실행한다.

```sh
node run.mjs --dry-run
```

출력은 `{plan, seal, codeHash}`다. [공개 입력](public.mjs)의 `plan`과 `seal`을 직접 가져와도 된다. 예측기는 정답, 채점 코드, 모의 응답, 실측 장부를 읽지 않는다. 이 분리는 파일·실행 경로로 구현했다. 같은 디스크에 접근할 수 있는 연구자를 기술적으로 차단하지는 않는다.

- `plan.tasks[id]`는 `id, family, prompt, fileCount, requiredReads, estimatedBytes, evidenceRequired, files, absent`를 담는다. `requiredReads`는 질문이 읽도록 지시한 파일 수다. 인용된 이름은 빼고 센다. `estimatedBytes`는 공개 파일 본문의 UTF-8 바이트 합이다. 관련 파일만 각 세션의 읽기 전용 작업 폴더에 제공한다.
- `base`는 기본 지침과 두 도구, `check`는 검증 문장 추가, `defer`는 처음에 `load_tools`만 노출, `both`는 두 변경을 함께 쓴다. `plan.arms`, `checkLine`, `router`, `tools`는 HW1과 같다. 권한 범위는 같다.
- `plan.order`의 첫 두 문제는 시간·개정 순서와 키 대조, 뒤 두 문제는 반올림과 순서 조작이다. 각 조건은 네 위치에 한 번씩 온다. 문제 안에서 바로 앞뒤에 오는 서로 다른 두 조건의 순서쌍도 모두 한 번씩이다.
- `seal`은 공개 계획의 해시다. 여기에 HW1 원본과 채점기 해시가 포함된다. `codeHash`는 HW2 어댑터까지 묶은 실행 코드 해시다. 예측 파일의 최상위 `seal`과 `predictions`를 잠근다. `predictions.t01.byArm.base`처럼 문제와 조건별 예측을 모두 채운다. 실행기는 일치하는 봉인과 비어 있지 않은 예측, 잠금 파일의 바이트 해시만 확인한다. 예측 지표와 16칸의 완전성은 사전등록 단계에서 확인한다.

## 실행과 검증

`ROOT`는 기존 격리 연구 폴더, `LOCK`은 사전등록한 JSON 경로, `OUT`은 새 비공개 장부의 절대 경로다. 다음은 외부 호출 없는 검사다. 모의 실행은 Pi SDK에 고정 응답을 넣는다. 모의 성공률과 호출 수, 바이트 수는 모델의 실측 성적과 분리한다.

```sh
node --test test.mjs
node run.mjs --dry-run --root "$ROOT"
node mock.mjs "$ROOT"
```

실측은 연구 책임자가 예측을 잠근 뒤 명시적으로 시작한다. 아래 첫 명령은 최대 12세션, 둘째는 같은 장부의 나머지 세션이다. 마지막 명령은 추가 호출 없이 검산한다.

```sh
node run.mjs --live --root "$ROOT" --lock "$LOCK" --out "$OUT" --sessions 12
node run.mjs --live --root "$ROOT" --lock "$LOCK" --out "$OUT" --resume
node run.mjs --verify --lock "$LOCK" --out "$OUT"
```

[실행 어댑터](run.mjs)는 HW1 네 파일의 해시를 확인하고 가드·브리지·실행기 원문을 임시 폴더에서 재사용한다. HW1의 계획과 장부는 유지한다. HW2의 누적 상한은 신규 입력과 출력 합계 28,000개다. 전송 전마다 이미 쓴 양에 요청 본문의 UTF-8 바이트 수, 여유 512개, 출력 최대 384개를 더해 판단한다. 서버 내부 추가량은 직접 알 수 없다. 한 세션은 최대 5요청이다. 예산 종료, `$OUT.pause`, 미계량 요청과 중단 후 재개 방식은 HW1과 같다.

## 해석

- `valid`는 측정 정상 여부다. 미완료 행의 채점값은 null이다. `value`는 순서대로 추출한 정수와 필요한 문자 배열, `format`은 출력 형식, `unit`은 해당 단위, `exact`는 앞뒤 공백 제거 후 문자열 일치다.
- `citation`은 인용 파일과 행 목록 일치다. `evidence`는 인용이 맞고 해당 행이 허용된 읽기로 반환되어 다음 모델 요청에 실렸을 때만 참이다. 무파일 문제는 두 지표 모두 null이다.
- `strict`는 문자열 일치와 필요한 근거를 모두 요구한다. 도구 금지가 명시된 마지막 문제에서는 도구를 한 번이라도 요청하면 엄격 채점을 통과할 수 없다. `unnecessary`에는 무파일 문제의 도구 요청 수를 기록한다.
- 실측 채택 전에는 `mode=live`, `complete=true`, `pending=null`, `amount.unknown=0`, `codeMatches=true`와 잠금 파일 일치를 함께 확인한다. 기존 장부의 첫 요청·후속·도구·캐시·시간 지표는 [HW1 명세](../../hw/live/README.md)에 따른다.
