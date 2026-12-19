## 독립 조사 워커 답변

검색 요약에서 얻은 제안이다. [직접 확인한 내용과 적용 판단](../조사-캐시.md)을 함께 본다.

## 조사 결과

네 도메인을 동시 검색했으나 GitHub만 관련 사례를 확보했다. X·linux.do·Reddit은 확인 가능한 직접 사례 없음. 핵심 자료 1건은 직접 열람이 차단되어 아래 내용은 검색 요약 기준이다.

- [pi-cachepoint](https://github.com/HeyHugo/pi-cachepoint/) — Codex Plus/Pro 지원. 캐시 만료 직전 기존 대화 끝에 요약 요청을 추가해 접두부 재사용을 유도한다. 모델·시스템 프롬프트·활성 도구 변경이 실패 조건이다.
- [pi-openai-compaction](https://github.com/jordyvandomselaar/pi-openai-compaction) — Pi ≥0.63.0. OpenAI 네이티브 압축 결과를 저장·재사용하며 실패하면 기본 압축으로 복귀한다.
- [Pi 공식 캐시 검증 코드](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/test/sdk-codex-cache-probe-tool-loop.ts) — main 브랜치의 도구 반복 호출용 수동 검증 코드. 내부 구현은 미확인.

**권장 실험** — 활성 도구를 필요한 최소 집합으로 고정하고 기본 자동 압축·유휴 직전 압축·네이티브 압축을 동일 작업으로 비교한다. 압축 전후 캐시 읽기 토큰, 비캐시 입력량, 지연시간, 작업 복원 정확도를 기록한다.

조기 압축은 캐시 재사용에 유리할 수 있지만 기존 문맥 손실을 수반한다. 상충하는 실측 결과와 최적 압축 임계값, 구독 한도 절감 효과는 검증되지 않았다.
