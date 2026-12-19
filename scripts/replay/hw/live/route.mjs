/**
 * 연구용 후보. 사용자 선택 시 새 세션의 첫 도구 목록만 정한다.
 * 기존 12세션에는 질문만 있었다. 첨부·동작을 나중에 부여한 구성은
 * 사후 가정이며 이 정책의 판별력·성능을 실측한 자료가 아니다.
 *
 * const r = createReadRoute()
 * const scope = {projectId, tabId, profileId, turnId}
 * const hints = [r.attachment(scope, 'input/v1.csv'), r.readRequest(scope, 'v2.csv')]
 * const names = r.initial({scope, mode:'explicit-files', available, current, hints})
 *
 * 호스트는 검증한 파일 첨부 또는 사용자가 직접 선택한 읽기 동작에만
 * 발급 함수를 쓴다. 문자열·도구 결과·모델 출력에서 표식을 만들지 않는다.
 * mode, available, current, scope도 호스트 상태다. 앱의 승인·경로 검사는
 * 실행 시 그대로 적용한다. 이 모듈에는 파일 조회, 모델 호출, 권한 부여가 없다.
 */
const fields = ['projectId','tabId','profileId','turnId']
const validId = value => typeof value === 'string' && value !== '' &&
  value === value.trim() && !/[\p{C}]/u.test(value)
function snapshot(scope) {
  if (!scope || !fields.every(key=>Object.hasOwn(scope,key))) return null
  const values = fields.map(key=>scope[key])
  return values.every(validId) ? values : null
}

// Host supplies one canonical project-relative file per event. Defer ambiguous spellings.
function explicitFile(file) {
  return typeof file === 'string' && file === file.normalize('NFC') &&
    file.split('/').every(part=>/^[\p{L}\p{N}_-]+(?:\.[\p{L}\p{N}_-]+)*$/u.test(part))
}

export function createReadRoute() {
  const issued = new WeakMap()
  function issue(scope,file) {
    const origin = snapshot(scope)
    if (!origin || !explicitFile(file)) return null
    const hint = Object.freeze(Object.create(null))
    issued.set(hint,origin)
    return hint
  }

  function initial({scope,mode,available,current=['load_tools'],hints=[]}) {
    const target = snapshot(scope)
    const allowed = new Set(Array.isArray(available) ? available : [])
    let ready = !!target && Array.isArray(hints) && hints.length > 0
    // Consume the whole batch, even for an expired scope or a non-selected mode.
    if (Array.isArray(hints)) {
      for (const hint of hints) {
        const origin = issued.get(hint)
        issued.delete(hint)
        if (!origin || !target || !origin.every((id,i)=>id === target[i])) ready=false
      }
    }
    if (mode !== 'explicit-files') {
      return Object.freeze(current.filter(name=>allowed.has(name)))
    }
    if (!allowed.has('load_tools')) return Object.freeze([])
    const tools = ['load_tools']
    if (ready && allowed.has('read')) tools.push('read')
    return Object.freeze(tools)
  }
  // Keep the issuing methods in the host. Serialized lookalikes cannot be used as hints.
  return Object.freeze({attachment:issue, readRequest:issue, initial})
}
