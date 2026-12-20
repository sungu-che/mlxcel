# 서버 기능 및 배포 가이드

이 문서는 `mlxcel-server`와 `mlxcel serve` 진입점에 대한 운영자용 안내서입니다.
루트 README의 기능 요약을 확장하되,
[`llama-server-compat.md`](llama-server-compat.md)에 있는 필드 단위의 호환성 기록은
중복하지 않습니다.

두 진입점은 동일한 HTTP 서버를 시작하며 서버 옵션도 서로 일치하도록 유지됩니다.
`mlxcel serve`는 추가로 `--estimate-memory`와 `--force`를 제공하여,
시작 전에 한 번만 수행하는 메모리 사전 점검(preflight)을 지원합니다.

## 모델 및 스토어 인자

`--models-dir`의 의미는 이 플래그를 오프라인 명령이 소유하는지, 서버 진입점이 소유하는지에 따라 달라집니다.

| 대상 | 옵션 | 의미 |
| --- | --- | --- |
| `mlxcel generate`, `run`, `inspect`, `download`, `list`, `rm` | `--models-dir PATH` | mlxcel이 관리하는 모델 스토어를 재정의합니다. |
| `mlxcel-server`, `mlxcel serve` | `--model-store-root PATH` | 저장소 해석과 다운로드에 사용되는, mlxcel이 관리하는 모델 스토어를 재정의합니다. |
| `mlxcel-server`, `mlxcel serve` | `--models-dir PATH` | 멀티 모델 라우터 모드를 시작하고 체크포인트 하위 디렉터리를 직접 탐색합니다. |

`MLXCEL_MODELS_DIR`은 모델 스토어에 대한 서버 측 환경 변수 재정의로 그대로 유지됩니다.
서버 명령줄에서는 `--models-dir`을 `-m/--model`과 함께 사용할 수 없습니다.
기본이 아닌 스토어에서 단일 모델을 시작하려면 `--model-store-root`를 사용하십시오.

단일 모델 예시:

```bash
mlxcel-server -m Qwen3.5-0.8B-4bit --port 8080

mlxcel-server -m mlx-community/Qwen3.5-0.8B-4bit \
  --model-store-root /var/lib/mlxcel/models --port 8080
```

저장소 id, `MLXCEL_DEFAULT_ORG` 아래의 이름만 있는 모델, 로컬 체크포인트 경로를 사용할 수 있습니다.
`--revision`은 HuggingFace 리비전을 해석하지만, mlxcel 스토어는 리비전별로 네임스페이스가 나뉘지 않습니다.
동일한 저장소의 여러 리비전을 유지해야 하는 배포 환경에서는 별도의 `--model-store-root`를 사용하십시오.

## HTTP 인터페이스

로드된 모델이 해당 모달리티를 처리할 수 없더라도 라우트는 마운트됩니다.
이 경우 핸들러는 체크포인트에 따라 라우트 탐색 결과가 달라지게 하는 대신, 구조화된 capability 오류를 반환합니다.

| 인터페이스 | 주요 라우트 | 참고 |
| --- | --- | --- |
| OpenAI | `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/responses/compact`, `/v1/embeddings`, `/v1/models` | Responses는 id로 조회(retrieve), 삭제(delete), 취소(cancel)와 대화 compaction(`/v1/responses/compact` 또는 Codex `compaction_trigger` 입력 항목을 통한 명시적 방식, 또는 컨텍스트 창보다 긴 히스토리를 최대 8회의 요약 패스로 접는 `context_management`를 통한 자동 방식)도 지원합니다. |
| Anthropic | `/v1/messages`, `/v1/messages/count_tokens`, `/api/hello` | `/api/hello`는 Claude Code의 시작 프로브입니다(빈 200 응답, API 키로 보호됨). 로드된 채팅 템플릿과 공유 토큰 계산 경로를 사용합니다. Claude Code의 요청별 청구 스탬프(billing stamp)는 고정(pin)되어 프롬프트가 캐시된 접두사를 유지할 수 있습니다. [컨텍스트, 배치 및 캐싱](#컨텍스트-배치-및-캐싱)을 참조하십시오. |
| Retrieval | `/v1/rerank`, `/v1/reranking` | Cohere/Jina 호환 리랭킹 인터페이스입니다. |
| Audio | `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/audio/translations` | Kokoro TTS, 오디오를 지원하는 채팅 모델, Whisper는 [`audio-api.md`](audio-api.md)에 설명되어 있습니다. |
| Native llama-server | `/completion`, `/completions`, `/embedding`, `/embeddings`, `/tokenize`, `/detokenize`, `/infill`, `/apply-template` | 네이티브 응답 스키마는 OpenAI `/v1/...` 스키마와 의도적으로 구분됩니다. |
| 프롬프트 검사 | `/chat/completions/input_tokens`, `/responses/input_tokens` 및 `/v1` 별칭 | 생성과 동일한 경로로 렌더링하고 토큰화합니다. |
| 운영 | `/health`, `/props`, `/slots`, `/metrics`, `/lora-adapters` | 일부 변경 및 조회 세부 기능은 해당 플래그로 활성화됩니다. |
| mlxcel 확장 | `/v1/cache/stats`, `/v1/cache/reset`, `/v1/internal/mtp-policy` | 프롬프트 캐시 및 적응형 speculative decoding 상태입니다. |

`/v1`이 아닌 대부분의 편의용 별칭은 계속 사용할 수 있습니다.
두 가지 별칭은 마이그레이션 시 중요한 예외입니다. `/completions`와 `/embeddings`는 이제 네이티브 `llama-server` 스키마를 반환합니다.
OpenAI 객체를 기대하는 클라이언트는 `/v1/completions`와 `/v1/embeddings`를 사용해야 합니다.

`POST /v1/chat/completions`와 `POST /v1/messages`는 유효 모델 컨텍스트에 여유가 없는 히스토리를 압축(compaction)합니다.
배치 스케줄러는 생성 허용(admission) 중에 미디어 프롬프트를 확장한 뒤 검사합니다.
두 엔드포인트 모두 `context_management`를 받아 더 이른 토큰 임계값을 설정하거나 `[]`로 옵트아웃할 수 있습니다.
압축은 응답이 시작되기 전에 완료되며 일반 JSON 또는 SSE 응답 스키마를 사용합니다.
[Chat Completions and Messages compaction](responses-api.md#chat-completions-and-messages-compaction)을 참조하십시오.

`POST /v1/completions`는 `prompt`를 문자열 또는 정확히 문자열 하나를 담은 배열로 받습니다.
예를 들어 `"prompt": ["Hello"]`는 스트리밍과 비스트리밍 요청 모두에서 `"prompt": "Hello"`와 똑같이 처리됩니다.
빈 배열이나 프롬프트가 여러 개인 배열은 `invalid_request_error` JSON 본문과 함께 HTTP 400을 반환하므로, 요청마다 프롬프트를 하나씩 보내십시오.
토큰 ID 배열과 그 밖의 JSON 타입은 지원되지 않습니다.
빈 문자열은 무조건 생성을 위한 유효한 요청으로 남지만, 공백만으로 이루어진 비어 있지 않은 문자열은 거부됩니다.
이 정책은 단일 노드 HTTP 서버, 분리형(disaggregated) HTTP 라우터, 직접 Rust 호출을 포함한 `InProcessServer::complete`가 공유합니다.
검증은 디스패치나 스트리밍 설정 이전에 수행됩니다.
프롬프트 배칭, 토큰 ID 입력, 여러 선택지(`n > 1`)는 별도의 후속 작업으로 남아 있습니다.

`/v1/chat/completions`, `/v1/responses`, `/v1/messages`, 그리고 `/v1/messages/count_tokens`는 `/v1`이 없는 해당 별칭들과 함께, 파싱할 수 없는 요청 본문에 대해 `/v1/completions`와 동일한 방식으로 응답합니다. 가용성 확인, 디스패치 또는 스트리밍 설정 전에 파서의 메시지를 담은 1 KiB로 잘린 `invalid_request_error` JSON 본문으로 응답합니다. 잘못되었거나 빈 JSON, 그리고 `model`과 같이 누락되거나 타입이 잘못된 필드는 HTTP 400을 반환하며, 누락되었거나 JSON이 아닌 `Content-Type`은 HTTP 415를 반환합니다. Anthropic 라우트는 자체 오류 엔벌로프인 `{"type": "error", "error": {...}}`를 사용하며, `count_tokens`는 `/v1/messages`와 정확히 동일하게 응답합니다. 분리형(disaggregated) HTTP 라우터의 `/v1/chat/completions`도 크기 제한을 초과한 본문에 대한 HTTP 413을 포함하여 동일하게 동작합니다. 단일 노드 서버에서는 서버 전반의 단일 계층이 Anthropic 라우트를 포함한 모든 HTTP 413에 대해 OpenAI 엔벌로프로 응답합니다.

비디오 입력은 요청당 `--max-video-decode-bytes`(기본값 4 GiB, 환경 변수 `MLXCEL_VIDEO_MAX_DECODE_BYTES`)로 제한되며, 이는 요청 내 모든 클립의 디코딩된 프레임 바이트 합계입니다.
네이티브 비디오 패밀리는 프로세서가 사용하는 크기보다 큰 프레임을 ffmpeg가 디코딩하는 동안 축소하며, 예산은 그 디코딩된 크기로 차감됩니다.
예산을 초과하는 요청은 프레임을 디코딩하기 전에 코드 `video_decode_budget_exceeded`와 함께 HTTP 400을 받으며, 메시지에는 요청된 바이트와 허용된 바이트, 프레임 수, 디코딩 해상도, 그리고 플래그 이름이 담깁니다.
다른 비디오 제한은 [`environment-variables.md`](environment-variables.md)를 참조하십시오.

`compat/llama-server/b10621/` 아래에 체크인된 b10621 매니페스트가 공식 호환성 목록입니다.
고정된(pinned) 모든 옵션, 라우트, 네이티브 completion 필드를 지원(supported), 별칭(aliased), 해당 없음(not applicable),
설계상 다름(different by design) 중 하나로 분류하며, 보류된 항목은 없습니다.
정확한 스키마, 차이점, 마이그레이션 참고 사항은
[`llama-server-compat.md`](llama-server-compat.md)를 참조하십시오.

## 컨텍스트, 배치, 캐싱

`--ctx-size`는 전체 컨텍스트 예산입니다. 기본값 `0`은 모델로부터 예산을 도출합니다.
`--parallel -1`은 자동 설정이며 현재 통합 컨텍스트 예산 방식으로 네 개의 슬롯으로 결정됩니다.
모든 슬롯이 전체 윈도우를 사용할 수 있고, 스케줄러가 모든 슬롯에 걸친 공유 활성 토큰 총합을 강제합니다.
명시적인 양수 `--parallel`은 `--kv-unified`가 함께 설정되지 않는 한 슬롯별로 분할된 윈도우를 유지합니다.
`--no-kv-unified`는 자동 슬롯 수에서도 분할 윈도우를 강제합니다.
캐시 레이아웃상 배치할 수 없는 패밀리는 로드 후 유효 decode 행 하나로 제한되지만, 요청별 컨텍스트 윈도우는 줄어들지 않습니다.
`/props`, `/slots`, `/v1/models`가 보고하는 값은 로드 후의 전체 윈도우 값입니다.

```bash
mlxcel-server -m Qwen3.5-0.8B-4bit \
  --ctx-size 65536 --parallel 4 --port 8080
```

연속 배칭(continuous batching)과 프롬프트 프리픽스 캐싱은 기본적으로 활성화되어 있습니다.
네이티브 `cache_prompt` 요청 필드를 사용하면 요청별로 조회와 제공(donation)을 모두 끌 수 있습니다.
캐시 히트 시 prefill이 두 부분으로 나뉘어 수행되어 반올림 결과가 달라질 수 있으므로,
greedy 출력이 캐시 상태에 의존하면 안 되는 경우에는 `cache_prompt: false`를 보내십시오
([`llama-server-compat.md`](llama-server-compat.md#재현-가능한-greedy-출력-cache_prompt-false를-보내십시오) 참조).
`/v1/cache/stats`는 캐시 상태를 보고하며, `POST /v1/cache/reset`은 캐시를 비웁니다.
컨텍스트 시프팅(context shifting)은 b10621과 일치하도록 기본적으로 비활성화되어 있습니다.
애플리케이션이 너무 긴 대화의 일부를 의도적으로 유지하려면 `--context-shift`를 활성화하고 `--keep`을 설정하십시오.

Claude Code는 시스템 프롬프트를 `x-anthropic-billing-header` 스탬프로 시작하는데, 이 스탬프의 `cch` 값은 매 요청마다 바뀌고 네 번째 `cc_version` 부분은 매 세션마다 바뀝니다. Anthropic Messages 라우트에서 서버는 렌더링 전에 이 두 값을 동일한 길이의 `f` 문자로 대체하므로, 턴이 스탬프에서 멈추지 않고 이전 프롬프트 전체를 재사용할 수 있습니다. 정확한 헤더로 시작하는 최상위 `system` 텍스트만 처리됩니다. 클라이언트의 텍스트를 수정 없이 그대로 전달하려면 `MLXCEL_ANTHROPIC_PIN_BILLING_STAMP=0`을 설정하십시오.

스케줄러와 분리형(disaggregated) 서빙에 대한 자세한 내용은 [`CONTINUOUS_BATCHING.md`](CONTINUOUS_BATCHING.md)를,
KV cache 모드는 [`turbo-kv-cache.md`](turbo-kv-cache.md)를 참조하십시오.

### 외부 프리픽스 티어

`--external-prefix-dir DIR`(기본값 꺼짐)은 프롬프트 캐시 뒤에 두 번째 티어를 추가합니다.
완전한 프롬프트 청크는 비공개 디렉터리에 게시되며, 디렉터리, 모델 콘텐츠, 네임스페이스, KV 레이아웃을 공유하는 모든 프로세스가 이를 복원합니다.
그러면 프리픽스는 로컬 퇴출(eviction)과 서버 재시작 후에도 유지되고, 요청은 복원된 프리픽스 다음 부분만 prefill합니다.
설계: [ADR 0011](adr/0011-external-prefix-kv.md).

```bash
mlxcel-server -m Qwen2.5-0.5B-Instruct-bf16 --parallel 4 \
  --external-prefix-dir /var/cache/mlxcel-prefix \
  --external-prefix-namespace team-a --metrics
```

로컬 프롬프트 캐시를 항상 먼저 조회하며 그 히트는 유지됩니다.
스토어는 로컬 히트보다 블록 정렬된 토큰을 더 많이 커버할 수 있을 때만 조회하며, 로컬 경계 이후의 청크만 읽습니다.
스토리지 I/O는 별도 스레드에서 실행되며 스케줄러는 이를 기다리지 않습니다.
요청은 다른 요청이 계속 decode하는 동안 최대 `--external-prefix-restore-timeout-ms`까지 복원을 기다린 뒤, 로컬 경계부터 prefill합니다.
대기 중인 요청은 prefill 큐 제한에 포함되어 계산되므로, 큐로 돌아올 때 "queue full"로 거부되지 않습니다.
프롬프트가 정확히 일치하는 히트에서도 로컬 히트와 마찬가지로 마지막 토큰은 다시 계산합니다.

범위: paged FP16 KV 백엔드(배칭 서버가 기본으로 선택)를 사용하는 full-attention dense-KV 패밀리(Qwen, Llama)의 텍스트 전용 요청.
양자화 KV 모드, 모델 자체 관리형, 순환형(recurrent), 슬라이딩 윈도우 패밀리, 런타임 LoRA 스케일, 멀티모달 프롬프트는 지원되지 않으며, 범위 밖 요청은 티어를 건너뛸 뿐입니다.
모델 로드 전에 미지원임을 알 수 있는 구성(양자화 KV 모드, dense decode 백엔드, 비활성화된 프롬프트 캐시, 32의 배수가 아닌 청크 크기)은 명령줄 오류이며 서버가 시작되지 않습니다.
로드 후에야 판단할 수 있는 모델이나 설정(모델 패밀리, 런타임 LoRA, prefill 전용 또는 decode 전용 노드 역할)은 모델 로드 실패와 같이 처리됩니다. 오류가 로그에 기록되고, 서버는 티어 없이 서비스하는 대신 추론 요청에 오류로 응답합니다.

| 플래그 | 기본값 | 의미 |
|------|---------|---------|
| `--external-prefix-lmcache-dir DIR` | 미설정(꺼짐) | 선택적 LMCache 브리지 소켓 디렉터리. `MLXCEL_EXTERNAL_PREFIX_LMCACHE_DIR`도 사용할 수 있습니다. |
| `--external-prefix-dir DIR` | 미설정(꺼짐) | 티어의 비공개 디렉터리. `MLXCEL_EXTERNAL_PREFIX_DIR`도 사용할 수 있습니다. |
| `--external-prefix-namespace NAME` | `default` | 모든 키에 바인딩되는 배포 네임스페이스. `MLXCEL_EXTERNAL_PREFIX_NAMESPACE`도 사용할 수 있습니다. |
| `--external-prefix-chunk-tokens N` | `256` | 청크당 토큰 수이며 32토큰 KV 블록의 배수. 완전한 청크만 게시됩니다. |
| `--external-prefix-quota-bytes N` | `4294967296` | 디렉터리 바이트 쿼터. 가장 오래 사용되지 않은 청크부터 퇴출됩니다. |
| `--external-prefix-ttl-seconds N` | `86400` | 이 시간 동안 조회되지 않은 청크는 만료됩니다. |
| `--external-prefix-staging-bytes N` | `268435456` | 읽기와 쓰기가 한 번에 스테이징할 수 있는 호스트 바이트. |
| `--external-prefix-restore-timeout-ms N` | `1000` | 요청이 복원을 기다리는 최대 시간. |
| `--external-prefix-max-pending-reads N` | `8` | 진행 중인 복원 수. 초과하는 요청은 티어를 건너뜁니다. |
| `--external-prefix-max-pending-writes N` | `16` | 대기 중인 게시 수. 초과하는 게시는 버려집니다. |
| `--external-prefix-weights-revision REV` | 콘텐츠 해시 | 불변 가중치 리비전(예: 허브 커밋). 미설정 시 서버가 시작할 때 가중치 파일을 한 번 해시합니다. |

키는 네임스페이스, 가중치·토크나이저·채팅 템플릿·어댑터 파일의 콘텐츠, 요청의 템플릿 입력, 토큰, 그리고 요소 타입(`float16` 또는 `bfloat16`)을 포함한 KV 레이아웃을 바인딩합니다.
표시용 모델 이름과 세션 키는 키에 포함되지 않으므로, 디렉터리와 네임스페이스를 공유하는 레플리카는 프리픽스를 공유합니다.
바인딩된 입력이 하나라도 다르면 미스입니다.
청크 다이제스트는 무결성을 보호할 뿐 진위(authenticity)를 보장하지 않으므로, 디렉터리를 배포 전용으로 비공개로 유지하고(`0700`으로 생성, 파일은 `0600`) 테넌트마다 별도의 네임스페이스나 디렉터리를 사용하십시오.
시작 시 다른 사용자 소유이거나 그룹 또는 기타 계정이 쓸 수 있는 디렉터리, 그리고 서비스 사용자나 root가 아닌 계정 소유이거나 그룹 또는 기타 계정이 쓸 수 있는 상위 디렉터리(`/`까지)를 가진 디렉터리는 거부됩니다(`/tmp`와 같은 root 소유 sticky 디렉터리는 허용).
이미 존재하는 디렉터리는 모드를 유지하므로, 거부된 디렉터리는 `chmod go-w`로 수정하십시오.
이러한 검사로 시작 이후에 경로 구성 요소를 바꿀 수 있는 것은 서비스 사용자나 root뿐입니다.
수집(collection)과 쿼터 퇴출은 디렉터리 안에서 발견된 링크를 따라가지 않습니다.

게시는 선택적 작업입니다. 스테이징, 쓰기 큐 또는 쿼터가 가득 차면 청크는 버려지고 집계됩니다.
파일은 임시 이름으로 쓰고 fsync한 뒤 이름을 바꾸며, 청크는 매니페스트가 마지막에 링크될 때만 보이게 됩니다. 그 전에 크래시가 나면 리더가 히트할 수 있는 것이 남지 않으며, 다음 시작 때 잔여물을 수집합니다.
정상 종료(graceful shutdown) 시 대기 중인 쓰기가 커밋되도록 최대 10초를 줍니다.

`/metrics`에 `mlxcel_external_prefix_*` 패밀리가 추가되고 `/v1/cache/stats`에 `external_prefix` 객체가 추가됩니다. 주목할 항목:

| 메트릭 | 의미 |
|--------|---------|
| `mlxcel_external_prefix_tokens_adopted_total` | 복원된 프리픽스가 연결되어 건너뛴 프롬프트 토큰. 재사용의 척도는 조회 카운터가 아니라 이 값입니다. |
| `mlxcel_external_prefix_suffix_tokens_total` | 해당 요청이 여전히 prefill한 프롬프트 토큰. |
| `mlxcel_external_prefix_fallbacks_total{reason}` | 스토어를 조회했지만 로컬 경계부터 prefill한 요청: `miss`, `timeout`, `cancelled`, `corrupt`, `store_error`, `staging_full`, `read_backpressure`, `no_capacity`, `capacity_lost`, `local_boundary_moved`, `attach_failed`. |
| `mlxcel_external_prefix_chunks_published_total`, `..._publish_dropped_total{reason}` | 커밋된 청크와 사유별로 버려진 게시. |
| `mlxcel_external_prefix_pending_reads`, `..._pending_writes`, `..._staging_bytes`, `..._reserved_blocks` | 진행 중인 제한된 작업. |
| `mlxcel_external_prefix_last_manifest_frontier_tokens`, `..._last_verified_frontier_tokens`, `..._last_attached_frontier_tokens` | 가장 최근 복원이 각 단계에서 도달한 지점. |

### 선택적 LMCache 브리지 (Unix)

파일시스템 티어 **대신** `--external-prefix-lmcache-dir DIR` 또는 `MLXCEL_EXTERNAL_PREFIX_LMCACHE_DIR`을 사용하십시오. 디렉터리에는 캐시가 아니라 Unix 소켓이 들어갑니다. 위의 모델, identity, 프롬프트 캐시 제한이 그대로 적용됩니다. 지원되는 청크 크기는 256 토큰뿐입니다. 파일시스템 TTL이나 쿼터는 설정하지 마십시오. 퇴출은 매니저가 제어합니다. 기본 서빙에 Python 의존성, 서브프로세스, 네트워크 연결이 추가되지 않습니다.

gRPC 데이터 포트와 HTTP 제어 포트에 신뢰할 수 없는 클라이언트(다른 로컬 사용자 포함)가 접근할 수 없도록 전용의 신뢰할 수 있는 배포를 사용하십시오. 소켓 디렉터리는 서비스 계정에 비공개(0700)로 두고 상위 디렉터리도 신뢰할 수 있게 유지하십시오. 체크섬은 손상을 감지할 뿐 악의적인 치환을 감지하지는 않습니다.

양쪽 환경에 같은 **LMCache 0.5.9** wheel을 설치하십시오. 예시는 Python 3.12와 PyTorch 2.14.0을 사용합니다. 각 명령은 별도 터미널에서 실행합니다.

```bash
lmcache server --transport grpc --host 127.0.0.1 --port 5555 \
  --http-host 127.0.0.1 --http-port 8089 --chunk-size 256 \
  --supported-transfer-mode engine_driven --l1-size-gb 1 \
  --no-l1-use-lazy --eviction-policy LRU
# 파일 기반 L2를 쓰려면 매니저를 시작하기 전에 다음을 추가하십시오:
#   --l2-adapter '{"type":"fs","base_path":"/private/lmcache-l2"}'

# 예시: 전역 레이어 16개, 차원 64의 KV head 8개.
python scripts/lmcache_bridge.py /private/bridge --port 5555 --http-port 8089 \
  --layers 16 --kv-width 512

mlxcel-server -m "$MODEL" --parallel 2 --metrics \
  --external-prefix-lmcache-dir /private/bridge \
  --external-prefix-namespace deployment-a
```

소켓 파일이 아니라 브리지의 `ready`를 기다리십시오. 이는 버전과 청크 검사를 통과했고 매니저가 인라인 engine-driven 컨텍스트를 수락했다는 뜻입니다. 레이아웃이 맞지 않거나 소켓이 없거나 RPC가 실패하거나 복원이 만료되면 일반적인 로컬 prefill 경로를 계속 사용할 수 있습니다. 배포 geometry를 바꾼 뒤에는 브리지를 재시작하십시오. 사이드카에서는 한 번에 하나의 요청만 실행됩니다. 강제 쿼터가 있는 볼륨의 전용 매니저 디렉터리를 사용하십시오. 게시가 성공했다고 해서 디스크 내구성이 보장되는 것은 아닙니다.

**매핑과 복사.** 레이어가 L개이고 KV 폭이 W이면 프레임은 `128 + L × (32 + 136 + 1024 × W)` 바이트입니다. XPM1 매니페스트 하나 뒤에 L개의 완전한 XPS1 샤드가 이어집니다. LMCache 객체 하나는 1024 바이트로 0 패딩된 프레임 하나를 CPU FP16 텐서 `[2, 1, 256, ceil(bytes / 1024)]`로 담습니다. 이는 불투명한 컨테이너이지 수치 변환이나 다른 엔진과의 교환 포맷이 아닙니다. 원래 FP16/BF16 비트 패턴과 레이아웃 지문은 그대로 유지됩니다. 네임스페이스가 바인딩된 SHA-256 체인 키는 0으로 256개까지 패딩된 8개의 합성 uint32 ID가 됩니다. 매니저는 이 ID를 고정 salt로 해시하여 프롬프트별 메트릭 레이블을 피합니다. 요청 토큰 ID는 mlxcel 밖으로 나가지 않습니다.

worker는 완전한 청크를 소켓으로 직렬화하고 인라인 커밋을 기다립니다. 이는 **zero-copy가 아닙니다**. 사이드카가 청크를 버퍼링하고 gRPC가 직렬화하며, 검색 시 텐서를 복사한 뒤 매니저에 돌려줍니다. worker는 기존 큐/스테이징 예산 외에 인코딩된 프레임을 최대 하나의 스테이징 예산만큼만 보유하며, 모든 샤드를 검증한 뒤 dense 복사본을 스케줄러에 넘깁니다. 각 프레임은 128 MiB로 제한됩니다. SDK, 직렬화 버퍼, 매니저의 L1 할당을 위해 호스트 메모리를 추가로 확보하십시오. 브리지와 매니저는 별도의 메모리 제한 서비스에 두십시오.

첫 번째로 누락된 청크에서 체인이 멈춥니다. 파일시스템 티어와 달리 매니저는 매니페스트만 돌려줄 수 없습니다. 따라서 root부터 연속성을 검사하면 이미 로컬에 있는 청크도 완전한 프레임을 전송합니다. worker의 읽기 바이트에는 추가로 검증된 페이로드만 집계됩니다. 기본 256 MiB 스테이징 한도는 16레이어 예시에서 인코딩된 프레임 31개, 즉 마감 시간을 고려하기 전 최대 7,936 토큰에 맞습니다. 이 frontier가 로컬 히트보다 확장되지 않으면 외부 토큰은 채택되지 않습니다. 설정된 복원 마감 시간은 샤드마다가 아니라 worker 조회 전체를 포함합니다. 요청을 중단해도 이미 진행 중인 매니저 RPC는 취소되지 않습니다.

**복구와 자격 검증.** 각 SDK 대기는 5초로 제한되며, 사이드카는 1초 backoff 후 등록을 재시도합니다. HTTP 서버 버전, gRPC 청크 크기, 인라인 등록을 확인한 뒤에만 `ready <frame bytes> LMCache 0.5.9`를 로그에 남깁니다. 같은 매니저의 두 포트를 모두 사용하십시오. 브리지는 전송마다 그리고 유휴 상태에서 1초마다, 투명한 gRPC 재연결 후에도 엔진 등록을 확인합니다. 재시작하면 작업 세트를 잃을 수 있지만, 다음에 성공하는 cold prefill이 이를 다시 채울 수 있습니다. 검사가 실패해도 네이티브 코덱을 우회하지는 않습니다. 브리지에는 키별 삭제 연산이 없으므로, 퇴출되거나 네임스페이스가 바뀔 때까지 오래된 프레임이 계속 미스로 남을 수 있습니다. L1을 비우기 전에 매니저의 L2 완료 메트릭을 확인하십시오.

로컬 Llama 3.2 1B Instruct 체크포인트와 디스크 볼륨의 새 출력 디렉터리로 재현하려면 브리지 환경에서 다음을 실행하십시오.

```bash
python scripts/qualify_lmcache.py /path/to/mlxcel-server "$MODEL" ./new-run
```

자체 loopback 매니저를 시작하고 요청마다 새 서버 프로세스를 사용합니다. L1과 L1을 비운 뒤의 파일시스템 L2가 모두 527개 프롬프트 토큰 중 512개를 공급하고, 로컬 히트는 0이며 15개가 prefill되는지 검사합니다. 16개의 greedy 토큰은 모두 기능을 끈 실행과 일치해야 합니다. 선택된 토큰의 log-probability는 512 토큰에서 나눈 cold 실행과 정확히 일치해야 하고, 단일 패스 cold 실행과는 0.5 이내여야 합니다(prefill 반올림 차이). 네임스페이스 격리, 잘못된 프레임, 멈춘 매니저와 중지된 매니저, cold 재시작 후 재사용도 검사합니다. 응답 JSON, 캐시 통계, Prometheus 스냅샷, 프로세스 로그는 새 디렉터리에 남습니다. 여기에는 KV 데이터가 있으므로 비공개로 취급하십시오.

## 멀티 모델 라우터 모드

`-m` 없이 라우터 모드를 시작합니다.

```bash
mlxcel-server --models-dir /srv/models \
  --model-store-root /var/lib/mlxcel/models \
  --models-max 4 --port 8080
```

레지스트리는 다음 세 가지 소스를 우선순위가 높아지는 순서로 조정합니다.

1. 모델 스토어 아래의 캐시 항목.
2. `--models-dir` 아래의 체크포인트 하위 디렉터리.
3. 선택적 `--models-preset` INI 파일의 섹션.

요청은 JSON `model` 필드 또는 GET 라우트의 `model` 쿼리 매개변수로 항목을 선택합니다.
`--models-max`는 LRU 방식의 축출(eviction)로 상주 모델 집합의 크기를 제한합니다.
자동 로드(autoload)는 기본적으로 켜져 있으며, `--no-models-autoload`로 전역적으로 끄거나
관리 요청의 `autoload`로 제어할 수 있습니다.

ID로 응답을 지정하는 Responses API 호출(`GET` 및 `DELETE /v1/responses/{id}`, `POST /v1/responses/{id}/cancel`)에는 `model`이 필요하지 않습니다. 라우터가 해당 ID를 보유한 로드된 모델을 찾아냅니다. 실행 중인 백그라운드 응답이 있는 모델은 축출되지 않습니다. [`responses-api.md`](responses-api.md#서빙-역할)를 참조하십시오.

라우터 관리는 인벤토리 조회와 재로드에 `GET /models` 또는 `/v1/models`를,
백그라운드 다운로드에 `POST /models`를, 캐시가 소유한 모델 삭제에 `DELETE /models?model=...`를,
상태 이벤트에 `GET /models/sse`를 사용합니다.
모델별 `/props`, `/slots` 및 유사한 GET 라우트는 `?model=...`을 받습니다.
모든 관리 라우트는 일반 API 키 미들웨어를 거칩니다.

## LoRA 어댑터

기본 LoRA 경로는 어댑터를 융합하지 않은 상태로 유지하므로, 재시작 없이 스케일을 변경할 수 있습니다.

```bash
mlxcel-server -m models/base \
  --lora adapters/code,adapters/style \
  --lora-scaled adapters/domain:0.5

curl http://localhost:8080/lora-adapters

curl http://localhost:8080/lora-adapters \
  -H 'Content-Type: application/json' \
  -d '[{"id":0,"scale":0.8},{"id":2,"scale":0.25}]'
```

각 요청은 승인(admission) 시점에 어댑터 스케일의 스냅샷을 가져오므로, 실시간 업데이트가 진행 중인 생성에 영향을 주지 않습니다.
네이티브 completion 요청은 자체 `lora` 선택을 제공할 수도 있습니다.
`--lora-init-without-apply`는 모든 어댑터를 스케일 0으로 시작합니다.

`--lora-fuse`는 어댑터를 기본 가중치에 통합하여 decode 오버헤드를 없애지만, 이 경우 스케일은 프로세스가 살아 있는 동안 고정됩니다.
융합 모드에서는 실시간 업데이트와 요청별 선택이 거부됩니다.
분산 tensor 및 pipeline 로더는 현재 융합 동작을 전제로 합니다.

어댑터는 융합 경로이든 비융합 경로이든 로드되는 체크포인트에 대응되어야 합니다.
`adapters.safetensors`의 모든 텐서는 모델이 실제로 보유한 기본 가중치에 대한
`<layer>.lora_a` / `<layer>.lora_b` 쌍의 한쪽이어야 합니다.
다른 아키텍처용으로 학습된 어댑터, 이름이 바뀐 projection, 또는 불필요한 텐서가 있으면,
기본 가중치로 응답하면서 어댑터가 로드되었다고 보고하는 서버를 시작하는 대신,
문제가 되는 모든 이름을 나열하며 로드가 실패합니다.
DoRA 어댑터는 아예 거부됩니다. 크기(magnitude) 벡터 없이 저랭크 쌍만 적용하면
기본 모델과도, 파인튜닝 모델과도 일치하지 않는 가중치가 만들어지기 때문입니다.
pipeline 병렬 실행에서 어댑터의 레이어를 하나도 소유하지 않은 스테이지는 아무것도 적용하지 않으며, 이는 여전히 유효한 로드입니다.

비융합 경로는 모델이 모든 어댑터 레이어를 실제로 소비하는지도 확인합니다. 항(term)은 레이어가 공유 linear 생성자 중 하나로 만들어지거나, `embed_tokens` 쌍의 경우 공유 임베딩 생성자로 만들어질 때에만 forward pass에 도달합니다. 패밀리가 다른 방식으로 만드는 레이어(직접 구성한 projection, 다른 이름의 임베딩 테이블)는 기본 가중치를 그대로 유지합니다. 이런 어댑터는 소유자가 없는 모든 레이어를 나열하며 시작 시 실패합니다. 양자화되지 않은 base에서는 융합이 delta를 기본 가중치에 기록하므로 대신 `--lora-fuse`로 서빙할 수 있습니다.

양자화된 체크포인트에서는 비융합 경로만 어댑터를 적용합니다. 융합(`mlxcel generate --adapter`, `--lora-fuse`, pipeline 병렬 stage 로더)은 기본 가중치에 `.scales` plane이 있는 쌍을 모두 거부합니다. dense delta를 더하는데 저장된 가중치는 packed 형태이기 때문이며, 이런 어댑터는 대신 `--lora`로 비융합 서빙하십시오. 비융합 경로는 레이어를 만들 때 모든 쌍을 레이어의 실제 입력 폭(scale의 group 수에 group 크기를 곱한 값)과 대조하므로, 다른 폭으로 학습된 어댑터는 첫 요청에서 중단되는 대신 해당 레이어를 명시하며 시작 시 실패합니다.

체크포인트가 출력 projection을 입력 임베딩과 tie하는 경우(`config.json`이 `tie_word_embeddings`를 설정하거나 체크포인트가 자체 `lm_head.weight`를 저장하지 않는 경우) `lm_head` 쌍은 거부됩니다. 그러면 모델이 임베딩 행렬을 통해 logit을 읽으므로, 그 쌍은 적용되지 않거나 두 projection을 조용히 untie하게 됩니다. tied mlx-lm 모델에는 `lm_head` 모듈이 없으므로 `mlx_lm.lora`는 이런 쌍을 학습하지 않습니다.

`model.embed_tokens` 쌍은 `lora_parameters.keys`가 임베딩을 지명할 때 `mlx_lm.lora`가 기록하는 것입니다. 그 `LoRAEmbedding`은 `lora_a = [vocab, rank]`와 `lora_b = [rank, hidden]`를 저장하고, 조회에 `scale * lora_a[ids] @ lora_b`를 더하며, tied 체크포인트에서는 logit에 `scale * (x @ lora_b.T) @ lora_a.T`를 더하고, `mlx_lm.fuse`는 `W + scale * lora_a @ lora_b`를 기록합니다. mlxcel은 이 레이아웃으로 쌍을 읽고(linear 방향의 `[hidden] -> [vocab]` projection용으로 작성된 쌍은 같은 delta로 정규화됨) 모든 경로에서 같은 방식으로 적용합니다. `--lora`는 조회 항을 임베딩에, 전치된 항을 tied head에 더하며 둘 다 어댑터의 단일 scale 핸들 뒤에 있으므로, `POST /lora-adapters`가 둘을 함께 움직이고 scale 0.0은 기본 logit을 정확히 서빙합니다. `--adapter`, `--lora-fuse`, `--pp-size N --adapter`는 delta를 양쪽이 읽는 하나의 테이블에 합칩니다(dense base만). untied 체크포인트는 mlx-lm처럼 조회만 적응합니다. tied 체크포인트에서는 `config.json`이 `tie_word_embeddings: true`를 설정한 Llama decoder(`llama`, `qwen2`)와, `false`로 설정하지 않은 Qwen3에서 지원됩니다. 그 밖의 tied 패밀리, `lm_head.weight`를 저장하지 않아서만 tied인 Llama 체크포인트, 또는 `language_model.model.embed_tokens` / `model.language_model.embed_tokens` VLM 표기의 쌍은 모든 로드 경로에서 여전히 시작 시 거부됩니다. 이런 어댑터는 `mlx_lm.fuse`로 병합한 뒤 병합된 체크포인트를 로드하십시오.

Mixture-of-experts expert 어댑터는 어느 경로에서도 지원되지 않습니다. mlx-lm의 `LoRASwitchLinear`는 expert마다 하나의 저랭크 쌍을 3차원 `lora_a` / `lora_b` 텐서로 저장하며, 이를 포함하는 어댑터는 제한을 명시하는 오류로 로드가 실패합니다. expert projection은 LoRA 대상 집합에서 제외하십시오. MoE 모델의 다른 projection에 대한 쌍은 다른 어댑터와 같이 검사됩니다.


## 샘플링, 구조화된 출력, 추론

서버는 top-k/top-p/min-p, typical-p, XTC, DRY, repetition/frequency/presence 페널티,
Mirostat, 동적 temperature, adaptive-p, logit bias, 확률 보고를 포함하여
llama-server에서 흔히 사용되는 샘플링 단계를 제공합니다.
시작 시 기본값은 지원되는 요청 스키마에서 재정의할 수 있습니다.

`/v1/completions`, `/v1/chat/completions`, `/v1/responses`, 네이티브 `/completion`은
불리언 `ignore_eos` 필드를 받습니다. `true`이면 모델의 모든 생성 종료 토큰(및 요청의 stop 토큰 id)을
`-inf` logit bias로 억제하므로, 생성은 토큰 예산 또는 stop 문자열까지 계속됩니다.
필드를 생략하면 `--ignore-eos`를 상속하며, `false`를 보내면 해당 요청에 한해 일반 EOS 처리로 복원됩니다.
`max_tokens`가 없으면 서버 기본 예산이 적용되므로(`--n-predict`, 없으면 모델의 generation config,
그것도 없으면 슬롯별 컨텍스트 윈도우), 요청이 고정된 길이를 생성해야 한다면 `max_tokens`를 설정하십시오.
OpenXLA 백엔드에는 토큰 bias 경로가 없어 이러한 요청을 오류로 실패시키며,
분리형(disaggregated) 라우터는 prefill/decode 핸드오프가 이를 전달할 수 없으므로
명시적인 `ignore_eos: true`에 400을 반환합니다.

mlxcel은 또한 `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, 네이티브 `/completion`에서
불리언 `p_less` 요청 필드(기본값 `false`)를 받습니다.
이 필드는 하이퍼파라미터가 필요 없는 p-less 절단을 활성화합니다.
페널티와 top-n-sigma 이후, temperature로 스케일된 softmax에서의 확률이
충돌 확률 `sum(p^2)`보다 낮은 토큰이 마스킹되므로,
뾰족한 분포는 argmax 쪽으로 수렴하고 평평한 분포는 어휘의 대부분을 유지합니다.
가장 확률이 높은 토큰은 항상 남고, greedy 요청은 필터를 건너뛰며, 서버 전체 기본값은 없습니다.
CLI에서는 `mlxcel generate --p-less`와 `mlxcel chat --p-less`가 이에 해당합니다.

`--grammar`, `--grammar-file`, `--json-schema`, `--json-schema-file`은 출력을 제약합니다.
네이티브 completion 및 infill 요청은 추가로 GBNF lazy-trigger 필드를 받습니다.
문법은 샘플링 중에 파싱되고 강제되며, 잘못된 제약은 힌트로 받아들여지지 않고 거부됩니다.

추론(reasoning)을 지원하는 체크포인트는 `--reasoning-format`, 선택적 별칭, assistant prefill,
토큰 예산, 네이티브 chat-control 엔드포인트를 통한 런타임 배치를 지원합니다.
모델이 생성한 tool call은 파싱하여 클라이언트에 반환할 수 있지만, mlxcel은 서버 측에서 도구를 실행하지 않습니다.

### 도구 호출과 `tool_choice`

`/v1/chat/completions`의 `tool_choice`와, 이를 변환한 Responses 및 Anthropic Messages의 `tool_choice`는
단순히 되돌려 주는 것이 아니라 실제로 강제됩니다.

- 생략 또는 `"auto"`: 선언된 모든 도구가 프롬프트에 렌더링됩니다.
- `"none"`: 어떤 도구도 렌더링되지 않습니다.
- `"required"`: 모든 도구가 렌더링되고 프롬프트에 지시문이 추가됩니다. `tools`가 없거나 비어 있으면 요청은 400으로 거부됩니다.
- `{"type": "function", "function": {"name": "f"}}`: `f`만 렌더링되며 모델은 이를 호출하도록 지시받습니다. `f`가 선언되지 않았거나, `type`이 `function`이 아니거나, 이름이 비어 있으면 요청은 400으로 거부됩니다.

지시문은 첫 번째 system 메시지에 추가되며, 없으면 마지막 user 메시지에 추가되고,
그것도 없으면 선두의 새 system 메시지로 삽입됩니다.
요청 객체 자체는 수정되지 않으며, 프롬프트 캐시는 실제로 렌더링된 프롬프트를 키로 사용합니다.

도구 호출의 와이어 형식이 고정된 래퍼 안의 JSON 객체인 템플릿에서는,
도구 스키마로 만든 구조화 출력 문법을 통해 호출이 추가로 강제됩니다.
따라서 `required`는 항상 선언된 함수에 대한 호출을 만들고,
이름을 지정한 형식은 항상 해당 함수를 만들며, `finish_reason: "tool_calls"`가 반환됩니다.
래퍼는 로드된 채팅 템플릿에서 읽습니다: Hermes / Qwen(`<tool_call>`),
Mistral Nemo(`[TOOL_CALLS]`), Llama 3(`<|python_tag|>` 또는 `"parameters":`).
JSON 와이어 형식이 없는 포맷(ATEM, Gemma 4, Qwen3-Coder 및 GLM 같은 XML 방언, DeepSeek-V4 DSML, Kimi K2, pythonic)은
지시문과 좁혀진 도구 목록만 받으며, 강제된 선택이 호출 없이 끝나면 포맷 이름과 함께 `warn` 수준으로 기록됩니다.

Llama 3.x `<|python_tag|>` 호출은 호출이 JSON 객체이든 `<|eom_id|>`로 닫히든, 비스트리밍 응답과 마찬가지로 스트리밍 `content`에서 보류됩니다. JSON tool call을 담지 않은 `<|python_tag|>` 블록은 두 모드 모두에서 `content`에서 제거되며, 태그 앞의 텍스트는 유지됩니다.

Granite 3.x는 chat template이 요구하는 대로 호출을 `<|tool_call|>` 뒤에 JSON 리스트(`<|tool_call|>[{"name": ..., "arguments": {...}}]`)로 씁니다. 특수 토큰은 파서에 도달하며, 리스트는 스트리밍과 비스트리밍 모두에서 리스트의 모든 호출과 함께 `tool_calls`로 반환됩니다. 리스트는 두 모드 모두에서 닫는 대괄호까지 `content`에서 제거되며, `tools` 유무와 무관합니다. 앞뒤 텍스트는 `content`에 남습니다. 잘린 리스트는 완전한 호출들을 유지하며, 인자가 객체로 시작된 호출 안에서 끝난 경우 그 호출도 유지합니다. 다른 패밀리의 호출(`<tool_call>` 블록, 단독 `<function=`, MiniMax `<invoke name=`, 또는 `<|python_tag|>` 호출)이 리스트보다 먼저 오면 그 패밀리가 응답을 소유하고 리스트는 `content`에서만 제거됩니다. 다른 패밀리의 호출 블록 안(예: `<tool_call>` 인자에 인용되거나 `<|python_tag|>` JSON 값 안에 있는)의 `<|tool_call|>` 마커는 그 호출의 인자 일부입니다. 최종 파싱과 스트림에서 인자에 남으며, 그 블록들 밖의 리스트만 제거됩니다.

Tool call id: 모델이 호출과 함께 id를 내보내면(예: Mistral `[TOOL_CALLS]` 항목의 `id` 필드) 응답은 이를 `tool_calls[].id`로 반환합니다. 모델이 id를 주지 않으면 서버가 `call_` id를 만듭니다.

**스트리밍되는 tool call 인자.** `stream: true`일 때 `/v1/chat/completions`는 Hermes / Qwen JSON(`<tool_call>{...}</tool_call>`), Mistral(`[TOOL_CALLS]name[ARGS]{...}` 및 `[TOOL_CALLS] [{...}]` 목록), Llama 3 JSON(단독 또는 `<|python_tag|>` 뒤), Granite 3.x `<|tool_call|>[{...}]` 리스트, Qwen3-Coder XML(`<function=...><parameter=...>`), DeepSeek-V4 DSML(`<｜DSML｜tool_calls><｜DSML｜invoke name="...">`)에 대해 호출의 `arguments`를 끝에 한 번에 보내는 대신 생성되는 대로 보냅니다. 호출의 첫 청크는 이름이 완성되면 `index`, `id`, `function.name`을 싣습니다. JSON 계열 호출, 즉 Hermes, Granite, Llama 3, Mistral 리스트는 인자 객체에서 시작하므로 이름만으로는 시작하지 않으며 인자 값이 객체가 아닌 경우에도 시작하지 않습니다. 따라서 최종 파싱이 버릴 호출은 스트리밍되지 않습니다. Qwen3-Coder는 이름 뒤 첫 본문 문자에서 시작합니다. 이후 청크는 `function.arguments` 조각을 실습니다. 올바르게 구성된 호출의 경우, 호출의 조각들을 이어 붙이면 정확히 최종 `arguments` 문자열이 됩니다. JSON 형식에서 그 문자열은 모델 자신의 객체 텍스트이며(비스트리밍 응답도 같은 텍스트를 반환), 문자열로 인코딩된 `arguments` 값은 디코딩된 한 조각으로 도착합니다. Qwen3-Coder에서는 생성 순서의 키를 가진 압축 JSON이며, 도구 스키마가 `string`으로 지정한 파라미터는 이스케이프된 조각으로 스트리밍되고 그 밖의 값은 `</parameter>`가 도착한 뒤 한 번에 전송됩니다. DeepSeek-V4 DSML도 같은 압축 객체를 스트리밍합니다. `string="true"` 값은 텍스트 그대로의 이스케이프된 조각으로, 그 밖의 값은 `</｜DSML｜parameter>`가 도착한 뒤 한 번에 전송됩니다. 이후의 중복 DSML 파라미터가 invoke를 무효화하면 Chat은 이미 보낸 조각을 철회할 수 없습니다. 같은 이름의 유효한 형제 호출은 폐기된 호출에 덧붙이지 않고 별도로 내보냅니다. 다른 형식은 스트림 끝의 단일 청크를 유지합니다.

생성 종료 시점의 파싱이 여전히 신뢰할 수 있는 기준입니다. 호출은 이름이 선언된 도구 필터를 통과한 뒤에만 스트리밍되며, 이름이 지정된 `tool_choice`는 다른 호출을 스트림에서 완전히 제외합니다(이전처럼 `index` 슬롯은 유지). thinking 블록 안의 텍스트는 스트리밍되지 않습니다. 첫 청크의 id는 스트림 나머지 동안 그 호출의 id입니다. 모델이 제공한 Mistral 목록 `id`는 `name`보다 앞에 있을 때만 사용되며(비스트리밍 파싱과 같이 검증되고 중복이 제거됨), 그렇지 않으면 서버가 첫 청크에서 id를 만들고 이후 모델의 id는 무시됩니다. 최종 파싱이 스트리밍된 내용과 다르면(호출 수, 이름, 인자가 다름) 서버는 요청 id와 함께 `warn`을 기록하고 그 호출에 대한 추가 조각을 보내지 않으며, 파싱된 호출을 한 번에 내보냅니다. 스트리밍된 호출이 이미 자신의 슬롯을 사용했다면 새 `index`로 내보냅니다. `finish_reason`은 여전히 파싱된 호출을 따릅니다.

**호출 안의 thinking 마커**(#4044). `tools`를 선언한 요청에서, 응답을 소유한 bare `<function=` 또는 `<invoke name=` 호출 안의 `<think>...</think>` 블록은 호출의 인자 일부이며, 프롬프트가 thinking 블록을 열지 않은 요청에서 호출 인자 안의 단독 `</think>`는 스트림과 비스트리밍 응답 모두에서 인자 텍스트입니다. `tools`가 없는 요청과 모든 Anthropic Messages 비스트리밍 응답도 #4067 이후 같은 규칙을 따릅니다. 전체 응답이 하나의 bare JSON tool call이면 스트림과 최종 응답 모두에서 빈 `content`를 가진 호출입니다. #4072 이후 단독 `</think>` 앞의 선언되지 않은 bare 호출은 비스트리밍 reasoning이 되지 않으며, 선두 JSON 값 앞의 공백은 최종 응답이 다듬는 것과 같이 스트림에서 제거됩니다. 단독 `</think>`가 있고 호출 블록이 없는 unprimed 응답은 의도적으로 여전히 다릅니다. 최종 응답은 닫는 마커에서 자르지만 스트림은 그렇지 않습니다. #4078 이후 `</function>`이 없는 `<function=` 블록을 감싼 `<tool_call>`은 스트림과 마찬가지로 최종 파싱에서 자신의 `</tool_call>`로 끝나므로 뒤의 텍스트는 `content`에 남고, tools가 선언된 경우 스트림은 최종 응답이 다듬는 것과 같이 첫 보이는 텍스트 앞의 공백을 제거합니다. `<tool_call>`로 감싼 호출의 인자 안에 문자 그대로 쓰인 `</tool_call>`(Functionary 또는 Qwen3-Coder 본문)은 최종 파싱에서 블록을 끝냅니다. 스트림과 Hermes JSON 호출에서 이미 그랬던 것과 같으므로, 그러한 호출은 예전에 파싱되던 지점에서 잘립니다. Qwen4는 철자로 쓰인 마커를 파싱 전에 마스킹하므로 영향을 받지 않습니다. #4082 이후 비스트리밍 `content`는 모든 라우트와 모든 tool-call 포맷에서 전체 응답에 대해 스트림의 필터를 실행해 만들어지므로, 스트리밍 클라이언트가 받는 텍스트와 같습니다. 이제 스트림은 `tools`가 없는 요청에서도 첫 보이는 텍스트 앞의 공백을 제거하며, 비스트리밍 응답은 항상 이를 다듬어 왔습니다. CLI의 일반 completion 렌더링은 변하지 않습니다. 보이는 텍스트가 있는 assistant prefill을 이어 가는 요청(Chat Completions 또는 Responses의 후행 assistant 메시지, `echo`가 있든 없든 Anthropic Messages prefill, 단일 노드, in-process 또는 라우터 경유)은 이미 content를 시작했으므로, 연속의 선두 공백은 두 경로에서 유지됩니다. prefill이 `"Hello"`이면 `" world"`가 되며, 이전에는 비스트리밍 응답이 `"world"`를 반환했습니다. 비어 있거나 공백뿐인 prefill은 해당하지 않습니다. 위의 unprimed 단독 `</think>` 잘라내기만이 유일한 예외입니다. 전체 규칙은 `docs/supported-models.md`를 참조하십시오.

**스트리밍된 호출과 최종 응답**(#4084). 스트리밍 클라이언트는 비스트리밍 응답이 반환하지 않을 tool call을 결코 받지 않습니다. 최종 파싱은 응답을 증분 호출 스트리머로 재생하며, 포맷 디스패처가 스트림이 이미 보낸 호출을 버리거나 그 완전한 인자를 다르게 읽으면(예: 호출 뒤의 텍스트가 응답을 다른 패밀리에 넘기는 경우, `[TOOL_CALLS]` 호출 뒤의 Harmony 헤더) 스트림이 보낸 호출이 두 경로의 응답 호출이 됩니다. 한 포맷으로 쓰인 응답은 영향을 받지 않습니다. 이름이 지정된 `tool_choice`에서는 스트림이 선택된 함수의 호출만 보내므로 그 호출만 최종 파싱을 구속합니다. 혼합 포맷 응답이 나중 포맷에서 선택된 호출을 명시하면 두 경로 모두에서 여전히 반환됩니다. bare JSON(마커 없는 `{"name": ..., "parameters": ...}`, Llama 3.x가 쓰는 형태)은 전체 응답일 때만 호출이며 이는 생성이 끝날 때 알 수 있으므로, 더 이상 증분으로 스트리밍되지 않습니다. 최종 tool-call 청크에서 완전한 형태로 도착합니다. `<|python_tag|>` 호출은 여전히 스트리밍됩니다. 스트림 필터는 아직 `<|message|>`를 기다리는 헤더 앞에서 미결정 `<function=` 오프너를 보류하므로 `content`가 더 이상 조각이 잘린 위치에 좌우되지 않습니다. `echo: true`로 에코된 assistant prefill은 두 경로 모두에서 리터럴 텍스트입니다. 응답 필터는 계속되는 텍스트로 취급하여 그 뒤에서 시작하며, 이전에는 비스트리밍 응답이 prefill을 필터에 통과시켰습니다(다듬고 마커를 읽음). 보이는 텍스트가 있는 prefill 뒤에서 전체가 하나의 bare JSON 호출인 연속은 여전히 `content` 없는 호출입니다. Qwen4에서는 마커를 철자로 쓰지 않은 비스트리밍 응답이 이제 제어 토큰 출처를 유지하므로, 그 안의 다른 패밀리 마크업은 스트림과 마찬가지로 텍스트이며, stop 문자열에 `<` 또는 `>`가 있는 요청은 스트림에서 이미 그랬던 것처럼 비스트리밍 응답에서 텍스트 매칭을 사용합니다. 실패한 Responses 실행은 prefill 연속의 선두 공백을 메시지 텍스트에 유지합니다. unprimed 단독 `</think>` 잘라내기는 여전히 유일한 content 예외입니다. 알려진 호출 예외가 하나 있습니다. 다른 패밀리의 마크업이 인자가 하나의 JSON 값을 이루기 전에 끊은 스트리밍 호출(`<function=f><parameter=a>1</parameter>` 뒤에 Harmony 헤더가 이어짐)은 어느 경로에서도 호출이 아니지만, Chat 스트리밍 클라이언트는 이전과 같이 이미 부분 `tool_calls` delta를 받습니다. Responses는 그 항목을 `incomplete`로 닫습니다.

**출력 한도로 잘린 호출**(`finish_reason: "length"`)은 위의 JSON 계열에 대해 비스트리밍 응답과 스트림 모두에서 반환됩니다(#4019). `arguments`는 응답이 끝나는 공백을 포함해 스트림이 보낸 것과 같은 텍스트이므로(#4040) 유효한 JSON이 아닐 수 있습니다(`{"city": "Pa`). 서버는 두 모드 모두에서 `finish_reason`을 `length`로 유지하므로, 클라이언트는 호출을 실행하기 전에 이를 확인해야 합니다. 인자가 객체에 도달하지 못한 호출(`<tool_call>{"name": "get_weather"`)은 반환되지 않습니다. Responses MCP 루프는 길이 제한 턴의 호출을 실행하지 않으며, 프로세스 내 채팅 턴(CLI REPL과 `mlxcel run`)은 그러한 턴에 대해 `tool_calls` 대신 `length`를 보고합니다.

Hermes(그리고 이를 통해 파싱하는 Granite), Mistral, Llama 3에서 객체 값의 `arguments`는 스트리밍이든 아니든 어디서나 재직렬화한 것이 아니라 모델이 출력한 원본 JSON 텍스트입니다. 키 순서, 공백, 숫자 형식이 유지됩니다. 이전 릴리스가 파싱된 객체를 재직렬화했던 것과 다른 변경입니다. 클라이언트는 `arguments`를 JSON으로 파싱해야 하며 표준 형태와 바이트 단위로 비교해서는 안 됩니다. 스트리머는 요청을 panic시키지 않습니다. 스캐너 panic은 잡혀서 그 조각이 버려지고, 가장 최근 호출의 전송 텍스트는 클라이언트가 받은 상태로 되돌려지며, 응답 나머지의 스트리밍은 중단되고 생성 종료 시점의 파싱이 보내지 않은 나머지를 한 청크로 보냅니다.


문법 엔진이 표현할 수 없는 도구 스키마는 요청을 실패시키는 대신 동일한 지시문 전용 경로로 폴백합니다.
컴파일 실패는 `warn` 수준으로 기록되고 생성은 제약 없이 실행됩니다.
클라이언트가 명시적으로 요청한 `response_format` 스키마만이 컴파일 실패를 400으로 바꿉니다.

강제된 `tool_choice`는 `response_format` 스키마와 함께 사용할 수 없습니다(400).
Anthropic의 `tool_choice` 값 `{"type": "any"}`와 `{"type": "tool", "name": "f"}`는
각각 `required`와 이름을 지정한 형식에 매핑되므로, `/v1/messages`에도 동일한 규칙이 적용됩니다.
`name`이 없는 `{"type": "tool"}`이거나, `type`이 `auto`, `any`, `none`, `tool` 중 하나가 아니면 400으로 거부됩니다.

## 관측성, 영속성, 재개 가능한 스트림

- `GET /health`와 `/v1/health`는 준비 상태(readiness)를 제공합니다.
- `GET /props`는 해석된 모델, 모달리티, 캐시, 컨텍스트, speculative, 엔드포인트 설정을 보고합니다.
- `GET /slots`는 실시간 요청 슬롯 상태를 노출합니다. `--slot-save-path DIR`은 `/slots/:id_slot`에서 저장, 복원, 삭제 동작을 활성화합니다.
- `--metrics`는 `GET /metrics`에서 Prometheus 출력을 활성화하며, b10621 `llamacpp:` 패밀리와 mlxcel 전용 패밀리를 포함합니다.

`X-Conversation-Id`가 있는 스트리밍 요청은 재개 가능한 전송을 위해 보존됩니다.
`GET /v1/stream?conv_id=...&from=N`은 이를 재생하고 이어서 따라가며,
`POST /v1/streams/lookup`은 알려진 id를 보고하고,
`DELETE /v1/stream?conv_id=...`는 이를 취소하고 제거합니다.
이 헤더가 없으면 클라이언트 연결 해제 시 기존과 같이 생성이 취소됩니다.

`--sleep-idle-seconds N`은 유휴 시간이 지나면 모델 워커와 프롬프트 캐시를 해제합니다.
슬립 중에도 health 및 검사 라우트는 계속 사용할 수 있으며,
다음 추론 요청이 모델을 다시 로드하고 자체 prefill을 수행합니다.
음수 값은 슬립을 비활성화하며, 이것이 기본값입니다. 워커가 슬립 중일 때 도착한 종료 요청은 사용하지 않을 로드를 기다리지 않도록 모델을 다시 로드하지 않고 워커를 종료하므로, 프로세스 종료가 대기하지 않습니다.

종료 시 서버는 `main`이 반환되기 전에 chat 모델 워커와 모든 보조 워커(audio, embedding, image, rerank, realtime)를 join합니다. C 런타임의 static destructor가 실행된 뒤 MLX 배열을 해제하는 스레드는 CPU 빌드를 `pure virtual method called`로 중단시키기 때문입니다. join은 120초 `WORKER_EXIT_TIMEOUT`(라우터의 pool drain은 150초)로 제한됩니다. 모델 로드에는 취소 지점이 없으므로, 마감 시한이 만료될 때 여전히 로드 중인 워커는 계속 실행됩니다. 이 경우 서버는 정상 종료를 보고하는 대신 워커가 여전히 실행 중이며 CPU 빌드가 종료 시 abort될 수 있다는 사실을 로그로 남깁니다.


## 실시간 설정

`--settings`는 `/v1/settings`와 `/settings`에 대한 인증된 `GET` 및 `PATCH`를 활성화합니다.
이 엔드포인트는 기본적으로 존재하지 않습니다.
API 키 없이 loopback이 아닌 TCP 리스너에 노출하려 하면 시작이 거부되며,
loopback 및 Unix 소켓 리스너는 인증 없이 실행할 수 있습니다.

```bash
mlxcel-server -m Qwen3.5-0.8B-4bit \
  --host 0.0.0.0 --api-key change-me --settings

curl http://localhost:8080/v1/settings \
  -H 'Authorization: Bearer change-me'

curl -X PATCH http://localhost:8080/v1/settings \
  -H 'Authorization: Bearer change-me' \
  -H 'Content-Type: application/json' \
  -d '{"default_temperature":0.2,"reasoning_budget":1024}'
```

GET은 타입이 지정된 스키마, 현재 값, 안정적인 fingerprint를 반환합니다.
일반 객체 PATCH는 병합을 수행하며, 명시적 형식은 `{"op":"merge|replace","values":{...}}`입니다.
서로 독립적인 유효한 설정은 하나의 원자적 교체(atomic swap)를 통해 함께 게시되고,
읽기 전용이거나 잘못된 이름은 `rejected`로 반환됩니다.
변경 가능한 그룹에는 요청 타임아웃, 생성 기본값, DRY, 언어 bias, 추론 예산,
chat-template kwargs, 루프 감지, diffusion 기본값이 포함됩니다.

읽기 전용 항목은 시작 시점의 값을 일반 JSON으로 보고합니다. 값이 없으면 `null`이고, enum은 CLI 표기 그대로(`preemption_policy: "longest-first"`, `decode_storage_backend: "auto"`, `serving_mode: "hybrid"`)입니다. `tensor_parallel`, `prompt_cache`, `batch_kv_quant`, `cors_policy`와 같은 구조화된 값은 이름이 있는 필드를 가진 평탄한(flat) 객체입니다. 스키마 타입은 `object`이며, `gcp`, `pipeline_parallel_runtime`, `remote_pipeline_stage`에는 `object_or_null`이 적용됩니다. `kv_cache_budget`은 `--kv-cache-budget` 표기(`auto`, `disabled`, 또는 바이트 수)이거나 `null`입니다.

## 전송 및 접근 제어

API 키는 반복 가능한 `--api-key` 값, 쉼표로 구분된 값, 또는 `--api-key-file`로 설정합니다.
키가 활성화되면 `/`, `/health`, `/v1/health`만 공개되며,
모델, 메트릭, 설정, 라우터, 생성 라우트는 유효한 bearer 키가 필요합니다.

기본 CORS 모드는 b10621을 따르며 허용적입니다.
명시적인 목록에는 `--allowed-origins`를 사용하고,
기존 llama-server 명령을 마이그레이션할 때는 `--cors-*` 호환 플래그를 사용하십시오.
TLS는 `--ssl-cert-file`과 `--ssl-key-file`을 모두 지정하면 활성화됩니다.
`.sock`으로 끝나는 `--host`는 Unix 도메인 소켓 리스너를 시작하며,
`--api-prefix`는 모든 라우트를 하나의 경로 아래에 중첩시킵니다.

정상 종료(graceful shutdown) 시 서버는 자신의 소켓 파일을 삭제합니다(해당 경로가 여전히 소켓인 경우에 한함). 강제 종료된 서버(SIGKILL, 크래시)는 이를 남겨 두므로, 동일한 경로에서 다시 시작하면 더 이상 아무도 리슨하지 않는 소켓을 대체합니다. 다른 서버가 여전히 리슨 중인 소켓, 프로브할 수 없는 소켓(연결 권한 없음 또는 다른 유형의 소켓), 또는 해당 경로의 소켓이 아닌 항목(일반 파일, 심볼릭 링크)은 대체하지 않습니다. 이 경우 시작이 실패하고 해당 항목은 그대로 유지됩니다. macOS에서 accept 큐가 완전히 가득 찬 리스너는 아무도 리슨하지 않는 소켓처럼 응답하므로 사용 중으로 인식되지 않습니다.

공개 경로 집합은 클라이언트가 보낸 요청 경로와 접두사를 포함해 문자 그대로 비교됩니다. 따라서 `--api-prefix /llama`와 키가 활성화된 경우 `/llama/health`와 `/llama/v1/health`는 공개 경로가 아니며 bearer 키가 필요하고, 이는 llama-server b10621과 일치합니다. 접두사 없는 `/health`는 여전히 공개로 취급되지만 마운트되어 있지 않아 404로 응답합니다. 키를 보낼 수 없는 health probe(예: 로드 밸런서)는 키가 활성화된 접두사 서버를 가리키면 안 됩니다. 두 설정이 함께 있으면 시작 시 경고를 로그로 남깁니다.


`AIP_MODE=PREDICTION`이면 서버는 Vertex AI 커스텀 컨테이너의
`AIP_HTTP_PORT`, `AIP_HEALTH_ROUTE`, `AIP_PREDICT_ROUTE` 변수도 따릅니다.
전체 환경 변수 목록은 [`environment-variables.md`](environment-variables.md)를 참조하십시오.

## 정상 종료(Graceful shutdown)

`mlxcel-server`와 `mlxcel serve`는 SIGTERM(`docker stop`, Kubernetes 파드 삭제, systemd)과
SIGINT(Ctrl-C)에 대해 동일한 시간 제한 drain을 통해 종료합니다.
서버가 PID 1로 실행되는 컨테이너에서 특히 중요한데, 그렇지 않으면 커널이
supervisor의 SIGKILL까지 두 시그널을 모두 무시하기 때문입니다.

첫 번째 시그널에서 서버는 `shutdown signal received: SIGTERM`(또는 `SIGINT`)을 로그로 남기고 다음을 수행합니다.

1. 리스너를 닫아, 새 연결은 응답받지 않고 거부됩니다.
2. 유휴 keep-alive 연결은 즉시 닫고, 진행 중인 모든 요청은 스트리밍 응답을 포함해 끝까지 마치도록 합니다.
   클라이언트는 마지막 `data: [DONE]` 이벤트를 그대로 받습니다. 진행 중인 TLS 핸드셰이크는 진행 중인 요청으로 간주됩니다.
3. `--shutdown-timeout`초(`MLXCEL_SHUTDOWN_TIMEOUT`, 기본값 `30`) 후에도 열려 있는 연결을 중단하고
   `shutdown: drain timeout after N s, aborting M connection(s)`를 로그로 남깁니다. `0`이면 즉시 중단합니다.
4. `.sock`으로 끝나는 `--host`인 경우 Unix 소켓 파일을 삭제합니다.
5. 모델 워커를 join하고 종료합니다.

| 결과 | 종료 코드 |
| --- | --- |
| 모든 연결이 drain됨 | `0` |
| drain이 `--shutdown-timeout`에 도달해 연결을 중단함 | `0` |
| drain 중 두 번째 SIGTERM 또는 SIGINT (`second shutdown signal; exiting without drain`) | `1` |

모델이 아직 로드 중일 때 도착한 시그널은 유실되지 않습니다. 서버는 로드가 끝나도 서비스를 시작하지 않고
동일한 워커 join을 통해 종료합니다. supervisor의 유예 시간은 `--shutdown-timeout`과 워커 join 시간의 합보다
크게 설정하여(Kubernetes `terminationGracePeriodSeconds`, `docker stop -t`),
SIGKILL 전에 drain이 끝나도록 하십시오. `/v1/realtime`의 WebSocket은 업그레이드되면
HTTP 연결을 벗어나므로 프로세스가 종료될 때 끊어집니다.

라우터 모드(`--models-dir`, `--models-preset`)에서는 동일한 drain이 HTTP 측을 제한하며,
이후 라우터는 고정된 150초 수명 주기 제한 안에서 자식 모델을 언로드합니다.
원격 파이프라인 스테이지도 두 시그널 모두에 종료합니다.

## 의도적인 비목표

mlxcel은 llama-server의 내장 Web UI를 제공하지 않으며,
llama-server의 내장 도구, `/tools` 엔드포인트, 에이전트 모드, UI CORS 프록시를 실행하지 않습니다.
자체 번들 WebUI는 `--webui`로 시작하는 별도의 옵트인 기능이며,
[`webui/README.md`](webui/README.md)를 참조하십시오.
이러한 호환성 플래그를 활성화하면, 해당 기능이 활성 상태인 것처럼 조용히 가장하는 대신 시작 시 실패합니다.
`/tools`와 `/cors-proxy`는 클라이언트가 기대하는 비활성 기능 응답 형태를 유지합니다.
실행은 클라이언트가 담당하므로, 클라이언트가 선언한 도구와 파싱된 `tool_calls`는 계속 지원됩니다.

MCP 서버는 유일한 예외이며, 명시적인 옵트인으로만 허용됩니다.
`--mcp-tools`를 `--mcp-servers-config` 또는 `--mcp-servers-json`과 함께 사용하면
`/v1/responses`의 내장 `mcp` 도구를 위한 서버 측 MCP 도구 루프가 실행됩니다.
기본값은 꺼짐이며, API 키 없이 loopback이 아닌 리스너에서는 거부되고,
라우터 모드와 분산 실행(tensor-parallel, pipeline-stage, `--node-role`)에서는 사용할 수 없습니다.
`--mcp-tools` 없이는 서버가 설정하는 두 플래그가 여전히 시작 실패를 일으킵니다.
[`responses-api.md`](responses-api.md#mcp-tools-server-side-tool-loop)를 참조하십시오.

여기에서 반복하지 않은 의도적인 차이점을 포함하여 모든 b10621 옵션과 네이티브 필드에 대해서는
[`llama-server-compat.md`](llama-server-compat.md)를 참조하십시오.
