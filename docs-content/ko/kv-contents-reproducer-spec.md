# KV contents reproducer 명세 (#2778 기준 1, 후반부)

상태: 명세는 2026-11-07에 M1 Pro에서 작성되었으며, 2026-11-08의 측정 결과가 추가되었습니다. 독립 실행형 하니스 `examples/kv_history_divergence.rs`는 트리에 포함되어 있으며 아래의 history-build 수치를 만들어 냈습니다. "Design"의 `MLXCEL_TRACE_KV_DUMP` 덤프와 `scripts/compare_kv_contents.py` 비교기는 아직 제안 단계이며, 둘 다 존재하지 않습니다. 소스 위치는 줄 번호가 변하므로 줄 번호 대신 심볼 이름(파일, 타입, 함수)으로 표기합니다.

하나의 전제는 이후 측정되었습니다. 미리 빌드된 2026-11-06 `logit_trace` 바이너리(재빌드 없음, 따라서 Metal 툴체인이 필요 없음)를 사용하여, KV contents를 고정한 상태에서 width만 바꾸는 통제 실험을 수행한 결과 fp16 logit 차이는 **정확히 1 ULP (0.015625)**였고 top-1과 top-5 순서는 변하지 않았습니다(context 197에서 `W=1,8,16,32`). 자세한 내용은 아래 `Measured bound` 절에 있습니다. 이는 width 효과의 상한을 정해 줄 뿐, 기준 1을 충족하지는 않습니다. KV contents를 block으로 만들지 않고 동일하게 유지한 실험이기 때문입니다.

## 이 문서의 목적

이슈 #2778의 기준 1은 "Qwen3 position 197 swing에 대한 target-only reproducer로서, plain 히스토리와 block으로 만든 히스토리의 logit과 KV contents를 비교할 것"을 요구합니다. 이 기준은 두 부분으로 이루어져 있으며, 각각의 장애물은 매우 다릅니다.

| 부분 | 장애물 | 지금 가능한가? |
|---|---|---|
| pos 197 swing 재현 | 원래 프롬프트 텍스트와 KV mode가 이슈에 없음. 보고는 M1 Ultra에서 측정됨 | 불가능 |
| plain 히스토리와 block 히스토리의 KV contents 비교 | 없음: 질문이 프롬프트와 무관함 | 가능 |

이 장애물은 #2778 스레드에 기록되어 있습니다. 기준에 대한 상태 코멘트는 이 항목에 대해 다음과 같이 말합니다. "**pos 197 swing에 대한 target-only reproducer는 열린 상태로 남김.** 재현되지 않음: 원래 실행의 프롬프트 텍스트와 KV mode가 이슈에 없으며, 여기서의 실행은 M1 Ultra가 아닌 M1 Pro에서 수행됨." 원 보고서는 프롬프트를 `Qwen3 copy`라고만 지칭하고(token id도, 텍스트도, 길이도 없음) 명시된 유일한 측정 조건은 "M1 Ultra Metal"이며, "Other backends not checked"와 "The root cause is unknown"이라고 되어 있습니다. 따라서 전반부는 사람의 응답을 기다리고 있으며, 아무리 코딩해도 해결되지 않습니다.

실제로 미해결 질문을 결정하는 것은 후반부입니다. flip을 예상된 동작으로 간주하는 결정은 명명된 재개 trigger인 `docs/temperature-0-block-history-flip.md`의 "Limits of this evidence"로 보호됩니다: *손상된 KV contents를 보여 주는 reproducer*. `examples/kv_history_divergence.rs`가 생기기 전까지 트리의 어떤 것도 KV cache contents를 읽지 않았습니다. 이 명세가 다루는 것이 바로 그 공백이며, 원래 프롬프트는 필요하지 않습니다.

## 답할 수 있는 형태로 서술한 질문

너비 `M`의 block verify는 한 번의 forward로 `M`개 token의 K/V를 쓰고, decode step은 `M = 1`로 한 token을 씁니다. MLX는 `M`마다 다른 kernel을 선택하므로 두 경로는 서로 다르게 반올림합니다. 가능한 결과는 세 가지이며 버그는 세 번째뿐입니다.

1. **Equal.** KV 바이트가 일치합니다. 그러면 flip은 cache에 전혀 없으며 탐색은 projection으로 되돌아갑니다.
2. **Rounding-equivalent.** KV는 다르지만 모든 element의 차이가 해당 위치의 저장 해상도 이내로 제한되고, 오차가 block index나 `M`에 따라 커지지 않습니다. 그러면 cache는 순서가 바뀐 모든 reduction이 손상시키는 정도로만 손상된 것이며, 문서의 "expected behaviour" 해석은 추론이 아니라 증거를 바탕으로 성립합니다.
3. **Corrupted.** KV가 반올림으로 설명할 수 있는 것보다 더 크게 다르거나, block을 따라 오차가 증가하거나, 순차 히스토리가 절대 쓰지 않는 위치가 쓰여 있습니다. 이는 재개 trigger를 작동시키고 0.8.0 결정을 다시 엽니다.

하니스는 이 셋을 구별할 수 있어야 합니다. 반올림 한계 없이 "KV differs"라고 보고하는 것은 "logits differ"라고 보고하는 것과 같은 실패, 즉 임계값 없는 관측입니다.

### width 축에서의 측정된 한계 (2026-11-08, M1 Pro)

무언가를 만들기 전에, 기존의 미리 빌드된 바이너리로 width 축을 측정하여 다른 모든 변수로부터 분리했습니다. Qwen3-0.6B에서 `MLXCEL_TRACE_START_TOKEN=197`, `PREFILL=197`, `MAX_CHUNKS=1`, `CHUNK_TOKENS=W ∈ {1,8,16,32}`입니다. context pass는 chunk로 나누지 않은 한 번의 forward이므로(`context_split`, `logit_trace/kv_mode.rs`; `MLXCEL_TRACE_DECODE_STEP`이 설정되지 않으면 `context_len`을 그대로 반환), 197-token 히스토리와 그 KV contents는 네 arm 모두에서 동일하고 traced forward의 width `W`만 다릅니다.

| `W` | top-1 | `W=1` 대비 최대 절대 logit delta | top-5 순서 |
|---|---|---|---|
| 1 | 483 | n/a | baseline |
| 8 | 483 | 0.015625 | 변화 없음 |
| 16 | 483 | 0.015625 | 변화 없음 |
| 32 | 483 | 0.015625 | 변화 없음 |

`0.015625 = 2^-6`이며, 이 크기에서 fp16 ULP 하나입니다.

여기에는 서로 반대 방향을 가리키는 두 가지 결론이 있습니다.

첫째, 이는 **`ULP_BOUND`의 prior를 정합니다.** 이 축에서의 차이는 1 ULP이므로 1보다 훨씬 큰 `ULP_BOUND`는 실제로 손상된 arm을 통과시키고, 1보다 작으면 깨끗한 arm을 실패시킵니다. 1에서 시작하고, 넓히는 경우 그 근거를 명시적으로 제시해야 합니다.

둘째, 더 중요한 점은 **width만으로는 보고된 swing을 만들 수 없다**는 것입니다. 이슈는 plain decode가 자신의 token을 2.0 차이로 선호하는 반면 대부분의 block 히스토리는 다른 token을 약 35 차이로 선호한다고 말합니다. 1 ULP의 width 효과는 그 격차에 비해 2~3 자릿수 부족합니다(128배와 2240배). 따라서 swing을 만드는 것은 kernel 선택 이야기 단독이 아니며, block으로 만든 히스토리의 *contents*가 어떻게 다른지, 또는 이 통제 실험이 다루지 않는 메커니즘에 있어야 합니다. 이로 인해 아래의 KV 비교의 가치가 올라갑니다. 이제 세 후보 중 하나가 아니라 가장 유력한 가설입니다.

이 수치와 함께 반드시 전달되어야 할 단서가 있습니다. KV를 동일하게 유지하는 통제 실험은 *width* 효과가 작다는 것을 증명할 뿐입니다. block으로 만든 히스토리가 같은 방식으로 반올림한다는 것은 증명하지 못합니다. 여기서는 히스토리 자체를 block으로 만든 적이 없기 때문입니다. 하니스가 메워야 할 공백이 바로 그것이며, 이 측정이 명세의 전제를 한정하면서도 기준 1을 해소하지 못하는 이유입니다.

#### 보완 통제: *history build*에 적용한 width

위 측정은 히스토리를 고정한 채 **traced forward**의 width를 바꿉니다. `examples/kv_history_divergence.rs`는 같은 모델에서 64-token context와 동일한 corpus로 대신 **history build**의 width를 바꿉니다. 이는 메커니즘의 나머지 절반을 분리하며, 두 통제 실험은 한 자릿수 차이로 서로 어긋납니다.

| 조작한 width | 최대 절대 logit delta |
|---|---|
| traced forward만 (히스토리 동일) | 0.015625 |
| history build (plain vs block), 64-token span | **0.343750** |
| history build (plain vs block), 448-token span | **2.757812** |

같은 바이너리에서의 byte 단위 sweep은 history arm의 성격이 바뀌는 지점을 특정합니다. `context = 64`, `max_n = 64`, corpus를 고정하면 width 1, 2, 4, 8은 모두 **KV 바이트 차이가 0**입니다(`kv_diff_bytes = 0`, KV 차이가 있는 traced position 0개). 이는 behavioral control이며, 하니스가 divergence를 인위적으로 만들어 내지 않는다는 것을 말해 줍니다. 첫 divergence는 `W = 16`에서 나타납니다.

| `W` | traced position 수 | 다른 KV 바이트 수 | `kv_max_abs` | `kv_rms_rel` 최대 | 최대 logit delta |
|---|---|---|---|---|---|
| 1 / 2 / 4 / 8 | 64 / 32 / 16 / 8 | 0 | 0 | 0 | 0 |
| 16 | 4 | 7946151 | 3.801758 | 0.028196 | 0.343750 |
| 32 | 2 | 4778963 | 3.801758 | 0.028196 | 0.343750 |
| 64 | 1 | 3201507 | 3.750000 | 0.027346 | 0.218750 |

이 표는 두 가지 통제로 뒷받침되며, 둘을 혼동해서는 안 됩니다. 첫째는 내부 통제입니다. `# arm_repeats_identical true`는 하니스가 모든 traced position에서 incremental arm을 다시 실행하여 **동일한 logit**을 얻었음을 의미하며, 그렇지 않으면 "negative control failed"와 함께 중단합니다. 범위를 정확히 읽어야 합니다. 이것은 KV 바이트가 아니라 logit을 비교하며, 한 arm이 *자기 자신*을 재현한다는 것을 증명할 뿐입니다. 두 arm이 같은 token을 같은 slot에 썼다는 것은 증명하지 **않습니다**. 둘째는 위 표의 `W <= 8` 행입니다. 어느 통제도 divergence가 완전히 설명되었다는 주장을 정당화하지 않습니다.

`W = 8`과 `W = 16` 사이의 도약은 추세가 아니라 불연속이며, kernel 선택 임계값이 보이는 모양과 같습니다. `W = 64`는 `W = 32`와 측정상 구별되므로 **`W = 32`는 포화가 아닙니다**. 다만 이 비교는 주의해서 읽어야 합니다. 각 arm은 각각 `max_n / W`개의 position을 trace하므로, 오른쪽 열은 width마다 서로 다른 position 집합에 대해 최댓값을 취합니다. 이 표는 불연속과 width 의존성을 보이기 위해 제시한 것이며 순서대로 정렬된 sweep이 아닙니다.

이 대비가 이 명세가 존재하는 이유가 되는 발견이지만, span을 늘리자 어떻게 바뀌었는지에 유의하십시오. 64-token span에서 history-build 효과는 단일 forward 효과의 **22배**입니다(0.343750 대 0.015625). 448-token span에서는 **2.757812**에 도달하며, 이는 보고된 2.0의 plain 쪽 선호와 같은 차수입니다. 따라서 이전 초안이 이 절에서 width 메커니즘이 원인이 되기에는 "2~3 자릿수 작다"고 주장한 것은 **틀렸습니다**. 짧은 span에서 일반화한 결과였기 때문입니다. 효과는 context 길이에 따라 커지며, 이는 content-accumulation 메커니즘이 보이는 모양입니다.

남는 것은 더 좁지만 여전히 유용합니다. 단일 forward의 width 효과는 1 ULP이며 원인이 *아니고*, history-build의 width 효과가 contents 가설이 놓인 곳입니다. 이 측정이 아직 설명하지 **못하는** 것은 flip입니다. 큰 delta가 top-1 logit을 완전히 빗나가는 것으로 드러나는 아래의 margin 절을 참조하십시오.

## 이 문서가 기반으로 하는 선행 작업

- `examples/logit_trace.rs`: teacher-forced position별 logit trace이며, chunk width가 시험 대상 kernel을 선택한다고 명시적으로 설명되어 있습니다. 필요한 두 arm이 이미 있고(`CHUNK_TOKENS`가 block width), model이 소유한 cache에 KV storage mode를 설치하는 `logit_trace/kv_mode.rs` submodule도 있습니다.
- `scripts/matched_width_trace.sh`: `w<W>.tsv`(block)와 `w1_p<P+j>.tsv`(행별 width-1 reference)를 실행합니다.
- `scripts/compare_matched_width.py`: 그 trace를 행 단위로 diff합니다. block의 0번 행은 순차적으로 만든 히스토리만 보고, 1..W-1번 행은 block 자신이 계산한 K/V를 봅니다. 이 0번 행 / 1번 이후 행의 구분이 바로 이 하니스에 필요한 분리자입니다.
- `docs/temperature-0-block-history-flip.md`: 측정된 probe 결과와 재개 trigger입니다.

그 집합 어디에도 KV cache contents를 읽는 것은 없습니다. `dump_kv`, `kv_digest`, `TRACE_KV_DUMP`는 트리에 일치하는 항목이 없습니다.

## Design

### 연결 위치

기존 `#[path = "logit_trace/kv_mode.rs"] mod kv_mode;` 관례를 따르는 새 submodule `examples/logit_trace/kv_dump.rs`와, 환경 변수로 제어되는 `main()`의 hook입니다. `logit_trace`에는 position별 비교를 의미 있게 만드는 두 arm, anchoring 규칙, `PREFILL`/chunk-width 의미가 이미 있습니다. 독립 실행형 `examples/kv_history_divergence.rs`가 존재하는 이유는 `logit_trace`가 append에 걸쳐 하나의 cache slice를 유지할 수 없기 때문이며(해당 모듈 주석 참조), 이것은 byte-identity 질문에는 답하지만 아래의 element별 분류에는 답하지 못합니다.

    MLXCEL_TRACE_KV_DUMP=DIR     # opt-in; unset means no dump, no cost

기본값은 꺼짐입니다. 덤프는 크고 trace는 hot path이기 때문입니다.

### 읽는 대상

각 example은 `mlxcel`과 `mlxcel_core` 라이브러리를 링크하는 별도의 crate이므로 public API만 사용합니다.

| 필드 | 접근 | 비고 |
|---|---|---|
| keys | `KVCache::keys: Option<UniquePtr<MlxArray>>` | 첫 쓰기 전에는 `None` |
| values | `KVCache::values: Option<UniquePtr<MlxArray>>` | 동일 |
| offset | `KVCache::offset: i32` | 단조 증가하는 절대 쓰기 위치 |
| live_len | `KVCache::live_len() -> i32` | `offset - live_start`, **public** |
| mode | `KVCache::mode: KVCacheMode` | 실제로 적용 중인 storage arm |
| bytes | `KVCache::nbytes() -> usize` | 크기만 확인하는 저비용 사전 검사 |
| key_scales | **`pub(crate)`**, accessor 없음 | INT8/Turbo token별 K scale |
| val_scales | **`pub(crate)`**, accessor 없음 | INT8/Turbo token별 V scale |
| v_packed | `KVCache::v_packed() -> Option<&MlxArray>` | **public**: 패킹된 V index |
| v_norms | `KVCache::v_norms() -> Option<&MlxArray>` | **public**: token별 V norm |
| v_rescale | `KVCache::v_rescale() -> Option<&MlxArray>` | **public**: fused-kernel rescale |
| cold_offset | `KVCache::cold_offset() -> i32` | **public**: cold V로 fold된 token 수 |
| k_packed, k_norms | **`pub(crate)`**, accessor 없음 | 대칭 `Turbo4` 전용: 패킹된 K와 그 norm |

scale이 일률적으로 장애물인 것은 아니며, 각 mode가 payload를 저장하는 방식에 따라 다릅니다. `int8` mode에서 extractor는 진짜 `Int8` array를 돌려줍니다. `cache.rs`의 `quantize_per_token`은 `round(x / absmax * 127)`을 계산하고, round/clip/cast 세 단계는 `ffi::astype(&x_clipped, dtype::INT8)`로 끝납니다. 호출자의 doc comment는 그 결과를 "INT8 tensors with per-token scale factors"라고 부릅니다. 따라서 저장 한 단계는 정확히 **정수 LSB 하나**이며, `delta = |q_a - q_b|`이고 `ulp_span`은 scale에 접근하지 않고도 정수 단위로 계산할 수 있습니다. scale이 필요한 것은 **float 공간**의 크기, 즉 logit 공간의 절대 오차나 fp16 arm과의 교차 비교뿐입니다. 그래서 `int8`은 새 API가 필요 없는 유일한 양자화 arm입니다.

scale은 **패킹된** mode에서는 여전히 장애물입니다. `Turbo3Asym`, `Turbo4Asym`, 대칭 `Turbo4`는 바이트당 여러 element를 저장하므로 byte 단위 delta는 value 단위 step이 아닙니다. V 쪽은 이전 초안이 가정한 것보다 사정이 좋습니다. `v_packed`, `v_norms`, `v_rescale`에 모두 public accessor가 있으므로 V 쪽 packed arm은 지금도 측정할 수 있습니다. public 경로가 없는 것은 대칭 `Turbo4`의 **K** 쪽(`k_packed` / `k_norms`)뿐입니다.

`live_start` 자체는 `pub(crate)`이지만 `live_len()`이 중요한 파생 값을 노출하므로, live window는 example crate에서 *접근 가능*합니다. 이 명세의 이전 초안은 이를 사용할 수 없다고 잘못 간주하여 `offset`만으로 하는 부분 정렬을 계획했습니다. 그럴 필요는 없습니다.

`visible_len()`은 `KVCache`가 아니라 `RotatingKVCache`의 method입니다. 이것은 더 이상 rotating arm을 막지 않지만, 이전 초안이 든 이유 때문은 아닙니다. public rotating extractor는 live window를 좁히지 **않습니다**. 미리 할당된 ring 전체를 반환하며, 하니스가 `logical_start()` / `visible_len()`을 직접 매핑해야 합니다("Limits" 참조).

### "KV contents"의 두 번째 정의를 만들지 말 것

메인 crate는 이미 disaggregated prefill→decode handoff를 위해 K/V를 추출하고 있으며, "어떤 바이트가 cache인가"에 이미 답해야 했습니다. 그 답은 `src/distributed/kv_cache_serde/serialize.rs`에 있습니다.

```rust
let live_len = cache.live_len();
// slice the pre-allocated buffer down to the filled portion
let filled_k = mlxcel_core::slice(keys, &[0, 0, 0, 0], &[ks[0], ks[1], live_len, ks[3]]);
```

이어서 `extract_mlx_array_data` → `array_to_raw_bytes`를 통해 `RawTensorData { data, shape, dtype }`가 됩니다. 해당 모듈의 주석이 의도를 밝히고 있습니다. `live_start == 0`이면 live-window slice는 `offset`에서 자르는 것과 *bit 단위로 동일*하므로 wire format과 단순한 덤프가 일치하며, 일치하지 않을 때는 live window가 올바른 쪽입니다.

이 helper 둘 다 모듈 private입니다. `extract_mlx_array_data`는 `pub fn`이 아니라 `fn`으로 선언되어 있습니다. 따라서 하니스는 이를 재구현하지 않으며 그럴 필요도 없습니다. 이를 감싸는 public extractor를 호출하여 handoff 경로가 보낼 것과 동일한 `RawTensorData`를 받습니다. 과제는 그 slicing 로직을 재현하는 것이 아니라, 하니스 자신은 그런 로직을 갖지 않는 것입니다.

요구 사항은 단계가 아니라 **바이트**에 대한 것입니다. wire format과 어긋나는 덤프는 손상과 구별할 수 없게 됩니다. slicing을 그대로 복제한 사본은 wire format에서 벗어날 수 있고, 그 벗어남은 손상처럼 보일 것입니다. extractor가 public API이므로 하니스에는 그런 사본이 필요하지 않습니다.

- `src/lib.rs`는 `pub mod distributed;`를 무조건 선언합니다.
- `src/distributed/kv_cache_serde/mod.rs`는 `pub mod serialize;`를 선언하고 `extract_kv_cache_entry`, `extract_rotating_cache_entry`, `extract_chunked_cache_entry`를 `mlxcel::distributed::kv_cache_serde::*`로 re-export합니다.
- 반환 타입은 외부에서 사용할 수 있습니다. `SerializableCacheEntry`는 `RawTensorData`의 `pub keys`/`pub values`를 가지며, `RawTensorData`의 `data`, `shape`, `dtype`은 모두 `pub`입니다.

따라서 하니스는 handoff 경로가 호출하는 것과 같은 함수를 호출하여 handoff 경로가 저장하는 바이트를 정확히 그대로 저장합니다.

```rust
let entry = mlxcel::distributed::kv_cache_serde::extract_kv_cache_entry(cache);
```

**하지만 extractor는 여섯 mode 중 둘만 다루며, 나머지에서는 조용히 실패합니다.** 본문은 두 갈래의 `match`입니다.

```rust
match (&cache.keys, &cache.values) {
    (Some(keys), Some(values)) if live_len > 0 => { /* slice + extract both */ }
    _ => SerializableCacheEntry { keys: None, values: None },
}
```

어느 갈래도 packed cache를 표현할 수 없습니다. `Turbo4Asym`과 `Turbo3Asym`은 K를 `keys`에 두지만 V는 `v_packed`/`v_norms`에만 저장하여 `values: None`이 됩니다. 대칭 `Turbo4`는 그 반대로, `keys: None`이고 양쪽 모두 packed로 저장합니다. 둘 다 `_` 갈래에 빠져 `(None, None)`을 반환합니다. 오류도 경고도 없고, 이를 드러낼 `mode` 필드도 `SerializableCacheEntry`에 없으므로(`types.rs`에는 정확히 `keys`와 `values`뿐입니다), 이 호출을 신뢰하는 하니스는 그 mode들에서 빈 덤프를 기록하고 이를 "KV cache가 일치하며 다른 바이트가 0"이라고 쉽게 읽을 수 있습니다. 이는 이 과제가 해결하려는 corruption 대 rounding 질문을 false negative로 답하는 것과 정확히 같습니다.

`Turbo4Delegated`는 비어 있는 것보다 나쁩니다. *첫 번째* 갈래를 타서 잘못된 바이트를 반환하기 때문입니다. 기본 경로에서 `values`는 통합 V buffer가 아니라 **hot ring뿐**이며, decode가 cold storage를 건드리지 않도록 `hot_threshold` 크기의 chunk로 일부러 줄여 둔 것입니다(`cache.rs`의 `KVCache` 필드 문서: "`values`: V hot ring FP16, `[B, H, v_hot_capacity, V_dim]`. Visible length is `hot_offset() = offset - cold_offset`"). extractor는 이를 `&[.., offset - cold_offset]`이 아니라 `&[.., live_len]`으로 slice하므로(`serialize.rs`에서 `keys`와 `values`에 같은 `live_len`을 사용), `cold_offset > 0`이면 읽기가 hot ring을 넘어서거나 오래된 tail을 가져오며, `v_packed`로 fold된 token은 아예 직렬화되지 않습니다. 선택적 FP16 fast path(`MLXCEL_TURBO4_DELEGATED_FP16_FAST_PATH=1`, `cache/turbo/mod.rs`의 `delegated_fp16_fast_path_enabled()`가 읽어 accessor가 없는 `pub(crate)` 필드 `KVCache::delegated_fp16_fast_path`에 저장)만이 visible length가 `offset`인 통합 `values` buffer를 복원하는데, 이 flag는 기본적으로 꺼져 있습니다(변수가 설정되지 않으면 helper는 `false`를 반환).

그 읽기의 순서는 함정이며 조용히 실패합니다. helper는 답을 영원히 캐시합니다. `cache/turbo/mod.rs`는 `static DELEGATED_FP16_FAST_PATH_ENABLED: OnceLock<bool>`을 선언하고, `delegated_fp16_fast_path_enabled()`는 `get_or_init`으로 이를 채웁니다. 환경 변수는 첫 호출에서 읽히고 다시는 읽히지 않습니다. 이후 각 `KVCache`는 생성 시점에 그 답을 자신의 필드에 snapshot합니다. 따라서 변수는 첫 cache가 만들어지기 전에 설정해야 합니다. 나중에, 중요한 forward pass 직전에 설정해도 `OnceLock`과 기존의 모든 cache는 `false` 그대로이며, arm은 피하려던 hot-ring 경로를 조용히 측정하게 됩니다. 그래서 하니스는 프로세스 시작 시 변수를 설정한 뒤, 추출된 `values`의 세 번째 차원이 `hot_offset()`이 아니라 `offset`과 같은지 확인하여 flag가 실제로 적용되었음을 assert합니다. flag와 그것이 선택하는 buffer에는 public accessor가 없으므로, 이 shape 차이가 두 체제를 외부에서 구별할 수 있는 유일한 방법입니다.

이것은 단순한 하니스의 불편이 아니라 handoff 경로의 실제 결함이며, `ulp_span` 질문과 별도로 보고할 가치가 있습니다. `Turbo4Delegated`가 활성인 상태의 disaggregated prefill→decode handoff는 fold가 발생할 때마다 잘린 V 히스토리를 조용히 전송합니다. reproducer 자체는 그 경로에 의존하지 않기만 하면 되므로 범위 밖입니다.

따라서 현재 코드 기준으로 wire-extractable한 mode는 둘뿐입니다. `Fp16`, 그리고 fast-path flag가 **켜진** `Turbo4Delegated`입니다.

즉 공유 호출 논거는 공유 호출이 데이터를 볼 수 있는 곳에서만 성립합니다. 그래서 하니스는 `Fp16`과 fast path가 켜진 `Turbo4Delegated`에는 `extract_kv_cache_entry`를 사용하고, packed arm에는 packed sidecar를 **public accessor**로 읽습니다. `v_packed()`, `v_norms()`, `v_rescale()`, 그리고 cold storage가 끝나고 hot ring이 시작되는 지점을 알기 위한 `cold_offset()`입니다. 대칭 `Turbo4` K 쪽에는 public accessor가 없으므로(`k_packed`/`k_norms`는 `pub(crate)`), 그 arm에는 여전히 읽기 전용 accessor 쌍이 필요하거나 이슈에 명시적인 "not measured" 메모가 필요합니다.

rotating arm은 `extract_rotating_cache_entry`를, chunked arm은 `extract_chunked_cache_entry`를 호출합니다. 둘 다 dense extractor와 다르며, 편의에 반하는 방향으로 다릅니다. 둘 다 `live_len > 0` guard가 없고 slice도 전혀 하지 않습니다. 미리 할당된 buffer 전체(쓰이지 않은 slot 포함)를 돌려주므로, 하니스는 무언가를 비교하기 전에 `logical_start()` / `visible_len()`으로 live window를 직접 좁혀야 합니다. "Limits"의 rotating 관련 메모를 참조하십시오.

`array_to_raw_bytes`는 `examples/logit_trace.rs`에 이미 import되어 있습니다.

### 덤프 형식

(arm, layer)당 파일 하나와 manifest 하나입니다. 텍스트가 아니라 바이너리입니다. 이 tensor는 `[B, H, L, D]` fp16이며 텍스트 덤프는 forward pass보다 느릴 것이기 때문입니다.

    <DIR>/manifest.tsv
    <DIR>/c<chunk>_l<layer>_k.bin       # raw evaluated key bytes, current live buffer
    <DIR>/c<chunk>_l<layer>_v.bin       # raw evaluated value bytes

`manifest.tsv`는 덤프된 tensor당 한 행이며 탭으로 구분하고, reader를 단순하게 유지하기 위해 header 주석은 없습니다.

    chunk  layer  offset  mode  dtype  byte_order  shape  bytes  path

- `chunk`: trace 행이 사용하는 것과 같은 chunk index이므로, KV 행은 `(chunk, offset)`으로 해당 logit 행과 join됩니다.
- `offset`: 덤프 시점의 `KVCache::offset`. join key입니다.
- `mode`: 요청된 값이 아니라 model이 저장한 `KVCacheMode`. `kv_mode.rs`는 이미 `kv_cache_layer_modes()`를 통해 요청된 값과 적용된 값이 같은지 assert하며, 덤프는 이를 신뢰하지 않고 다시 assert해야 합니다. 이 열은 arm마다 균일하지 않으며 reader가 그렇게 가정해서는 안 됩니다. `KVCache`와 `RotatingKVCache`는 둘 다 `pub mode: KVCacheMode`를 가지지만, `ChunkedKVCache`에는 **mode 필드도 mode method도 전혀 없습니다**. 구조상 FP16입니다. 따라서 chunked arm은 여기에 문자 그대로 `fp16`을 쓰며, `mode`를 어느 arm이 바이트를 만들었는지의 증거로 읽는 comparator는 그 arm에서 상수를 읽는 셈입니다.
- `dtype`/`shape`: comparator가 layout을 하드코딩하지 않도록 합니다. `dtype`은 이름이 아니라 **정수 MLX dtype 코드**입니다. `RawTensorData`는 "MLX dtype code (matches `mlxcel_core::dtype` constants)"라는 주석과 함께 `pub dtype: i32`를 선언합니다. 따라서 manifest는 쓸 때 이를 이름(`float16`, `int8`)으로 렌더링해야 하며, 그렇지 않으면 reader가 같은 상수 표와 join해야 하고, 잘못된 표는 오류 없이 int8 arm을 float16처럼 보이게 만듭니다. 이름을 쓰면 형식이 self-describing이 되며, 이것이 이 열의 핵심입니다. `mlxcel-core` 어디에도 dtype 이름 helper는 **없으므로**(`dtype_name`/`dtype_to_string` 검색 결과 없음), 하니스는 자체적으로 작은 `i32 -> &'static str` 표를 가지며, 조용히 `"unknown"`으로 떨어지는 lookup이 아니라 exhaustive `match`여야 합니다. 코드는 `extract_mlx_array_data`가 내부에서 호출하는 것과 같은 `ffi::array_dtype`을 통해 얻습니다.
- `byte_order`: 기록된 대로 `le` 또는 `be`. reader가 host 순서를 가정하지 않도록 둔 것이며, 아래 byte order 관련 메모를 참조하십시오.
- `bytes`: 파일 길이와 같아야 합니다. 그렇지 않으면 잘린 쓰기가 조용히 넘어갑니다.

평가 순서가 중요합니다. 바이트를 읽기 전에 array에 `eval()`을 호출해야 하며, 그렇지 않으면 덤프가 구체화된 K/V 대신 lazy node를 관측할 수 있습니다. 이는 실수가 그럴듯해 보이는 쓰레기 값을 만드는, 설계에서 유일한 지점입니다.

byte order는 구현 세부 사항이 아니라 형식의 일부입니다. 이 파일들은 다른 toolchain의 Python comparator가 다시 읽기 때문입니다. 여기에서 고정하지 않으면 payload를 재해석하는 첫 reader가 writer와 조용히 어긋나게 됩니다.

- `array_to_raw_bytes`는 host가 배치한 그대로의 바이트를 반환합니다. 기존의 두 사용처는 그것이 무엇을 의미하는지에 이미 의견이 갈립니다. `examples/logit_trace.rs`는 `f32::from_le_bytes`로 디코드하고 `examples/paged_decode_v2_correctness.rs`는 `f32::from_ne_bytes`로 디코드합니다. little-endian host에서는 둘을 구별할 수 없으며, 그래서 이 불일치가 살아남았습니다.
- 따라서 덤프는 자신이 쓴 byte order를 manifest에 기록하고, reader는 가정하는 대신 그 열에 따라 분기합니다. 이를 무의미하게 만드는 한 줄짜리 방법은 `cfg!(target_endian = "big")`일 때 덤프를 **little-endian으로 선언하고 쓸 때 변환**하는 것입니다. 그러면 manifest 열은 상수가 되고 Python reader는 무조건적으로 동작합니다.
- 이는 위의 un-evaluated array와 같은 종류의 결함입니다. 개발자의 머신에서는 맞고 다른 곳에서는 틀리며, 누군가 숫자를 들여다보기 전까지는 드러나지 않습니다.

### 비용 제어

`MLXCEL_TRACE_KV_DUMP`는 일반 trace에서는 설정하지 않은 상태로 둡니다. 설정하면 mixed-width sweep에서 모든 chunk의 모든 layer를 덤프하는 데 기가바이트가 듭니다. 두 가지 조절 항목이 있습니다.

    MLXCEL_TRACE_KV_DUMP_LAYERS=0,17,27   # default: first, middle, last
    MLXCEL_TRACE_KV_DUMP_CHUNKS=0,1       # default: first two chunks

layer 세 개면 layer별 mode 경계(`MLXCEL_KV_BOUNDARY_V_LAYERS`)를 잡을 수 있고, 첫 layer와 마지막 layer는 layer-0 배선 버그와 깊이에 따라 누적되는 오차를 잡습니다. chunk 두 개면 전체 sweep 없이 첫 chunk의 seeding 버그를 잡을 수 있습니다.

### Comparator

`scripts/compare_kv_contents.py`는 `compare_matched_width.py`와 같은 스타일로, 덤프 디렉터리 두 개를 읽어 표를 출력하고 분류 3일 때만 0이 아닌 값으로 종료합니다.

입력은 block arm `w<W>/`와 width-1 arm `w1/`입니다. 정렬은 `(layer, offset)` 기준입니다. 각 단조 position에 대해 block arm의 element는 *같이 쓰인 token*에 대한 width-1 arm의 element와 비교되어야 하며, token 동일성 검사는 기존 logit trace에서 가져옵니다(`pos`와 `tok` 열이 이미 이를 assert합니다. `compare_matched_width.py`에 바로 이 때문에 `assert tok1 == tokb`가 있습니다).

`(layer, position, side)`별로 다음을 계산합니다.

- `exact`: byte 단위로 동일.
- `max_abs_delta`, `rms_delta`: head_dim 축에 대해.
- `ulp_span`: delta를 해당 크기에서의 저장 해상도로 나눈 값. raw delta가 아니라 이것이 반올림 검정입니다.
- `n_clipped`: mode의 포화 한계에 있는 element 수(turbo codebook과 int8 모두 clip됩니다. clip된 element는 반올림 이야기 없이도 움직일 수 있습니다).

`ulp_span`은 `fp16`/`bf16`에서는 public API로 계산할 수 있고(해상도는 dtype만의 함수입니다), 이 절의 이전 초안과 달리 **`int8`**에서도 scale 없이 계산할 수 있습니다. quantizer는 다음과 같습니다.

```rust
let absmax = ffi::max_axis(&ffi::abs(x), -1, true);       // [B, H, T, 1]
let scale = divide_scalar(&absmax, 127.0);                // [B, H, T, 1]
let is_zero = ffi::equal(&scale, &zero);
let safe_scale = ffi::where_cond(&is_zero, &one, &scale);  // 1.0 for all-zero tokens
let x_div = ffi::divide(x, &safe_scale);
let x_rounded = ffi::round(&x_div);
let x_clipped = ffi::clip(&x_rounded, &lo, &hi);           // -128 ..= 127
let x_int8 = ffi::astype(&x_clipped, dtype::INT8);
(x_int8, safe_scale)
```

(`cache.rs`의 `quantize_per_token`, 축약). 저장되는 element는 정수 `q`이고, 그것이 나타내는 값은 `q * safe_scale`입니다. 따라서 저장 영역에서의 저장 해상도는 정확히 **정수 한 step**이며, 두 `int8` 저장 사이의 delta는 정수 단위의 delta입니다. 그러므로 int8 arm의 `ulp_span`은 raw 정수 delta이며 scale이 전혀 필요 없습니다. 두 arm이 서로 다르게 계산했을 수 있는 scale에 의존하지 않으므로 이쪽이 *더 강한* 주장입니다.

scale은 다른 양에 대해 중요합니다. 정수 delta를 절대 오차 `|Δq| * scale`로 변환할 때, 그리고 두 arm이 같은 token에 대해 *서로 다른 grid*를 선택했는지 물을 때입니다. 두 번째는 따로 기록할 가치가 있으며 역시 읽을 수 있습니다. grid가 다르면 element는 다른 lattice로 이동하며, grid가 같지 않을 때 정수 영역끼리 비교하면 `int8`이 손상되지 않았는데도 손상된 것처럼 보일 수 있습니다. 이는 comparator 규칙(scale 상대 비교는 두 arm이 같은 `absmax`를 저장했을 때만 유효함)이지 장애물이 아닙니다.

실제로 막혀 있는 것은 **packed `turbo*`의 K 쪽**입니다. 이 mode들은 패킹된 index와 token별 norm을 저장합니다. V 쪽은 `v_packed`/`v_norms`/ `v_rescale`, K 쪽은 `k_packed`/`k_norms`입니다. 이들은 모두 `pub(crate)` *필드*이지만(`cache.rs`의 `KVCache` struct에서 `key_scales`부터 `k_norms`까지 참조), 시험 대상은 필드 가시성이 아니라 accessor 가시성입니다. V 쪽은 이를 통과합니다. `v_packed()`, `v_norms()`, `v_rescale()`는 `pub fn`이므로 V 쪽 packed delta는 지금도 읽을 수 있습니다. K 쪽은 그렇지 않습니다. `k_packed`와 `k_norms`는 impl 어디에도 accessor가 없는 `pub(crate)`이며, 대칭 `Turbo4`에만 존재합니다. codebook index는 norm 없이는 해상도로서 의미가 없으므로 raw delta만 쓰는 것은 계획이 아니라 대체 수단입니다. 대칭 `Turbo4`의 K 쪽에 대한 정직한 입장은 다음과 같습니다.

1. fp16과 int8 arm, 그리고 모든 V 쪽 packed arm에서 `ulp_span`을 보고하고, 대칭 `Turbo4` K는 `max_abs_delta`로 낮춥니다. 더 약한 주장은 그것이 유일하게 방어 가능한 arm으로 한정됩니다.
2. `k_packed`/`k_norms`에 대한 읽기 전용 `pub fn` 쌍(또는 `pub` re-export)을 추가합니다. 그러면 `ulp_span`이 균일해집니다. 작고 리뷰하기 쉽습니다.

명세가 유지보수자를 대신해 선택하지는 않지만, 질문은 이전보다 훨씬 좁아졌습니다. 이제 "모든 양자화 arm"이나 accessor 다섯 개를 일괄 추가하는 문제가 아니라, **한 mode의 accessor 두 개**에 관한 것입니다.

완전을 기하자면, extractor가 이 문제를 해소하지는 않습니다. `SerializableCacheEntry`는 `keys`와 `values`만 가지고 있고 `RawTensorData`는 `data`, `shape`, `dtype`만 가집니다. scale과 norm은 entry가 생성되기 전에 버려집니다. `int8`에서는 정수 lattice로 충분하므로 더 이상 문제가 되지 않지만, `turbo*`에서는 바로 그것이 빠진 조각입니다.

이로써 드러나는 함정이 하나 있으며, 이는 sliding-window 모델에서 int8 arm을 조용히 무력화합니다.

- `RotatingKVCache::update_and_fetch`는 mode에 대해 match하며 `Fp16`과 `Turbo4Asym`만 실제 구현에 도달합니다. `Int8`, `Turbo4`, `Turbo4Delegated`, `Turbo3Asym`은 모두 `update_and_fetch_fp16`을 호출합니다. 주석이 이를 명시적으로 말합니다. 예: "Fall back to FP16 storage so the path is correct, even if mis-configured", "Turbo3Asym is not wired into RotatingKVCache in this PR"(`cache.rs`, `match self.mode` 블록. `fp16`과 `Turbo4Asym`만이 위임하지 않는 arm).
- 따라서 sliding-window 모델에서 측정 가능한 storage arm은 **오직** `fp16`과 `Turbo4Asym`입니다. 요청된 다른 모든 mode는 조용히 storage-FP16이 됩니다.
- `mode` 필드는 재설정되지 *않으므로* 바이트는 FP16인데도 `KVCache::mode`는 여전히 `Int8`로 읽힙니다.
- 이런 모델의 덤프는 `mode=int8`, `dtype=float16`을 기록할 것이며, int8으로 보정된 comparator는 `dtype`에 따라 올바르게 분류하겠지만 `mode` 열을 신뢰하는 reader는 int8 arm이 실행되지 않았는데도 실행되었다고 결론지을 것입니다. 따라서 manifest는 `cache.mode` **와** 추출된 `dtype`을 함께 기록하고, comparator는 이 둘이 예상된 짝(fp16↔ float16, int8↔int8)을 이루는지 assert합니다. 불일치는 통과가 아니라 "arm not actually exercised"로 보고됩니다. 이는 5단계와 동일한 검사를 manifest 자체의 용어로 서술한 것입니다.

분류에는 명시된 한계가 필요하며, 그렇지 않으면 시험이 아닙니다.

- **equal**: 모든 position에서 `max_abs_delta == 0`.
- **rounding-equivalent**: 모든 `ulp_span <= ULP_BOUND`이고 `n_clipped == 0`이며 `max_abs_delta`가 position index에 따라 단조 증가하지 않음. 증가 조항은 "각 쓰기가 독립적으로 반올림됨"과 "block을 따라 오차가 누적됨"을 구별하는 것이며, 후자만이 corruption입니다.
- **corrupted**: 다음 중 하나라도 해당: `ulp_span > ULP_BOUND`, position에 따른 증가, 한 arm에는 쓰여 있고 다른 arm에는 없는 position, `bytes`가 파일 길이와 불일치, arm 사이의 `byte_order` 불일치(reader가 잘못 읽은 숫자를 비교하게 됨), `mode`가 요청된 arm과 불일치.

`ULP_BOUND`는 산술 차이가 가장 작은 `fp16` arm에서 먼저 보정한 다음 `int8`/`turbo4`에 그대로 적용해야 합니다. arm마다 따로 고르면 각 arm이 자신의 통과 기준을 정의하게 됩니다. 위의 width 축 측정이 이미 prior를 제공합니다. logit이 실제로 보인 한계이므로 `ULP_BOUND = 1`에서 시작하고 명시된 이유가 있을 때만 넓히십시오.

### 반증 가능하도록 하니스가 추가로 기록해야 하는 것

- manifest에 **절대 경로와 `MLXCEL_*` 환경**. 기존 문서의 약점은 원래 실행의 구성이 사라졌다는 것이며, 새 하니스에서 같은 실수를 반복하는 것은 만들지 않는 것보다 나쁩니다.
- **백엔드와 칩.** 원 보고는 M1 Ultra입니다. M1 Pro에서 corruption이 없음을 증명하는 하니스 실행은 이전되지 않습니다. 분류에는 `platform` 필드가 있어야 하며 write-up은 그 경계를 넘어 일반화해서는 안 됩니다.
- **프롬프트 식별.** 하니스는 원래의 프롬프트를 필요로 하지 않더라도, 실행은 corpus 파일과 그 hash를 명시하여 나중의 reader가 무엇을 비교했는지 다시 도출할 수 있어야 합니다.

## Limits

- **이것은 기준 1을 문면 그대로 충족하지 않습니다.** KV 절반만 만들어 냅니다. pos 197 절반에는 여전히 `inureyes`의 프롬프트, 또는 비슷한 모델에서 top-2 near-tie를 유발함이 입증된 대체 프롬프트가 필요하며, 그 대체는 가정이 아니라 이슈에서 논증되어야 합니다.
- **Rotating cache와 chunked cache는 하니스 쪽 windowing이 필요합니다.** 이전 초안은 `live_len()`이 `KVCache` 전용 method라는 이유로 이들을 미지원이라고 부른 뒤, 지나치게 바로잡아 public extractor가 live window 질문에 "스스로 답한다"고 주장했습니다. extractor 본문은 그렇지 않다고 말합니다. `extract_rotating_cache_entry`는 `cache.keys`와 `cache.values`를 `slice` 호출 없이 곧바로 `extract_mlx_array_data`에 넘기고, `extract_chunked_cache_entry`도 byte 단위로 같은 형태입니다. 둘 다 **미리 할당된 buffer 전체를 slice 없이** 반환합니다. 쓰이지 않은 slot이 포함되고, 반환된 shape로는 ring의 시작점을 복원할 수 없습니다(그 테스트는 4-slot ring에 대해 `shape[2]`가 `3..=4` 어디에 있든 허용합니다). 따라서 rotating arm은 하니스 *내부*에서 `visible_len()` / `logical_start()`로 live window를 직접 매핑해야 하며, 체제에 따라 다릅니다. `visible_len()`은 고정 buffer cache(`buffer_size > 0`)에서는 `idx.max(0)`이고 그렇지 않으면 `seq_len().min(offset).max(0)`입니다. `logical_start()`는 `buffer_size > 0`이거나 `offset <= visible_len`인 동안(즉 ring이 wrap되기 전) `0`이며, 그 이후에야 `idx.rem_euclid(visible_len())`이 됩니다. 어느 한 체제만 가정하면 diff에서 한 바퀴 어긋나는 off-by-a-rotation이 조용히 생깁니다. extractor에서 진정으로 올바른 것은 *관례*입니다. 반환된 바이트는 handoff 경로가 보내는 것과 정확히 같으므로, 덮어쓰는 ring에 대한 comparator의 정렬 문제(`offset > buffer_size`가 되면 `(layer, offset)`이 더 이상 key가 아님)는 덤프 계열에서 여전히 남은 진짜 공백입니다.
- **범위.** `logit_trace`는 자체 cache를 소유한 모델에 대해서만 KV mode를 설치합니다(그렇지 않으면 `kv_cache_layer_modes()`가 오류를 냅니다). 하니스 자신의 `make_caches()`가 cache를 보유한 family는 같은 코드 경로로 다뤄지지만 그 assertion으로는 다뤄지지 않습니다.
- **wire extractor는 범용 KV reader가 아닙니다.** `extract_kv_cache_entry`는 handoff 경로가 보내는 shape을 위한 handoff serializer이며, 그 밖에서는 조용히 성능이 저하됩니다. 두 asymmetric turbo mode와 대칭 `Turbo4`에서는 `(None, None)`, fold가 `cold_offset`을 진행시킨 `Turbo4Delegated`에서는 *잘린* V입니다. "Do not invent a second definition of 'the KV contents'"를 참조하십시오. packed arm은 대신 public sidecar accessor를 읽습니다.
- **`ulp_span`은 대칭 `Turbo4`에서만 API 결정이 필요합니다.** `int8`은 정수 LSB로 해상도가 정해지고 `v_packed`/`v_norms`/`v_rescale`은 public이므로 그 arm들에는 새로 필요한 것이 없습니다. accessor가 없는 `pub(crate)`는 `k_packed`/`k_norms`(대칭 `Turbo4` K 쪽)뿐이며, 그 arm은 읽기 전용 accessor가 생기기 전까지 raw-delta 전용이거나 측정되지 않습니다.
- **인용하는 것을 검증하고, 실행한 것을 인용하십시오.** 이 문서의 소스 offset은 소스에서 읽은 것이며 관측한 것이 아닙니다. 2026-11-08의 두 절에 있는 *측정*은 다릅니다. 이는 `--features metal,accelerate`로 빌드하여 Metal(`# device Apple GPU (Metal)`)에서 실행한 `examples/kv_history_divergence.rs`에서 나왔으며, 거기 있는 모든 숫자는 footer와 함께 인용된 TSV에서 읽은 것입니다. 이 문서를 편집할 때 두 종류의 주장을 구분해 두십시오. 소스 offset은 TSV 행이 틀릴 수 없는 방식으로 틀릴 수 있고, 그 반대도 마찬가지입니다.

## 권장하는 다음 작업 (순서대로)

1. #2778에서 `inureyes`에게 `Qwen3 copy` 프롬프트 텍스트와 KV mode를 요청합니다. 코멘트 하나로 현재 불가능한 절반이 풀립니다. (기준 1을 "코드 수준 수정"으로 보던 이전 프레임은 스레드에서 정정되었으며, PR #2879는 이제 `Refs #2778`로 되어 있습니다. 기준 1은 logit **과 KV contents**를 비교하는 reproducer이며, 열려 있는 동안 이슈가 자동으로 닫혀서는 안 됩니다.)
2. 대칭 **`Turbo4`**에 한해서만 K 쪽 accessor 문제를 결정합니다(`cache.rs`의 `pub(crate)` `k_packed`/`k_norms`, accessor 없음). V 쪽은 더 이상 결정이 필요 없습니다. `v_packed()`, `v_norms()`, `v_rescale()`은 이미 `pub fn`입니다. K 쪽에 읽기 전용 accessor 쌍을 추가하거나, 대칭 `Turbo4`는 raw delta만으로 판단한다고 이슈에 명시합니다. `int8`에는 accessor가 전혀 필요 없습니다. 해상도가 정수 한 step이며 추출된 `Int8` 바이트에서 읽을 수 있습니다.
3. `MLXCEL_TRACE_KV_DUMP` 뒤에 KV 덤프를 반영합니다. 작고, 기본값은 꺼짐이며, cache shape 조사 어디에서나 그 자체로 유용합니다. 이제 이 명세가 처음에 가정한 것보다 작아졌습니다. dense `Fp16` arm에서는 layer마다 public `extract_kv_cache_entry`를 한 번 호출하면 직접 작성한 `live_len()` / `slice` / `eval` 순서를 대체하므로, 리뷰할 cache shape 산술도, 동기화를 유지해야 할 "KV contents"의 두 번째 정의도 없습니다. packed arm은 여전히 sidecar를 직접 읽으며, 덤프는 각 행을 어떤 source가 만들었는지 기록합니다.
4. ~~실행하고 `fp16`에서 `ULP_BOUND`를 보정합니다.~~ **완료**되었으며, Gemma 3 probe가 아니라 Qwen3-0.6B-4bit에서 새 API가 필요 없는 독립 실행형 하니스로 수행했습니다. 답은 **byte 단위로 동일하지 않음**입니다. `kv_rms_rel`은 최대 0.0455, element의 최대 73.97%가 교란되었습니다. 따라서 width 축 통제에서 물려받은 fp16 `ULP_BOUND` prior(1 ULP)는 **history arm에는 틀립니다**. 다른 양에 대한 한계이기 때문입니다. history arm 자체의 측정 분포를 기준으로 보정하십시오.
5. API 변경 없이(정수 단위 `ulp_span`) `int8`로 확장하고, 2단계에서 accessor를 추가한 경우에 한해 대칭 `Turbo4`의 K 쪽으로 확장합니다. 어떤 arm에 도달할 수 있는지는 cache 클래스에 따라 다릅니다. dense 모델에서는 여섯 mode 모두 선언된 대로 저장되지만, `RotatingKVCache`는 `Int8`, `Turbo4`, `Turbo4Delegated`, `Turbo3Asym`에 대해 조용히 FP16으로 되돌아가므로 그곳에서 실제로 측정 가능한 것은 `fp16`과 `Turbo4Asym`뿐입니다. 따라서 행마다 어떤 mode가 바이트를 만들었는지 기록하고 하니스 쪽에서 assert하십시오. 추출된 entry에는 `mode`가 없으므로 round-trip 검사는 아닙니다. `KVCache`와 `RotatingKVCache`는 `pub mode`를 노출하지만 `ChunkedKVCache`는 필드도 method도 노출하지 않으므로, 그 arm에서는 문자 그대로의 `fp16`이 얻을 수 있는 유일한 값이며 아무것도 증명하지 못합니다. mode를 읽을 수 있는 곳에서는 추출된 `dtype`과 일치하는지 확인하고, 읽을 수 없는 곳에서는 값을 지어내지 말고 행에 그렇다고 적으십시오. 그런 다음 불일치를 통과로 세지 말고 "arm not actually exercised"로 보고하십시오.
6. 분류를 #2778에 게시합니다. **byte-identity** 질문에는 이제 답이 나왔습니다. float KV는 `W = 16`부터 plain 히스토리와 block으로 만든 히스토리 사이에서 byte 단위로 동일하지 *않습니다*(그 width에서는 결과 1이 배제됨). 차이가 rounding-equivalent인지 corrupted인지(결과 2와 3)는 아직 결정되지 않았습니다. 그러려면 element별 comparator와 보정된 `ULP_BOUND`가 필요하기 때문이며, 그때까지 재개 trigger는 작동한 것이 아니라 열려 있는 상태입니다. 답이 **나오지 않은** 것은 flip입니다. 이 corpus에서는 교란이 top-1 logit을 빗나가며 `positions_with_flip`은 0이므로, 보고된 2.0 대 35의 역전은 *재현되지 않았습니다*. 어느 한쪽만 보고하지 말고 정확히 이렇게 나누어 게시하십시오. byte 단위로 동일하지 않음, 아직 분류되지 않음, flip은 재현되지 않음, 절대적인 재현은 프롬프트 텍스트에 막혀 있음.

## 2026-11-08 측정이 계획에 이미 바꾼 것

1단계는 swing 절반이 사람을 기다리고 있다고 했고, 보고된 실행의 *문자 그대로의* 재현에 대해서는 여전히 그렇습니다. 하지만 width 통제는 원래 프롬프트 없이도 탐색 범위를 좁힙니다. *단일 traced forward*의 width를 바꾸면 logit이 1 ULP(0.015625) 움직이며, 이것으로는 2.0 대 35의 swing을 만들 수 없습니다. *history build*의 width를 바꾸는 것은 다른 이야기입니다. 64 token에서 logit을 0.343750, **448 token에서 2.757812** 움직이며, 이는 보고된 2.0의 plain 쪽 선호와 같은 차수입니다. 따라서 남은 후보는 block으로 만든 히스토리의 *contents*이며, 긴 context에서는 크기만으로 이를 배제할 수 없습니다.

그래서 4단계는 보정 잡무가 아니라 가장 가치 있는 단계가 됩니다. 이제 실행되었습니다. float KV는 plain 히스토리와 block으로 만든 히스토리 사이에서 byte 단위로 동일하지 **않으며**, `kv_rms_rel`은 0.0455에 도달하고 element의 최대 73.97%가 교란됩니다. 이는 결과 1을 배제하지만 그것만으로 결과 2와 3을 가르지는 못합니다. 초기 layer의 반올림 차이는 이후 모든 layer의 입력을 바꾸므로, 깊은 layer에서의 광범위한 교란은 어느 쪽에서든 예상됩니다. 아직 설명되지 않은 것은 flip이 왜 따라오지 않는가이며, 아래의 margin 측정이 이 corpus에 대해 이에 답합니다.

이 측정이 정당화하지 않는 것이 하나 있습니다. flip이 설명되었다는 주장입니다. 이것은 한 축에 대한, 한 백엔드에서의, M1 Pro에서의, 대체 프롬프트를 사용한 한계입니다. 이슈 자신의 조건(M1 Ultra, 원래의 `Qwen3 copy` 프롬프트)은 재현되지 않은 채 남아 있으며, write-up은 계속 그렇게 말해야 합니다.

## margin 측정이 확정하는 것 (2026-11-08, 두 번째 실행)

4단계는 KV divergence가 문제가 될 만큼 큰지 물었습니다. 실행되었고, 답은 질문을 뒤집습니다. Qwen3-0.6B-4bit, `W = 16`, 64-token context, 448-token span에서 divergence는 실재하며 큽니다. traced된 **28**개 position 모두 KV 바이트가 다르고, `kv_rms_rel`은 0.0455에 도달하며, element의 최대 73.97%가 교란되고, pos 352에서 whole-vocabulary logit delta는 **2.757812**입니다. 이는 이슈의 2.0 plain 쪽 선호와 같은 차수이므로 크기는 처음부터 빠진 조각이 아니었습니다.

(하니스는 `W`번째 히스토리 길이마다 trace하므로, `W = 16`에서 448-token span은 `positions_traced` = 28이 되고 `positions_with_kv_diff`도 28이었습니다. 아래의 position별 최댓값은 그 28개에 대한 최댓값입니다.)

빠져 있던 것은 교란이 *어디에* 놓이는가입니다. `d_top1` 열(151936개 전체에 대한 최댓값이 아니라, incremental arm 자신의 우승 logit에서의 변화량)을 추가하면 그림이 명확해집니다.

| pos | `d_top1` | `margin_inc` | `d_top1` / margin | `max_abs_delta` |
|---|---|---|---|---|
| 352 | 0.500 | 12.000 | 4.17% | 2.757812 |
| 448 | 0.375 | 6.875 | 5.45% | 0.437500 |

divergence가 있는 28개 position 전체에서 top-1 교란이 소모하는 margin은 최대 **5.455%**(pos 448)입니다. `d_top1`은 부호가 있으므로 정직한 요약에는 그 크기를 사용합니다. 평균은 28개 position 전체에서 margin의 **1.53%**, `d_top1`이 0이 아닌 18개에서는 **2.38%**입니다. `margin_consumed_positions`는 **0**입니다. traced된 28개 position 중 argmax 경합에 근접한 것은 없었습니다. pos 352에서 whole-vocabulary의 2.76 움직임은 전부 top-1 logit을 빗나가며, top-1 logit은 12.0의 격차에 대해 0.5 움직입니다.

따라서 **flip하지 않는 것이 이 corpus에서는 올바르고 예상된 결과**이며, 설명을 기다리는 이상 현상이 아닙니다. 그러므로 보고된 swing은 이 margin 규모에서의 argmax 경합에서 생길 수 없습니다. 2.0 대 35의 선호 역전을 만든 것은 상위 vocabulary를 재구성했거나, 다른 프롬프트를 썼거나, 이 하니스가 Qwen3에 설치할 수 없는 KV mode에서 실행되었어야 합니다(`kv_mode.rs`: 모델이 자신의 cache를 소유하지 않으므로 int8-KV 가설은 여기서 시험할 수 없고, 덤프는 하니스가 소유한 `make_caches()` cache를 읽습니다).

가져가야 할 방법론적 정정이 있습니다. 이 열의 첫 버전은 whole-vocabulary 최댓값을 top-1 격차와 비교하여 pos 64에서 `margin_consumed = true`를 하나 보고했는데, 그곳에서 delta는 0.21875, 격차는 0.125였지만 `flip`은 `false`로 유지되었습니다. 이는 서로 다른 지지집합(support)의 양을 비교한 데서 온 false positive였습니다. 수천 등 아래에 있는 logit은 경합에 들어가지 않고도 3.0 움직일 수 있습니다. 정확한 검사는 `|log_blk[ai] - log_inc[ai]| > margin_inc`를 사용하며, 이로써 개수가 1에서 0으로 줄었습니다. 이 하니스를 사용하는 모든 downstream reader는 17열 layout을 사용해야 합니다. `d_top1`은 11번째 필드이고 `flip`은 17번째 필드로 옮겨졌습니다.
