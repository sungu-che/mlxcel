# MLA 행렬 흡수(matrix-absorbed) decode

Multi-head latent attention(MLA)은 K와 V를 token당 하나의 latent 벡터로 압축하는 DeepSeek 계열의 attention입니다. 이 페이지는 latent를 먼저 up-projection하지 않고 그 latent에 대해 직접 attention을 수행하는 mlxcel의 행렬 흡수 decode 경로를 다룹니다.

상태: DeepSeek V2에 대해 opt-in이며 기본값은 꺼짐입니다. deepseek-v2-lite-chat-4bit-mlx에서 기본 압축 해제 레이아웃과 비교 측정되었습니다(이슈 #3102). 왜 opt-in으로 유지되는지는 [DeepSeek V2의 기본 레이아웃](#deepseek-v2의-기본-레이아웃)을 참조하십시오.

## 항등식

MLA는 폭이 `kv_lora_rank`(출시된 모든 체크포인트에서 512)인 latent `c` 하나와 폭이 `qk_rope_head_dim`(64)인 공유 rope 스트림 `k_pe`를 저장합니다. `kv_b_proj`는 `c`를 head별 key와 value로 up-projection합니다. 그 두 행 블록을 `W_UK`와 `W_UV`라고 하면,

```
score:  q_nope . (W_UK c)  ==  (W_UK^T q_nope) . c
output: attn @ (W_UV c)    ==  (attn @ c) @ W_UV
```

`W_UK`를 query projection에 접어 넣고 `W_UV`를 attention 뒤로 옮기면 산술은 바꾸지 않으면서 decode 그래프에서 up-projection이 사라집니다. 그러면 attention은 하나의 latent KV head를 공유하는 `num_heads`개의 query head로 `c`에 대해 실행되며, 점수는 `kv_lora_rank`에 대한 내적과 `qk_rope_head_dim`에 대한 내적, 두 내적의 합이 됩니다.

## 얻는 것

KV cache가 head 수에 따라 증가하지 않게 됩니다.

| 지오메트리 | 압축 해제 시 바이트/token/레이어 (f16) | latent 바이트/token/레이어 (f16) | 비율 |
|---|---|---|---|
| DeepSeek-V2-Lite (head 16개) | 10240 | 1152 | 8.9x |
| DeepSeek-V3 (head 128개) | 81920 | 1152 | 71.1x |

이 값은 벤치마크 하니스가 출력하는 것과 동일한 함수인 `mlxcel_core::mla::decompressed_bytes_per_token`과 `latent_bytes_per_token`에서 가져온 것이므로, 표가 코드와 어긋날 수 없습니다.

비용은 고정된 가중치 메모리이며, 그 양은 체크포인트에 따라 다릅니다. 양자화된 `kv_b_proj`는 역양자화(dequantizing) 없이 fold됩니다. 패킹된 행들은 rank 축을 따라 헤드별로 재그룹화되므로, `absorb_queries`와 `unabsorb_output`은 체크포인트 자체의 평면에서 배치된 `quantized_matmul`로 실행됩니다(DeepSeek-V2-Lite에서 30.4 MiB, 4-bit 원본 28 MiB 대비)(#3121). 양자화되지 않은 레이어, NVFP4 글로벌 스케일, 런타임 LoRA 항 또는 모드 불일치는 dense f16 fold(V2-Lite에서 약 113 MiB)를 유지합니다. 로드 시점의 로그 라인이 `folded 27/27 layers (27 quantized, 30.4 MiB)`와 같이 어느 쪽인지 표시합니다.

## DeepSeek V2의 기본 레이아웃

DeepSeek V2는 fused 흡수 decode 커널이 실행되는 모든 곳(#3131)과 CUDA 및 ROCm(#3133)에서 MLA latent를 기본적으로 캐시하며, 그 외의 환경이나 `MLXCEL_MLA_ABSORBED=0`에서는 헤드별 K와 V를 압축 해제하여 캐시합니다. 이 기본값은 두 차례의 측정을 거쳐 결정되었습니다. 이슈 #3102는 M5 Max(2026-11-15)에서 deepseek-v2-lite-chat-4bit-mlx를 대상으로 두 레이아웃을 측정했으며, 디코드 처리량을 몇 퍼센트 이내로 유지하고 teacher-forced 트레이스가 실질적인 불일치를 보이지 않는 경우에만 latent 레이아웃을 기본값으로 삼는 규칙을 적용했습니다:

| 측정 항목 | 압축 해제 (당시 기본값) | 흡수 | |
|---|---|---|---|
| decode, pp512/tg128 (중앙값 tok/s) | 200.6 | 180.7 | -9.9% |
| decode, 2048 토큰 프롬프트, tg128 | 168.1 | 161.9 | -3.7% |
| decode, 16384 토큰 프롬프트, tg128 (평균) | 70.9 | 111.2 | +57% |
| 피크, 28,705 토큰 프롬프트, 2048 토큰 조각 | 20.20 GB | 13.52 GB | -6.68 GB |
| 피크, 동일 프롬프트, 단일 패스 | 48.55 GB | 41.02 GB | -7.53 GB |
| logit 트레이스, 불일치하는 확실한 위치 | 레퍼런스 | 3,653개 중 0개 | prefill 폭 2048 및 decode 폭 1 |

트레이스 조건은 충족되었습니다. 모든 불일치는 레퍼런스의 상위 2개가 0.19 logit 이내인 지점에서만 발생했으므로 두 레이아웃은 반올림 클래스에서만 다릅니다. 그러나 처리량 조건은 충족되지 않았습니다. 흡수 decode는 512 토큰 컨텍스트에서 스텝당 약 0.55 ms의 고정 비용을 수반하며, 더 작은 캐시 읽기가 이를 보상하는 것은 대략 3K 토큰을 지난 시점부터였습니다. 짧은 채팅 길이 요청에서 필요 없는 메모리를 아끼기 위해 10% 더 느려지는 기본값은 당시 기각되었고, 압축 해제 레이아웃이 기본값으로 유지되었습니다.

이 결정을 바꾸기 위해 필요한 것은 해당 고정 비용을 없애는 것이었습니다. 이슈 #3121이 그 대부분을 제거하면서 결정이 다시 열렸습니다:

- 이제 fold가 양자화 상태로 실행됩니다.
- 마스크되지 않은 단일 쿼리 흡수 attention은 최대 8192개 키 윈도우까지 fused Metal 커널(`MLXCEL_MLA_FUSED_DECODE`, 기본값 on)에서 실행됩니다. int8 latent 윈도우는 최대 2048개 키까지 커널의 양자화 변형을 사용합니다(#3156, 양자화 latent 절 참조).
- 커널의 partial pass는 threadgroup당 1024 스레드를 실행하며, Metal은 커널의 레지스터 사용량에 따라 칩마다 각 pipeline의 스레드 한도를 정합니다. M1 Ultra에서 latent rank 512의 pipeline은 768 스레드로 제한되므로(int8 변형은 640) 커널이 그곳에서 실행될 수 없습니다. 어느 변형이든 geometry(dtype, latent rank, rope 폭, int8의 경우 sidecar dtype)에서 사용하기 전에 키 하나짜리 윈도우로 한 번 실행하고 평가하며, 실패하면 해당 step은 composed 경로를 따르고 DeepSeek V2 레이아웃 기본값(rank 512, rope 폭 64에서 probe)은 압축 해제로 유지됩니다. 이 검사가 없으면 step이 eval에서 `Thread group size (1024) is greater than the maximum allowed threads per threadgroup (768)`로 실패했습니다.

동일한 체크포인트에서 재측정된 결과(2026-11-16):

| 측정 항목 | 압축 해제 (당시 기본값) | 흡수 | |
|---|---|---|---|
| decode, pp512/tg128 (중앙값 tok/s) | 205.5 | 201.4 | -2.0% |
| decode, 2048 토큰 프롬프트, tg128 | 170.1 | 180.7 | +6.2% |
| decode, 16384 토큰 프롬프트, tg128 | 73.5 | 114.4 | +56% |
| logit 트레이스, 불일치하는 확실한 위치 | 레퍼런스 | 393개 중 0개 | 1024, 4096, 8192 뒤의 decode 폭 1 |

두 조건이 모두 충족되었으며, 이슈 #3131은 측정이 이루어진 Metal에서 흡수 decode를 기본값으로 지정했습니다. 전환된 바이너리에서 재측정된 결과(2026-11-16, 공유 호스트이므로 절대 속도는 낮으며, arm들이 인터리브됨):

| 측정 항목 | `MLXCEL_MLA_ABSORBED=0` (압축 해제) | 기본값 (흡수) | |
|---|---|---|---|
| decode, pp512/tg128 (6회 중앙값) | 171.3 | 168.5 | -1.7% |
| decode, 2048 토큰 프롬프트, tg128 (4회 중앙값) | 150.9 | 153.5 | +1.8% |
| decode, 16384 토큰 프롬프트, tg128 | 71.4 | 105.8 | +48% |
| logit 트레이스, 불일치하는 확실한 위치 | 레퍼런스 | 315개 중 0개 | 1024 및 4096 뒤의 decode 폭 1 |

`MLXCEL_MLA_ABSORBED=0`은 자신의 워크로드를 다르게 측정하는 사용자를 위해 압축 해제 레이아웃을 유지합니다. 같은 실행에서 항상 흡수하는 패밀리에서도 fused 커널을 종단 간으로 검증했습니다. kimi-vl-a3b-thinking-4bit(`deepseek_v3` decoder)에서 `absorbed_fused` 카운터는 1024 및 4096 토큰 뒤의 모든 decode step을 포함하고, `MLXCEL_MLA_FUSED_DECODE=0`과 비교한 trace는 확실한 위치 242개 중 0개에서 불일치하며, decode는 512 및 2048 토큰 모두에서 7% 더 빠릅니다. 행: [#3121 벤치마크 결과](benchmark_results/mla-absorbed-decode-cost-m5max-2026-11-16.md)와 [#3131 결과](benchmark_results/mla-absorbed-default-m5max-2026-11-16.md).

CUDA에는 fused 커널이 없으므로 그곳의 흡수 decode는 composed 경로를 따릅니다. 이슈 #3133은 같은 두 조건에 대해 GB10(sm_121, CUDA 13.0)에서 ABBA 순서로, 512 토큰에서 arm당 다섯 번씩 측정했습니다:

| 측정 항목 | `MLXCEL_MLA_ABSORBED=0` | `MLXCEL_MLA_ABSORBED=1` (composed) | |
|---|---|---|---|
| decode, pp512/tg128 (5회 중앙값) | 96.05 | 98.52 | +2.6% |
| decode, pp512/tg128, 160 warmup 토큰 (5회 중앙값) | 98.63 | 98.92 | +0.3% |
| decode, pp512/tg512 (3회 중앙값) | 93.47 | 94.43 | +1.0% |
| decode, 2048 토큰 프롬프트, tg128 (2회) | 83.8 / 79.1 | 98.7 / 96.9 | 약 +20% |
| decode, 16384 토큰 프롬프트, tg128 (2회) | 30.1 / 30.4 | 72.0 / 73.7 | 약 2.4x |
| logit 트레이스, 불일치하는 확실한 위치 | 레퍼런스 | 208개 중 0개 및 106개 중 0개 | 1024 및 4096 뒤의 decode 폭 1 |

arm 내 실행 간 편차는 512 토큰에서 4~8%이고 중앙값이 composed 경로를 뒤로 밀어낸 적이 없으므로 두 조건이 모두 충족되며, 기본값은 CUDA에서도 흡수합니다. `MLXCEL_MLA_FUSED_DECODE=0`인 Metal에서 composed 경로는 #3102가 약 -10%로 측정한 것이므로 그 구성은 압축 해제 기본값을 유지하며, CPU 백엔드는 측정되지 않았으므로 마찬가지로 유지합니다. 행: [#3133 결과](benchmark_results/mla-and-prefill-memory-cuda-gb10-2026-11-18.md).

ROCm에도 fused 커널이 없으므로 그곳의 흡수 decode는 같은 composed 경로입니다. 이슈 #3133은 gfx1151 호스트(Radeon 8060S, 30 GB 통합 메모리)에서 ABBA 순서로, 각 실행 전 60 s 유휴 상태를 두고 측정했습니다:

| 측정 항목 | `MLXCEL_MLA_ABSORBED=0` | `MLXCEL_MLA_ABSORBED=1` (composed) | |
|---|---|---|---|
| decode, pp512/tg128 (5회 중앙값) | 42.72 (41.62 to 43.57) | 41.28 (36.94 to 41.78) | -3.4% |
| decode, 2048 토큰 프롬프트, tg128 (2회 중앙값) | 35.28 (35.87, 34.68) | 41.41 (40.88, 41.93) | +17% |
| decode, 16384 토큰 프롬프트, tg128 (2회 중앙값) | 22.04 (22.05, 22.02) | 36.49 (36.19, 36.78) | +65% |
| 단계 피크, 16384 토큰 프롬프트 | 16.06 GB | 12.39 GB | -23% |
| logit 트레이스, 불일치하는 확실한 위치 | 레퍼런스 | 208개 중 0개 및 105개 중 0개 | 1024 및 4096 뒤의 decode 폭 1 |

512 토큰 셀은 두 번 실행했습니다. 처음의 ABBA 쌍은 압축 해제 arm의 편차 14%에서 +5.6%로 읽혔고, arm당 다섯 번씩 반복한 결과는 -3.4%로 읽히며, 이는 Metal이 fused 커널 이득과 맞바꾼 -1.7%에 가깝습니다. 2048부터는 두 arm 모두 안정적이고 composed 경로가 크게 앞서며, 어느 trace에서도 확실한 위치의 불일치가 없으므로 ROCm에서도 두 조건이 모두 충족됩니다. 행: [#3133 ROCm 결과](benchmark_results/mla-and-prefill-memory-rocm-gfx1151-2026-11-18.md).

다른 패밀리는 이 선택을 공유하지 않습니다. `deepseek_v3`와 `deepseek_v32`는 무조건 흡수하고, `minicpm3`와 `dots1`은 흡수 경로 없이 압축 해제된 K/V를 캐시합니다. 모든 샘플과 trace 행은 [벤치마크 결과](benchmark_results/mla-v2-default-layout-m5max-2026-11-15.md)에 있습니다.

## 플래그

| 변수 | 효과 |
|---|---|
| `MLXCEL_MLA_ABSORBED` | `(ckv, kpe)`를 캐시하고 흡수 decode를 실행합니다(Stage 1). fused 커널이 실행되는 곳(#3131)과 CUDA 및 ROCm(#3133)에서는 기본적으로 켜져 있습니다. `1`, `true`, `on`, `yes`는 모든 백엔드에서 강제로 켜고, `0`, `false`, `off`, `no`는 압축 해제된 헤드별 K/V 캐시로 복원합니다. |
| `MLXCEL_MLA_SPLIT_KV=1` | 추가로 latent 범위를 청크로 나누고 부분 상태를 병합합니다(Stage 2). 기본값 off. `MLXCEL_MLA_ABSORBED=0`에서는 무시됩니다. |

`MLXCEL_MLA_ABSORBED`는 tri-state(`mlxcel_core::mla::AbsorbedMode`)입니다. 켬 표기(`1`, `true`, `on`, `yes`)는 흡수 decode를 강제하고, 끔 표기는 압축 해제 레이아웃을 강제하며, 설정되지 않았거나 비어 있거나 인식할 수 없는 값은 기본값입니다. 기본값(`mlxcel_core::mla::default_absorbs`)은 fused 흡수 decode 커널이 실행되는 곳, 즉 현재로서는 `MLXCEL_MLA_FUSED_DECODE`가 꺼지지 않은 Metal과, #3133이 composed 경로를 512 토큰에서 압축 해제 경로의 몇 퍼센트 이내, 2K부터는 그보다 앞선다고 측정한 CUDA 및 ROCm에서 흡수합니다. 그 밖의 곳에서는 그 증거 없이 흡수 decode가 composed 경로를 따릅니다. 커널이 꺼진 Metal은 #3102가 측정한 약 10%의 짧은 컨텍스트 비용을 안고 있었고 CPU 백엔드는 측정되지 않았으므로, 둘 다 기본적으로 압축 해제 레이아웃을 유지합니다. 오타는 기본 레이아웃을 바꾸지 않고 유지합니다. `MLXCEL_MLA_SPLIT_KV`는 계속 옵트인이며 켬 표기만 받습니다.

`MLXCEL_MLA_ABSORBED=0`에서는 fold가 만들어지지 않고, 어떤 가중치도 dequantize되지 않으며, 패밀리는 기존의 압축 해제 경로를 변경 없이 실행합니다. 흡수 decode는 Turbo KV cache 모드와 paged-backed 캐시에 대해서는 캐시별로 여전히 거절하고 압축 해제 경로를 유지합니다. 흡수가 켜진 상태에서 `--kv-cache-mode int8`(또는 `--kv-bits 8`)은 latent 자체를 양자화하여 저장하며(#3155, 아래 참조), `deepseek_v2` 모드 resolver는 Turbo 요청을 fp16으로 대체하고 경고합니다. 압축 해제된 양자화 레이아웃이 fp16 latent보다 크기 때문입니다(V2-Lite에서 turbo4-asym은 token당 layer당 약 7.2 KB, fp16 latent는 1152). `MLXCEL_MLA_ABSORBED=0`은 양자화된 압축 해제 레이아웃을 유지합니다. 메모리 추정(`mlxcel inspect`, `--estimate-memory`, `--recommend-quant`, prompt-cache store 예산)은 실행이 해석한 레이아웃을 기준으로 크기를 계산합니다(#3153, #3155).

## 적용 대상

| 패밀리 | 이 작업 이전 | 현재 |
|---|---|---|
| `deepseek_v2` | 압축 해제된 캐시 | Metal에서는 기본적으로 흡수됨(#3131), CUDA 및 ROCm에서도 기본적으로 흡수됨(#3133), 그 외에서는 기본적으로 압축 해제됨; `MLXCEL_MLA_ABSORBED`로 강제 가능 |
| `deepseek_v3` | 이미 흡수됨(`sanitize_weights`의 `embed_q` / `unembed_out` 분해) | 변경 없음 |
| `deepseek_v32` | 이미 흡수됨, 동일한 분해 | 변경 없음 |
| `minicpm3` | 압축 해제된 캐시 | 변경 없음, 여전히 압축 해제 |
| `dots1` | 압축 해제된 캐시 | 변경 없음, 여전히 압축 해제 |

V3와 V3.2는 이 작업 이전부터 흡수 변환의 자체 사본을 가지고 있었습니다. 공유 `mlxcel_core::mla` 모듈은 이들이 수렴할 수 있는 곳이며, MiniCPM3와 dots1을 다음에 fold할 수 있는 곳이기도 합니다.

## 캐시 레이아웃과 계속 동작하는 것

latent 캐시는 FP16 모드의 `KVCache`이며, 두 슬롯은 비대칭 텐서를 보유합니다.

| 슬롯 | 보유하는 것 | 형태 |
|---|---|---|
| `keys` | `ckv` | `[B, 1, L, kv_lora_rank]` |
| `values` | `kpe` | `[B, 1, L, qk_rope_head_dim]` |

FP16 업데이트 경로는 이미 각 쪽의 head 차원을 자신의 shape에서 읽으므로 새로운 캐시 타입이 필요하지 않습니다. 이 점이 중요합니다. 진정으로 새로운 타입이면 패밀리를 SSM 하이브리드가 사용하는 `ModelOwnedSequenceState` 탈출구로 밀어 넣어야 하며, 이는 batching, paged decode 백엔드, 일반 prompt-cache 제공 경로의 비용을 치르게 합니다. 대신 `offset`, `live_start`, `trim`, `trim_front`, `nbytes`, `can_trim_prompt_cache`는 모두 latent 행에서도 기존 의미를 유지합니다.

슬롯 할당은 `src/models/deepseek_v3.rs`가 항상 해 오던 것과 일치하므로, 공유 타입으로 fold된 V2와 V3의 기존 코드는 동일한 버퍼를 설명합니다.

### 양자화 latent (`int8`)

`--kv-cache-mode int8`에서는 같은 캐시가 latent를 `quantize_weights`가 만드는 MLX affine 3-튜플로 저장하며, 헤드별 INT8 캐시가 가진 token별 버퍼 네 개를 재사용하므로 `trim`, `trim_front`, `gather_positions`, detach/adopt, prompt-cache store가 행과 그 scale을 함께 옮깁니다(#3155):

| 슬롯 | 보유하는 것 | 형태 | dtype |
|---|---|---|---|
| `keys` | 패킹된 `ckv` | `[B, 1, L, kv_lora_rank * 8 / 32]` | uint32 |
| `values` | `kpe` | `[B, 1, L, qk_rope_head_dim]` | fp16 |
| `key_scales` | affine 그룹 scale | `[B, 1, L, kv_lora_rank / 64]` | fp16 |
| `val_scales` | affine 그룹 bias | `[B, 1, L, kv_lora_rank / 64]` | fp16 |

이는 V2-Lite에서 token당 layer당 672 바이트이며, fp16 latent는 1152입니다. `MlaLatentCache::update_and_fetch`는 `Dense { ckv, kpe }` 또는 `Quantized { ckv_q, scales, biases, kpe, bits, group_size }`인 `LatentWindow`를 반환하고, 리더는 윈도우에서 코덱 파라미터를 가져옵니다. 단일 쿼리 step은 패킹된 행에서 두 contraction을 모두 실행합니다:

```text
scores   = scale * quantized_matmul(q_absorbed, ckv_q, transpose = true) + scale * q_pe @ kpe^T
o_latent = quantized_matmul(softmax(scores), ckv_q, transpose = false)
```

이는 f32로 계산되며 `absorbed_composed`로 기록됩니다. Metal에서 최대 2048개 키 윈도우에 대한 마스크 없는 단일 쿼리 step은 대신 fused 커널의 두 번째 변형에서 실행됩니다(#3156, `mla::decode::fused_absorbed_decode_quantized`, `absorbed_fused`로 기록). 이는 latent 읽기만 다른 같은 커널 본체입니다. 패킹된 코드를 바이트로 읽고 각 그룹의 scale과 bias를 score와 value 합에서 분리해 내므로 윈도우는 dequantize되지 않습니다. `MLXCEL_MLA_FUSED_DECODE=0`은 fp16 커널과 함께 이를 끕니다. 한도는 fp16 커널의 8192(`FUSED_DECODE_QUANTIZED_MAX_KEYS`)보다 낮은데, 더 긴 윈도우에서는 composed 양자화 경로가 더 빠르기 때문입니다. M3 Ultra에서 int8 decode는 512 토큰 뒤에서 커널이 composed 경로보다 5.9% 빠르고, 2048 근처에서는 비슷하며, 3840 뒤에서는 4.6% 느리고, composed int8 경로 및 fp16 latent 어느 쪽과 비교해도 trace에서 확실한 위치의 불일치가 없습니다([mla-fused-quantized-decode-m3ultra-2026-11-19](benchmark_results/mla-fused-quantized-decode-m3ultra-2026-11-19.md)). 4-bit 윈도우, 64가 아닌 group size, 64에서 1024 사이의 2의 거듭제곱이 아닌 rank, 마스크된 step, 그 밖의 모든 백엔드는 composed 경로를 유지합니다. dense fused 커널과 split-KV는 fp16 latent를 읽으므로 양자화 윈도우에서는 시도하지 않습니다. 다중 토큰 step과 cold prefill은 새 chunk를 양자화하여 저장한 뒤, step마다 라이브 윈도우를 한 번 dequantize하고 fp16 코드를 변경 없이 실행합니다. `quantize_weights`, `quantized_matmul`, `dequantize`만 사용하므로 이 경로는 양자화 가중치 경로가 실행되는 모든 백엔드에서 실행됩니다. 64의 배수가 아닌 `kv_lora_rank`는 양자화 latent를 거절하고 압축 해제 경로를 유지합니다. 품질과 속도: [mla-quantized-latent-m3ultra-2026-11-19](benchmark_results/mla-quantized-latent-m3ultra-2026-11-19.md). 4-bit latent는 같은 gate를 통과하지 못해 제공하지 않으며, WHT 회전된 latent에 대한 Turbo-4 코덱도 마찬가지였습니다([mla-turbo-latent-m3ultra-2026-11-19](benchmark_results/mla-turbo-latent-m3ultra-2026-11-19.md), #3157).

메시지와 함께 거절되어 압축 해제 경로로 폴백하는 경우:

- 모든 Turbo KV cache 모드(`fp16+turbo4`, `turbo4`, `fp16+turbo3`, `turbo4-delegated`). 이들의 token별 quantization은 head별 K/V 행에 맞춰 보정된 것이며, 이를 읽는 모든 query head에 의해 복원 오차가 증폭되는 512 폭 latent에는 맞지 않습니다.
- Paged backing. pool은 양쪽에 하나의 head 차원을 사용하는 `[num_blocks, page_size, Hkv, head_dim]`을 할당하는데, 비대칭 `(512, 64)` 분할은 이를 채울 수 없습니다.

거절은 캐시별로 결정되고 그 답은 캐시의 수명 동안 고정되므로, 첫 step에서 거절하는 실행은 모든 step에서 거절하며 캐시가 두 레이아웃을 섞는 일은 없습니다.

## 다중 토큰 스텝

흡수는 단일 토큰 디코드에만 국한되지 않습니다. 헤드별로 `r = kv_lora_rank`, `d = qk_nope_head_dim + v_head_dim`, `L`개의 쿼리 및 이번 스텝 업데이트 후의 `T`개의 캐시된 latent 위치에 대해, 흡수 경로의 비용은 `L*r*d + 2*L*T*r`이고 구체화(materializing) 비용은 `T*r*d + L*T*d`입니다. `L < r*d / (r*d/T + 2*r - d)`인 동안 흡수가 우세합니다. `mlxcel_core::mla::use_absorbed_mla`는 호출마다 이 한계를 한 번 평가하며 모든 MLA 패밀리는 쿼리 개수 대신 이 결과에 따라 분기합니다.

단일 쿼리는 항상 흡수됩니다. `T`가 커질수록 이 한계는 `r*d / (2*r - d)`(DeepSeek-V3의 경우 170 쿼리, GLM-4.7-Flash의 경우 398)에 수렴하므로, 긴 캐시 뒤의 speculative verify 블록이나 chunked-prefill 연속은 흡수로 실행됩니다. 콜드 캐시(`T == L`)에서는 배포된 모든 구성에 대해 한계가 실제 `L` 미만으로 떨어지므로, 새로운 prefill은 여전히 구체화 경로를 거치며 기준선과 수치적으로 동일하게 유지됩니다.

두 경로 모두 동일한 latent 캐시를 기록하므로, 아무것도 다시 패킹하지 않고 스텝 간에 두 경로를 전환할 수 있습니다. 다중 토큰 흡수 스텝에는 구체화 경로가 `causal_attention`에서 얻는 causal mask가 필요합니다. `deepseek_v3`과 `deepseek_v32`는 흡수 또는 구체화에 관계없이 모든 다중 토큰 스텝을 `mla::rope_folded_attention`을 통해 실행하며, 이는 rope 절반을 SDPA 헤드 차원에 이어 붙이고 causal 모드 또는 호출자의 마스크를 적용합니다(#3071). 공유 `absorbed_attention`도 다중 토큰 스텝에 대해 동일한 folded 호출을 사용하며, `deepseek_v2`의 `forward_absorbed`는 호출자가 마스크를 전달하지 않은 경우 causal mask를 구성하고 호출자가 제공한 패딩 마스크가 우선합니다. 구체화 측은 여전히 원래의 `kv_b_proj`를 로드된 상태로 유지하며, 캐시가 더 이상 압축 해제된 형태로 보관하지 않으므로 이전 청크가 이미 처리한 행을 다시 up-projection합니다.

## 2단계: split-KV

흡수 decode는 head마다 query 행 하나가 캐시된 전체 윈도우에 대해 수행되므로 병렬성이 `batch * num_heads`로 제한되고 컨텍스트가 늘어도 늘지 않습니다. Stage 2는 latent 범위를 청크로 나누고 그 부분 softmax 상태를 나중에 결합하며, 이는 이슈 #898이 paged decode에 대해 한 관찰과 동일합니다.

병합은 이슈 #898의 `paged_attention_merge_states`이며, 커널, FFI 시그니처, C++ launcher를 변경하지 않고 재사용합니다. 그 계약은 의도적으로 paging과 무관합니다. `v_in [N, H, D]`는 자체 분모로 이미 나눈 부분 결과, `lse_in [N, H]`는 **log2** 단위, `o_indptr [M + 1]`은 그룹화입니다. MLA는 `H = num_heads`, `D = kv_lora_rank`, `M = batch`, `N = batch * chunks`로 여기에 맞습니다.

log2 요구 사항은 조용히 실패하는 유일한 조항입니다. 자연로그 LSE도 병합은 되며 그럴듯하지만 잘못된 가중 평균을 반환하므로, 변환은 이름 있는 상수(`mla::split_kv::LOG2_E`)로 두었고 `merge_rejects_natural_log_lse_units`는 자연로그 변형이 레퍼런스와 일치하지 *않음*을 단언하는 음성 대조군입니다.

부분 결과 생산자는 현재 MLX 연산으로 구성됩니다. 올바르며 fused 부분 커널을 검증할 때의 레퍼런스이지만, Stage 1이 하나의 큰 matmul을 실행하는 곳에서 `C`개의 작은 matmul을 실행하므로 Stage 1보다 느릴 것으로 예상됩니다. fused 부분 커널이 존재하기 전에는 Stage 2 처리량 수치를 인용하지 마십시오.

## 벤치마크

```bash
export DEVELOPER_DIR=/Applications/Xcode-26.6.0.app/Contents/Developer
cargo run --release --features metal,accelerate --example mla_absorbed_decode_bench --     --contexts 4096,16384,32768 --batches 1,4 --steps 64 --warmup 16
```

세 가지 방식에 걸쳐 decode step당 MLA attention 블록 하나를 측정하고 KV 메모리 표를 출력합니다. 실제 체크포인트가 아닌 합성 텐서이므로, 수치는 종단 간 모델 처리량이 아니라 변경된 레이어의 처리량입니다.

모든 행은 `mlxcel_core::mla::stats`의 `paths=` 필드로 끝나며, 이는 측정 구간 앞뒤로 취하고 리셋한 값입니다. 하니스는 카운터가 해당 방식의 레이블과 일치하지 않는 행에 `WARNING`을 출력합니다. **`paths=` 필드가 자신의 방식을 가리키지 않는 행은 보고하지 마십시오.** 이슈 #899는 한 번도 활성화되지 않은 fused decode 경로를 배포했고 그 전/후 벤치마크는 폴백을 자기 자신과 비교했습니다. 그 null 결과는 깨끗해 보였고 거의 받아들여질 뻔했습니다.

어떤 경로로 forward가 실행되었는지 단언하는 테스트는 전후의 `snapshot()`이 아니라 `mlxcel_core::mla::stats::scoped(|| ...)`로 카운터를 읽으며, 이는 호출 스레드에서 이루어진 호출만 반환합니다. 전역 카운터는 하니스가 병렬로 실행하는 모든 MLA 테스트도 세기 때문입니다(#3298). 경로 선택은 그래프를 만드는 동안 `forward`를 호출하는 스레드에서 일어나므로, 테스트 자신의 forward는 항상 그 scope에 들어갑니다.

실제 체크포인트의 경우, `MLXCEL_MLA_ABSORBED=1 mlxcel generate -m models/<deepseek> ...`(명시적 활성화 표기; 기본값은 tracing을 통해 info 수준, `RUST_LOG=info`로 동일한 줄을 보고함)는 로드 시 몇 개 레이어가 fold되었는지와 전/후 바이트/token을 알리는 stderr 한 줄을 출력합니다. 해당 줄이 `0/27 layers`라고 읽히는 실행은 폴백을 실행하고 있는 것이며, 기본값 하에서도 거절(decline)은 stderr에 출력됩니다. 이 줄은 stdout이 아닌 stderr로 가므로 생성된 텍스트와 섞이지 않으며 `RUST_LOG`에 의존하지 않습니다.

## 관련 항목

- 구현은 `src/lib/mlxcel-core/src/mla/`.
- 병합 커널과 그 계약은 `src/lib/mlxcel-core/src/paged_v2/`.
- 이 경로가 거절하는 KV cache 모드는 [`docs/turbo-kv-cache.md`](turbo-kv-cache.md).
