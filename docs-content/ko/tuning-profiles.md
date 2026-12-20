# 튜닝 프로파일

mlxcel에는 두 종류의 노브를 위한 두 종류의 튜닝이 있습니다.

| | 커널 tactic (이슈 #906) | 튜닝 프로파일 |
|---|---|---|
| 결정 대상 | shape 버킷별 한 번의 런치 구성 (타일, split 수) | 시작 시 한 번 읽는 프로세스 전역 노브 (스케줄러 창, 커널 임계값, 어텐션 버킷) |
| 측정 방법 | 커널 단독 마이크로벤치마크, `mlxcel tune --op ...` | 모델 서빙, `mlxcel tune --serving` |
| 저장 위치 | `${MLXCEL_CACHE_DIR:-~/.cache/mlxcel}/autotune/` | `${MLXCEL_CACHE_DIR:-~/.cache/mlxcel}/tuning/`, 모델 디렉터리, 공유 카탈로그, 바이너리 |
| 적용 시점 | `MLXCEL_AUTOTUNE=cache` 또는 `1`일 때 | 디바이스와 체크포인트가 프로파일과 일치하는 매 시작 시 |

W4A4 NVFP4 GEMM도 가중치 shape을 처음 볼 때 자체 tactic을 튜닝합니다
(`MLXCEL_W4A4_AUTOTUNE`, 기본 켜짐). 그 캐시는 tactic 캐시 옆에 있습니다.

이 페이지는 튜닝 프로파일을 다룹니다. 튜닝 프로파일은 프로세스 전역 노브와
mlxcel 자체 CUDA 커널의 행 버킷별 런치 매개변수 표를 담습니다
([프로파일의 커널 tactic](#프로파일의-커널-tactic) 참조).

## 프로파일이란

디바이스, 체크포인트, 노브 값 집합을 이름 붙인 JSON 파일입니다.

```json
{
  "schema": 1,
  "name": "NVIDIA B200 gemma4 (nvfp4)",
  "device": {"name": "NVIDIA B200", "arch": "sm_100"},
  "model": {"model_type": "gemma4", "quantization": "nvfp4", "hidden_size": 5376, "num_hidden_layers": 60},
  "workload": {"parallel": 64, "concurrency": 64, "input_len": 512, "output_len": 128},
  "env": {"MLXCEL_ADMISSION_COALESCE_US": "2000"},
  "measured": {"mlxcel_version": "0.10.0", "date": "2026-12-12", "output_tok_s": 3000.0, "baseline_tok_s": 2950.0}
}
```

모델은 경로 나 리포지토리 이름이 아니라 어떤 커널이 실행될지를 결정하는
것(`model_type`, 양자화 레이블, 레이어 shape)으로 매칭하므로, 체크포인트의
모든 사본과 같은 아키텍처 및 형식의 모든 파인튜닝이 일치합니다. 없는
필드는 무엇과도 일치합니다. 양자화 레이블은 `quantization_config`가 있는
체크포인트는 `nvfp4`, `mxfp4`, `fp8` 등, MLX affine 체크포인트는
`affine4` / `affine8`, 양자화되지 않은 것은 `none`입니다.
`mlxcel tune --show-profile -m <model>`은 체크포인트와 디바이스의 서명을
출력합니다.

파일은 프로파일 하나 또는 목록(예: 디바이스당 하나)을 담을 수 있습니다.

## 프로파일을 찾는 위치

모든 `mlxcel`과 `mlxcel-server` 시작은 다음 순서로 찾고, 일치하는 항목을
담은 첫 소스를 택합니다. 소스 안에서는 가장 구체적인 일치(일치하는 필드가
가장 많은 것)가 이깁니다.

1. `MLXCEL_TUNING_PROFILE=<file>`: 그 파일만. `MLXCEL_TUNING_PROFILE=off`는
   프로파일을 완전히 끕니다.
2. 자신의 측정값: `${MLXCEL_CACHE_DIR:-~/.cache/mlxcel}/tuning/*.json`.
   `mlxcel tune --serving`이 쓰는 곳입니다.
3. 공유 카탈로그: `MLXCEL_TUNING_CATALOG` 디렉터리(`:`로 구분)의 모든
   `*.json`. 팀 NFS 디렉터리나 체크아웃한 카탈로그 리포지토리용입니다.
4. 체크포인트 자체의 `mlxcel-tuning.json`. 모델 리포지토리에 게시됩니다.
   `mlxcel download`는 다른 파일처럼 이를 가져오므로 게시자가 시험한
   디바이스의 측정 설정을 함께 배포할 수 있습니다.
5. 바이너리에 내장된 카탈로그 (`src/lib/mlxcel-core/tuning-catalog/`).

시작 로그는 프로파일, 그 소스, 설정한 모든 값을 알려줍니다.

## 프로파일이 설정할 수 있는 것

등록된 노브(`src/lib/mlxcel-core/src/autotune/catalog.rs`의 `KNOBS`)만,
각각 허용된 값으로만, 적용되는 곳에서만 설정할 수 있습니다(CUDA에서는
CUDA 노브, NVFP4 체크포인트에서는 NVFP4 노브). 프로파일은 직접 작성하지
않은 파일에서 올 수 있으므로 그 밖의 것은 로그에 남기고 건너뜁니다.
`LD_PRELOAD`, 캐시 경로, 범위를 벗어난 값을 설정할 수 없습니다. 직접
설정한 변수는 항상 프로파일보다 우선합니다.

| 노브 | 값 | 범위 |
|---|---|---|
| `MLXCEL_PREFILL_CHUNK` | 1024, 2048, 4096 | 전체 |
| `MLXCEL_PREFILL_GRANT_INTERVAL` | 8, 16, 32 | 전체 |
| `MLXCEL_ADMISSION_COALESCE_US` | 0, 2000, 5000, 10000 | 전체 |
| `MLXCEL_SDPA_PREFILL_BUCKET` | 0, 64, 128, 256 | CUDA |
| `MLXCEL_SDPA_FOLD_POW2` | 0, 1 | CUDA |
| `MLXCEL_HEAD_NORM_ROPE_HPB` | 1, 2, 4, 8 | CUDA |
| `MLXCEL_GEMMA_NORM_LANE_ROWS` | 64, 128, 256 | CUDA |
| `MLXCEL_QUANT_ROWS_MIN` | 0, 64, 128, 256 | CUDA sm_100, NVFP4 |
| `MLXCEL_PAGED_SPLIT_LPT` | 8, 16, 32 | CUDA, 연산 변경 |
| `MLXCEL_PAGED_RING_NARROW` | 0, 1 | CUDA, 연산 변경 |

각 노브는 [`environment-variables.md`](environment-variables.md)에 문서화되어
있습니다. 노브를 추가하려면 레지스트리 항목을 추가해야 합니다
(`every_knob_is_documented` 테스트가 그 문서에 행을 요구합니다).

## 프로파일 측정

```bash
mlxcel tune --serving -m models/<model> --parallel 64 --ctx-size 131072
```

각 후보는 새 `mlxcel serve` 자식 프로세스입니다(노브는 프로세스당 한 번
읽습니다). 내장 스트리밍 부하로 구동합니다. `--clients` 동시 클라이언트
(기본값 `--parallel`), `--prompts` 요청(기본값 클라이언트의 두 배),
공유 접두사가 없는 무작위 단어로 만든 약 `--input-len` 토큰 프롬프트,
`ignore_eos`를 쓰는 `--output-len` 탐욕 토큰입니다. 측정 전에 각 자식을
요청 한 라운드로 웜업합니다. 탐색은 기본값에서 시작하는 좌표 하강입니다.
각 노브는 지금까지의 최선 집합 위에 자신의 값들을 시도하고, 출력 초당
토큰이 `--min-gain`(1.5%)보다 개선될 때만 값을 유지합니다. 그다음 승자와
기본값을 다시 측정하고, 두 실행 평균이 여전히 그 개선만큼 다를 때만
승자를 씁니다. 그렇지 않으면 프로파일은 기본값을 기록합니다. 연산을 바꾸는
노브는 `--include-numeric`을 주지 않으면 제외되고, `--knob NAME`은 탐색을
제한하며, `--serve-arg`는 모든 자식에 추가 인자를 넘기고, `--dry-run`은
계획을 출력합니다.

프로파일은 사용자 튜닝 디렉터리(또는 `--output`)로 가므로 이 머신의 다음
시작이 이를 사용합니다. 공유하려면 모델 리포지토리에
`mlxcel-tuning.json`으로 복사하거나 `MLXCEL_TUNING_CATALOG` 디렉터리에
넣거나 기록된 측정과 함께 내장 카탈로그에 제안하십시오.

Gemma 4 31B NVFP4에서 64클라이언트로 정확 노브 8개를 전체 탐색하면 약
30번의 서버 시작이 걸립니다. 출력 프로파일에 이미 커널 tactic이 있으면
(아래 참조) 모든 서빙 자식이 이를 적용하므로 튜닝된 커널 위에서 노브를
탐색하고, 쓰인 프로파일은 이를 유지합니다.

## 프로파일의 커널 tactic

wave32 ROCm에서는 실험적 헤드 정규화와 RoPE 포트가 같은
`head_norm_rope_hpb` 프로파일 항목을 사용합니다. 헤드 폭 128, 256, 512에
대해 `MLXCEL_HEAD_NORM_ROPE=1 mlxcel tune --kernels --quick -m models/<model> --parallel 4`를
실행하십시오. `MLXCEL_HEAD_NORM_ROPE_HPB`는 설정하지 마십시오. 사용
가능한 HIP Gemma norm 포트가 있으면 `MLXCEL_GEMMA_FUSED_NORMS=1`을 켜고
`MLXCEL_GEMMA_NORM_LANE_ROWS`를 해제해 레이아웃 탐색을 포함하십시오.
튜너는 eager 런치를 측정하고 후보 출력이 정확한지 확인합니다. 포트를
사용하려면 서빙할 때도 `MLXCEL_HEAD_NORM_ROPE=1`을 설정하십시오. 헤드당
wave 1개와 2개를 비교하려면 튜닝과 서빙 동안
`MLXCEL_ROCM_HEAD_NORM_ROPE_WAVES`를 일관되게 설정하고 두 프로파일을
별도 출력 파일에 보관하십시오. 옵트인을 해제하면 별도 연산으로
돌아갑니다.

mlxcel CUDA 커널의 일부 런치 매개변수는 런치의 행 수(디코드 스텝의 배치,
프리필 청크의 토큰)와 디바이스(SM 수, 공유 메모리, 클럭)에 따라 달라지므로
하나의 프로세스 전역 값이 모든 곳에서 옳을 수 없습니다. 각 런처는 내장
규칙으로 폴백하기 전에 (op, geometry, 행 버킷)을 키로 하는 표를 읽습니다
(`src/lib/mlxcelverse/kernels/kernel_tactics.h`). 행은 다음 2의 거듭제곱으로
올림되므로 64행 항목은 33~64를 처리합니다. 항목이 없는 버킷은 규칙을
유지하고, 같은 노브에 명시적으로 설정한 환경 변수는 여전히 우선합니다.

| Op | Geometry | 값 | 대체 대상 |
|---|---|---|---|
| `head_norm_rope_hpb` | 헤드 수, 헤드 차원 | 1, 2, 4, 8 | 블록당 헤드 4개 (`MLXCEL_HEAD_NORM_ROPE_HPB`) |
| `paged_ring_group` | GQA 그룹, 헤드 차원 | 그룹의 약수 중 8 이하 | 그런 약수 중 가장 큰 값 |
| `paged_ring_splits` | GQA 그룹, 헤드 차원 | 1~256 | CTA 한 wave |
| `paged_ring_narrow` | GQA 그룹, 헤드 차원 | 0, 1 | 한 wave를 넘는 좁은 링 (`MLXCEL_PAGED_RING_NARROW`) |
| `paged_ring_w3` | GQA 그룹, 헤드 차원 256 | 0, 1 | Step 96의 전체 wave 규칙 (`MLXCEL_PAGED_RING_W3`) |
| `gemma_norm_lane` | 은닉 폭 | 0, 1 | 128행에서의 레인 레이아웃 (`MLXCEL_GEMMA_NORM_LANE_ROWS`) |
| `affine_qmv_layout` | 가중치 shape, `(N / 16) << 10 \| (K / 128)` | 21, 22, 41, 42, 81, 82, 83, 84, 161, 162, 321 (10 x warp + 로드 스텝) | 16행 512블록에서 8 warp, 아니면 16 (`MLXCEL_AFFINE_QMV_TC_CONFIG`) |

`paged_ring_*` op는 FP8 paged decode 텐서 코어 링
(`paged_decode_split.cpp`)입니다. 프로파일은 항목을
`"kernel_tactics": [{"op": "paged_ring_narrow", "geometry": 131328, "rows": 1, "value": 1}, ...]`로
나열합니다(geometry는 `heads_or_group << 16 | head_dim`).
`affine_qmv_layout`은 affine 4비트 텐서 코어 행렬-벡터 커널(CUDA
오버레이의 `qmm/qmv.cu`에 있는 `affine_qmv_tc`)의 블록 레이아웃입니다.
항목은 `rows` 1을 사용하고 런처는 1~64의 모든 행 수에서 그 항목을 읽으므로
shape은 레이아웃 하나를 유지하고 행의 결과는 배치와 독립적입니다. 항목은
노브처럼 검증되고(알려진 op, 허용된 값, 2의 거듭제곱 버킷) 측정된 디바이스
아키텍처를 이름 붙인 프로파일에서만 적용됩니다.

```bash
mlxcel tune --kernels -m models/<model> --parallel 64
```

는 한 체크포인트 shape에 대한 표를 측정하며 `config.json`만 읽습니다.
쿼리 및 KV 헤드 수에서 헤드 norm, 각 어텐션 레이어 유형에서 paged ring
(Gemma 4의 슬라이딩과 글로벌 레이어는 두 가지), 은닉 폭에서 Gemma norm,
affine 4비트 체크포인트에서는 각 조밀 프로젝션 shape(q, k/v, o, gate/up,
down, 어휘)에서 affine 텐서 코어 커널을 측정합니다. 디코드 버킷은 1에서
`--parallel` 행까지, 프리필 버킷은 512와 2048토큰이며, 각 디코드 행에 보이는
토큰은 `--context`입니다(기본값 `--input-len` + `--output-len` / 2). 표에는
컨텍스트 축이 없으므로 paged ring 후보는 그 컨텍스트와 긴 컨텍스트(8배,
4096~32768토큰)에서 규칙과 비트 단위로 동일해야 하고, 튜닝된 컨텍스트에서만
time이 측정됩니다(긴 것과 합산하면 긴 컨텍스트가 지배해 1% 느린 split 수를
선택했습니다). Gemma 4 31B에서 한 행의 좁은 링은 576토큰에서는 규칙과 비트
단위로 동일하지만 4096에서는 아닙니다. 모든 후보의 런치는 하나의 CUDA
그래프로 캡처되어 재생되므로 샘플은 MLX의 런치당 호스트 작업이 아니라
커널을 측정합니다(런치당 약 30us 대 4~20us 커널). 런치는 MLX 자체 CUDA
그래프를 끈 상태(`MLX_USE_CUDA_GRAPHS=0`, 명령이 설정)에서 캡처되어 디코드
스텝처럼 런치 순서로 연결되고 각 어텐션 런치는 이전 레이어를 기다립니다.
독립적인 런치가 겹치면 샘플은 대신 처리량을 측정해 split이 적은 쪽을
선호했고, Gemma 4 31B에서는 14~36% 빠르게 측정됐지만 서빙은 0.5~1.6%
느렸습니다. 규칙은 두 번 캡처하고 후보는 두 캡처를 모두 측정된 분산보다
크게 이길 때만 유지합니다(같은 런치의 두 캡처가 최대 9% 차이). 런처가
보고하는 규칙 자체 런치와 같은 후보는 측정하지 않습니다. 출력이 규칙과
비트 단위로 동일하지 않은 후보(split 수나 헤드 그룹이 다르면 대부분 축소
순서가 바뀜)는 `--include-numeric`을 주지 않으면 제외되므로 기본적으로
튜닝된 표는 속도만 바꿉니다. affine 레이아웃은 예외입니다. 모든
레이아웃이 같은 곱을 fp32에서 다른 순서로 합산하므로 어느 것도 다른 것과
비트 단위로 동일하지 않고, 각 출력이 규칙의 한 bf16 반올림 스텝(상대
2^-7 + 최대 출력의 1e-4) 안이면 레이아웃이 허용됩니다. 레이아웃 하나가
모든 행 수를 처리하므로 후보는 전체 디코드 버킷 집합에 대해 한 번에
측정됩니다. 샘플당 행 수별 런치 하나입니다. 항목은 `--serving`이 쓰는 같은
프로파일에 기록되고 그 노브를 유지합니다. `--quick`은 약 4분의 1 시간만
샘플링합니다.

## ROCm 양자화 행렬곱 프로파일

오프라인 HIP 탐색을 사용해 로컬 체크포인트의 정확한 BF16 프로젝션 shape을
찾으십시오. 빠른 패스는 정확히 `--parallel` 행에서 지원되는 가장 작은
프로젝션을 선택합니다. Qwen3-8B에서는 1024 x 4096 KV 프로젝션을 선택합니다.
전체 패스는 그 한도까지의 디코드 행과 128 및 512행 프리필을 포함합니다.
모델 설정을 읽고 시드가 있는 합성 피연산자를 만듭니다. 출력 파일의 기존
서빙 노브와 정규화 tactic은 그대로 둡니다. 각 실행은 `rocm_qmm` 섹션을
교체하므로 탐색적 빠른 실행에는 별도 출력 파일을 지정하십시오.

```bash
model=models/qwen3-8b-4bit
profile="$PWD/qwen-kv.json"
mlxcel tune --kernels --rocm-qmm --quick --parallel 9 -m "$model" \
  --output "$profile"
jq '.rocm_qmm' "$profile"
MLXCEL_TUNING_PROFILE="$profile" MLXCEL_AUTOTUNE=cache \
  MLXCEL_ROCM_QMM_TRACE=1 mlxcel generate -m "$model" \
  --no-chat-template -p 'A B C D E F G H I' --temp 0 -n 8
```

모든 경로는 곱을 BF16으로 반올림하므로 다른 순서로 합산하는 경로는 비트
단위로 동일하지 않습니다. 내장 규칙은 이미 그런 경계를 넘습니다. 8행과
9행 사이에서 QMV에서 WMMA로 이동합니다. 따라서 튜너는 각 후보를 같은
활성화와 역양자화된 가중치의 정확한 float32 곱과 비교하고, 상대 RMS 오차가
규칙의 최대 1.5배이고 최대 원소 오차가 규칙의 최대 2배일 때만 규칙과 다른
후보를 허용합니다. 비트 단위로 동일한 후보는 항상 허용되고 비유한 결과는
절대 허용되지 않습니다. 비트 단위로 동일한 경로만 허용하려면
`--rocm-qmm-exact`를 넘기십시오.

gfx1151에서 실제 Qwen3-8B 가중치(레이어 0, 17, 35, 7개 프로젝션 전체,
이상치 채널이 있는 시드 활성화, 행 2~32, `examples/qmm_route_error.rs`
참조)로 정확한 곱에 대한 상대 RMS 오차는 모든 행 수에서 QMV가 2.2e-3,
WMMA와 역양자화 + GEMM이 1.7e-3였습니다. 역양자화 + GEMM은 WMMA와 1.1e-4
달랐습니다. QMV와 WMMA는 2.3e-3 달랐고, 이는 규칙이 8~9행 경계에서
만드는 차이와 같습니다. 9행 전체 프로파일(gate와 up은 QMV, 4096 폭
프로젝션은 역양자화 + GEMM)은 WikiText-2 1,800토큰을 9토큰 청크로
스코어링해 모든 forward가 9행에서 실행되게 했습니다. 미튜닝 실행 대비 평균
다음 토큰 KL 발산은 1.1e-3(99백분위 5.7e-3), top-1 일치 98.7%,
퍼플렉서티는 273.43 대비 273.77이었습니다. 미튜닝 실행 두 번은 비트
단위로 동일했습니다. 9행에서 경로를 바꾸면 같은 크기의 변화가
따라옵니다. 역양자화 + GEMM 셀만 강제하면(곱당 규칙과 1.1e-4) KL 1.06e-3,
퍼플렉서티 273.44였고, 모든 9행 셀에 QMV를 강제하면(8행 배치가 이미
규칙에서 받는 연산) KL 1.07e-3, 퍼플렉서티 273.61이었습니다. 따라서 튜닝된
프로파일은 기본 규칙에서 배치를 8행에서 9행으로 옮기는 것보다 출력을 더
바꾸지 않습니다.

커널 튜너는 QMV, 적격 디바이스의 affine 그룹 64용 네이티브 wave32 WMMA,
rocBLAS가 있을 때 BF16 역양자화 + GEMM을 비교합니다. 낮은 CU의 WMMA,
비전치 또는 배치 가중치, 지원되지 않는 아키텍처와 레이아웃, 조밀 BF16
스크래치 256MiB 초과 가중치는 제외합니다. 후보가 측정한 추가 MLX 할당은
디바이스 메모리의 16분의 1과 1GiB 안에 맞아야 합니다. 이 런치별 확인은
여러 진행 중 프로젝션의 피크 메모리를 예측할 수 없습니다. MXFP4는 여기
지원 경로가 하나뿐이라 튜너가 프로파일을 쓰지 않고 건너뜁니다. NVFP4는
바이어스 없는 그룹 16을 사용하고 조밀 MLP shape을 탐색합니다. 바이어스가
있는 affine4는 그룹 32, 64, 128을 받습니다.

허용된 모든 후보는 웜업과 인터리브 샘플링을 거칩니다. 선택은 내장 규칙의
두 측정을 분산 조정 임계값으로 이기고 두 번째 스윕에서도 이겨야 합니다.
빈 셀 목록은 기본값을 유지합니다. 후보 사이에 환경 변수를 바꾸지 않습니다.
프로세스 전역 재정의는 각각 새 프로세스에서 실행하십시오. 명시적 ROCm
QMM, QMV, WMMA, NVFP4, 하드웨어 재정의 또는 BLAS 설정은 프로파일
디스패치를 억제합니다.

프로파일은 아키텍처, 런타임 버전, BLAS와 WMMA 능력, mlxcel-core 버전,
커널 ABI, dtype, 레이아웃, 양자화를 저장합니다. 각 셀은 정확한 M, N, K,
그룹, 경로를 저장합니다. 유효 stride 클래스는 백엔드 정규화 후 행
연속입니다. 지원되지 않는 셀이나 오래된 서명은 섹션을 무효화합니다.
업그레이드 후 다시 튜닝하십시오. 명시적 `MLXCEL_AUTOTUNE=off`는 이 섹션을
건너뜁니다. 모든 프로파일을 무시하려면 `MLXCEL_TUNING_PROFILE=off`를
사용하십시오. 둘 다 없으면 일치하는 튜닝 프로파일이 정상 시작 선택을
따릅니다.

격리된 디스패치 확인에는 새 프로세스에서 예제를 사용하십시오. 9행 KV
tactic만 있는 프로파일에서는 M=9만 `QMM tactic=` 줄을 출력해야 합니다.
경로 1, 2, 3은 각각 QMV, WMMA, 역양자화 + GEMM을 뜻합니다. 타이밍을 재기
전에 트레이싱을 끄십시오.

```bash
QMM_PROFILE_MODEL="$model" MLXCEL_TUNING_PROFILE="$profile" \
  MLXCEL_ROCM_QMM_TRACE=1 SHAPE=1024,4096 CHECK=1 QMM_REPORT=1 \
  target/release/examples/qmm_rows_sweep 8,9,10 2 1
```

전체 탐색과 새 프로세스 확인은
[gfx1151 프로파일 스모크](../benchmarks/rocm_3996_gfx1151/README.md)를
참조하십시오. 빠른 KV shape은 시험한 Qwen 생성에 나타나지 않았습니다.
전체 탐색은 실제로 적중이 있었던 추가 프로젝션을 다뤘습니다.

## ROCm 자동 서빙 슬롯

gfx1151에서 시험한 E2B와 Qwen3 워크로드에는 자동 병렬성을 4로 두십시오.
[슬롯 스윕](../benchmarks/rocm_4001_gfx1151/README.md)은 같은 요청을 6개
슬롯 수에서 비교합니다. 탐욕 출력이 바뀌면 총 처리량이 올라도 후보에서
탈락합니다.

서빙 튜닝은 고정 폭에서 노브를 측정합니다. ROCm에서는 각 후보 서버를
로드하기 전에 메모리를 확인하고 디바이스, 모델, 수치 범위를 벗어난 명시적
노브 요청을 거부합니다. 일반 프로파일은 폭을 넘는 증거가 없어 서버의 슬롯
수를 바꿀 수 없습니다. 서빙 재튜닝은 오래된 슬롯 증거를 지웁니다.
런치 설정, 모델 가중치, 프롬프트 믹스, 런타임을 바꾼 후 다시 시험하십시오.

로컬 실험에서는 먼저 모든 arm에 같은 모델, 컨텍스트, 통합 KV 설정, 커널
프로파일, 플래그를 사용하십시오. 최소 5번의 짝지은 라운드로 스윕을
실행하십시오. 의도한 워크로드와 홀드아웃 믹스를 슬롯 4개와 비교하십시오.
피크 메모리, 오류, 꼬리 지연, 생성된 토큰 ID를 확인하십시오. 토큰이
바뀌거나 이득이 관측된 분산 안이거나 지연 예산을 놓치면 더 빠른 후보를
버리십시오. 워크로드마다 별도 파일을 사용하십시오.

그 확인 후에만 튜닝 출력에서 정확한 디바이스와 모델 필드를 전용
프로파일로 복사하십시오. 측정된 슬롯 수를 `workload.parallel`에, 패키지
버전을 `measured.mlxcel_version`에, 실제 후보와 4슬롯 속도를
`measured.output_tok_s`와 `measured.baseline_tok_s`에 넣으십시오. 다음
필드를 가진 최상위 `rocm_slots` 객체를 추가하십시오. 서버는 이 측정 선언을
신뢰합니다. 그것을 만든 트래픽을 검사할 수는 없습니다.

| 필드 | 적격 실행의 값 |
| --- | --- |
| `uma` | 공유 메모리 분류 불리언, gfx1151은 true |
| `ctx_size`, `kv_unified` | 컨텍스트 인자와 유효 통합 KV 설정 |
| `pairs`, `greedy_matches` | 짝지은 쌍 수와 모든 토큰이 일치했는지 여부 |
| `slab_plan`, `prefill_rows`, `kv_scatter` | 제한된 slab plan, 배치 프리필, 디코드 scatter에 대한 불리언 |

통합 KV로 16384토큰에서 측정한 프로파일은 새 서버를 시작하십시오.

```bash
MLXCEL_AUTOTUNE=cache MLXCEL_TUNING_PROFILE="$profile" \
  mlxcel-server -m "$model" --ctx-size 16384 --kv-unified
```

시작 알림에서 `ROCm tuning profile selected`를 찾으십시오. 6개 디바이스
및 모델 필드가 모두 있는 명시적 프로파일만 슬롯 1, 2, 4, 8, 16, 32를
선택할 수 있습니다. 이 확인은 5쌍 이상, 정확한 탐욕 일치, 측정된 이득,
일치하는 버전과 설정, 새 메모리 추정을 요구합니다. 알려진 APU에는 25%,
알려진 외장 GPU에는 10%를 워크스페이스와 할당자 캐시에 더해 예약합니다.
정보가 없거나 하드웨어가 알려지지 않았거나 명시적 slab 재정의가 있으면
이전 자동 선택을 유지합니다. 명시적 병렬 및 배치 한도가 우선합니다.

롤백하려면 `MLXCEL_TUNING_PROFILE=off`를 설정하고 재시작하십시오.
`--parallel 4 --kv-unified`를 사용하면 통합 KV를 유지하면서 슬롯 수를
고정할 수 있습니다.