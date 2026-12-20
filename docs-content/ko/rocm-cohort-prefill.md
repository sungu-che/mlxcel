# gfx1151에서 Gemma 4 코호트 프리필 (#3983)

현재 기본값을 유지하십시오. AMD Radeon 8060S에서 처리량과 지연 시간의
트레이드오프를 조사하려면 `MLXCEL_GEMMA4_COHORT_PREFILL=0`으로 별도 서버를
실행하십시오. 기본값으로 되돌리려면 설정을 해제하고 재시작하십시오.
배포를 검토하기 전에 탐욕 출력과 가장 느린 스트림을 확인하십시오. 이
실험은 튜닝 프로파일을 설치하지 않습니다.

## 재현

릴리스 서버는 `38937f1f4669eb826f6ed04eb4b4c38f50b98115`에서
빌드했습니다(SHA-256 `ed286bb9c2353dadd2797297e517d5dca85eb1d94d0423c28194635ac1febc02`).
이 체크아웃에서 `SERVER`를 해당 실행 파일로 가리켜 하니스를 실행하십시오.
GPU는 ROCm 10.1.0, HIP 7.16.26385의 gfx1151 wave32였습니다. `MODEL`은
로컬 `mlx-community/gemma-4-e2b-it-4bit` 스냅샷
`238767527555cb75a05732a84dff5d6ba0dd6809`(4비트 affine, BF16 설정,
FP16 KV)로 설정하십시오. 이 체크포인트는 512토큰 슬라이딩 윈도를
사용합니다.

```sh
d=$(mktemp -d)
export MLXCEL_CACHE_DIR="$d/cache-release"
scripts/rocm_gpu_guard.sh --idle-secs 4 --max-wait 3600 --max-attempts 1 -- \
  timeout 260 python3 scripts/bench_rocm_cohorts.py --server "$SERVER" \
  --model "$MODEL" --out "$d/release" --clients 8 --cases equal uneven \
  --rounds 5 --tokens 8 --arms default off 16384 legacy 2048 4096 8192
python3 scripts/bench_rocm_cohorts.py --report "$d/release/raw.jsonl"
```

가드는 깨끗한 모니터링 샘플 110개를 보고했습니다. 각 설정은 슬롯 8개짜리
새 서버에서 실행합니다. 입력 믹스마다 웜업 1회 후 측정 버스트 5회를
수행합니다. 모든 arm은 시드와 요청 인덱스로 동일하고 토크나이저로 검증된
프롬프트를 재생합니다. 도착 순서는 달라질 수 있습니다. 페어링된 실행은
설정별로 묶이므로 시간 드리프트가 가능합니다. 탐욕 스트림은 EOS를
무시하고 프롬프트 캐싱을 끄며, 8개 토큰 ID가 모두 길이 제한에서 끝나야
합니다. 서버는 처음에 빈 캐시로 `MLXCEL_TUNING_PROFILE=off`와
`MLXCEL_AUTOTUNE=cache`를 사용합니다. 기존 tactic을 시험하려면 채워진
캐시 사본을 `MLXCEL_CACHE_DIR`로 가리키거나 음성 대조군으로
`--autotune off`를 넘기십시오.

자동 상한은 64행과 패딩 토큰 16,384개입니다.
`MLXCEL_MAX_BATCH_PREFILL_TOKENS`를 설정하면 자동 행 증가가 억제되므로
숫자 arm도 `--max-batch-prefill 64`를 넘깁니다. 16384 arm은 명시적
재정의로 유효 기본값을 반복합니다. legacy arm은
`MLXCEL_PREFILL_COHORT_CAPS=0`을 설정해 4행과 그에서 파생된
4,096토큰 예산을 씁니다. off arm은 코호트 프리필을 끕니다. 측정된 모든
릴리스 arm은 paged row scatter를 끈 상태로 둡니다.

## 릴리스 결과

[원시 버스트](../benchmarks/rocm_3983_gfx1151.jsonl)에는 순서가 있는 출력
ID와 스케줄러의 배치 프리필 로그 항목이 행 수와 패딩 폭의 쌍으로 들어
있습니다. equal 프롬프트는 실제 토큰 합계 4,096개입니다. uneven 프롬프트는
512와 256을 번갈아 실제 토큰 3,072개입니다. 8 × 512 배치 하나나 4 × 512
배치 둘은 모두 패딩 토큰 4,096개를 처리합니다. 빈 트레이스는 로그에 남은
배치 스텝이 없다는 뜻입니다. 개별 forward는 그 카운터에 포함되지 않습니다.

출력 처리량에는 프리필과 최대 5ms 폴링 간격 하나가 포함됩니다. 표는
버스트 간 중앙값과 전체 처리량 범위를 보여줍니다. nearest-rank p95 TTFT는
8개 클라이언트 중 가장 느린 값입니다. Max TPOT는 가장 느린 스트림의 첫
토큰 이후 토큰당 평균 시간을 측정하므로 개별 디코드 스톨은 더 길 수
있습니다. 피크 메모리는 케이스 사이에도 서버가 유지하는 할당을 포함해
5ms 간격으로 표본화한 디바이스 전체 VRAM의 최고값입니다.

| c | 입력 | Arm | 버스트 | 출력 tok/s (범위) | p95 TTFT ms | 피크 GiB | Max TPOT ms | 기본값 대비 변경된 스트림 |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 8 | equal | default | 5 | 36.69 (36.30–36.87) | 1366.4 | 15.255 | 54.3 | 0/40 |
| 8 | uneven | default | 5 | 36.46 (36.16–36.67) | 1366.7 | 15.640 | 55.6 | 0/40 |
| 8 | equal | off | 5 | 68.23 (65.91–68.75) | 561.7 | 13.699 | 123.1 | 4/40 |
| 8 | uneven | off | 5 | 73.85 (72.97–75.12) | 480.9 | 13.685 | 114.5 | 7/40 |
| 8 | equal | 16384 | 5 | 36.99 (36.30–37.15) | 1355.3 | 15.694 | 53.7 | 2/40 |
| 8 | uneven | 16384 | 5 | 36.83 (36.62–36.99) | 1345.7 | 15.487 | 55.7 | 5/40 |
| 8 | equal | legacy | 5 | 37.12 (36.96–37.26) | 1344.9 | 12.755 | 148.2 | 3/40 |
| 8 | uneven | legacy | 5 | 42.95 (36.92–43.07) | 1101.1 | 12.886 | 152.1 | 3/40 |
| 8 | equal | 2048 | 5 | 37.17 (37.01–37.30) | 1347.3 | 12.761 | 147.7 | 4/40 |
| 8 | uneven | 2048 | 5 | 36.86 (36.79–37.06) | 1345.7 | 12.837 | 150.1 | 4/40 |
| 8 | equal | 4096 | 5 | 36.88 (36.59–37.00) | 1355.7 | 15.169 | 54.3 | 5/40 |
| 8 | uneven | 4096 | 5 | 36.83 (36.61–36.86) | 1348.3 | 15.839 | 56.1 | 5/40 |
| 8 | equal | 8192 | 5 | 37.19 (37.02–37.30) | 1345.3 | 15.251 | 53.4 | 3/40 |
| 8 | uneven | 8192 | 5 | 36.60 (36.41–36.75) | 1355.8 | 15.474 | 55.3 | 4/40 |

legacy arm은 uneven 버스트 5회 중 3회에서 짧은 프롬프트 4개를 모두 함께
묶어 4 × 256 다음 4 × 512로 토큰 3,072개를 디스패치했습니다. 나머지 두
버스트는 4 × 512를 두 번 디스패치했습니다. 이 admission 순서 효과가
legacy 중앙값이 명목상 비슷한 2,048토큰 상한보다 적은 작업을 포함하는
이유를 설명합니다.

두 입력 믹스에서 코호트를 끄면 탐욕 스트림 80개 중 11개가 바뀌었고 그중
5개는 첫 토큰에서 바뀌었습니다. 명시적 16,384토큰 대조군도 유효 상한과
8 × 512 디스패치가 같은데도 7개 스트림이 바뀌었고 4개는 첫 토큰에서
바뀌었습니다. 서버는 웜업을 포함해 완료된 모든 요청에서 캐시된 토큰이
0이라고 기록했습니다. 차이는 이후 디코드 전에 발생할 수 있습니다. 이
실험은 행 순서를 고정하거나 logit을 캡처하지 않으므로 차이를 예산 탓으로만
돌릴 수 없습니다.

off arm은 처리량과 TTFT를 개선하지만 가장 느린 스트림의 평균 토큰 간격을
두 배 이상 늘립니다. 버스트를 더 작은 배치로 나누면 표본화된 피크 VRAM은
줄지만 그 스트림도 느려집니다. 더 큰 토큰 예산은 이 워크로드의 전체
4,096토큰 디스패치를 바꿀 수 없습니다. 이 결과는 튜닝 프로파일에 다른
기본값을 등록할 근거가 되지 않습니다.

## 동시성과 긴 프롬프트 대조군

같은 릴리스 실행 파일, 모델, 캐시를 사용하십시오. 첫 번째 명령은 모든
동시성 수준에서 슬롯 16개를 유지합니다. 두 번째는 앞선 예산 스윕과 맞추기
위해 슬롯 8개를 사용합니다. 각 outlier 버스트에서 첫 512토큰 프롬프트를
4,096토큰 프롬프트로 바꿉니다. c=1에서는 equal과 uneven 케이스가 모두
512토큰 프롬프트를 재생합니다. 이는 반복 대조군 역할을 합니다. 추가
c=1/4/16 스윕은 GPU 시간을 제한하기 위해 출력 토큰 4개를 사용합니다.
출력 길이와 사용 가능한 슬롯이 처리량에 영향을 주므로 각 행 쌍 안에서
설정을 비교하십시오.

```sh
scripts/rocm_gpu_guard.sh --idle-secs 4 --max-wait 3600 --max-attempts 1 -- \
  timeout 260 python3 scripts/bench_rocm_cohorts.py --server "$SERVER" \
  --model "$MODEL" --out "$d/extended" --clients 1 4 16 \
  --cases equal uneven outlier --rounds 5 --tokens 4 --arms default off
scripts/rocm_gpu_guard.sh --idle-secs 4 --max-wait 3600 --max-attempts 1 -- \
  timeout 240 python3 scripts/bench_rocm_cohorts.py --server "$SERVER" \
  --model "$MODEL" --out "$d/outlier" --clients 8 \
  --cases outlier --rounds 5 --tokens 8 --arms default off
cat "$d/extended/raw.jsonl" "$d/outlier/raw.jsonl" > "$d/controls.jsonl"
python3 scripts/bench_rocm_cohorts.py --report "$d/controls.jsonl"
```

[원시 대조군](../benchmarks/rocm_3983_gfx1151_controls.jsonl)은 이 더 넓은
행렬에서 default와 off arm만 기록합니다.

| c | 입력 | Arm | 버스트 | 출력 tok/s (범위) | p95 TTFT ms | 피크 GiB | Max TPOT ms | 기본값 대비 변경된 스트림 |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | equal | default | 5 | 35.54 (35.18–35.68) | 71.5 | 11.164 | 13.1 | 0/5 |
| 4 | equal | default | 5 | 19.84 (19.75–20.17) | 686.8 | 14.411 | 39.2 | 0/20 |
| 16 | equal | default | 5 | 19.74 (19.69–19.89) | 2790.3 | 21.038 | 150.0 | 0/80 |
| 1 | uneven | default | 5 | 35.28 (33.38–37.10) | 73.8 | 11.548 | 13.0 | 0/5 |
| 4 | uneven | default | 5 | 19.69 (19.53–20.09) | 688.2 | 14.847 | 40.3 | 0/20 |
| 16 | uneven | default | 5 | 19.75 (19.69–19.78) | 2805.1 | 20.944 | 145.3 | 0/80 |
| 1 | outlier | default | 5 | 5.98 (5.91–6.19) | 620.1 | 12.796 | 15.3 | 0/5 |
| 4 | outlier | default | 5 | 1.74 (1.73–2.35) | 9076.3 | 17.259 | 43.2 | 0/20 |
| 16 | outlier | default | 5 | 17.28 (17.15–17.70) | 3656.5 | 19.239 | 911.8 | 0/80 |
| 1 | equal | off | 5 | 37.08 (35.61–37.39) | 68.9 | 10.996 | 12.1 | 0/5 |
| 4 | equal | off | 5 | 39.53 (39.38–40.96) | 283.1 | 13.531 | 109.6 | 2/20 |
| 16 | equal | off | 5 | 40.83 (40.63–41.25) | 1131.7 | 14.879 | 495.8 | 8/80 |
| 1 | uneven | off | 5 | 34.79 (33.35–35.50) | 76.2 | 11.404 | 12.4 | 0/5 |
| 4 | uneven | off | 5 | 44.11 (43.17–45.33) | 240.3 | 13.555 | 102.2 | 1/20 |
| 16 | uneven | off | 5 | 45.15 (44.84–45.53) | 952.0 | 14.383 | 447.5 | 7/80 |
| 1 | outlier | off | 5 | 6.05 (5.92–6.14) | 616.5 | 12.609 | 15.3 | 0/5 |
| 4 | outlier | off | 5 | 16.59 (16.42–16.88) | 919.3 | 13.603 | 97.2 | 2/20 |
| 16 | outlier | off | 5 | 29.88 (29.54–30.15) | 2091.4 | 15.488 | 479.5 | 5/80 |
| 8 | outlier | default | 5 | 29.93 (28.34–30.13) | 2043.5 | 14.411 | 198.7 | 0/40 |
| 8 | outlier | off | 5 | 41.72 (41.20–41.90) | 1436.5 | 13.017 | 115.1 | 4/40 |

c=4에서 긴 프롬프트 하나가 가장 큰 패딩 비용을 드러냈습니다. 버스트 5회
중 4회에서 실제 토큰 5,632개가 패딩 토큰 16,384개가 되었고, 5회 전체의
p95 TTFT 중앙값은 9.08초였습니다. off arm은 이를 0.92초로 줄였지만 가장
느린 스트림의 평균 간격을 43.2ms에서 97.2ms로 늘렸고 탐욕 출력 20개 중
2개를 바꿨습니다. c=16에서는 스케줄러가 측정된 모든 버스트에서
4,096토큰 요청을 로그에 남은 배치에서 제외했습니다. off arm은 두 지표를
모두 개선했지만 출력 80개 중 5개를 바꿨습니다.

단일 클라이언트 대조군 15개는 모두 설정 간에 일치했습니다. 각 설정 안에서
c=4와 c=16의 첫 요청은 c=1과 같은 프롬프트와 시드를 사용했습니다. 그 30개
비교 중 기본 상한에서 1개(c=4 outlier)가 달랐고 코호트를 끈 경우에는
없었습니다. 클라이언트의 요청 순서는 내부 스케줄러 행을 식별하지 않습니다.
탐욕 불일치와 스트림 지연 회귀 때문에 이 디바이스에서 자동 변경은
불가능합니다.

## 회귀 커버리지

`server::batch::prefill_cohort::tests::` 아래 테스트 24개가 통과했습니다.
여기에는 자동 선택, 지원되지 않는 모델, CLI 한도, 환경 변수 우선순위를
다루는 `cohort_capable_models_get_the_cohort_caps_only_at_the_defaults`가
포함됩니다. `python3 tests/test_bench_rocm_cohorts.py`의 호스트 테스트
8개도 통과했습니다.

추가 스윕 두 개도 모두 깨끗한 가드(117개와 20개 샘플)로 완료했습니다. 세
릴리스 스윕 전체에서 페어링된 off 대 default 스트림 435개 중 40개가
달랐습니다. integration test-fast 바이너리에서는 다음 집중 Gemma 픽스처가
GPU 가드 아래에서 통과했습니다. 이 픽스처는 마지막 실제 logit, 패딩된
rewind 오프셋, 후속 디코드, 슬라이딩 레이어의 롤백을 포함해 행을 독립
프리필과 비교합니다. 작은 모델의 동등성이 전체 체크포인트의 동등성을
입증하지는 않습니다.

```sh
"$TEST_BINARY" server::batch::prefill_cohort::tests:: --test-threads=1
scripts/rocm_gpu_guard.sh --idle-secs 4 --max-wait 3600 --max-attempts 1 -- \
  timeout 60 "$TEST_BINARY" \
  models::gemma4::gemma4_paged_sliding_tests::a_cohort_prefill_matches_each_row_prefilled_alone \
  models::gemma4::gemma4_paged_sliding_tests::a_padded_cohort_prefill_matches_each_row_prefilled_alone \
  models::gemma4::gemma4_paged_sliding_tests::speculative_rollback_rewinds_paged_sliding_layers \
  --test-threads=1
```

## 추가 확인

`--clients`, `--cases`, `--arms`를 생략하면 모든 상한 조합과 HIP scatter를
지원하는 빌드의 추가 `MLXCEL_PAGED_PREFILL_ROWS=1` 대조군을 실행합니다.
그 행렬에서는 타임아웃을 늘리십시오. `--verify-alone`을 사용하면 시간
측정 버스트 후에 각 프롬프트의 단일 요청 출력을 별도 파일에 저장합니다.
형제 `mlxcel` 실행 파일과 함께 `--tune`을 사용하면 첫 서버를 시작하기
전에 비공개 캐시에서 기하별 paged decode split을 한 번 프로파일링합니다.
이는 프리필 예산과 독립적으로 디코드 tactic을 튜닝합니다.

릴리스 실행에는 그런 추가 대조군, 전체 체크포인트 캐시 재사용, 직접 logit
트레이스, 다른 GPU, 추가 가중치 형식이 포함되지 않습니다. HIP scatter를
쓴 별도의 test-fast 스윕은 컴파일러 경합으로 GPU 가드가 거부해
제외했습니다.