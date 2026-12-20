# ROCm QMM 프로젝션 스윕

유휴 GPU에서 픽스처를 하나씩 실행하십시오. 기본 행 수는 1, 2, 3, 4, 5, 8,
9, 16, 32, 64, 128, 512입니다. 모든 프로젝션 이름은 `--help`를
참조하십시오. LM 헤드는 조밀한 FP32 참조와 임시 양자화 버퍼를 위해 상당한
호스트 및 디바이스 메모리가 필요합니다.

```bash
cargo build --release --features rocm --example qmm_rows_sweep
bin=target/release/examples/qmm_rows_sweep
scripts/rocm_gpu_guard.sh --idle-secs 4 --max-wait 3600 --max-attempts 1 -- \
  env MLXCEL_AUTOTUNE=cache python3 scripts/bench_rocm_qmm.py "$bin" \
  --shape qwen3-8b.kv --layout affine64 --rows 1 9 128 --trace > qmm.jsonl
```

`--layout`을 affine32, affine128, nvfp4(그룹 16), mxfp4(그룹 32)로
바꾸십시오. N=129는 `--shape odd --repeat-row`를, 거부되는 K=129는
`--shape invalid`를 사용하십시오. 모든 픽스처는 전치된 가중치를 사용합니다.
N과 K는 Gemma 4 31B IT와 Qwen3 8B 프로젝션 차원을 따릅니다. 합성
결정론적 BF16 입력과 가중치는 디스패치를 체크포인트 로딩에서 분리합니다.
레이아웃 스윕은 원본 체크포인트가 조밀하게 유지하는 레이어에 패킹 형식을
적용할 수 있습니다.

JSONL의 각 행은 하나의 M/N/K와 요청한 경로, 기본값으로 5개의 새 프로세스
샘플, 누산을 포함한 QMM당 마이크로초 중앙값과 범위를 담습니다. arm은 짝을
이루는 쌍에서 순서를 번갈아 바꿉니다. 각 샘플은 첫 양자화된 가중치에 대한
FP32 조밀 검사를 실행하고, 64개 곱 한 라운드의 타이밍을 재기 전에 웜업
one회를 수행합니다. 타이밍을 잰 그래프는 경계에서 동기화합니다. 최대 절대
오차와 참조 크기는 같은 입력의 automatic arm과 비교하십시오. 피크에서
active를 뺀 메모리에는 살아 있는 출력과 할당자 임시 공간이 포함됩니다.
라이브러리 경로는 디바이스 능력이 아니라 링크를 설명합니다. HIP 그래프는
꺼져 있습니다. 러너는 등록된 연산의 오토튜닝 설정을 보존합니다. 조밀 ROCm
QMM은 자체 디스패치 제어를 사용합니다.

`--trace`를 쓰면 별도 rocprofv3 프로세스가 웜업 한 번과 곱 하나를 조밀
참조 없이 실행합니다. 보고되는 구간은 마지막 QMV, WMMA 또는 역양자화
커널에서 시작합니다. 복사 수는 이 구간 안의 커널만 세고, scratch는 그
안에서 가장 큰 프로파일러 Scratch_Size이며, 역양자화 시간은 나노초입니다.
캐시된 GEMM에는 보이는 역양자화 커널이 없을 수 있습니다. 승인을 귀속하기
전에 커널 이름을 확인하십시오. 검증되지 않았거나 지원되지 않거나 폴백된
행은 교차점을 입증할 수 없습니다. 트레이스 수집은 지연 시간 샘플 안에서
실행되지 않습니다. 백엔드 기본값은 바뀌지 않습니다.

## gfx1151 스모크 실행

AMD Radeon 8060S Graphics, wave32, HIP 7.16.26385-0000000, hipBLASLt BF16
사용 가능, FP8 사용 불가. b5a44b1937907cddee92bc49bd50833b4c175958의 기존
test-fast 예제가 기준을 제공했습니다. 합성 입력에는 체크포인트 리비전이
적용되지 않습니다. GPU 가드는 CLEAN을 보고했습니다. 이 제한된 스모크
실행은 곱 8개와 릴리스 LTO 없음을 사용했습니다. 정책을 바꾸기 전에 더 긴
기본 실행으로 릴리스에서 반복하십시오.

표는 쌍 순서의 곱당 원시 마이크로초, 중앙값, 조밀 참조 대비 최대 절대
오차를 보여줍니다. 독립적인 automatic rocprofv3 트레이스는 M=1, 9, 128에서
각각 affine wide QMV, WMMA, 역양자화와 GEMM을 관측했습니다. 해당 NVFP4
트레이스는 QMV, QMV, 역양자화와 GEMM을 보여줬습니다. 강제 열은 요청한
설정을 설명합니다. M=1의 WMMA는 자격이 없었고 폴백은 제외했습니다.

| M | 요청 | 5회 타이밍 (µs) | 중앙값 (µs) | 최대 오차 |
|---|---|---|---|---|
| 1 | auto | 51.36, 51.22, 69.17, 22.13, 20.63 | 51.22 | 0.01593 |
| 1 | qmv | 25.54, 22.98, 51.74, 25.64, 59.65 | 25.64 | 0.01593 |
| 1 | gemm | 104.13, 133.77, 155.07, 97.87, 113.89 | 113.89 | 0.01556 |
| 9 | auto | 357.81, 291.87, 309.15, 296.69, 297.12 | 297.12 | 0.03108 |
| 9 | qmv | 119.81, 129.61, 126.79, 177.96, 135.41 | 129.61 | 0.03148 |
| 9 | gemm | 96.96, 99.44, 156.04, 133.69, 100.47 | 100.47 | 0.03108 |
| 9 | wmma | 292.89, 349.26, 289.6, 298.76, 327.29 | 298.76 | 0.03108 |
| 128 | auto | 131.86, 122.81, 123.44, 127.19, 122.48 | 123.44 | 0.03141 |
| 128 | qmv | 1265.98, 1348.79, 1343.29, 1240.62, 1290.07 | 1290.07 | 0.03162 |
| 128 | gemm | 126.52, 133.44, 121.37, 134.38, 129.47 | 129.47 | 0.03141 |
| 128 | wmma | 345.0, 356.35, 402.22, 345.64, 394.75 | 356.35 | 0.03141 |

예전 바이너리로 기준을 재현하려면 `binary`를 절대 경로로 설정하고 위
플래그로 이 스크립트를 GPU 가드 아래에서 실행하십시오. 두 프로파일 호출은
별도의 가드 슬롯을 사용했습니다.

```bash
set -e
export SHAPE=1024,4096 MODE=affine MLX_USE_HIP_GRAPHS=0 CHECK=1
for i in {1..5};do
  arms='auto qmv gemm wmma'
  if ((i%2==0));then arms='wmma gemm qmv auto';fi
  for a in $arms;do
    (case $a in
       qmv) export MLX_ROCM_WMMA_QMM=0 MLX_ROCM_QMM_DEQUANT_GEMM=0;;
       wmma) export MLX_ROCM_WMMA_QMM=1;;
       gemm) export MLX_ROCM_WMMA_QMM=0 MLX_ROCM_QMM_DEQUANT_GEMM=1 MLX_ROCM_QMM_DEQUANT_M_THRESHOLD=1;;
    esac
    "$binary" 1,9,128 8 1 >"$a.$i" 2>&1)
  done
done
unset CHECK
for mode in affine nvfp4; do
    MODE=$mode rocprofv3 --kernel-trace -f csv -o "$mode" -d "$PWD" -- "$binary" 1,9,128 2 1
done
```