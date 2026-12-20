# #3981을 위한 페어링된 ROCm 벤치마크

두 빌드에 같은 호스트, 컴파일러, 런타임, 전원 설정, 모델 파일, 클라이언트를
사용하십시오. #3650 비교에서는 분리된 두 워크트리가 아래의 정확한 소스
리비전을 포함해야 합니다. Cargo 출력 디렉터리는 분리하고 실행이 끝날
때까지 소스 트리를 깨끗하게 유지하십시오.

```bash
export ROCM_PATH=/opt/rocm MLX_ROCM_ARCHITECTURES=gfx1151
export OPENSSL_LIB_DIR=/usr/lib/x86_64-linux-gnu OPENSSL_INCLUDE_DIR=/usr/include
export CARGO_BUILD_JOBS=6 CMAKE_BUILD_PARALLEL_LEVEL=4
unset CARGO_TARGET_DIR
for rev in 5e9cd000a 38937f1f4; do
    git worktree add --detach "../baseline-$rev" "$rev" || exit 1
    (cd "../baseline-$rev" && cargo build -p mlxcel --release --features rocm \
        --bin mlxcel --bin mlxcel-server --bin mlxcel-bench-decode) || exit 1
done

scripts/rocm_gpu_guard.sh --max-attempts 1 --log /tmp/pair-guard.log -- \
    python3 scripts/bench_rocm_pair.py --before ../baseline-5e9cd000a \
    --after ../baseline-38937f1f4 --out benchmarks/pair-untuned \
    --model-dir models --device gfx1151 --rocm "$(cat /opt/rocm/core/.info/version)" --mixed
```

시도마다 새 출력 디렉터리를 사용하십시오. 가드 종료 코드 75는 시도 전체를
무효화합니다. 벤치마크 종료 코드 1은 불완전한 데이터, 실패한 측정, 탐욕
트레이스 불일치를 뜻합니다. 결론을 내리기 전에 JSONL과 로그를 확인하십시오.
체크포인트 리포지토리 리비전을 보고서와 함께 보관하십시오. 행의 설정과
가중치 인덱스 핑거프린트는 가중치 바이트가 아니라 메타데이터를 식별합니다.
정확한 빌드 플래그와 환경 재정의를 보관하십시오. 관련 없는 튜닝 재정의는
모두 해제하십시오.

기본 행렬에는 Gemma 4 31B affine, NVFP4, MXFP4, Gemma 4 E2B affine,
Qwen3 8B affine이 포함됩니다. 5라운드는 A/B와 B/A를 번갈아 수행하고
노이즈 추정을 위해 A를 반복합니다. 각 직접 프로세스는 결정론적 내장
프롬프트로 웜업한 후 측정합니다. 모든 서빙 arm은 새 프로세스에서 실행하고
워크로드별로 따로 웜업합니다. `--clients 1 4 8 16 32`는 용량이 허용되는
경우에만 사용하십시오. 독립적인 `--slots` 설정은 기본값이 4입니다. mixed
케이스는 대상 프롬프트와 절반 길이 프롬프트를 번갈아 사용합니다. 네이티브
스트리밍 엔드포인트는 실제 프롬프트와 완성 수, 중지 유형, 생성된 토큰 ID를
보고합니다. 직접 측정은 수와 타이밍만 노출합니다. 탐욕 토큰 트레이스는
서빙 경로에서 확인하십시오. 프롬프트 시드는 라운드마다 달라지고 arm
간에는 동일합니다.

짧은 검증 실행에는 `--models gemma-4-e2b-it-4bit --contexts 512 --clients 1 --samplers greedy --rounds 1 --output-tokens 16`을
추가하십시오. 성능 판단에는 5라운드 이상과 전체 128토큰 예산을
사용하십시오.

## 오토튜닝 대조군

같은 명령을 다른 출력 디렉터리와 `--tune`으로 반복하십시오. 이는 타이밍
측정 전에 각 워크트리에서 `mlxcel tune --op paged-decode-splits`를
프로파일링하며, 실행 디렉터리 아래에 별도 tactic 캐시를 둡니다. shape
목록은 체크포인트의 로컬 및 글로벌 차원을 사용합니다. Gemma 4 31B는 헤드
차원, 쿼리 헤드, KV 헤드에 256/32/16과 512/32/4를 사용합니다. 거부된
스윕은 튜닝 실행을 멈추고 로그를 보존합니다. 측정 프로세스는
`MLXCEL_AUTOTUNE=cache`로 캐시된 tactic을 소비합니다. 캐시 미스는 여전히
기본 tactic을 사용합니다. 채워진 캐시만으로 모델 디스패치가 v1 paged
커널에 도달했다고 증명할 수는 없습니다. 두 arm 모두
`MLXCEL_TUNING_PROFILE=off`로 자동 서빙 프로파일을 꺼서 커널 처리를
격리합니다. tactic을 활성화하기 전에 별도의 미튜닝 보고서와 튜닝 보고서를
비교하십시오.

## 해석

- `manifest.json`은 소스 및 ROCm 오버레이 리비전, 설정, 보고된 디바이스
  한도를 기록합니다. `raw.jsonl`은 각 측정과 실패를 보존합니다. 직접 피크
  메모리는 MLX 할당자의 최고 수위입니다. 서빙 피크 RSS는 웜업을 포함한
  호스트 프로세스의 수명 최고 수위입니다. 디바이스 메모리 사용량을
  입증하지는 못합니다.
- `comparison.json`은 완료된 삼중항을 워크로드별로 묶습니다. 표는 중앙값
  속도, 중앙값 페어링 백분율 변화, 전체 범위, 최대 절대 반복 A 델타를
  보고합니다. 관측된 이 노이즈 바닥 안의 변화나 5라운드 미만에 근거한
  변화는 미해결로 남습니다. 실패했거나 불완전한 실행으로 변경을 승격하지
  마십시오.
- 서빙 TTFT와 TPOT는 밀리초입니다. 각 행은 그 버스트의 성공한 요청에 대한
  nearest-rank p50/p95/p99를 보고합니다. 작은 버스트로는 모집단 꼬리
  지연을 안정적으로 추정할 수 없습니다. TPOT는 첫 토큰 이후의 스트림
  마무리 작업을 포함합니다. 처리량은 실패한 요청을 포함한 벽시계 시간으로
  성공한 출력 토큰을 나눕니다. 트레이스 불일치와 누락된 스트리밍 ID는
  따로 보고됩니다.

## #3981의 Radeon 8060S 결과

[측정값](../benchmarks/rocm_3981_gfx1151/measurements.csv)은 ROCm 10.1.0,
gfx1151, Gemma 4 E2B affine 4비트, 탐욕 512 입력 128 출력을 서버 슬롯
4개와 클라이언트 1개로 다룹니다. 두 리비전 모두
MLX_ROCM_ARCHITECTURES=gfx1151로 cargo build --release --features rocm을
사용했습니다. 각 처리는 5번의 교대 쌍과 매 라운드 이전 빌드의 반복으로
구성했습니다. GPU 가드는 두 실행을 모두 깨끗하다고 표시했습니다. CSV는
모델 설정과 샤드 인덱스 해시, 시드, 수, 메모리, 서빙 토큰 해시를
기록합니다. 서빙 지연 관측은 요청별입니다. arm당 요청 5개로는 프로덕션
꼬리 지연을 안정적으로 추정할 수 없습니다.

| 모드 | 경로 | 5e9cd000a tok/s | 38937f1f4 tok/s | 중앙값 페어링 변화 | 최대 반복 차이 |
| --- | --- | ---: | ---: | ---: | ---: |
| [기본값](../benchmarks/rocm_3981_gfx1151/default.json) | 직접 | 78.25 | 77.46 | -1.41% | 2.22% |
| 기본값 | 서빙 | 74.85 | 75.23 | +1.90% | 4.71% |
| [캐시](../benchmarks/rocm_3981_gfx1151/cache.json) | 직접 | 78.06 | 77.65 | -0.85% | 1.10% |
| 캐시 | 서빙 | 75.05 | 75.43 | +0.06% | 3.57% |

모든 처리량 변화는 반복 차이 안에 있었습니다. 모든 서빙 트레이스는 각
라운드에서 리비전 간에 일치했습니다. 두 리비전 모두 기본 split 수 28과
14를 유지했습니다. 서버는 paged v2도 사용했으므로 이 실험으로 v1 캐시
적중률을 입증할 수 없습니다. 기본값을 유지하십시오.

위 명령을 `--models gemma-4-e2b-it-4bit --contexts 512 --clients 1 --samplers greedy --rounds 5 --output-tokens 128`로
제한한 뒤 새 출력 경로와 `--tune`으로 반복해 재현하십시오. 각 체크아웃에서
세 실행 파일의 별도 릴리스 빌드를 사용하십시오.

31B 측정은 별도로 남습니다. NVIDIA Gemma-4-31B-IT-NVFP4 리비전
4135a98a9b728a548947683219633b25682223ac는 컴파일이 활성 상태인 채
5e9cd000a에서 ModelOpt 리패킹 중 1200초 후 타임아웃되었습니다. 이는 로드
진단입니다. MLX Community MXFP4 체크포인트
727417543e2bf99528c00d70d35a76cc0df5b0ab는 기존 0.10.0-beta.2 빌드에서
올바른 짧은 완성을 생성했습니다. 두 진단 모두 페어링 속도를 제공하지
않습니다. E2B 결과를 31B, 더 긴 컨텍스트, 더 높은 동시성, 다른
아키텍처로 외삽할 수 없습니다.