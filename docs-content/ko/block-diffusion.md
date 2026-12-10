# Block-diffusion 생성 (DiffusionGemma)

DiffusionGemma(`google/diffusiongemma-26B-A4B-it`)는 왼쪽에서 오른쪽으로 진행하는
autoregressive decoding 대신 block-diffusion을 사용하는 텍스트 생성 모델입니다. 이
페이지에서는 생성 메커니즘, 이를 제어하는 CLI 플래그, 측정된 처리량, 현재의 제한 사항을
설명합니다.

## 동작 방식

Autoregressive 모델은 이전의 모든 token을 조건으로 한 번에 하나의 token을 예측합니다.
DiffusionGemma는 반복적인 denoising을 통해 token의 *캔버스(canvas)*를 한 번에 decode합니다.
캔버스는 균일한 무작위 token id로 시작하며, 모델은 token이 안정적이고 신뢰도가 높은
예측에 도달할 때까지 매 step마다 전체 블록을 다듬습니다. 그 후 step 루프는 조기에
종료되거나 step 예산을 모두 소진합니다.

생성 루프는 다음과 같이 동작합니다. 먼저 프롬프트를 dense FP16 KV cache에 저장되는
읽기 전용 접두사(prefix)로 인코딩합니다. 그런 다음 각 출력 블록마다 다음을 수행합니다.

1. 무작위 token id(재현성을 위해 `--seed`로 시드 지정)로 캔버스를 초기화하며, 길이는
   `min(max_canvas, max(remaining, min_canvas))`입니다.
2. 최대 `--max-denoising-steps`번의 denoising step을 실행합니다. 각 step은 학습된
   self-conditioning 신호와 함께 현재 캔버스를 임베딩하고, 캔버스 내부에서는 양방향으로,
   접두사에 대해서는 인과적(causal)으로 attention을 수행하며, sampler를 사용해 새로운
   token 예측을 수락합니다.
3. 각 step 이후 stable-and-confident 조기 종료는 캔버스 내용이 `stability_threshold`
   연속 step 동안 변하지 않았는지 확인합니다. 그렇다면 블록을 확정하고 루프가 다음으로
   넘어갑니다.
4. 확정된 캔버스를 접두사에 이어 붙이고, 출력이 남아 있으면 다음 캔버스 블록을 시작합니다.

### Sampler

`--diffusion-sampler`를 통해 두 가지 step별 수락 sampler를 사용할 수 있습니다.

- **`entropy-bound`**(기본값): 각 캔버스 위치에 대해 token별 엔트로피를 계산합니다.
  위치를 엔트로피 오름차순으로 정렬합니다. 엔트로피의 누적 합이 `entropy_bound`
  (체크포인트의 `generation_config`에서 읽음)를 초과할 때까지 그 순서대로 위치를
  수락합니다. 최소 한 개의 위치는 항상 수락됩니다. 이는 mlx-vlm 레퍼런스의
  `(cumsum - cummax) <= bound` 규칙을 재현합니다.

- **`confidence-threshold`**: top-1 token 확률이 `--diffusion-threshold`(기본값 0.9)를
  초과하는 아직 공개되지 않은 모든 위치를 수락합니다. 조건을 만족하는 위치가 없으면,
  루프가 항상 진행되도록 신뢰도가 가장 높은 공개되지 않은 위치를 무조건 수락합니다.

## CLI 플래그

모든 diffusion 플래그는 `mlxcel generate --help` 출력의 `Diffusion Options` 제목 아래에
나타납니다. Autoregressive 모델은 이를 완전히 무시합니다.

| 플래그 | 기본값 | 비고 |
|------|---------|-------|
| `--max-denoising-steps N` | 체크포인트 `generation_config` (일반적으로 48) | 캔버스 블록당 최대 denoising 반복 횟수. 값을 낮추면 품질을 희생하는 대신 속도를 얻습니다. |
| `--diffusion-sampler entropy-bound\|confidence-threshold` | `entropy-bound` | step별 token 수락 전략. 위를 참고하십시오. |
| `--diffusion-threshold FLOAT` | `0.9` | `confidence-threshold` sampler의 신뢰도 임계값. Nemotron-Labs-Diffusion은 0.9보다 먼저 체크포인트의 `default_diffusion_threshold`를 따릅니다. |
| `--diffusion-min-canvas-length N` | `64` | 생성 꼬리 부분의 가장 짧은 캔버스. 아주 작은 마지막 블록을 방지합니다. |
| `--diffusion-max-canvas-length N` | 모델 `canvas_length` (일반적으로 256) | 블록당 캔버스 길이의 상한. |
| `--diffusion-full-canvas` | off | 블록마다 항상 모델의 전체 `canvas_length`를 할당합니다. |
| `--seed N` | 설정 안 함 (비결정적) | MLX의 전역 RNG를 시드하며, 이는 캔버스 초기화도 제어합니다. 동일한 시드와 temperature 0으로 두 번 실행하면 동일한 출력이 생성됩니다. |
| `--generation-mode ar\|diffusion\|linear_speculative` | 체크포인트 `default_generation_mode` (없으면 `ar`) | Nemotron-Labs-Diffusion 전용. [아래](#nemotron-labs-diffusion)를 참고하십시오. 다른 모델은 `diffusion`과 `linear_speculative`를 거부합니다. |
| `--diffusion-transfer-sampler NAME`, `--diffusion-min-threshold FLOAT`, `--diffusion-scaling-factor FLOAT`, `--diffusion-num-to-transfer N`, `--diffusion-max-transfer-per-step N`, `--ar-weight FLOAT` | 체크포인트, 그다음 참조 구현 기본값 | Nemotron-Labs-Diffusion block diffusion 전용. [Samplers](#samplers)를 참고하십시오. |

## 처리량

step당 비용이 처리량을 좌우합니다. 모델이 빠르게 수렴하면 stable-and-confident 조기
종료가 더 일찍 작동하므로, tokens/sec는 프롬프트와 출력의 난이도에 따라 달라집니다.

`diffusiongemma-26B-A4B-it-4bit`로 M1 Ultra에서 측정한 결과:

- 짧은 답변은 약 20 tok/s (64-token 캔버스, 48 step 중 약 12 step에서 수렴)
- 256-token 캔버스에서 48 step 예산의 대부분을 필요로 하는 더 긴 출력은 약 8 tok/s

동일한 하드웨어에서의 step당 시간: 64-token 캔버스는 254 ms/step(261 ms/step인 mlx-vlm
Python 레퍼런스의 103%), 256-token 캔버스는 651 ms/step(626 ms/step인 레퍼런스의 96%)입니다.

모델 로드: 13.5 GiB 상주(4-bit quantization 체크포인트, M1 Ultra).

## 재현성

캔버스 노이즈가 비결정성의 주된 원인입니다. 생성이 시작되기 전에 MLX의 전역 RNG를
시드하려면 `--seed N`을 전달하십시오. 동일한 시드, 동일한 프롬프트, 동일한
`--max-tokens`로 두 번 실행하면 temperature 0에서 동일한 커밋 스트림이 생성됩니다. 시드는
autoregressive 샘플링 경로에도 영향을 주므로 두 모델 패밀리 모두에 유용합니다.

환경 변수 `MLXCEL_DIFFUSION_DEBUG_CANVAS=1`은 모든 무작위 캔버스 초기화를 고정된 결정적
패턴으로 대체합니다. 이는 Python 레퍼런스와의 구현 간 동등성(parity) 테스트를 위한
것이며, 출력은 일반적인 생성에는 유용하지 않습니다. 자세한 내용은
[환경 변수](environment-variables.md)를 참고하십시오.

## 이미지 입력

프롬프트에 이미지를 포함하려면 하나 이상의 `--image <path>` 플래그를 전달하십시오. 이 플래그는 여러 이미지 프롬프트를 위해 반복해서 사용할 수 있습니다.

```
mlxcel generate -m google/diffusiongemma-26B-A4B-it \
  --image photo.jpg \
  -p "Describe what you see." \
  --max-tokens 256 \
  --seed 42
```

전처리는 Gemma 4 비전 파이프라인을 재사용합니다. 이미지는 768x768로 크기가 조정되고 패딩된 후 이미지당 256개의 soft token으로 투영됩니다. 각 이미지 블록은 prefill 중에 양방향 attention을 받으며, 이는 Gemma 4 Unified가 사용하는 것과 동일한 오버레이입니다. 이미지 token은 프롬프트 시퀀스에서 `boi`와 `eoi` 센티널 token 사이에 삽입됩니다.

비디오 및 오디오 입력은 지원되지 않으며 명확한 오류 메시지와 함께 거부됩니다.

## 서버 모드

`mlxcel-server --model <diffusion-model>`(또는 `mlxcel serve -m <diffusion-model>`)은 체크포인트를 로드하고 `/v1/chat/completions` 및 `/v1/completions`를 제공합니다. 스트리밍(SSE)과 비스트리밍 응답을 모두 지원합니다. 요청은 순차적으로 처리됩니다. DiffusionGemma는 batch 스케줄러에 참여할 수 없으므로, 서버는 요청을 도착 순서대로 큐에 넣고 한 번에 하나씩 처리합니다. 대기 중인 요청 큐는 여전히 `--max-queue-depth`를 따르며, 가득 차면 batch 서빙과 동일한 overloaded 응답을 반환합니다. 이는 일시적인 제한이 아니라 의도된 설계입니다.

Diffusion 모델에 영향을 주는 serve 수준 플래그:

| 플래그 | 기본값 | 비고 |
|------|---------|-------|
| `--diffusion-sampler entropy-bound\|confidence-threshold` | `entropy-bound` | step별 token 수락 전략. |
| `--diffusion-threshold FLOAT` | `0.9` | 신뢰도 임계값. 시작 시 `[0, 1]` 범위로 검증됩니다. |
| `--max-denoising-steps N` | 체크포인트 기본값 (일반적으로 48) | 캔버스 블록당 최대 denoising 반복 횟수. |
| `--generation-mode`, `--diffusion-transfer-sampler`, `--diffusion-min-threshold`, `--diffusion-scaling-factor`, `--diffusion-num-to-transfer`, `--diffusion-max-transfer-per-step`, `--ar-weight` | 체크포인트, 그다음 참조 구현 기본값 | Nemotron-Labs-Diffusion 전용. [서버 섹션](#server)을 참고하십시오. |
| `--diffusing-interval N` | `1` | N번 denoising step마다 잠정(provisional) 스냅샷을 출력합니다(양의 정수만 허용). |

두 OpenAI 엔드포인트 모두에서 `max_denoising_steps`(양의 정수), `diffusion_sampler`,
`diffusion_threshold`가 서버 기본값을 단일 요청에 대해 재정의할 수 있습니다. 서버는
step 수를 구성해 둔 상한으로 클램프합니다
(서버 상한이 설정되지 않은 경우 체크포인트 기본값으로).

`"stream": true, "diffusing": true`를 사용하면 각 SSE 갱신은 이전 텍스트에
이어서 붙이는 대신 이를 대체합니다. 채팅 스트림에서는
`choices[0].delta.reasoning_content`와 `choices[0].delta.content`를 모두
대체하십시오. raw completions에서는 `choices[0].text`를 대체합니다. 잠정 캔버스는
reasoning과 답변 사이에서 텍스트를 줄이거나 이동시킬 수 있습니다. 동일한 미리보기는
건너뜁니다. `finish_reason`이 null이 아닌 chunk가 확정된 결과를 담고 있으며,
미리보기가 나올 차례가 아니었더라도 그렇습니다. 일반적인 append-only 스트리밍에는
`diffusing`을 생략하십시오. 비스트리밍 요청과 autoregressive 모델은 이를
무시합니다.

이미지 입력은 표준 OpenAI `image_url` content part 형식을 따릅니다. 비디오나 오디오를 포함하는 요청은 명확한 오류와 함께 거부되며, 연결은 열린 상태로 유지되고 다음 요청은 정상적으로 처리됩니다.

### 운영상 주의 사항

이 체크포인트는 thinking-channel 모델입니다. 어시스턴트는 보이는 응답을 작성하기 전에 `reasoning_content` 채널을 채웁니다. 몇 가지 실질적인 결과는 다음과 같습니다.

- **요청에 충분한 `max_tokens`를 지정하십시오.** 예산이 64 token이면 간단한 질문도 reasoning만 생성하여 `content`가 비어 있고 `finish_reason: "length"`가 될 수 있습니다. 256의 예산이면 대부분의 짧은 프롬프트에서 전체 답변이 생성됩니다.
- **Reasoning은 두 경로 모두에서 노출됩니다.** 스트리밍 응답은 이를 `delta.reasoning_content`와 동일한 `delta.reasoning` 별칭으로 전달하며, 비스트리밍 `/v1/chat/completions` 응답은 어시스턴트 메시지에 두 필드를 모두 포함합니다. 모델이 reasoning을 생성하지 않으면 생략되며, `--reasoning-alias-field none`은 `reasoning` 중복 필드만 제거합니다.
- **`/v1/completions`는 동작하지만 raw 프롬프트는 품질이 저하됩니다.** 이 엔드포인트는 템플릿이 적용되지 않은 텍스트를 기계적으로 받아들이지만, 모델이 채팅 구조에 의존하므로 출력 품질이 크게 저하됩니다. `/v1/chat/completions`를 사용하는 것을 권장합니다.
- **취소의 분해능.** 취소된 요청은 즉시가 아니라 최대 한 번의 denoising step 이내에 중단됩니다.

## 남은 제한 사항

- **Tensor parallelism**: TP 플래너에는 이 패밀리를 위한 자리 표시자(placeholder) 분기가 있습니다.

## Nemotron-Labs-Diffusion

`nvidia/Nemotron-Labs-Diffusion-3B`(`model_type: nemotron_labs_diffusion`)는 left-to-right, block-diffusion, self-speculative 디코딩을 위해 학습되었으며, 체크포인트의 기본값은 첫 번째입니다. encoder는 Ministral 3 decoder 스택이므로 mlxcel은 이를 그렇게 로드하고 기본 모드를 일반 엔진으로 실행합니다. `mlxcel generate`, `mlxcel run`, `mlxcel chat`, `mlxcel-server`는 이를 autoregressive 방식으로 디코딩하며, 서버는 다른 텍스트 모델처럼 배치 처리합니다.

`--generation-mode`는 `generate` 실행 또는 서버 전체에 대해 세 가지 모드 중 하나를 선택합니다. 지정하지 않으면 체크포인트의 `default_generation_mode`가 적용됩니다.

| 모드 | 실행되는 것 |
|------|-----------|
| `ar` | 일반 엔진. 서버에서 배치 처리됩니다. |
| `diffusion` | Block diffusion. mlx-vlm의 `generate_blocks` 포트. |
| `linear_speculative` | Self-speculative 디코딩. mlx-vlm의 `linear_spec_generate` 포트. |

### Block diffusion

`--generation-mode diffusion`은 `mlx_vlm.generate`가 사용하는 설정으로 실행됩니다.

1. 프롬프트를 causal하게 prefill하고 head가 다음 token을 고릅니다.
2. 32개 위치의 각 블록은 그 token과 뒤따르는 `mask_token_id`로 구성됩니다(마지막 블록은 남은 `--max-tokens`로 잘림). 최대 `--max-denoising-steps` step(기본값: 체크포인트의 `default_diffusion_steps`, 32)을 블록 길이로 클램프하여, 블록을 캐시된 prefix에 대해 양방향으로 실행하고, 아직 마스크된 위치를 점수화한 뒤 sampler가 유지하는 위치를 공개합니다. 가장 신뢰도 높은 위치는 항상 포함됩니다. 마지막 step은 나머지를 모두 공개합니다.
3. 블록은 KV 캐시에 추가되고 head가 다음 블록을 여는 token을 고릅니다.
4. 첫 `<|im_end|>`를 포함하는 블록 이후, 또는 `--max-tokens`에서 생성이 멈춥니다.

확률과 모든 sampler 비교는 참조 구현과 같이 logits의 dtype으로 유지되므로, bf16 체크포인트에서 임계값은 `bf16(0.9) = 0.8984375`입니다. `--temp`, `--top-k`, `--top-p`는 참조 구현과 같이 필터링된 logits 기준 확률로 샘플링되는 각 위치에 적용되며, 다른 샘플링 플래그, `--diffusion-sampler`, 캔버스 길이 플래그는 이 모드에 적용되지 않습니다.

`--diffusion-threshold`의 기본값은 체크포인트의 `default_diffusion_threshold`입니다. 키가 없으면 0.9이고, 명시적 `null`이면 0.95입니다(이 경우 참조 구현은 임계값을 전달하지 않고 자체 기본값으로 떨어집니다).

### Samplers

`--diffusion-transfer-sampler NAME`은 공개 규칙을 선택합니다(기본값: 체크포인트의 `default_diffusion_sampler`, 없으면 `native`). 각 step은 마스크된 위치를 신뢰도 `c`의 내림차순으로 정렬하며, rank `k`는 0부터 세고 신뢰도가 같으면 블록 내 위치 순으로 순위를 매깁니다. rank 0은 항상 공개됩니다.

| Sampler | 별칭 | rank `k`를 공개하는 조건 |
|---------|---------|-----------------------|
| `native` | `hf`, `upstream`, `confidence_threshold`, `threshold` | `c >= threshold` |
| `fixed` | | `k < limit` 그리고 `c >= threshold` |
| `confidence_threshold_ref` | `threshold_ref`, `ref` | `k`까지의 모든 rank가 `c >= threshold` 그리고 `c >= pos_thr`이며, `k < limit` |
| `confidence_threshold_bound` | `optimized`, `threshold_bound`, `bound` | `c >= threshold`, 또는 `c >= min_threshold` 그리고 `c >= pos_thr`; 그리고 step별 상한이 설정된 경우에만 `k < limit` |
| `cumulative_error` | `cumulative` | `k`까지의 신뢰도 곱이 `threshold` 이상이며, `k < limit` |

`pos_thr`는 `1 - factor / (k + 2)`입니다. `limit`은 마스크된 위치의 수이며, `fixed`에서는 `--diffusion-num-to-transfer`, `--diffusion-max-transfer-per-step`이 설정된 경우 그 값 이하입니다. `default`는 체크포인트의 sampler를 가리킵니다.

| 플래그 | 기본값 | 적용 대상 |
|------|---------|------------|
| `--diffusion-min-threshold FLOAT` | 체크포인트 `default_diffusion_min_threshold`, 없으면 0.45 | `confidence_threshold_bound` |
| `--diffusion-scaling-factor FLOAT` | `confidence_threshold_bound`는 체크포인트 `default_diffusion_sampling_scaling_factor`(2.0), 그 외 1.0 | `pos_thr`를 쓰는 두 sampler; 0보다 큰 유한한 수(시작 시 검사) |
| `--diffusion-num-to-transfer N` | 1 | `fixed` |
| `--diffusion-max-transfer-per-step N` | 없음 | `native`를 제외한 모든 sampler; `[1, 32]`로 클램프 |
| `--ar-weight FLOAT` | 0 | 모든 sampler |

`native`는 모든 forward를 참조 구현의 f32 eager attention(f32 score와 softmax, value 곱 전에 가중치를 activation dtype으로 되돌림)으로 실행하며, 참조 구현도 이 sampler에 대해서만 그렇게 합니다. 다른 sampler는 activation dtype의 MLX scaled-dot-product attention을 사용합니다.

Prefill은 메모리를 제한하기 위해 청크로 나뉩니다. `native`의 eager attention은 forward당 512 token, 다른 sampler와 self-speculative 디코딩은 2048 token입니다. 2048 token 이하의 프롬프트(모든 parity 테스트 프롬프트)는 여전히 한 번에 실행됩니다.

`confidence_threshold_bound`는 0.9 미만의 많은 위치를 공개하므로(처음 세 rank의 위치 임계값은 최대 0.5) `native`보다 훨씬 적은 step이 필요합니다. 검증 프롬프트 세 개에서 `native`의 50, 50, 56 대비 31, 27, 18 step입니다.

`--ar-weight w`(0~1)는 denoising step마다 causal forward를 한 번 추가하고 `(1 - w) * h + w * shift(h_causal)`로 점수화합니다. causal hidden state를 한 위치 오른쪽으로 옮긴 값이며, 첫 token은 양방향 상태를 유지합니다. 0이면 추가 forward가 실행되지 않습니다.

여섯 플래그는 `diffusion` 모드에서만 적용됩니다. `ar`와 `linear_speculative`, 그리고 다른 모든 모델 패밀리는 로드 전에 이를 거부합니다.

### Self-speculative decoding

`--generation-mode linear_speculative`는 한 번의 forward로 여러 token을 draft하고 또 한 번의 forward로 검증합니다.

1. 프롬프트를 causal하게 prefill하고 head가 첫 token을 고릅니다.
2. 최대 8개 위치의 window(마지막으로 수락된 token과 뒤따르는 mask token)를, 모든 `o_proj`에 체크포인트의 `linear_spec_lora` adapter를 더한 상태로 양방향 실행합니다. 그 head가 window를 채웁니다.
3. adapter 없는 causal forward가 draft된 window를 읽습니다. 라운드는 causal head의 첫 token과, 이를 재현한 선행 draft token마다 하나씩을 더 수락합니다. KV 캐시는 수락된 위치까지 다시 잘라냅니다.
4. window는 라운드가 완전히 수락되면 두 배(최대 32)가 되고, 절반 이하만 수락되면 절반(최소 8)이 됩니다.

출력되는 모든 token은 causal head 자신의 선택이므로, `--temp 0`에서 출력은 부동소수점 반올림 오차를 제외하면 autoregressive 출력과 같습니다. `--temp`가 0보다 크면 참조 구현과 같이 라운드가 두 개의 독립 샘플을 비교하므로 출력 분포는 autoregressive와 정확히 같지 않습니다.

adapter는 체크포인트 디렉터리의 `linear_spec_lora/adapter_model.safetensors`입니다(PEFT LoRA, `r = 128`, `lora_alpha = 512`, 대상 `o_proj`). 첫 self-speculative 생성에서 로드되며(`linear_speculative` 서버는 시작 시 로드하고 없거나 유효하지 않으면 시작을 거부함) 가중치에 병합되지 않습니다. adapter가 없으면 기대 경로를 알리는 오류가 발생하며, 참조 구현은 대신 adapter 없이 draft합니다. `--profile`은 라운드 수, draft와 verify forward, 라운드당 평균 수락 token 수를 출력합니다.

### Server

`mlxcel serve --generation-mode diffusion`(또는 `linear_speculative`, `mlxcel-server`에서도 가능)은 모든 요청에 대해 체크포인트를 그 모드로 서빙합니다. 모드는 시작 시 고정되며 요청별 모드 필드는 없습니다. 플래그가 없으면 체크포인트의 `default_generation_mode`가 적용되고, `ar`는 배치 스케줄러를 유지합니다.

모델이 소유하는 두 모드에서는 요청이 DiffusionGemma 및 LLaDA-2 MoE와 같은 단일 스트림 루프에서 도착 순서대로 한 번에 하나씩 처리됩니다. `--max-queue-depth`가 적용되며 큐가 가득 차면 표준 overloaded 응답을 반환합니다. 취소된 요청은 한 번의 denoising step 또는 한 번의 self-speculative 라운드 이내에 중단됩니다.

- 두 OpenAI 엔드포인트 모두에서 요청별로 `max_denoising_steps`와 `diffusion_threshold`는 serve 플래그를 재정의하고, serve 플래그는 체크포인트 기본값을 재정의합니다. `temperature`, `top_k`, `top_p`, `seed`, `max_tokens`, `stop_token_ids`가 적용됩니다.
- 위의 여섯 sampler 플래그는 serve 수준이며 모든 요청에 적용됩니다.
- `diffusion_sampler`는 DiffusionGemma의 sampler 이름이므로 무시됩니다. `diffusing: true`도 무시되며, 확정된 token은 append-only로 스트리밍됩니다.
- 이미지, 오디오, 비디오 입력이 있는 요청은 거부됩니다. 이 모델은 텍스트 전용입니다.

시작 시 다른 모델 패밀리, tensor 또는 pipeline parallelism, draft 모델, 비하이브리드 `--node-role`에 대한 `ar`가 아닌 모드는 거부됩니다. `--no-batch`와 함께 쓰는 `--generation-mode` 및 sampler 플래그도 거부됩니다. 레거시 순차 worker는 엔진 기본값으로 체크포인트를 자체 기본 모드로 서빙하며 이를 읽지 않기 때문입니다.

### `run`과 `chat`

`mlxcel run <model> -p "..." --generation-mode diffusion`(또는 `linear_speculative`, 혹은 아무 sampler 플래그)은 `generate` 경로를 탑니다. 대화형 REPL(`-p` 없는 `mlxcel run`)은 시작 시 모드가 고정되는 in-process 서버를 통해 채팅하므로 이를 거부합니다.

지원되지 않음: 요청별 모드 또는 sampler 필드, 이 패밀리의 캔버스 미리보기(`diffusing`), 참조 구현의 `threshold=None` step 스케줄과 청크 head 점수화, tensor 또는 pipeline parallelism.

```
mlxcel generate -m nvidia/Nemotron-Labs-Diffusion-3B \
  -p "Explain why the sky is blue in two sentences." \
  --max-tokens 96 --temp 0 --generation-mode diffusion

mlxcel generate -m nvidia/Nemotron-Labs-Diffusion-3B \
  -p "Explain why the sky is blue in two sentences." \
  --max-tokens 96 --temp 0 --generation-mode diffusion \
  --diffusion-transfer-sampler confidence_threshold_bound

mlxcel generate -m nvidia/Nemotron-Labs-Diffusion-3B \
  -p "Explain why the sky is blue in two sentences." \
  --max-tokens 96 --temp 0 --generation-mode linear_speculative --profile

mlxcel serve -m nvidia/Nemotron-Labs-Diffusion-3B --generation-mode diffusion
```

## 사용 예시

```
mlxcel generate -m google/diffusiongemma-26B-A4B-it \
  -p "Why is the sky blue?" \
  --max-tokens 256 \
  --seed 42
```

모델 스토어에 있는 4-bit quantization 스냅샷의 경우:

```
mlxcel generate -m diffusiongemma-26B-A4B-it-4bit \
  -p "Explain TCP vs UDP in one paragraph." \
  --max-tokens 512 \
  --diffusion-sampler entropy-bound \
  --max-denoising-steps 32
```
