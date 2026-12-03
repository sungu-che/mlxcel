# 타입이 지정된 Decisions API 및 CLI

decision 모델은 생성된 텍스트 대신, 상태(state)에 대한 이름 있는 질문에 보정된(calibrated) 확률로 답합니다. 예를 들어 티켓을 `billing`으로 라우팅하거나, 스크린샷을 `low`에서 `high`까지로 평가하거나, 대화 기록이 환불을 요청하는지를 말해 줍니다. mlxcel은 이를 `POST /v1/decisions`, `--decision-model` 서버 플래그, 오프라인 `mlxcel decide` 명령으로 제공합니다. 계약은 mlx-vlm의 공유 decision API([`decision.py`](https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/decision.py), [`decide.py`](https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/decide.py), [`server/decisions.py`](https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/server/decisions.py))이며 검증 메시지도 포함하므로, mlx-vlm에 맞춰 작성된 클라이언트는 같은 응답을 받습니다.

**현재 상태.** API 표면(요청 검증, worker, 라우트, 서버 플래그, CLI)은 구현되어 있습니다. 일곱 개 계열이 포팅되어 있으며, LiquidAI d1-3B(#2367), Decider-2b(#2359), Clef(#2365), Laya(#2363), LiquidAI d1-omni(#2368), 그리고 LFM3 기반의 LiquidAI d1-2B와 d1-Omni-2B(#3218)입니다. [지원되는 decision 모델](#supported-decision-models)을 참조하십시오. 어느 계열도 인식하지 못하는 체크포인트는 `<path> is not a decision checkpoint`로 거절됩니다.

## 지원되는 decision 모델

| 계열 | 감지 | 체크포인트 | 타입 | 미디어 |
|--------|-----------|-------------|-------|-------|
| LiquidAI d1 | `model_type`이 `lfm2_vl`(또는 `lfm2-vl`)이고 `auto_map.AutoModel`이 `D1Model`로 끝남 | [`LiquidAI/d1-3B`](https://huggingface.co/LiquidAI/d1-3B), [`LiquidAI/d1-3B-MLX-8bit`](https://huggingface.co/LiquidAI/d1-3B-MLX-8bit)(검증됨), `-MLX-4bit`, `-MLX-fp16` | `choice`, `score`(2~10 레벨), `bool`(`noul`) | `images` |
| Decider-2b | `model_type` `decider2` | [`nativ-community/decider-2b`](https://huggingface.co/nativ-community/decider-2b)(bf16, 검증됨) | `choice`(2~255 옵션), `score`(2~10 레벨), `bool`(`noul`) | 없음 |
| Clef, Clef-Flash | `model_type` `clef` | [`nativ-community/clef-flash-MLX-8bit`](https://huggingface.co/nativ-community/clef-flash-MLX-8bit)(검증됨), [`nativ-community/clef-MLX-8bit`](https://huggingface.co/nativ-community/clef-MLX-8bit)(로드되고 응답함. parity 테스트는 하지 않음). `-MLX-NVFP4` / `-MLX-MXFP4` 빌드는 같은 경로로 로드되지만 실행해 보지 않았음 | `choice`, `score`, `bool`(`noul`) | `images`, `videos` |
| Laya | `model_type` `laya` | [`nativ-community/laya`](https://huggingface.co/nativ-community/laya)(f16, 검증됨) | `choice`, `score`, `bool`(`noul`) | 없음 |
| LiquidAI d1-omni | `model_type` `d1_omni` | [`LiquidAI/d1-omni-600M`](https://huggingface.co/LiquidAI/d1-omni-600M)(f32, 검증됨), [`LiquidAI/d1-omni-600M-MLX-8bit`](https://huggingface.co/LiquidAI/d1-omni-600M-MLX-8bit)(README 텍스트 요청에서 같은 답). `-MLX-fp16`은 같은 경로로 로드되지만 실행해 보지 않았음. 4-bit보다 8-bit를 권장하며, upstream은 4-bit에서 상당한 비율의 답이 바뀐다고 측정함 | `choice`, `score`(2~10 레벨), `bool`(`noul`) | `images`, `audio`(요청마다 둘 중 하나) |
| LiquidAI d1-2B (LFM3-VL) | `model_type`이 `lfm3_vl`(또는 `lfm3-vl`)이고 `architectures` 또는 `auto_map.AutoModel`이 `D1Model`로 끝남 | [`LiquidAI/d1-2B`](https://huggingface.co/LiquidAI/d1-2B)(bf16, 검증됨) | `choice`, `score`(2~10 레벨), `bool`(`noul`) | `images` |
| LiquidAI d1-Omni-2B (LFM3-Omni) | `model_type`이 `lfm3_omni`이고 `architectures` 또는 `auto_map.AutoModel`이 `D1Model`로 끝남 | [`LiquidAI/d1-Omni-2B`](https://huggingface.co/LiquidAI/d1-Omni-2B)(bf16, 검증됨) | `choice`, `score`(2~10 레벨), `bool`(`noul`) | `images`, `audio` |

### LiquidAI d1-3B

d1-3B는 LFM2.5-VL-3B를 finetune한 모델로, 답변 슬롯의 다음 토큰 log-probability를 읽어 답하며, mlx-vlm의 [`models/d1`](https://github.com/Blaizzy/mlx-vlm/tree/main/mlx_vlm/models/d1)에서 포팅했습니다. `config.json`은 `model_type: lfm2_vl`을 유지하므로 `mlxcel generate`와 `-m`은 여전히 이를 일반 LFM2-VL 채팅 모델로 로드하며, `--decision-model`과 `mlxcel decide`만 `auto_map`을 기준으로 이를 decision scorer로 라우팅합니다. 일반 LFM2-VL 체크포인트를 `--decision-model`에 넘기면 거절됩니다.

- **프롬프트.** 공개된 System One 기본값입니다. system turn이 없고, state(문자열은 그대로, 다른 JSON 값은 비ASCII 텍스트를 유지한 채 공백 두 칸으로 들여쓰기) 다음에 `QUESTION:`, 그 다음 질문이 오며, assistant 헤더까지 LFM2 채팅 템플릿으로 렌더링됩니다. 이미지마다 `<image>` 하나가 state 앞에 옵니다.
- **Readout.** `bool`은 단일 토큰 `yes` / `Yes` / `YES`와 `no` / `No` / `NO` 중 가장 좋은 값을 읽습니다. `score`는 숫자 토큰 `0`~`n-1`을 읽습니다. `choice`는 각 옵션에 단일 토큰 코드를 부여하고(모든 label이 한 글자이면 label 자체, 아니면 `A`, `B`, ..., 26개 옵션을 넘으면 `00`, `01`, ..., 코드가 사용되지 않은 단일 토큰이 아니면 fallback 풀 사용) 그 코드와 공백이 앞에 붙은 형태를 읽습니다. 옵션별 점수는 temperature와 보정 없이 softmax되며, 모든 숫자는 소수 넷째 자리까지 반올림됩니다.
- **답변.** `metadata.confidence`는 `choice`와 `score`에서 argmax 확률이며, `score`는 `metadata.legend`도 가집니다. `bool` 답변에는 metadata가 없습니다.
- **모델 한도(400).** `instructions`가 없는 질문(``a question needs `instructions` ``), 2~10 레벨을 벗어난 score, `true`와 `false` 이외의 키를 가진 `bool` criteria, 단일 토큰 코드가 부족해진 choice, 그리고 체크포인트의 `text_config.max_position_embeddings`(d1-3B에서는 32768)보다 긴 프롬프트입니다. 길이는 state와 이미지 토큰을 한 번, 그리고 모든 질문을 더한 값으로 세며 `usage.input_tokens`가 보고하는 총계와 같습니다.
- **여러 질문.** state와 그 이미지는 공유 trunk로 한 번 읽히고, 각 질문은 그것을 이어 자신의 행으로 처리되며, 길이가 비슷한 것끼리 batch로 묶입니다(가장 긴 것부터, 어떤 행도 자기 길이의 두 배 넘게 패딩되지 않음, batch당 최대 65536 패딩 토큰, trunk 포함). trunk, 단일 프롬프트, 또는 2048 토큰보다 넓은 행 batch는 2048 토큰 chunk로 읽힙니다. 질문이 하나이면 단일 pass입니다. `usage.input_tokens`는 trunk를 한 번, 그리고 모든 질문의 토큰을 더한 값입니다.
- **이미지.** 각 이미지는 EXIF 방향에 따라 바로 세워지고 RGB로 변환되며, 면적이 1024 x 1024 픽셀을 넘으면 그 면적으로 bicubic 축소된 뒤, LFM2-VL 프로세서가 체크포인트 자체의 resize filter로 타일링합니다. parity fixture는 상한 이하의 이미지와 초과하는 이미지를 모두 포함합니다(`tests/fixtures/d1/reference.json`, 케이스 `cats`와 `cats_2x`).
- **Parity.** `LiquidAI/d1-3B-MLX-8bit`에서 확률은 README 텍스트 및 COCO 이미지 예제에서 mlx-vlm과 2e-3 이내로 일치합니다(`src/decision/d1_tests.rs`). upstream은 bf16 추론이 PyTorch 레퍼런스 대비 확률을 최대 수 hundredth 움직이며 4-bit 변환은 그보다 더 움직인다고 보고합니다.

```bash
mlxcel decide -m LiquidAI/d1-3B-MLX-8bit --state "I was charged twice, please refund one." \
  --questions '{"refund": {"type": "bool", "instructions": "Is the customer asking for a refund?"}}'
mlxcel decide -m LiquidAI/d1-3B-MLX-8bit --image cats.jpg \
  --questions '{"cats": {"type": "choice", "instructions": "How many cats are there?", "criteria": ["one", "two", "more"]}}'
```

### Decider-2b

Decider-2b(`src/decision/decider2.rs`)는 열린 답변 슬롯에서 label 토큰 logit을 읽는 Qwen3.5-2B finetune입니다. 생성은 하지 않으며 `mlxcel generate`는 `mlxcel decide`를 안내하며 이를 거절합니다. 각 질문은 자신만의 프롬프트를 가집니다. `Context:\n<state>`(문자열 state는 그대로, 다른 JSON 값은 항목 8개 이상의 리스트에 항목마다 `_index`를 붙인 뒤 Python의 `json.dumps(..., ensure_ascii=False)`처럼 직렬화)를 `decision_config.max_state_tokens`(32768) 토큰으로 잘라 붙이고, 이어서 질문, 옵션마다 `(A) option` 한 줄, 그리고 `Answer: (`가 옵니다. 옵션은 `A`~`Z`, 이후 `AA`부터(255개 label)로 표기되며, 옵션이 10개를 넘으면 각 label 토큰 id가 직접 삽입됩니다. 프롬프트는 `rows * longest <= 8192` 토큰인 동안 batch로 묶이고, 64의 배수로 오른쪽 패딩되며, 각 프롬프트의 마지막 토큰에서의 post-norm hidden에 label 토큰들의 embedding 행을 곱합니다. logit은 f32 softmax 전에 `decision_config.temperature_by_type`(`choice` 1.164, `score` 1.124, `noul` 1.624)으로 나뉩니다. 프롬프트 하나가 backbone의 `max_position_embeddings`(262144)보다 길거나 프롬프트들의 합이 1048576 토큰을 넘으면 요청은 400으로 거절됩니다. 각 질문(그리고 각 isolated score 레벨)은 state를 반복하므로, 이는 한 요청이 decision worker에 쌓을 수 있는 prefill의 양을 제한합니다. `isolated_levels`(공개된 기본값)에서 `score` 질문은 레벨마다 한 번씩 yes/no "Does the proposed answer fit?" 행으로 질문되며, 레벨 확률은 레벨별 `p(yes)`를 그 합으로 정규화한 값입니다.

모델 한도(400): `choice needs 2 to 255 options`, `score needs 2 to 10 levels`, `Question needs instructions`(`instructions`, 없으면 `question`은 비어 있으면 안 됨). `max_state_tokens`보다 긴 state는 거절되지 않고 잘립니다. Metadata: `choice`와 `score`에는 `confidence`(argmax 확률)와 `certainty`(`max(0, 1 - entropy / ln(n))`), `score`에는 `legend`, `level_fit`(레벨별 `p(yes)`), `fit_mass`(그 합)가 있습니다. 확률은 소수 4자리로, score `value`는 2자리로 반올림됩니다. `usage.input_tokens`는 모든 프롬프트가 공유하는 prefix를 한 번 셉니다. upstream의 packed 모드(`independent=False`)와 호출별 `isolated` override는 Python 키워드 인자일 뿐이며 포팅되지 않았습니다.

### Clef 및 Clef-Flash

Clef(`src/decision/clef.rs`)는 모든 질문의 모든 옵션을 한 번의 forward pass로 점수화하는 joint schema head를 가진 Qwen3.5 vision-language backbone이며, mlx-vlm의 [`models/clef`](https://github.com/Blaizzy/mlx-vlm/tree/main/mlx_vlm/models/clef)에서 포팅했습니다. backbone은 Qwen3.5 VLM 로더(`language_model.*`, `vision_tower.*`)로 로드되고, head(`head.*`, `config.json`의 `head_config`)는 저장된 dtype으로 따로 로드되며 양자화되지 않습니다. PyTorch 레이아웃(`in_proj_weight` / `in_proj_bias`, `Sequential` 인덱스 `.3.`)도 받아들입니다. `head_config` 키나 head 텐서가 없으면 로드 시 그 이름을 대며 실패합니다. `mlxcel generate`는 `mlxcel decide`를 안내하며 이 체크포인트를 거절합니다.

- **시퀀스.** 요청마다 시퀀스 하나입니다. 고정된 system turn, `STATE:`, 미디어, state(문자열은 그대로, 다른 JSON 값은 키를 정렬한 compact JSON), 그 다음 질문마다 `FIELD` 하나를 가진 schema(그 `ID`, `TYPE`(`choice`, `score`, `bool`의 경우 `noul`), `INSTRUCTION`(instructions, 비어 있으면 질문 이름), 옵션마다 `OPTION n: {"description":...,"option_id":...}` 한 줄), 그리고 답변 접미사입니다. `choice` 옵션은 label을 정렬하여 나열하고, `bool`은 criteria가 override하는 기본 설명과 함께 `true` 다음 `false`를 나열하며, `score`는 레벨 `0`~`n-1`을 나열합니다. state는 전체 시퀀스가 16384 토큰 안에 들어오도록 잘리며, 혼자서 그 한도를 넘는 schema(미디어 포함)는 `schema requires N tokens before state; maximum is 16384`로 거절됩니다. schema는 한도까지만 인코딩되고 비디오는 지금까지의 시퀀스가 들어갈 때에만 한 번에 하나씩 디코딩되므로, 들어갈 수 없는 요청은 전부 인코딩·디코딩되는 대신 `schema requires at least N tokens`로 일찍 거절됩니다. 이미지나 비디오가 있을 때 state나 질문에 `<|image_pad|>` 또는 `<|video_pad|>` 토큰이 들어 있으면 vision feature와 맞지 않으므로 거절됩니다.
- **Readout.** backbone의 전체 시퀀스에 대한 post-norm hidden이 head로 들어갑니다. 각 질문의 instruction span과 각 옵션 span의 평균 hidden, 각 옵션의 lexical vector(그 span 토큰들의 평균 `lm_head` 행, 체크포인트의 `group_size`, `bits`, `mode`로 dequantize), 두 개의 evidence routing layer, 질문별 softmax 가중 옵션 요약, 네 개의 field decoder layer, 그리고 옵션마다 prior-plus-gated-joint logit이 이어집니다. 각 질문의 옵션 logit은 f32로 softmax됩니다. `choice`와 `score`는 요청 순서대로(choice label은 보낸 그대로) 확률을 `metadata.confidence`(argmax 확률)와 함께 보고하며, `score`는 `metadata.legend`도 가지고 그 `value`는 기댓값 레벨 인덱스입니다. 모든 숫자는 소수 넷째 자리까지 반올림됩니다. `usage.input_tokens`는 시퀀스 길이입니다.
- **미디어.** 이미지는 체크포인트의 이미지 범위(`min_pixels` 65536, `max_pixels` 16777216)를 사용하며 state 앞에 배치되고, 비디오는 이미지 뒤에 옵니다. 비디오는 upstream처럼 샘플링됩니다. `int(total / 24 * fps)` 프레임(`fps` 2)을 `[min_frames, max_frames]`(4, 768)과 클립 길이로 clamp하고, `linspace(0, total - 1, n)`을 반올림한 위치에서 뽑아 24 fps 클립으로 stamp하며(각 시간 그룹 앞에 `<t seconds>`), Qwen3-VL 비디오 프로세서처럼 모든 프레임을 클립의 픽셀 예산(전체 프레임에 대해 `min_pixels` 131072, `max_pixels` 786432)에서 정해진 하나의 크기로 resize합니다. 오디오는 공유 gate에서 거절됩니다(`This model does not support audio input`).
- **모델 한도(400).** 위의 16384 토큰 시퀀스 상한(어떤 픽셀도 처리하기 전에 계산됨). 한 요청의 비디오는 최대 4 GiB의 프레임(소스 픽셀당 4바이트)까지만 디코딩할 수 있으며, 클립은 최소 2 프레임이 필요합니다.
- **Parity.** `nativ-community/clef-flash-MLX-8bit`에서 두 필드 schema(이미지 유무 모두)와 샘플링된 비디오에 대해 토큰 id와 모든 질문 및 옵션 span이 upstream과 정확히 일치하며(`tests/fixtures/decision/clef_parity.json`), 네 질문 텍스트 요청(확률 2.3e-3 이내, score value 2.8e-3 이내)과 null-state 이미지 요청(1.1e-3 이내)에서 답이 mlx-vlm과 일치하고 모든 곳에서 argmax가 같습니다(`src/decision/clef_parity_tests.rs`, 한도 3e-3 및 2e-3). 텍스트에서의 차이는 bf16 반올림 순서에서 비롯됩니다. 같은 체크포인트의 f32 사본에서는 두 구현이 두 요청 모두에서 소수 넷째 자리까지 동일한 답을 내며, mlx-vlm 자체의 bf16과 f32 실행도 최대 7.9e-3 차이가 납니다. 비디오에는 커밋된 parity 테스트가 없습니다. 4초 320 x 240 테스트 클립에서 답은 같은 usage로 mlx-vlm과 7e-4 이내였습니다. upstream의 `fps` / `num_frames` 키워드 override는 포팅되지 않았습니다.

```bash
mlxcel decide -m nativ-community/clef-flash-MLX-8bit --state "Please refund my duplicate charge" \
  --questions '{"department": {"type": "choice", "instructions": "Which team should handle this ticket?", "criteria": ["billing", "technical", "sales"]}}'
mlxcel decide -m nativ-community/clef-flash-MLX-8bit --video clip.mp4 \
  --questions '{"moving": {"type": "bool", "instructions": "Does anything move in the clip?"}}'
```

### Laya

Laya(`src/decision/laya.rs`)는 옵션마다 marker 토큰 하나를 점수화하는 2-layer decision head를 가진 ModernBERT-large encoder이며, mlx-vlm의 [`models/laya`](https://github.com/Blaizzy/mlx-vlm/tree/main/mlx_vlm/models/laya)에서 포팅했습니다. encoder(`encoder.*`)는 ModernBERT 스택으로 로드되며, `encoder_config.rope_parameters`는 `global_rope_theta`(full attention, 160000)와 `local_rope_theta`(sliding attention, 10000)에 매핑되고, MLP GELU는 mlx-vlm의 ModernBERT가 쓰는 tanh 형태(`nn.GELU(approx="precise")`, `x**3`을 한 번 반올림)로 바뀝니다. ModernBERT embedding 및 rerank 경로는 HF의 erf GELU를 유지합니다. head(`type_emb`, `head.layers.N`, `scorer.layers.N`, `act_head.layers.N`)는 `src/decision/marker_head.rs`의 공유 marker head이며, 분할되지 않은 PyTorch 레이아웃(`self_attn.in_proj_*`, `self_attn.out_proj`, `scorer.N`)도 받아들이고, 없거나 형태가 틀린 head 텐서는 로드 시 그 이름을 대며 실패합니다. `mlxcel generate`는 `mlxcel decide`를 안내하며 이 체크포인트를 거절합니다.

- **행.** 질문마다 행 하나이고, 모든 질문이 오른쪽 패딩된 하나의 batch에 들어갑니다. `[CLS]`, `{type} question: {instructions}`(`type`은 `choice`, `score`, `noul`. 문자열이 아닌 instructions는 `json.dumps`), `[SEP]`, 옵션마다 `[MASK]` marker 하나와 최대 48 토큰, `[SEP]`, state(문자열은 그대로, 다른 값은 `json.dumps(..., ensure_ascii=False)`), `[SEP]`이며, 최대 `decision_config.max_len`(512) 토큰입니다. 옵션은 요청 순서를 유지합니다. `choice`는 `label` 또는 `label: description`, `score`는 `level i: text`, `bool`은 criteria가 override하는 기본 설명과 함께 `false: ...` 다음 `true: ...`로 렌더링하며, 문자열이 아닌 설명은 Python 기본 구분자를 쓰는 JSON입니다. 질문과 그 옵션은 `head_max_len`(192) 토큰을 공유하며, 질문에 남은 것이 16 미만이면 모든 옵션이 `max(4, (192 - 16) // n)` 토큰으로 잘립니다. 호출자 텍스트 안의 `[MASK]` 텍스트는 공백으로 바뀝니다.
- **Readout.** encoder hidden에 질문 타입 embedding을 더한 값이 두 개의 pre-norm self-attention layer(16 head, key padding mask)를 거치고, scorer가 각 marker를 읽으며, 각 질문의 logit은 f32 softmax 전에 `temperature_by_options["{type}:{bucket}"]`(bucket `2`, `3-5`, `6-10`, `11+`), 없으면 `temperature[type]`으로 나뉘고 [0.5, 5.0]으로 clamp됩니다. `metadata.confidence`는 옵션 분포의 정규화된 엔트로피를 1에서 뺀 값(argmax 확률이 아니라 Laya 자체의 정의)이며, `metadata.rl_agent.act_probability`는 action head의 첫 번째 출력입니다. `bool` 답변은 `metadata.rl_agent`만 가집니다. 모든 확률은 소수 넷째 자리까지 반올림됩니다. `usage.input_tokens`는 행 길이의 합입니다.
- **모델 한도(400).** `instructions`가 없는 질문(`Laya questions need instructions`), marker를 `max_len` 밖으로 밀어내는 옵션(`Options do not fit the Laya question budget`), 그리고 행들이 합쳐서 2^20 토큰을 넘게 필요로 하는 요청(Decider-2b의 한도, 512 토큰 전체 행 2048개)입니다. 행은 최대 2^16 토큰(전체 행 128개)의 패딩된 batch로 실행되므로 큰 요청이 하나의 `[questions, max_len]` forward가 되지 않으며, 패딩은 마스크되므로 분할은 f16 반올림만큼만 수치를 움직입니다(parity 요청에서 하나의 batch 대비 5e-3 이내, 같은 label).
- **Parity.** `nativ-community/laya`(f16)에서 토큰 id와 marker 위치는 아홉 개 행 케이스(설명이 있는 choice, 문자열이 아닌 레벨이 있는 score, criteria 유무에 따른 bool, 옵션 상한 분기, 호출자 텍스트의 mask 토큰, 512 토큰보다 긴 state, JSON instructions와 state, budget 실패. `tests/fixtures/decision/laya_parity.json`)에서 upstream과 정확히 일치합니다. README 요청(department choice와 refund bool)은 같은 usage로 mlx-vlm과 4e-4 이내, 하나의 패딩된 batch에 담긴 다섯 질문 혼합 요청은 5e-4 이내로 일치하며 모든 곳에서 argmax가 같습니다(`src/decision/laya_parity_tests.rs`, 둘 다 한도 1e-3). 체크포인트의 f32 사본에서는 두 구현이 두 요청 모두에서 소수 넷째 자리까지 일치합니다(mlx-vlm은 `MLX_ENABLE_TF32=0`으로 실행). mlxcel과 mlx-vlm 모두 CUDA(GB10)에서 측정했으며 Metal은 실행하지 않았습니다.

```bash
mlxcel decide -m nativ-community/laya --state "Please refund my duplicate charge" \
  --questions '{"department": {"type": "choice", "instructions": "Which team should handle this ticket?", "criteria": {"billing": null, "technical": null, "sales": null}}, "refund": {"type": "bool", "instructions": "Does the customer request a refund?"}}'
```

### LiquidAI d1-omni

d1-omni-600M(`src/decision/d1_omni/`)은 텍스트, 이미지 또는 음성에 대한 decision 모델이며, mlx-vlm의 [`models/d1_omni`](https://github.com/Blaizzy/mlx-vlm/tree/main/mlx_vlm/models/d1_omni)에서 포팅했습니다. trunk는 LFM2.5-Encoder-350M의 양방향 LFM2 스택(LFM2.5 embedder가 만드는 `Lfm2Model`)이며, 이미지는 LFM2-VL SigLIP2 tower와 pixel-unshuffle projector로, 음성은 Nemotron-H Nano Omni의 log-mel front end와 FastConformer encoder에 d1-omni의 adapter와 residual을 더한 것으로 들어가고, 둘 중 하나가 텍스트 앞에 prefix로 놓입니다. head는 `src/decision/marker_head.rs`의 공유 marker head(질문 타입 embedding, 텍스트 패딩을 key mask로 쓰는 두 개의 pre-norm layer, 각 `<|mask|>` marker에서의 scorer)입니다. `mlxcel generate`는 `mlxcel decide`를 안내하며 이 체크포인트를 거절합니다.

- **Trunk.** 미디어 prefix의 query는 텍스트 key에 attend하지 않으며, 중앙 정렬된 3-tap convolution의 오른쪽 tap은 마지막 미디어 위치에서 0이 되므로 prefix는 텍스트와 독립적으로 인코딩됩니다. 이 두 규칙은 d1-omni만 호출하는 `Lfm2Model::forward_embeds_media_prefixed`(`src/models/lfm2_media_prefix.rs`)에 실려 있으며, 생성과 embedder는 자신의 forward를 유지합니다. head는 텍스트 위치만 읽습니다.
- **프롬프트.** `<bos> <|reserved_7|> state <|reserved_8|> instructions`, 그 다음 옵션마다 `<|reserved_9|> <|mask|> text <|reserved_10|>`, 그 다음 `<|reserved_11|>`입니다. 호출자 텍스트의 `<|name|>`은 토큰화 전에 `<¦name¦>`으로 바뀝니다. 옵션 블록은 `max(96, min(24 n + 32, max_len / 2))` 토큰을, 각 옵션은 그중 `max(2, (budget - 3 n) / n)` 토큰을 받고, state는 남은 공간에 맞춰 잘립니다. `choice`는 `label` 또는 `label: description`, `score`는 `level i: text`, `bool`은 `false: ...` 다음 `true: ...`(criteria 키는 `true` / `false` 또는 `yes` / `no`)로 렌더링합니다. 이미지 뒤에서 criteria 없는 `bool`은 `false: no` / `true: yes`로 읽히고, 오디오 뒤에서 choice는 `option_000: description`으로, `bool`은 항상 `false: no` / `true: yes`로 읽히며, null state는 `{}`로 읽힙니다.
- **길이.** 텍스트는 미디어가 없으면 16384 위치, 이미지 뒤에서는 `min(896, 16384 - prefix)`, 오디오 뒤에서는 `min(15360, 16384 - prefix)` 위치를 받습니다. 각 이미지는 LFM2-VL처럼 타일링됩니다(64~256 토큰의 smart-resize 썸네일에, 큰 프레임에는 최대 열 개의 512 px 타일). resize는 일반 filter가 아니라 torchvision의 uint8 antialiased bilinear filter tap을 사용하며, 이미지는 upstream처럼 EXIF 회전 없이 디코딩된 그대로 사용됩니다. 클립은 30 s로 잘리고 0.5 s까지 무음으로 패딩되며 80 ms마다 prefix 위치 하나를 줍니다.
- **Readout.** 각 질문은 한 행이며, 행은 가장 긴 것부터 최대 16384 패딩 위치(upstream의 `token_budget`)의 batch로 실행되고 어떤 행도 자기 길이의 두 배 넘게 패딩되지 않습니다. 미디어가 있고 질문이 둘 이상이면 prefix는 trunk를 한 번 통과하고, 각 batch는 upstream의 `prefix_state` / `after`처럼 layer별 상태(attention key와 value, 마지막 미디어 위치의 conv tap)에 대해 텍스트만 실행하며, 이때 두 배 길이 규칙은 텍스트 길이를 비교합니다. 텍스트 행은 logit을 `temperatures["{type}:{bucket}"]`(bucket `2`, `3-5`, `6-10`, `11+`), 없으면 `temperatures[type]`, 없으면 1.0으로 나누며 clamp하지 않고, 이미지와 오디오 행은 보정하지 않습니다. `metadata.confidence`는 argmax 확률이고, `score`는 `metadata.legend`도 가지며, `bool` 답변에는 metadata가 없습니다. 확률은 소수 넷째 자리까지 반올림됩니다. `usage.input_tokens`는 모든 trunk 위치를 세므로 각 질문이 미디어 prefix를 다시 셉니다.
- **모델 한도(400).** 이미지와 오디오가 모두 있는 요청(`a request carries images or audio, not both`, 공유 gate가 아니라 이 모델의 검사), `instructions`가 없는 질문, 2~10 레벨을 벗어난 score, 다른 키를 가진 `bool` criteria, marker를 텍스트 길이 밖으로 밀어내는 옵션(`the options do not fit in the context`), 텍스트 위치를 64개 미만으로 남기는 이미지(`the media take {p} of the 16384 positions; send fewer images`), 썸네일이 256 위치보다 많이 차지하는 이미지(`images[i]: a WxH image is too narrow for the vision tower ...`. smart resize는 약 256:1 종횡비를 넘으면 crop을 제한하지 않음), NaN 또는 무한 샘플을 가진 오디오(`the audio holds non-finite samples (NaN or infinity)`), 그리고 행들이 합쳐서 2^20 위치를 넘게 필요로 하는 요청(Laya의 한도)입니다. 마지막 세 가지는 upstream에 없습니다. 모든 길이 검사는 vision 또는 audio tower가 실행되기 전에 이루어집니다.
- **양자화.** MLX 8-bit export는 trunk, audio encoder, decision layer를 양자화하고, vision tower, `head.type_emb`, `head.scorer`는 float16으로 유지합니다. marker head가 float linear를 읽으므로 양자화된 decision layer는 로드 시 한 번 dequantize됩니다. 4-bit보다 8-bit를 권장합니다. upstream은 4-bit에서 상당한 비율의 답이 바뀐다고 측정했으며 4-bit export를 게시하지 않습니다.
- **Parity.** `LiquidAI/d1-omni-600M`(f32)에서 토큰 id와 marker 위치는 열한 개 행 케이스(텍스트 choice, criteria 및 `yes` / `no` 키가 있는 bool, 위조된 구분자가 들어 있는 JSON state에 대한 score, instructions의 escape, 잘린 state, budget 실패, criteria 없는 이미지 bool, 이미지 choice, 오디오 choice, `{}`에 대한 오디오 bool)에서 upstream과 정확히 일치하며, 타일 레이아웃과 uint8 resize는 비트 단위로 정확합니다(`tests/fixtures/decision/d1_omni_parity.json`). 반올림하지 않은 모든 확률은 같은 usage와 label로 mlx-vlm과 1e-4 이내입니다(`src/decision/d1_omni/parity_tests.rs`). 측정값: README 텍스트 요청 9.2e-7, 다섯 질문 혼합 텍스트 요청 2.1e-6, README cats 이미지 5.5e-6, README 음성 클립 1.0e-9(null state에서는 1.7e-10). 음성 답이 포화되어 있으므로 음성 log-mel feature는 따로 고정합니다(네 프레임에서 mlx-vlm과 1.2e-5 이내). 8-bit export는 README 텍스트 요청에 모든 질문에서 같은 argmax로 답하며 f32 upstream 답과 4.2e-3 이내입니다. mlx-vlm 0.8.1은 `MLX_ENABLE_TF32=0`으로 CUDA에서 실행했고, mlxcel은 CUDA(GB10)에서 실행했습니다. Metal은 실행하지 않았습니다. d1-omni와 Nemotron-H Nano Omni는 모두 mlx-audio의 STFT(대칭 Hann window, `1 + len / hop` 프레임)와 subsampling convolution의 bias를 사용합니다. 이것이 없으면 upstream이 0.9999로 답하는 음성 요청이 0.019로 답합니다.

```bash
mlxcel decide -m LiquidAI/d1-omni-600M --state "I was charged twice this month, please refund one of them." \
  --questions '{"refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"}}'
mlxcel decide -m LiquidAI/d1-omni-600M --image cats.jpg \
  --questions '{"cats": {"type": "choice", "instructions": "How many cats are there?", "criteria": {"one": "One", "two": "Two", "more": "Three or more"}}}'
mlxcel decide -m LiquidAI/d1-omni-600M --audio voice.flac --state "Voice note from a user." \
  --questions '{"topic": {"type": "choice", "instructions": "What is the speaker talking about?", "criteria": {"food": "Food and meals", "travel": "Travel and transport", "weather": "The weather"}}}'
```

### LiquidAI d1-2B and d1-Omni-2B (LFM3)

`LiquidAI/d1-2B`와 `LiquidAI/d1-Omni-2B`(`src/decision/d1_lfm3/`)는 LFM3 기반의 d1 System One 모델로, mlx-vlm의 [`models/d1_lfm3_vl`](https://github.com/Blaizzy/mlx-vlm/tree/main/mlx_vlm/models/d1_lfm3_vl)과 `d1_lfm3_omni`(merge `29e033ae`)에서 포팅했습니다. 이미 포팅된 LFM3-VL과 LFM3-Omni 스택을 재사용합니다: LFM3 텍스트 backbone, vision tower와 projector, audio encoder와 projector, 이미지/audio processor입니다. prompt, question, packing, set-mask, calibration 코드는 체크포인트에 LFM Open License v1.0으로 함께 동봉된 System One 코드에서 파생되었습니다(`NOTICE` 참조). 두 체크포인트 모두 `model_type: lfm3_vl` / `lfm3_omni`를 유지하고 `architectures: ["D1Model"]`을 선언하므로 생성 loader가 d1 메시지로 이를 거절하며, `mlxcel generate`는 계속 이를 거절하고 `--decision-model`과 `mlxcel decide`만 여기로 라우팅합니다. 일반 LFM3-VL 또는 LFM3-Omni 체크포인트를 `--decision-model`에 넘기면 거절됩니다.

- **Prompt.** system turn이 없는 ChatML입니다: `<bos><|im_start|>user\n`, 미디어 마크업(`<|vision_start|>` + merged patch row마다 `<|image|>` 하나, 그마다 `<|vision_end|>`), 그리고 Omni에서는 `<|audio|>` 주위에 같은 span), 이어서 state(`json_only`: 문자열은 그대로, 다른 값은 비ASCII 텍스트를 유지한 채 공백 두 칸으로 들여쓴 JSON) 다음 빈 줄과 `QUESTION:`입니다. state가 null이면 질문이 미디어 뒤에 바로 옵니다. 호출자 텍스트는 escape됩니다: state 안의 special token은 첫 문자 뒤에 zero-width space가 들어가서 읽는 그대로, 그 토큰으로는 인코딩되지 않습니다. 질문 블록은 `A`, `B`, ... 옵션을 설명과 함께(또는 label을, `_`를 공백으로 해석) 나열하고, criteria가 있는 bool은 `Yes:` / `No:` 설명, level 줄은 `0`~`n-1`이며, 모든 접미사는 `<|im_end|>\n<|im_start|>assistant\n thinking</think>`(LFM3 템플릿의 닫힌 reasoning 블록)에서 끝납니다.
- **Packing and set attention.** 질문은 state 뒤에 `d1_set_size`(두 체크포인트 모두 16)씩 묶어 그룹당 padding 없는 행 하나로 순서대로 실행합니다: prefix와 첫 질문은 하나의 문자열로 토큰화하고, 이후 질문마다 `QUESTION:\n`과 자기 접미사를 덧붙입니다. 모든 토큰은 그룹 id를 지니고(state는 `-1`), full-attention layer는 가산식 set mask `(q < s) | (k < s) | (g[q] == g[k])`를 쓰므로 state는 모든 질문을 읽고 각 질문은 state와 자기 그룹을 읽습니다. sliding layer는 256-token window에서 causal을 유지하고 convolution은 행을 따라 causal입니다. 두 체크포인트 모두 `set` attention만 읽으므로(config는 그 밖의 값을 거절합니다) 모든 묶인 행은 set mask를 지니고, 질문 하나만 담은 행은 그룹이 하나라 모든 토큰이 서로를 보며, 이는 upstream의 reference runner와 같습니다. `usage.input_tokens`는 묶인 행 길이들의 합입니다.
- **Readout.** `bool`은 단일 토큰 `yes` / `Yes` / `YES`과 `no` / `No` / `NO` 중 가장 좋은 값을 읽습니다. `score`은 숫자 토큰 `0`~`n-1`을 읽습니다. `choice`은 각 옵션에 단일 토큰 코드를 부여합니다: 모든 label이 한 글자이면 label 자체, 아니면 `A`~`Z`까지 26개 옵션, 그 다음에는 체크포인트의 방식(`d1_codes` 1: `00`, `01`, ...; 2: `A`~`Z`까지, 이후 `AA`, `AB`, ...), 그리고 코드가 사용되지 않은 단일 토큰이 아니면 reference fallback pool을 씁니다. 각 slot에서는 tied head의 옵션 행만 계산합니다: slot의 hidden 행에 옵션 토큰들의 embedding 행을 체크포인트 dtype으로 곱하고 결과를 float32로 읽으며, 이는 upstream과 같습니다. 각 옵션은 가장 좋은 형태를 읽고, 점수는 그 질문의 bucket temperature로 나눈 뒤 softmax하여 확률을 얻습니다. 답변은 공유된 형태입니다: `choice`은 argmax에 `metadata.confidence`, `score`은 기댓값 level에 `metadata.confidence`과 `metadata.legend`, `bool`는 true의 확률입니다. 모든 숫자는 소수 넷째 자리까지 반올림됩니다.
- **Calibration.** 가중치 옆의 `calibration.json`이 `default` temperature(d1-2B는 1.3374, d1-Omni-2B는 3.383)와 bucket별 `temperatures`를 제공합니다: `noul`, `score:<levels>`, `choice:small`(옵션 3개까지), `choice:mid`(8개까지), `choice:large`(26개까지), `choice:inventory`(그 이상). 파일이 없으면 temperature 1이고, `tables`는 타입 지정 답변에 쓰는 것이지만 무시됩니다.
- **Media.** 이미지는 RGB로 변환되며 면적이 `d1_vision_max_pixels`(두 체크포인트 모두 1,638,400, `D1_VISION_MAX_PIXELS`로 override 가능)을 넘으면 그 면적으로 bicubic 축소된 뒤 LFM3-VL processor에 들어갑니다. 각 이미지와 각 Omni 클립은 요청당 한 번 인코딩되어 묶인 모든 행의 자기 placeholder에 배치되고, 이미지가 먼저, 그 다음 클립이 옵니다. 오디오는 체크포인트 자체의 16 kHz log-mel front end와 encoder입니다. 비디오와 음성 질문은 범위 밖이며 거절됩니다.
- **Model limits (400).** `multiple: true`인 choice(`d1 multiple-choice questions are not supported yet`), 텍스트 `instructions`이 없는 질문, 2~10 레벨을 벗어난 score입니다. 필요한 단일 토큰 형태가 없는 tokenizer는 upstream의 메시지로 internal error입니다. 공유 gate가 d1-2B의 오디오와 두 모델의 비디오, `multi_label`을 이미 거절합니다.
- **Parity.** mlx-vlm이 이 Linux host에서 실행되지 않으므로 수치 parity fixture는 커밋되지 않았습니다. deterministic gate는 prompt 텍스트와 토큰 id, readout 그룹, README 티켓의 묶인 id와 group id와 slot, 손으로 만든 두 질문 mask, calibration bucket을 고정하며, forward와 답변 slot은 두 bf16 체크포인트에서 `mlxcel decide`(으)로 실행해 보았습니다. upstream은 bf16이 PyTorch 레퍼런스 대비 확률을 최대 수 hundredth 움직이고 4-bit 변환은 답을 바꾼다고 보고합니다. bf16 또는 8-bit를 사용하십시오.

```bash
mlxcel decide -m models/d1-2b --state "I was charged twice. Please refund one charge." \
  --questions '{"refund": {"type": "bool", "instructions": "Is it a refund request?"}}'
mlxcel decide -m models/d1-omni-2b --audio call.wav \
  --questions '{"refund": {"type": "bool", "instructions": "Is the speaker asking for a refund?"}}'
```

## 엔드포인트

| 메서드 | 경로 | 설명 |
|--------|------|-------------|
| POST | `/v1/decisions` | state와 선택적 미디어에 대한 타입 지정 질문에 답합니다. |
| POST | `/decisions` | `/v1` 접두사가 없는 별칭입니다. |
| GET | `/v1/models` | 채팅 모델 옆에 `decision` capability를 가진 decision 모델을 나열합니다. |

`--decision-model`이 없으면 두 라우트 모두 그 플래그를 명시하는 메시지와 함께 `501 Not Implemented`로 응답합니다. decision 모델은 항상 보조(side) 모델입니다. upstream의 `--decision-model`도 채팅 모델이 아니듯, `-m`으로는 서빙되지 않습니다.

## 요청

```json
{
  "model": "optional id",
  "state": "string, any JSON value, or null",
  "questions": {
    "topic": {"type": "choice", "instructions": "Route the ticket", "criteria": ["billing", "technical", "sales"]},
    "urgent": {"type": "bool", "criteria": {"false": "can wait", "true": "needs a reply today"}},
    "severity": {"type": "score", "criteria": ["minor", "major", "critical"]},
    "tags": {"type": "multi_label", "criteria": {"refund": null, "outage": "service down"}, "threshold": 0.4}
  },
  "images": ["URL, path or data URI"],
  "videos": ["URL or path"],
  "audio": "URL, path or base64 data URI"
}
```

- `model`의 기본값은 서빙 중인 decision 모델의 id(디렉터리 이름)입니다. 다른 것을 지정하면 400입니다.
- `images`는 채팅 이미지와 같은 URL, private-address, `--media-path`, payload 한도로 가져와 디코딩됩니다.
- `videos`는 로컬 경로에 대한 `MLXCEL_VIDEO_DIR_ALLOWLIST`를 포함해 채팅 비디오 입력과 같은 resolver를 거칩니다. 요청은 최대 8개의 비디오(`MAX_DECISION_VIDEOS`, 고정 상수)를 가질 수 있으며, 그보다 많으면 `` `videos` holds <n> entries; at most 8 are allowed per request ``를 읽는 400입니다. 이 검사와 `ffmpeg` 검사(`PATH`에 `ffmpeg`가 없는 호스트는 그것을 명시하는 400을 받음)는 모두 어떤 클립이든 다운로드하기 전에 실행됩니다. 다운로드된 클립은 그것을 읽는 prediction이 끝난 뒤 decision worker가 제거하므로, 504로 타임아웃된 요청이 실행 중인 decode의 파일을 빼앗지 않으며, 호출자가 타임아웃했을 때 아직 대기열에 있던 요청은 실행되는 대신 건너뜁니다. 이 필드는 mlxcel의 추가 사항입니다. upstream의 라우트는 `images`와 `audio`만 받지만, 그 Python `predict`는 Clef가 선언하는 `videos`도 받습니다.
- `audio`는 채팅 `input_audio.data`가 받는 어떤 형태든(wav, mp3 또는 flac 바이트) 하나의 클립이며, blocking pool에서 16 kHz mono로 디코딩됩니다. 디코딩에 실패한 클립은 디코더의 메시지를 담은 400입니다. 디코딩 후 300초보다 긴 클립(`MAX_DECISION_AUDIO_SECONDS`, 채팅 오디오 계열이 선언하는 클립별 한도 중 가장 긴 값)은 `audio: audio is <n> seconds long; decision audio is limited to 300 seconds`를 읽는 400입니다. 이 한도는 환경 변수가 아닌 고정 상수입니다. 어떤 샘플이든 디코딩하기 전에 컨테이너가 선언한 길이에 대해, 그리고 resampling 전에 디코딩된 native 샘플에 대해 다시 검사됩니다. 소스 샘플레이트는 채팅 오디오 상한인 192 kHz로 제한되므로, 수 MHz 레이트를 선언한 헤더가 짧은 선언 길이를 수억 개의 디코딩된 샘플로 바꿀 수 없으며, 그런 클립은 디코더의 `source sample rate` 한도 메시지를 담은 400입니다.

### 검증

규칙은 이 순서로 실행됩니다. 각 실패는 라우트에서는 `400 invalid_request_error`, CLI에서는 같은 메시지와 함께 0이 아닌 종료 코드입니다.

| # | 규칙 | 메시지 |
|---|------|---------|
| 1 | `state`는 `images`, `videos` 또는 `audio`가 있을 때만 `null`이거나 없을 수 있습니다. | `state is required unless images or audio are given` |
| 2 | 모델이 최소 하나의 질문 타입을 선언합니다. | `This model does not support decision prediction` |
| 3 | 존재하는 모든 미디어가 모델이 선언한 미디어에 있습니다. | `This model does not support image input`(또는 `video`, `audio`) |
| 4 | `questions`는 이름에서 객체로의 비어 있지 않은 맵입니다. | `At least one named question is required`, `Questions must map names to question dictionaries` |
| 5 | `type`의 기본값은 `choice`이며 `choice`, `score`, `bool`, `multi_label`(`noul`은 `bool`의 별칭) 중 하나이고 모델이 선언한 것이어야 합니다. | `This model does not support '<type>' decisions` |
| 6 | `choice`와 `score`는 최소 2개, `multi_label`은 최소 1개의 `criteria`가 필요하며, 리스트이거나 `label -> description` 맵(설명은 `null`일 수 있음)입니다. label은 비어 있지 않고 고유해야 합니다. `score` criteria는 순서가 있는 리스트입니다. | `<type> needs at least <n> criteria`, `Decision labels must be nonempty strings`, `Decision labels must be unique`, `score criteria must be an ordered list` |
| 7 | `multi_label`의 `threshold`는 기본값이 0.5이며 [0, 1] 범위의 숫자입니다. boolean은 거절됩니다. | `threshold must be a number between zero and one` |
| 8 | `bool` criteria는 없거나, 선택적인 `false` 및 `true` 설명을 가진 맵입니다. | `bool criteria must map false and true to descriptions` |

미디어는 가져오기 전에 검증되므로 거절된 미디어는 다운로드 비용이 들지 않습니다. 모델이 스스로 정하는 한도(예를 들어 Decider의 2~255 choice 옵션)는 모델이 검사하며 마찬가지로 400으로 나타납니다.

## 응답

```json
{
  "model": "decider-2b",
  "answers": {
    "topic": {"type": "choice", "value": "billing", "probabilities": {"billing": 0.91, "technical": 0.06, "sales": 0.03}, "metadata": {"confidence": 0.91}},
    "urgent": {"type": "bool", "value": true, "probability": 0.83},
    "severity": {"type": "score", "value": 1.2, "probabilities": {"0": 0.1, "1": 0.6, "2": 0.3}, "metadata": {"legend": {"0": "minor", "1": "major", "2": "critical"}}},
    "tags": {"type": "multi_label", "value": ["refund"], "scores": {"refund": 0.72, "outage": 0.08}}
  },
  "usage": {"input_tokens": 123, "output_tokens": 0}
}
```

- `choice`: `value`는 argmax label이고, `probabilities`는 요청 순서대로 label을 키로 하며, `metadata.confidence`는 argmax 확률입니다.
- `score`: `value`는 기댓값 레벨 인덱스이고, `probabilities`는 `"0"`~`"n-1"`을 키로 하며, `metadata.legend`는 각 레벨을 그 설명에 매핑합니다.
- `bool`(`noul` 질문에 대한 답도 포함): `value`는 `probability >= 0.5`이며, `probability`는 true의 확률입니다.
- `multi_label`: `value`는 `threshold` 이상인 label을 나열하며, `scores`는 독립적이므로 합이 1일 필요가 없습니다.
- 답변은 질문 순서대로 나타납니다. 모델별 지표(certainty, level fit, action probability)는 `metadata`에만 나타나며 모델 간에 비교할 수 없습니다.
- `usage.output_tokens`는 항상 0입니다. 생성되는 토큰이 없습니다.

### 오류

| 상태 | 조건 |
|--------|------|
| 400 | 검증 규칙, 모델별 한도, 다른 체크포인트를 지정한 `model`, 가져오거나 디코딩할 수 없는 미디어. |
| 501 | 로드된 decision 모델이 없습니다. 메시지는 `--decision-model`을 명시합니다. |
| 503 | decision worker 대기열이 가득 찼습니다. |
| 504 | worker가 요청 타임아웃 안에 응답하지 않았습니다. 진행 중인 작업은 취소되지 않습니다. |
| 500 | 모델이 실패했거나, 질문된 질문들에 순서대로 답하지 않는 결과, 질문 종류에 맞지 않는 답변 타입(예를 들어 `choice` 질문에 대한 `bool` 답변), 또는 유한하지 않은 숫자를 반환했습니다. 상세는 `Decision prediction failed`이며 원인은 서버 로그에 있습니다. |

## 서버 플래그

| 플래그 | 환경 변수 | 기본값 | 효과 |
|------|-------------|---------|--------|
| `--decision-model <path or repo-id>` | `MLXCEL_DECISION_MODEL` | 미설정 | `-m`의 채팅 모델 옆에서 `/v1/decisions`로 서빙되는 decision 체크포인트이며, `-m`처럼 해석되고 자동 다운로드됩니다. 플래그가 변수보다 우선합니다. decision 모델이 아닌 체크포인트를 포함해 로드 실패는 시작 오류입니다. |

worker는 `--embedding-queue-depth`(기본값 8)와 `--embedding-request-timeout-secs`(기본값 120) 한도를 embedding 및 rerank worker와 공유합니다. `mlxcel-server`와 `mlxcel serve` 모두 이 플래그를 받습니다. 이미지 전용 서빙(`-m` 없이 `--image-model`)은 이를 거절합니다.

```bash
mlxcel-server -m models/qwen3.5-4b-4bit --decision-model <decision checkpoint> --port 8080
curl -s localhost:8080/v1/decisions -H 'content-type: application/json' -d '{
  "state": "My invoice was charged twice",
  "questions": {"topic": {"type": "choice", "criteria": ["billing", "technical", "sales"]}}
}'
```

## `mlxcel decide`

```bash
mlxcel decide -m <MODEL_OR_REPO_ID> [--state TEXT | --state-file PATH] \
  [--image PATH_OR_URL]... [--video PATH]... [--audio PATH_OR_URL] \
  (--questions JSON | --questions-file PATH)
```

이 명령은 `POST /v1/decisions` 응답 JSON을, 비ASCII 텍스트를 그대로 둔 채 보기 좋게 출력합니다. `--state`와 `--state-file`은 서로 배타적이며, `--questions`와 `--questions-file`도 마찬가지입니다. 질문은 파싱되어 규칙 4에 대해 검사되며, state도 미디어도 없는 호출은 모델이 resolve되거나 로드되기 전에 거절됩니다. 모델이 로드되면 어떤 미디어든 읽기 전에 전체 검증이 실행되므로, 모델이 선언하지 않은 미디어는 읽거나 가져오지 않고 거절됩니다. 로컬 미디어 경로는 직접 읽고, URL과 data URI는 서버의 fetcher와 한도를 거칩니다. `--models-dir`(또는 `MLXCEL_MODELS_DIR`)은 repo id가 resolve되는 저장소를 지정합니다.

## 구현 소스 맵

| 모듈 | 책임 |
|--------|----------------|
| `src/decision/mod.rs` | `QuestionKind`, `MediaKind`, `Question`, `Criteria`, `DecisionMedia`, `DecisionResult`, `DecisionError`, `DecisionModel` trait, `predict`. |
| `src/decision/validate.rs` | `validate_questions`(규칙 1~8)와 `validate_question_structure`(규칙 4). |
| `src/decision/answer.rs` | `Answer` 생성자와 답변 JSON. |
| `src/decision/loader.rs` | `DecisionKind`, `detect_decision_kind`, `load_decision_model`. |
| `src/decision/d1.rs`, `src/decision/d1_prompt.rs` | LiquidAI d1 scorer(LFM2-VL 스택 위의 trunk/branch forward)와 그 프롬프트, 옵션 코드, readout. |
| `src/decision/decider2.rs`, `decider2_prompt.rs`, `decider2_rows.rs` | Decider-2b: 로딩, `Qwen35Model::forward_prefill_hidden` 위의 batch 점수화, 질문 렌더링과 프롬프트 id, 행 계획과 답변. |
| `src/decision/laya.rs`, `laya_sequence.rs` | Laya: 로딩, batch marker forward, 행과 답변. |
| `src/decision/d1_omni/` | LiquidAI d1-omni: 로딩과 sanitize(`mod.rs`), 미디어 prefix trunk(`trunk.rs`, `src/models/lfm2_media_prefix.rs` 위), 프롬프트(`prompt.rs`), 이미지 타일링과 resize(`vision.rs`), audio tower(`audio.rs`), batching, 보정, 답변(`rows.rs`). |
| `src/decision/head_layers.rs`, `marker_head.rs` | 계열 간에 공유되는 head layer(linear, GELU, masked multi-head attention. pre-norm marker decision head, marker batching, 옵션 수 보정). |
| `src/decision/cli.rs`, `src/decision/media.rs` | `mlxcel decide` 입력 준비, 오디오 디코딩, CLI 미디어 로딩. |
| `src/server/decision_model.rs` | `DecisionModelProvider`와 `DecisionProviderError`. |
| `src/server/decision_worker.rs` | `DecisionWorkerProvider`(bounded queue, 타임아웃, panic 경계)와 시작 시 로딩. |
| `src/server/routes/decisions.rs` | `/v1/decisions`와 `/decisions`에 마운트된 `create_decisions`. |
| `src/commands/decide.rs` | `mlxcel decide` 하위 명령. |

## decision 모델 추가하기

모델 포트는 세 가지를 추가하며 그 밖의 것은 건드리지 않습니다. worker, 라우트, CLI, `/v1/models` 목록은 변경 없이 이를 인식합니다.

1. `src/decision/loader.rs`의 `DecisionKind` variant와 그 `as_str` arm.
2. `config.json`에서 체크포인트를 인식하는 `detect_decision_kind`의 감지 arm과, 체크포인트 디렉터리에서 scorer를 만드는 `construct`의 생성자 arm.
3. `DecisionModel`을 구현하는 scorer:
   - `decision_types`는 그것이 답하는 질문 종류를 나열합니다(`noul` 요청은 `QuestionKind::Bool`로 도착합니다).
   - `decision_media`는 그것이 읽는 미디어를 나열합니다. 다른 미디어를 가진 요청은 `predict`가 실행되기 전에 거절되므로, 추가 인자로 미디어를 읽는 모델도 여기에 선언해야 합니다.
   - `predict`는 공유 검증을 통과한 질문만 요청 순서대로 받으며 그 순서대로 각각에 답해야 합니다. 자체 한도(옵션 수, 레벨 수, d1-omni의 이미지 또는 오디오 배타성 같은 규칙)를 검사하고 `DecisionError::InvalidInput`으로 보고하며, 이는 400으로 나타납니다.
   - 답변은 `Answer::choice`, `Answer::score`, `Answer::bool`, `Answer::multi_label`로 만드십시오. 이들은 `confidence`, `legend`, bool `value`를 모든 모델에서 같은 방식으로 채웁니다. 모델별 지표는 이들에 전달하는 `metadata` 맵에 넣으십시오. Decider-2b는 예외입니다. upstream이 score value를 2자리로 반올림하는데 `Answer::score`는 그렇게 하지 않으므로, 그 scorer는 `Answer` 값을 직접 만듭니다.

포트의 테스트는 mlx-vlm으로 생성한 fixture에 대해 실제 체크포인트로 `decision::predict`를 통해 scorer를 실행하며(`src/decision/decider2_parity_tests.rs`와 `tests/fixtures/generate_decider2_fixture.py`가 템플릿입니다), 포트는 Decision models 아래의 표에 행을 추가합니다.
