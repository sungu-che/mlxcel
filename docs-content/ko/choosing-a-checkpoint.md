# 체크포인트 선택

mlxcel에는 체크포인트 **디렉터리** 또는 Hugging Face **리포지토리 ID**를 넘깁니다.
예를 들어 [mlx-community/Qwen3-0.6B-4bit](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit)에는
모델 설정, 토크나이저, MLX SafeTensors 가중치가 들어 있습니다.
익스포트를 고르기 전에 [지원 모델](supported-models.md)을 확인하십시오.
`.safetensors` 확장자만으로 호환성이 보장되지는 않습니다.

## 메모리 확인과 모델 실행

다운로드하기 전에 모델 페이지의 가중치 파일 크기와 사용 가능한 메모리를 비교하십시오.
예를 들어 [위의 Qwen3 익스포트](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/tree/main)의
가중치는 약 320 MiB입니다. 샤딩된 모델이라면 모든 샤드를 합산하십시오.
컨텍스트 길이에 따라 커지는 KV 캐시와 임시 버퍼를 위한 여유도 남겨 두십시오.

더 정확한 추정치를 원하면 로컬 디렉터리나 캐시된 모델을 사용하십시오.
`inspect --json`은 오프라인으로 동작하며, 없는 리포지토리를 가져오지 않습니다.
이미 모델이 있다면 다운로드 줄은 건너뛰십시오.

```bash
model=mlx-community/Qwen3-0.6B-4bit
mlxcel download "$model"
mlxcel inspect --json -m "$model" --max-tokens 4096
```

종료 상태가 아니라 `fits`를 확인하십시오. `total_bytes`를
`budget_bytes`와 비교하고, `weights_bytes`와 `kv_bytes_total`로 가중치와
캐시가 각각 얼마나 차지하는지 확인하십시오. 추정치가 너무 크면 더 작은
체크포인트를 시도하거나 더 짧은 컨텍스트로 추정하십시오. 4,096 토큰에서
맞는다고 해서 더 긴 대화에서도 보장되는 것은 아닙니다. 맞는다면 짧은
프롬프트로 시도해 보십시오. Qwen3는 답을 출력하기 전에 출력 예산의 일부를
추론에 사용할 수 있으므로 출력 토큰 수를 넉넉히 잡으십시오.

```bash
mlxcel run "$model" -p "What is the capital of France?" -n 512
```

## GGUF밖에 없는 경우

mlxcel은 GGUF 파일을 읽거나 변환하거나 재조립할 수 없습니다. 같은 모델,
크기, 인스트럭션 튜닝 변형을 [mlx-community](https://huggingface.co/mlx-community)
나 게시자의 MLX 익스포트에서 찾으십시오. 익스포트가 없다면
[MLX-LM](https://github.com/ml-explore/mlx-lm)이 원본 텍스트 모델을
지원하는지 확인하십시오. MLX-LM이 설치된 머신에서 GGUF 파일이 아니라
**원본** 가중치를 변환하십시오.

```bash
mlx_lm.convert --hf-path Qwen/Qwen3-0.6B --mlx-path ./qwen3-mlx -q --q-bits 4
mlxcel inspect --json -m ./qwen3-mlx --max-tokens 4096
```

원본 가중치를 구할 수 없다면 다른 체크포인트를 선택하거나 GGUF를 직접
읽는 런타임을 사용하십시오.