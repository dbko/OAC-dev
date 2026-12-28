# OAC-dev · EXAONE 4.0 1.2B

`etri-omnicore`는 [EXAONE 4.0 1.2B](https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-1.2B)를 CPU와 AMD XDNA2 NPU에서 함께 실행합니다. **전체 층에서 융합 커널을 실행하려면 `build --fused`로 빌드하고 `run --layers all --fused`로 채팅하세요.** [MLIR-AIE 1.3.4](https://github.com/Xilinx/mlir-aie/releases/tag/v1.3.4)와 IRON으로 데이터 경로를 구성하고 Peano로 AIE2P 커널을 컴파일합니다.

## ETRI-OmniCore 백엔드

| 모드 | 선택한 층에서 XDNA2가 처리하는 연산 | xclbin 수 | 디코딩 시 층당 XRT 명령 |
| --- | --- | ---: | ---: |
| 기본 | 어텐션과 FFN 출력의 RMSNorm, SwiGLU | 2 | 3 |
| `--ffn` | 기본 연산과 `gate_proj`, `up_proj`, `down_proj` | 4 | 6 |
| `--fused` | `--ffn`의 모든 연산과 두 잔차 덧셈 | 1 | 1 |

임베딩, 어텐션과 그 선형 투영, Q/K 정규화, RoPE, KV 캐시, 최종 정규화, LM 헤드, 선택하지 않은 층은 PyTorch CPU에서 처리합니다.

### 단일 xclbin과 상주형 융합 커널

[MLIR-AIE 설계](oac/backends/etri_omnicore/fused.py)는 XDNA2의 8개 열과 열당 4개 코어에 반복 실행되는 워커를 배치합니다. 각 열은 출력 채널의 1/8을 담당합니다. 프롬프트 처리 시 한 열의 코어 4개가 같은 가중치를 받아 서로 다른 토큰을 처리합니다. 디코딩처럼 입력이 4개 미만이면 나머지 행을 0으로 채우고 유효한 출력만 사용합니다.

한 층의 어텐션이 끝나면 [융합 커널](oac/backends/etri_omnicore/fused.cc)이 한 번의 XRT 제출로 다음 세 단계를 실행합니다.

1. 어텐션 출력을 RMSNorm으로 정규화하고 잔차를 더합니다. 2,048개 원소를 가진 게이트·상향 투영의 가중치 행을 쌍으로 읽고, 두 투영 결과에 곧바로 SwiGLU를 적용합니다.
2. 모든 열의 SwiGLU 출력을 모아 4,096개 원소의 벡터를 만들고 하향 투영을 계산합니다.
3. 하향 투영의 전체 출력을 모아 RMSNorm을 적용하고 첫 단계에서 보관한 잔차를 더합니다.

[런타임](oac/backends/etri_omnicore/runtime.py)은 세션 동안 XRT 실행 핸들과 명령 버퍼, 입출력 버퍼, 층별로 재배열한 BF16 가중치를 재사용합니다. 가중치는 실행마다 XRT 버퍼에서 코어로 스트리밍합니다. 단계 사이에 열끼리 결과를 교환할 때는 64 KiB의 공유 메모리 버퍼를 사용합니다. NPU가 DMA로 직접 읽고 쓰므로 CPU는 중간 결과를 복사하지 않습니다.

### 설치와 빌드

Linux x86-64, Python 3.12, XRT와 `pyxrt`가 설치된 XDNA2 환경에서 실행합니다. 호스트 모델은 CPU용 PyTorch를 사용합니다.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements-exaone4.txt
source /opt/xilinx/xrt/setup.sh
python -m oac.exaone4 build --fused
```

`--fused`는 `build/exaone4/fused/`에 `design.mlir`, `design.xclbin`, `insts.bin` 한 세트를 만듭니다. 기본 빌드는 `rmsnorm`과 `swiglu`를 개별 빌드하고, `--ffn`은 `gemv_2048`과 `gemv_4096`을 추가합니다. 빌드와 실행에서 같은 모드를 선택하세요. 중간 표현만 확인하려면 `python -m oac.exaone4 build --fused --emit mlir -o build/ir`를 실행합니다.

> Peano 21 배포 휠의 파일명은 `py3-none`이고 내부 태그는 `cp310`입니다. 이 차이로 Python 3.12에서 `uv pip check`가 플랫폼 불일치를 보고합니다. 이 프로젝트는 휠에 들어 있는 `clang++` 실행 파일을 사용하며, 아래 실기기 테스트로 컴파일과 실행을 확인했습니다.

### 채팅

`EXAONE4_MODEL` 또는 `--model`로 모델과 토크나이저가 있는 로컬 체크포인트 디렉터리를 지정합니다. 실행 중 가중치를 다운로드하지 않습니다.

```bash
export EXAONE4_MODEL=/path/to/EXAONE-4.0-1.2B
export OMP_NUM_THREADS=8
python -m oac.exaone4 run --layers all --fused
```

질문을 입력하면 답변이 생성되는 대로 표시됩니다. 모델과 NPU 가중치 버퍼는 세션 내에서 재사용합니다. 각 질문을 처리할 때 이전 문답도 입력에 포함하므로 대화가 길어지면 첫 토큰까지 더 오래 걸릴 수 있습니다.

```text
나> 대한민국의 수도는 어디인가요?
EXAONE> 대한민국의 수도는 서울입니다.
나> 그럼 일본은요?
EXAONE> 일본의 수도는 도쿄입니다.
나> /exit
```

- `/reset`은 대화 기록을 지웁니다. `/exit`, `/quit`, Ctrl+D로 종료합니다.
- `--prompt '질문'`을 지정하면 답변만 출력하고 종료합니다. 답변당 생성 한도는 기본 256토큰이며 `--max-new-tokens`로 조절합니다.
- `-v` 또는 `--verbose`를 켜면 답변마다 통계를 한 줄의 JSON으로 표준 오류에 기록합니다. 표준 출력에는 통계가 섞이지 않습니다.

```bash
# 한 번만 질문하고, 답변과 별도로 속도 및 하드웨어 완료 건수 확인
python -m oac.exaone4 run --layers all --fused --verify-npu --verbose \
    --prompt '대한민국의 수도는 어디인가요?'
```

### 실행 옵션

- `--layers`는 적용할 층을 선택합니다. 기본값은 첫 층인 `0`이며 `0,1`이나 `all`도 가능합니다. 가중치용 XRT 버퍼는 `--ffn`에서 층당 48 MiB, `--fused`에서 두 정규화 가중치를 포함해 층당 48 MiB + 64 KiB입니다. 전체 30개 층의 융합 가중치는 약 1,442 MiB입니다.
- `--verify-npu`는 생성 전후 `xrt-smi examine -r aie-partitions`에서 현재 PID의 제출·완료 횟수와 오류 수를 읽습니다. 완료 건수가 0이거나, 제출·완료 건수가 프로그램의 XRT 호출 수와 다르거나, 오류가 있으면 실패합니다.
- `--compare`는 원본 PyTorch 모델로 프롬프트를 한 번 더 처리해 첫 생성 단계의 로짓 코사인 유사도, 상대 L2 오차, 최상위 토큰 ID를 비교합니다. NPU 사용 여부만 확인할 때는 생략하세요.
- CPU 실행은 `--backend torch`로 선택합니다. XDNA2 실행 중 오류가 발생하면 해당 오류를 반환합니다.

### 토큰 생성 속도

`--verbose`에서 `decode_tps`는 첫 토큰이 생성된 시점부터 마지막 토큰까지의 속도입니다. 첫 토큰을 제외한 토큰 수를 그 구간의 초 단위 시간으로 나눕니다. 한 토큰만 생성하면 `null`입니다. `tps`는 프롬프트 처리까지 포함한 `generate()` 전체 시간 기준입니다. `ttft_ms`는 첫 토큰 생성까지 걸린 시간입니다. 토큰 수는 생성된 종료 토큰도 포함합니다.

ODROID-H6에서 CPU 스레드 8개, BF16, 스트리밍 채팅, 입력 32토큰, 출력 64토큰으로 측정했습니다. 모드별로 한 번 예열한 뒤 세 번 측정한 중앙값입니다. 모델 로드, 가중치 준비, XRT 카운터 조회는 제외했습니다.

| 실행 모드 | 디코딩 TPS | 전체 TPS | 첫 토큰까지 | 답변당 XRT 완료 |
| --- | ---: | ---: | ---: | ---: |
| `--backend torch` | 12.72 | 11.39 | 0.67초 | 해당 없음 |
| `--layers all` | 7.81 | 6.88 | 1.22초 | 8,550 |
| `--layers all --ffn` | 7.53 | 6.09 | 2.12초 | 17,100 |
| **`--layers all --fused`** | **13.64** | **11.67** | **0.87초** | **2,130** |

이 입력에서 `--fused`는 `--ffn` 대비 디코딩이 1.81배, 전체 생성이 1.92배 빨랐습니다. 네 번 모두 두 모드의 출력 텍스트가 같았습니다. 융합 모드는 프롬프트 32토큰을 8번에 처리하고, 첫 토큰 이후 63번 디코딩하므로 30개 층에서 총 `(8 + 63) × 30 = 2,130`건을 제출합니다. 첫 토큰은 CPU 단독 실행이 더 빨랐습니다.

다음 명령은 같은 질문을 네 번 반복합니다. 각 질문 사이에 대화 기록을 지워 입력 길이를 맞춥니다. 개별 커널과 비교하려면 `build --ffn`으로 별도 빌드한 뒤 실행 옵션을 `--ffn`으로 바꾸세요.

```bash
for i in 1 2 3 4; do
    printf '%s\n' '1부터 100까지 숫자를 쉼표로 구분해서 순서대로 적어 주세요.' '/reset'
done | python -m oac.exaone4 run --layers all --fused --verify-npu \
    --max-new-tokens 64 --verbose
```

### NPU 활동 확인

기본 연산은 한 열에서 짧게 실행되므로 사용률 표본이 0%인 구간이 생깁니다. `--verify-npu --verbose`로 실행하면 `xrt_smi.completed`에 해당 프로세스가 이번 답변에서 완료한 하드웨어 명령 수가 표시됩니다. `npu_calls`는 연산별 성공 건수이며 `xrt_submit_wait_ms`는 호스트가 명령을 제출하고 완료를 기다린 시간입니다.

ODROID-H6에서 “대한민국의 수도는 어디인가요?”를 사용해 각 모드를 한 번씩 실행한 결과입니다. `generate_ms`는 모델 로드와 가중치 준비를 제외합니다. NPU 활동은 SMU의 열별 지표를 100ms 간격으로 읽은 최댓값입니다.

| 실행 모드 | XRT 완료 | NPU 열별 최대 활동 | 생성 시간 |
| --- | ---: | --- | ---: |
| PyTorch CPU | 해당 없음 | 8개 열 모두 0% | 1.21초 |
| `--layers all` | 2,430 | 첫 열 8%, 나머지 0% | 1.89초 |
| `--layers all --ffn` | 4,860 | 8개 열 각각 43% | 2.69초 |
| `--layers all --fused` | 360 | 8개 열 각각 20% | 1.26초 |

네 경로 모두 “대한민국의 수도는 서울입니다.”를 생성했습니다. `--fused`의 첫 가중치 준비에 0.66초가 추가로 걸렸습니다. 별도 `--compare` 실행에서 융합 커널의 첫 토큰 로짓은 PyTorch와 최상위 토큰이 같았고 코사인 유사도는 0.99967, 상대 L2 오차는 0.02551이었습니다. 다른 입력에서는 BF16 반올림과 SiLU 근사로 생성 결과가 달라질 수 있습니다.

### 구현과 검증

- [데이터 경로와 커널](oac/backends/etri_omnicore/)은 [FastFlow SDK](https://github.com/ROCm/FastFlow-SDK/tree/168984329f0888bce50dc21abd400b37862e7188)의 [가중 행 연산](https://github.com/amd/IRON/blob/b7e8ea91eaad163c01fbc93e9253eb66163d4fce/iron/common/elementwise.py)과 [SwiGLU](https://github.com/Xilinx/mlir-aie/blob/e5a3fa14879d2049295e2baff02fcc6a82697e73/aie_kernels/activation/swiglu.cc)를 참고했습니다. [BF16 연산 코드](oac/backends/etri_omnicore/bf16.h)는 개별 커널과 융합 커널이 공유합니다.
- [모델 어댑터](oac/exaone4/model.py)의 `offload(model, backend, layers)`는 선택한 모듈을 일시적으로 교체하고, 예외가 발생해도 원래 모듈을 복원합니다. `model.eval()`과 `torch.inference_mode()`에서 사용합니다.

```bash
# 실기기 없이 MLIR과 모델 어댑터 검증
python -m unittest discover -s tests -v

# XDNA2에서 커널 수치 오차와 실제 모델의 로짓, XRT 하드웨어 완료 건수 검증
OAC_TEST_NPU=1 EXAONE4_MODEL="$EXAONE4_MODEL" python -m unittest discover -s tests -v
```

## 기본 DMA 템플릿

커널 연산 없이 호스트에서 보낸 `i32` 원소 4,096개를 256개씩 나눠 메모리 타일을 거쳐 그대로 돌려보냅니다. 이 예제만 사용할 때는 별도 가상환경에서 `requirements.txt`만 설치하면 됩니다.

### MLIR 생성

Linux x86-64, Python 3.12, `uv` 기준입니다. 이 단계는 NPU와 XRT 없이 실행할 수 있습니다.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt

python -m oac examples/passthrough.toml
aie-opt build/mlir/design.mlir -o /dev/null
python -m unittest discover -s tests -v
```

### XRT 빌드와 실기기 검증

빌드에는 XRT의 `xclbinutil`이 필요합니다. 실기기 테스트에는 NPU2와 Python 3.12용 `pyxrt`도 필요합니다.

```bash
source /opt/xilinx/xrt/setup.sh
python -m oac examples/passthrough.toml --emit xclbin
OAC_TEST_NPU=1 python -m unittest discover -s tests -v
```

`build/xclbin/`에 `design.mlir`, `design.xclbin`, `insts.bin`이 생성됩니다. `-o 경로`로 출력 디렉터리를 지정할 수 있습니다. 실기기 테스트는 임시 디렉터리에 다시 빌드한 뒤 난수 입력과 NPU 출력을 원소별로 비교합니다.

### 템플릿 수정

[examples/passthrough.toml](examples/passthrough.toml)에서 타깃과 전송 단위를 바꿀 수 있습니다. 두 타깃 모두 AIE 배열의 한 열을 사용합니다.

| 설정 | 의미 | 예제 값 |
| --- | --- | --- |
| `target` | 기기 계열 (`npu1` 또는 `npu2`) | `npu2` |
| `dtype` | 원소 자료형 (`i8`, `i16`, `i32`, `bf16`, `f32`) | `i32` |
| `elements` | 호스트 버퍼 하나의 전체 원소 수 | `4096` |
| `tile_elements` | FIFO 객체 하나의 원소 수 | `256` |

`elements`는 `tile_elements`의 배수여야 하며 FIFO 객체 하나의 크기는 4바이트 단위여야 합니다.

연산을 추가할 때는 [oac/design.py](oac/design.py)의 `inputs.cons().forward(...)` 자리에 출력용 `ObjectFifo`와 `Worker`를 연결하고, `runtime.sequence` 안에서 `runtime.start(worker)`를 호출합니다. 컴파일 옵션과 결과 파일 처리는 [oac/compiler.py](oac/compiler.py)에 분리했습니다.


### Collaborators
본 프로젝트는 ETRI OAC 구성원들과 함께 개발하고 있습니다. 온디바이스 AI 실행 환경과 NPU 가속 기술을 함께 연구하고 개선해 나가고 있습니다.
- @JinseKwon
- @YoojinLim
- @kylin-1q84
- @sihyeong
- @leejaymin
- @gihwan-kim
- @dbko
