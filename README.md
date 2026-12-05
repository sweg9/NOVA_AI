# NOVA_AI

NOVA의 인식과 확인을 담당합니다. Nitro Enclave가 실행하는 `ai_engine` 패키지와, 그 모델을 오프라인에서 학습하고 평가하는 스크립트가 들어 있습니다. 시스템의 모든 부분은 실행 위치별로 [NOVA](https://github.com/sweg9/NOVA)에도 모여 있습니다: `training/`.

## 프로젝트 구조

```text
NOVA_AI/
├── ai_engine/          # enclave가 호출하는 Engine (pip install .); enclave 테스트용 FakeEngine
├── detector/           # FR-01: YOLO11n 조작부 검출기: 데이터셋 구성, 학습, 최종 테스트
├── state/              # 스위치 켜짐/꺼짐 분류기 (YOLO11n-cls)
├── linker/             # FR-02: 조작부가 어떤 기기를 움직이는지 (prior.json), 그리고 실행 시뮬레이터
├── effect_check/       # FR-08: 전후 비교 확인 (밝기 측정, 학습된 MobileNet)
├── lights/             # 데모 방의 천장 조명 검출기, hard negative로 학습
├── synthetic/          # 학습용 스위치 패널 Blender 렌더
├── demo/               # 브라우저 카메라 데모와 녹화한 방 둘러보기 영상
├── reports/            # 모델 카드와 점수
├── tests/              # FR-01, FR-02, Engine 테스트, 모델 파일이나 집 사진 없이 실행
├── settings.yaml       # 모든 수치와 경로 (C-12); 스크립트에서는 settings.py가 읽음
└── skills/             # harness, git submodule
```

가중치는 `models/`에 두며 git에서 제외됩니다. 학습된 가중치는 `models-lfs` 브랜치에 있습니다. 사진은 비공개 [dataset](https://github.com/sweg9/dataset) 저장소에 있으며, 이 저장소 옆에 체크아웃해 둡니다.

## enclave용 인터페이스

`NOVA_backend`의 enclave 프로그램(`src/backend/enclave/`)이 이 패키지를 import하고, 하나의 `ai_engine.Engine` 객체를 통해 호출합니다. hub와 server는 이 패키지를 import하지 않습니다. enclave는 시작할 때 vsock으로 설정을 받으므로, 어떤 이미지에도 설정이 들어 있지 않습니다. 호출 목록, 결과, 필요한 설정은 위키에 있습니다: [ai-engine 인터페이스](https://sweg9.github.io/NOVA_document/api/ai-engine).

```python
import yaml
from ai_engine import Engine

engine = Engine.load(yaml.safe_load(settings_text))   # enclave는 settings_text를 vsock으로 받음
controls = engine.detect_controls(frame)              # frame: uint8 BGR 배열
guesses = engine.link_guess(controls, "living_room")
```

| 호출 | 현재 상태 |
|---|---|
| `detect_controls`, `link_guess`, `is_clear`, `measure_change`, `find_people`, `plan_press` | 동작합니다. `detect_controls`와 `find_people`은 `models/`(git에서 제외)에 가중치가 있어야 하며, 없으면 `EngineError`를 발생시킵니다. 따라서 모델이 없는 상황이 "아무것도 없음"으로 읽히지 않습니다 |
| `check_effect` | `light`는 밝기 측정을 사용합니다(조명 영역, 두 번째 확인으로 전체 프레임). `fan`은 `check.fan` 임곗값을 측정하기 전까지 `unsure`로 답합니다. `check.learned: true`이면 학습된 MobileNet 확인(`paths.effect_weights`)이 조명의 주 확인이 됩니다 |
| `detect_devices` | 데모 방의 천장 조명 검출기(`models-lfs` 브랜치의 `models/light-yolo11n-hn2.pt`)이며, 클래스 `ceiling_light`는 `devices.types`를 통해 `light`로 이름 붙습니다 |
| `read_state` | 벽 스위치용 YOLO11n-cls(`models/state-yolo11n-cls.pt`, `state/train.py`로 학습)입니다. 다른 종류는 `unknown`으로 남습니다 |
| `refind_control` | 종류와 위치로 찾습니다: 같은 종류이면서 중심이 최대 `refind.max_shift`만큼 이동한 것입니다. 이미지 지문은 없습니다(DINOv2는 2026-12-03에 제외됨) |

`ai_engine.testing.FakeEngine`은 enclave 프로그램의 테스트를 위해 스크립트대로 답합니다. 패키지는 `pip install .`로 단독 설치됩니다(YOLO가 필요하면 `[models]` 추가). `python -m pytest`는 모델 파일 없이 테스트를 실행합니다.

## Skills와 표준

`skills/`는 [harness](https://github.com/sweg9/harness) 저장소의 git submodule이며, 팀이 공유하는 표준과 skill을 담고 있습니다.

```bash
git clone --recurse-submodules <this repo>
git submodule update --init            # 이미 클론한 저장소에서
git submodule update --remote skills   # 최신 skills로 이동한 뒤 커밋
```

## 모델

조작부 검출기(YOLO11n), 조명 검출기, 연결 추정, 전후 효과 확인이 있으며, 카메라 데모가 함께 있습니다(FR-01, FR-02).

| 모델 | 카드 |
|---|---|
| 조작부 검출기, 사용 중 (`paths.detector_weights`) | [reports/yolo11n-640-touch2x.md](reports/yolo11n-640-touch2x.md) |
| 조작부 검출기, 이전 버전 | [reports/yolo11n-640-synth.md](reports/yolo11n-640-synth.md) |
| 천장 조명 검출기 | [reports/light-yolo11n-hn2.md](reports/light-yolo11n-hn2.md) |

```bash
pip install -r requirements.txt                 # Python 3.11
python detector/build_yolo.py                   # ../dataset과 ../synthetic/evidence 필요; ../synthetic/demo를 렌더링
python detector/train.py
python linker/linker.py --fit --eval
python effect_check/learned.py --train --eval
python linker/sim.py --checker learned --only syn-e41 syn-e42
python demo/server.py                           # http://localhost:8000, Chrome에서 카메라 사용
python -m pytest tests                          # FR-01, FR-02 테스트, 집 사진 불필요
python detector/eval_test.py NAME WEIGHTS       # 선택한 모델의 최종 테스트 점수 (한 번만)
python demo/video_run.py VIDEO.MOV OUT_DIR      # 녹화한 방 둘러보기 영상을 데모 파이프라인에 통과
```

조명 검출기(`lights/train/`). 프레임과 라벨은 저장소 밖의 `paths.light_work`에 둡니다(C-05):

```bash
python lights/train/label_frames.py extract VIDEO...
python lights/train/finalize.py boxes && python lights/train/finalize.py write
python lights/train/train_light.py train
python lights/train/hard_neg.py write --v2 && python lights/train/hard_neg.py train --v2
python lights/train/hard_neg.py compare 0.4 --v2
```

설정은 `settings.yaml`에 있습니다(C-12). 가중치는 `models/`에 두며 git에서 제외됩니다.
합성 렌더: Blender 5.2로 `synthetic/run_par.sh`를 실행합니다.

### 데모 침실 세트 (각자의 컴퓨터에서 렌더링)

데모 방의 합성 사진입니다. 모든 장면은 침실이고, 모든 키는 천장 조명
(`bedroom_ceiling_light`, `bedroom_ceiling_light_2`)을 움직이며, 대부분의 플레이트는 조명이 꺼져 있을 때
표시등이 켜지는 평면 터치 패널이고, 근접 촬영이 많습니다. 시드 61-70, 약 300장입니다.

이미지는 git에 없습니다(C-05). `python detector/build_yolo.py`는 빌드 전에 없는 시드 폴더를
`../synthetic/demo`에 렌더링하므로, Blender 4.5 이상만 있으면 됩니다:

```bash
export BLENDER=/path/to/blender                # 또는 settings.yaml에서 synthetic.blender 설정
python synthetic/render.py                     # 선택: 세트만 따로 렌더링 (약 30분)
python detector/build_yolo.py --no-render      # 데모 세트 없이 빌드
```

같은 시드는 어느 컴퓨터에서든 같은 장면과 라벨을 만듭니다. 시드, 장면 수, 플래그는
`settings.yaml`의 `synthetic` 아래에 있습니다.
