# 3D 비전 딥러닝: CMU 16-825 기반 비공식 독학 가이드

PyTorch와 2D 딥러닝을 아는 독자가 3D 비전으로 넘어갈 때 읽는 책입니다. CMU 16-825의 핵심 주제를 바탕으로 3D 표현과 카메라 기하, NeRF와 3D 가우시안 스플래팅, 다중 시점 복원, 3D 생성과 점군 학습을 다룹니다. 순수 PyTorch로 핵심 연산을 실습하고, 일부 렌더링 예제에는 PyTorch3D를 사용합니다. Fall 2026 과제의 다중 시점 트랜스포머는 작은 CPU 예제로 구조를 확인하고, 전체 데이터 학습은 공식 과제 자료를 따릅니다.

> **판본 및 비제휴 고지**
> - **비제휴 고지:** 본 프로젝트는 공개된 CMU 16-825 강의 커리큘럼에서 영감을 받아 독자적으로 작성된 한국어 학습서이며, CMU의 공식 출판물이나 제휴 교재가 아닙니다.
> - **강의·과제 기준 판본:** 이론 본문은 **2025–2026 강의 커리큘럼**(LVSM, VGGT, $\pi^3$, Depth Anything 3 등 최신 피드포워드 다중 시점 기하 포함)을 반영합니다. 실습 장은 **Assignment 0**(환경·웹페이지 설정)부터 **Assignment 5**까지 수록하며, 특히 **Assignment 3**(Fall 2026: NeRF·3DGS / Spring 2025: NeRF·VolSDF)과 **Assignment 4**(Fall 2026: Multi-View Transformers `mini-LVSM`·`mini-VGGT` / Spring 2025: 3DGS·SDS)는 두 판본 트랙을 함께 안내합니다.

---

## 디렉터리 구조

```text
l43dv/
├── index.adoc                                      # 전체 도서 마스터 AsciiDoc
├── docinfo.html                                    # PDF/인쇄용 CJK·페이지 나누기 스타일
├── CONVENTIONS.md                                  # 집필·용어·AsciiDoc·울트라 러닝 규약
├── LICENSE                                         # 이중 라이선스 (본문 CC BY-NC-SA 4.0 / 코드 MIT)
├── 00-preface.adoc                                 # 머리말 & 울트라 러닝 학습법 가이드
├── 00b-setup-and-math-warmup.adoc                  # 실습 환경 구축 & 3D 수학·PyTorch 워밍업
├── 01-introduction-to-3d-vision.adoc               # 1장: 3D 비전이란 무엇인가? (L01)
├── 02-3d-representations.adoc                      # 2장: 3D 표현의 세계 (L02–L03)
├── 03-camera-geometry-and-rendering.adoc           # 3장: 카메라 기하학과 영상 형성 (L04)
├── L1-assignment-1-pytorch3d-rendering.adoc        # [실습 1] PyTorch3D 렌더링 기초 (A1)
├── 04-single-view-3d.adoc                          # 4장: 단일 이미지 3D 복원 (L05–L06)
├── 05-implicit-and-articulated-3d.adoc             # 5장: 암시적 단일 시점 & 관절형 3D (L07b–L08)
├── L2-assignment-2-single-view-to-3d.adoc          # [실습 2] Single-View to 3D (A2)
├── 06-volume-rendering-and-nerf.adoc               # 6장: 볼륨 렌더링과 NeRF (L09–L10)
├── 07-neural-surfaces-and-3dgs.adoc                # 7장: 암시적 표면 & 3DGS (L11–L12)
├── L3-assignment-3-nerf.adoc                       # [실습 3] 볼륨 렌더링, NeRF, VolSDF & 3DGS (A3)
├── 08-relightable-and-dynamic-4d.adoc              # 8장: 재조명 3D & 동적 4D (L13–L14)
├── 09-multi-view-synthesis-and-reconstruction.adoc # 9장: 다중 시점 합성 & 복원 (L15–L16, LVSM·VGGT)
├── 10-generative-3d.adoc                           # 10장: 3D 생성 모델 & SDS (L17–L18)
├── L4-assignment-4-3dgs-and-sds.adoc               # [실습 4] 3DGS·SDS & Multi-View Transformers (A4)
├── 11-point-cloud-deep-learning.adoc               # 11장: 포인트 클라우드 딥러닝 (L19, L21)
├── L5-assignment-5-point-cloud-learning.adoc       # [실습 5] PointNet 분류·분할·강건성 (A5)
├── 12-mesh-deep-learning-and-future.adoc           # 12장: 메쉬 딥러닝과 3D 비전의 미래 (L22–L23)
├── A0-lecture-mapping-and-conventions.adoc         # 부록 A: 원전 강의·과제 대응표 및 규약
├── A1-exercise-solutions.adoc                      # 부록 B: 주요 연습문제 해답 및 참고문헌
├── A2-ultralearning-playbook.adoc                  # 부록 C: 울트라 러닝 실천 플레이북
├── images/                                         # 고해상도 개념·실험 그림 모음
└── examples/                                       # 실행 가능한 PyTorch/NumPy 검증 코드 & 과제 드릴
    ├── mug_case_study/                             # 통합 미니 프로젝트 (머그컵 파이프라인)
    ├── assignments/                                # Assignment 1–5 핵심 수학·텐서 자동 검증 드릴
    └── test_book_listings.py                       # AsciiDoc 코드 리스팅 & HTML 린트 검증기
```

---

## 책 검증 방법 (HTML)

```bash
# 1) HTML 빌드 (MathJax 수식 렌더링 지원, 경고 0건 강제)
asciidoctor --failure-level=WARN -a docinfo=shared index.adoc -o index.html

# 2) HTML 마크업·수식 누수 자동 린트 및 Python 코드 구문 검증
python3 examples/test_book_listings.py --lint-html index.html
```

PDF는 상위 [open-publishing-workspace](https://github.com/y30n9ju1v/open-publishing-workspace)의 통합 `asciidoc-typst` 파이프라인에서 생성합니다.

---

## 실습 환경 설치 및 자동 검증

PyTorch3D 공식 호환 범위에 맞춰 `torch>=2.1.0,<=2.4.1`과 Python 3.10/3.11을 권장합니다. macOS(Apple Silicon)나 로컬 CUDA 충돌로 PyTorch3D 소스 빌드가 어려운 경우에도 1) `requirements.txt`만으로 본서 순수 PyTorch 리스팅과 자동 검증 드릴(`verify_all_drills.py`, `run_mug_pipeline.py`)을 CPU에서 즉시 실행하고, PyTorch3D 풀 렌더링만 Google Colab에서 병행할 수 있습니다.

```bash
python3 -m venv .venv
source .venv/bin/activate

# 1) 핵심 드릴 및 순수 PyTorch 리스팅 실행 환경
python -m pip install -r requirements.txt

# 2) (선택) PyTorch3D 전체 렌더링 실습 환경 (Linux CUDA / Colab)
python -m pip install -r requirements-pytorch3d.txt
python -m pip install "git+https://github.com/facebookresearch/pytorch3d.git@stable"

# 3) 전체 코드 검증 및 드릴 실행
python examples/test_book_listings.py --run
python examples/assignments/verify_all_drills.py
python examples/mug_case_study/run_mug_pipeline.py
```

---

## 라이선스 및 정오표

- **본문 및 자체 제작 그림:** CC BY-NC-SA 4.0 ([LICENSE](LICENSE))
- **예제 코드 및 검증 스크립트:** MIT License ([examples/LICENSE](examples/LICENSE))
- **오류 제보 및 정오표:** https://github.com/y30n9ju1v/Learning-for-3D-Vision/issues
