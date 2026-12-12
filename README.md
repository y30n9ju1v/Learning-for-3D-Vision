# 입문자를 위한 친절한 3D 비전 딥러닝 (CMU 16-825 울트라 러닝 가이드)

카네기 멜런 대학교(CMU) Shubham Tulsiani 교수의 공개 강좌 **CMU 16-825: Learning for 3D Vision** 강의 슬라이드(L01–L23)와 **PyTorch3D 기반 실습 과제 5개(Assignment 1–5)**를 결합해, 입문자가 이론과 구현을 **울트라 러닝(Ultralearning)** 기법으로 완주할 수 있도록 구성한 한국어 AsciiDoc(`.adoc`) 도서 프로젝트입니다.

> **비제휴 고지**: 본 프로젝트는 공개된 CMU 16-825 강의 자료의 학술적 흐름과 과제 주제에서 영감을 받아 독자적으로 작성된 한국어 학습서이며, CMU의 공식 출판물이나 제휴 교재가 아닙니다.

---

## 디렉터리 구조

```text
l43dv/
├── index.adoc                                   # 전체 도서 마스터 AsciiDoc
├── CONVENTIONS.md                               # 집필·용어·AsciiDoc·울트라 러닝 규약
├── 00-preface.adoc                              # 머리말 & 울트라 러닝 학습법 가이드
├── 01-introduction-to-3d-vision.adoc            # 1장: 3D 비전이란 무엇인가? (L01)
├── 02-3d-representations.adoc                   # 2장: 3D 표현의 세계 (L02–L03)
├── 03-camera-geometry-and-rendering.adoc        # 3장: 카메라 기하학과 영상 형성 (L04)
├── L1-assignment-1-pytorch3d-rendering.adoc     # 실습 1: PyTorch3D 렌더링 기초 (A1)
├── 04-single-view-3d.adoc                       # 4장: 단일 이미지 3D 복원 (L05–L06)
├── 05-implicit-and-articulated-3d.adoc          # 5장: 암시적 단일 시점 & 관절형 3D (L07b–L08)
├── L2-assignment-2-single-view-to-3d.adoc       # 실습 2: Single-View to 3D (A2)
├── 06-volume-rendering-and-nerf.adoc            # 6장: 볼륨 렌더링과 NeRF (L09–L10)
├── L3-assignment-3-nerf.adoc                    # 실습 3: Volume Rendering, NeRF & VolSDF (A3)
├── 07-neural-surfaces-and-3dgs.adoc             # 7장: 암시적 표면 & 3DGS (L11–L12)
├── 08-relightable-and-dynamic-4d.adoc           # 8장: 재조명 3D & 동적 4D (L13–L14)
├── 09-multi-view-synthesis-and-reconstruction.adoc # 9장: 다중 시점 합성 & 복원 (L15–L16)
├── 10-generative-3d.adoc                        # 10장: 3D 생성 모델 & SDS (L17–L18)
├── L4-assignment-4-3dgs-and-sds.adoc            # 실습 4: 3DGS & SDS 구현 (A4)
├── 11-point-cloud-deep-learning.adoc            # 11장: 포인트 클라우드 딥러닝 (L19, L21)
├── L5-assignment-5-point-cloud-learning.adoc    # 실습 5: PointNet 분류·분할·강건성 (A5)
├── 12-mesh-deep-learning-and-future.adoc        # 12장: 메쉬 딥러닝과 3D 비전의 미래 (L22–L23)
├── A0-lecture-mapping-and-conventions.adoc      # 부록 A: 원전 강의·과제 대응표 및 규약
├── A1-exercise-solutions.adoc                   # 부록 B: 주요 연습문제 해답 및 힌트
├── A2-ultralearning-playbook.adoc               # 부록 C: 울트라 러닝 실천 플레이북
├── images/                                      # 고해상도 개념·실험 그림 모음
└── examples/                                    # 실행 가능한 PyTorch/NumPy 검증 코드 & 과제 드릴
    ├── mug_case_study/                          # 통합 미니 프로젝트 (머그컵 파이프라인)
    ├── assignments/                             # Assignment 1–5 핵심 수학·텐서 자동 검증 드릴
    └── test_book_listings.py                    # 본문 코드 리스팅 검증 도구
```

---

## 책 빌드 방법 (HTML / PDF)

```bash
# HTML 빌드 (MathJax 수식 렌더링 지원)
asciidoctor index.adoc -o index.html

# PDF 빌드 (asciidoctor-pdf 설치 시)
asciidoctor-pdf index.adoc -o book.pdf
```

---

## 실습 코드 및 울트라 러닝 드릴 실행

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# 1) 통합 머그컵 파이프라인 실행 (NumPy 전용, CPU 1초 이내)
python examples/mug_case_study/run_mug_pipeline.py

# 2) CMU 16-825 Assignment 1–5 핵심 드릴 자동 검증 실행
python examples/assignments/verify_all_drills.py
```
