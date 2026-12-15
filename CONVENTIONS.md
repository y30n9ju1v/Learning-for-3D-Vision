# 『입문자를 위한 친절한 3D 비전 딥러닝 (CMU 16-825 울트라 러닝 가이드)』 집필 및 AsciiDoc 규약

이 문서는 CMU 16-825 *Learning for 3D Vision* 공개 강의 슬라이드(L01–L23)와 PyTorch3D 기반 실습 과제(Assignment 0–5)를 **이론과 실습이 결합된 울트라 러닝(Ultralearning) 기반 한국어 AsciiDoc(`.adoc`) 도서**로 구성·관리하기 위한 표준 지침입니다. 폴더 구조와 AsciiDoc 문법 체계는 본 저장소의 표준 기술서 출판 규약을 따릅니다.

---

## 1. 문체와 어조 (Tone & Register)

- **기본 문체**: 친절하고 명쾌하며 신뢰감을 주는 기술서 **하십시오체(`~합니다`, `~습니다`, `~살펴보겠습니다`)**를 사용합니다.
- **3단 깊이 계약 (3-Step Depth Contract)**:
  1. **직관적 설명 및 기초 전제**: 일상 비유와 실패 사례로 문제의식을 먼저 잡습니다.
  2. **엄밀한 수식 유도**: 핵심 방정식을 생략 없이 전개하고 모든 기호의 물리적·기하학적 의미를 풀이합니다.
  3. **실행 가능한 PyTorch/PyTorch3D 코드**: 텐서 차원(예: `[B, N, 3]`)을 명시한 짧은 검증 코드로 수식을 즉시 확인합니다.
- **울트라 러닝(Ultralearning) 학습 장치**:
  - 모든 이론 장 끝에는 **인출 점검(Retrieval Check)**, **핵심 드릴(Targeted Drill)**, **실습 과제 연결(Directness Link)**을 배치합니다.
  - 5개의 독립 실습 장(`L1`–`L5`)은 CMU 16-825의 PyTorch3D 과제(A1–A5)를 **직접성(Directness)·드릴(Drill)·즉각 피드백(Feedback)·실험(Experimentation)** 루프로 완주하도록 설계합니다.
- **외래어·영문 병기 원칙**:
  - 핵심 용어 첫 등장 시 `한글 용어(English term)` 형태로 병기하고 이후 통일된 표기를 유지합니다.

---

## 2. 핵심 용어집 (Terminology Glossary)

| English | 권장 한국어 표기 | 비고 |
| --- | --- | --- |
| voxel | 복셀 | 첫 등장 시 `복셀(Voxel)` |
| point cloud | 포인트 클라우드 / 점군 | 맥락에 따라 혼용하되 장 내 일관 유지 |
| mesh | 메쉬 / 메시 | 본문 원고와 통일해 `메쉬(Mesh)` 우선 |
| signed distance function (SDF) | 부호 있는 거리 함수(SDF) | |
| occupancy | 점유도(Occupancy) | |
| intrinsics / extrinsics | 카메라 내부 파라미터 / 외부 파라미터 | `K`, `[R \| t]` 병기 |
| world-to-camera (W2C) / C2W | 월드-카메라 변환(W2C) / 카메라-월드 변환(C2W) | 좌표계 규약 명시 필수 |
| differentiable rendering | 미분 가능한 렌더링 | |
| Chamfer Distance (CD) | 챔퍼 거리(Chamfer Distance) | |
| Earth Mover's Distance (EMD) | EMD(Earth Mover's Distance) | |
| volume rendering | 볼륨 렌더링 | |
| transmittance | 투과율 | latexmath:[T(t)] |
| Neural Radiance Fields (NeRF) | 뉴럴 래디언스 필드(NeRF) | |
| 3D Gaussian Splatting (3DGS) | 3D 가우시안 스플래팅(3DGS) | |
| Score Distillation Sampling (SDS) | 스코어 증류 샘플링(SDS) | |
| permutation invariance | 순열 불변성 | |
| Farthest Point Sampling (FPS) | 최원점 샘플링(FPS) | |
| Laplace-Beltrami Operator (LBO) | 라플라스-벨트라미 연산자(LBO) | |

---

## 3. 파일 구성 및 챕터 앵커 규칙

모든 챕터 파일은 프로젝트 루트에 위치하며 `index.adoc`에서 `include::`로 포함됩니다. 각 파일 최상단에는 단독 렌더링을 위한 기본 속성을 선언합니다.

```asciidoc
ifndef::imagesdir[:imagesdir: images]
ifndef::stem[:stem: latexmath]
ifndef::xrefstyle[:xrefstyle: short]
```

| 파일명 | 챕터 앵커 ID | 구분 | 대응 강의 / 과제 |
| --- | --- | --- | --- |
| `00-preface.adoc` | `[[ch-00-preface]]` | `[preface]` | 머리말 & 울트라 러닝 학습 가이드 |
| `00b-setup-and-math-warmup.adoc` | `[[ch-00b-setup-warmup]]` | 앞부분 워밍업 | 실습 환경 구축, 3D 수학·PyTorch 워밍업 & Assignment 0 |
| `01-introduction-to-3d-vision.adoc` | `[[ch-01-introduction-to-3d-vision]]` | 1부 1장 | L01 |
| `02-3d-representations.adoc` | `[[ch-02-3d-representations]]` | 1부 2장 | L02–L03 |
| `03-camera-geometry-and-rendering.adoc` | `[[ch-03-camera-geometry-and-rendering]]` | 1부 3장 | L04 |
| `L1-assignment-1-pytorch3d-rendering.adoc` | `[[lab-01-pytorch3d-rendering]]` | 1부 실습 1 | CMU 16-825 Assignment 0–1 |
| `04-single-view-3d.adoc` | `[[ch-04-single-view-3d]]` | 2부 4장 | L05–L06 |
| `05-implicit-and-articulated-3d.adoc` | `[[ch-05-implicit-and-articulated-3d]]` | 2부 5장 | L07b–L08 |
| `L2-assignment-2-single-view-to-3d.adoc` | `[[lab-02-single-view-to-3d]]` | 2부 실습 2 | CMU 16-825 Assignment 2 |
| `06-volume-rendering-and-nerf.adoc` | `[[ch-06-volume-rendering-and-nerf]]` | 3부 6장 | L09–L10 |
| `07-neural-surfaces-and-3dgs.adoc` | `[[ch-07-neural-surfaces-and-3dgs]]` | 3부 7장 | L11–L12 |
| `L3-assignment-3-nerf.adoc` | `[[lab-03-nerf]]` | 3부 실습 3 | CMU 16-825 Assignment 3 (Fall 2026: NeRF+3DGS / Spring 2025: NeRF+VolSDF) |
| `08-relightable-and-dynamic-4d.adoc` | `[[ch-08-relightable-and-dynamic-4d]]` | 3부 8장 | L13–L14 |
| `09-multi-view-synthesis-and-reconstruction.adoc` | `[[ch-09-multi-view-synthesis-and-reconstruction]]` | 3부 9장 | L15–L16 (LVSM, DUSt3R, VGGT 포함) |
| `10-generative-3d.adoc` | `[[ch-10-generative-3d]]` | 4부 10장 | L17–L18 |
| `L4-assignment-4-3dgs-and-sds.adoc` | `[[lab-04-3dgs-and-sds]]` | 4부 실습 4 | CMU 16-825 Assignment 4 (Spring 2025: 3DGS·SDS / Fall 2026: mini-LVSM·mini-VGGT) |
| `11-point-cloud-deep-learning.adoc` | `[[ch-11-point-cloud-deep-learning]]` | 4부 11장 | L19, L21 |
| `L5-assignment-5-point-cloud-learning.adoc` | `[[lab-05-point-cloud-learning]]` | 4부 실습 5 | CMU 16-825 Assignment 5 |
| `12-mesh-deep-learning-and-future.adoc` | `[[ch-12-mesh-deep-learning-and-future]]` | 4부 12장 | L22–L23 |
| `A0-lecture-mapping-and-conventions.adoc` | `[[app-a-lectures]]` | `[appendix]` | L01–L23 & A0–A5 대응표 |
| `A1-exercise-solutions.adoc` | `[[app-b-solutions]]` | `[appendix]` | 연습문제 해답 및 힌트 |
| `A2-ultralearning-playbook.adoc` | `[[app-c-ultralearning]]` | `[appendix]` | 울트라 러닝 플레이북 |

---

## 4. AsciiDoc 작성 규칙

### 4.1 섹션 계층
- 파트(`index.adoc`): `= N부: ...`
- 장 제목: `== 장 제목`
- 절 제목: `=== 절 제목`
- 소절 제목: `==== 소절 제목`
- 세부 제목: `===== 세부 제목`

### 4.2 수식 (`latexmath` / `[stem]`)
- 인라인 수식: `latexmath:[...]` (수식 내부의 `]`는 반드시 `\]`로 이스케이프합니다. 예: `latexmath:[t \in [0, 1\]]`)
- 디스플레이 수식:
  ```asciidoc
  [stem]
  ++++
  \hat{C}(\mathbf{r}) = \sum_{i=1}^{N} T_i \alpha_i \mathbf{c}_i
  ++++
  ```

### 4.3 코드 블록 및 콜아웃
- Python/PyTorch 코드는 `[source,python]` 블록을 사용하며, 가능하면 텐서 shape 주석을 포함합니다.
- 학습 목표, 입문자 직관, 실무 함정(Production Pitfall), 아키텍처 트레이드오프, 울트라 러닝 체크포인트는 AsciiDoc 어드모니션(`[NOTE]`, `[TIP]`, `[IMPORTANT]`, `[WARNING]`) 또는 사이드바 블록(`****`)으로 시각화합니다.

### 4.4 이미지
- 모든 이미지는 `images/` 디렉터리에 저장하며 `image::파일명[대체 텍스트, width=90%]` 형식으로 참조합니다.

---

## 5. 판본 정책(Fall 2026 vs. Spring 2025) 및 릴리스 전 검증 체크리스트

### 5.1 실습 과제(L3/L4) 이원 트랙 정책
- **Assignment 0:** `00b-setup-and-math-warmup.adoc` 및 `L1` 서두에서 환경 검증과 HTML 제출 리포트 생성을 다룹니다.
- **L3 (`L3-assignment-3-nerf.adoc`):** 6장(NeRF)과 7장(VolSDF/NeuS·3DGS) 학습 직후에 배치하여 **Fall 2026 공식 트랙(Volume Rendering, NeRF, 3DGS)**과 **Spring 2025 보조 트랙(VolSDF & Eikonal)**을 모두 지원합니다.
- **L4 (`L4-assignment-4-3dgs-and-sds.adoc`):** **Fall 2026 공식 트랙(Multi-View Transformers: `mini-LVSM` & `mini-VGGT`, 9장 연계)**과 **Spring 2025 보존 트랙(3DGS & SDS, 7장·10장 연계)**을 함께 유지합니다.

### 5.2 릴리스 전 필수 검증 커맨드
원고 수정 또는 릴리스 전에는 반드시 아래 5개 자동 게이트를 모두 통과해야 합니다.

```bash
# 1) AsciiDoc HTML 빌드 (경고 0건 강제)
asciidoctor --failure-level=WARN -a docinfo=shared index.adoc -o index.html

# 2) HTML 마크업·수식 누수 린트
python3 examples/test_book_listings.py --lint-html index.html

# 3) 전 장 Python 코드 리스팅 구문·실행 검증
python3 examples/test_book_listings.py --run

# 4) Assignment 핵심 수학·텐서 자동 검증 드릴
python3 examples/assignments/verify_all_drills.py

# 5) 통합 미니 프로젝트(머그컵 파이프라인) 스모크 검증
python3 examples/mug_case_study/run_mug_pipeline.py
```
