# 8장씩으로 32장 배치 학습 재현하기 (기울기 누적)

딥러닝 기말 개인 프로젝트입니다. `load_digits` 손글씨 숫자 분류 MLP를 세 방법으로 학습하고 비교합니다.

| 실험 | 한 번에 읽는 장수 | 갱신 시점 |
|---|---|---|
| A · 기준 | 32 | 32장 평균 손실로 1번 |
| B · 작은 배치 | 8 | 8장마다 매번 |
| C · 기울기 누적 | 8 | 8장 × 4번 누적(각 손실 ÷ 4) 후 1번 |

## 필요한 패키지
- Python 3.9 이상
- torch, scikit-learn, numpy (CPU만으로 실행됩니다)

```bash
pip install -r requirements.txt
```

## 실행 방법
```bash
# 1) A·B·C 기본 실험 (5 에포크). 결과표를 출력하고 results/에 저장
python grad_accum.py

# 2) 발표 영상용 4장 조건: 4장씩 8묶음 누적(손실 ÷ 8), 처음 32장만 실행해 A와 비교
python grad_accum.py --micro 4 --first32-only

# (참고) 손실 나누기를 빼면 어떻게 되는지 확인
python grad_accum.py --micro 4 --first32-only --no-scale
```

## 공통 설정
- 데이터: `load_digits()`, 픽셀 ÷ 16, 길이 64 벡터
- 분할: `train_test_split(train_size=1280, stratify=y, random_state=42)` → 학습 1280장, 테스트 517장
- 학습 순서: 분할 결과 순서로 고정 (셔플 없음). A의 첫 32장과 B·C의 첫 네 묶음이 같은지 `assert`로 확인
- 모델: `Linear(64,32) → ReLU → Linear(32,10)`, `torch.manual_seed(0)`으로 만든 초기 가중치를 저장해 두고 모든 실험이 여기서 시작
- 손실과 최적화: 평균 `CrossEntropyLoss`, `SGD(lr=0.1, momentum=0)`, 5 에포크

## 결과 (CPU, torch 2.14)
| 방법 | 첫 32장 후 A와의 최대 차이 | 총 갱신 횟수 | 정답 수 / 517 | 정확도 |
|---|---|---|---|---|
| A | 0 (자기 자신과 비교) | 200 | 464 / 517 | 0.8975 |
| B | 1.022e-02 | 800 | 495 / 517 | 0.9574 |
| C | 7.451e-09 | 200 | 464 / 517 | 0.8975 |

4장 조건 (`--micro 4 --first32-only`): 갱신 1회, A 대비 최대 차이 7.451e-09.
손실 나누기를 빼면 (`--no-scale`) 최대 차이가 2.494e-02로 커집니다.

## 핵심 코드 (`grad_accum.py`의 `train`)
```python
loss = criterion(model(xb), yb) / accum_steps  # 각 묶음의 비중 맞추기
loss.backward()                                # .grad에 기울기 누적
if (k + 1) % accum_steps == 0:
    optimizer.step()                           # 모인 기울기로 갱신
    optimizer.zero_grad()                      # 다음 누적 전에 지우기
```
