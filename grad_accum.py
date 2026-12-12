"""8장씩 처리해서 32장 배치 학습을 재현할 수 있을까? (기울기 누적 실험)

A: 32장 평균 손실로 1번 갱신
B: 8장 평균 손실로 매번 갱신
C: 8장 x 4번 기울기 누적 후 1번 갱신 (각 묶음 손실 / 4)

사용법
  python grad_accum.py                          # A, B, C 기본 실험 (5 에포크)
  python grad_accum.py --micro 4 --first32-only # 영상용: 4장씩, 처음 32장만
  python grad_accum.py --micro 4 --first32-only --no-scale  # 손실 나누기를 뺀 버그 재현
"""
import argparse
import copy
import json
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

TARGET_BATCH = 32   # 재현하려는 배치 크기 (A)
EPOCHS = 5
LR = 0.1
SEED = 0


# ---------------------------------------------------------------- 공통 설정
def load_data():
    digits = load_digits()
    X = (digits.data / 16.0).astype("float32")      # 픽셀 0~16 -> 0~1, 이미 길이 64 벡터
    y = digits.target
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, train_size=1280, stratify=y, random_state=42
    )
    # 분할 뒤 순서를 그대로 고정해서 사용 (셔플 없음)
    return (torch.from_numpy(X_tr), torch.from_numpy(y_tr).long(),
            torch.from_numpy(X_te), torch.from_numpy(y_te).long())


def build_model():
    return nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))


def make_initial_state():
    torch.manual_seed(SEED)
    return copy.deepcopy(build_model().state_dict())


def fresh_model(init_state):
    """저장해 둔 같은 초기 가중치에서 새 모델과 새 optimizer를 만든다."""
    model = build_model()
    model.load_state_dict(init_state)
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.0)
    return model, optimizer


# ---------------------------------------------------------------- 학습
def train(init_state, X, y, micro_bs, accum_steps, epochs=EPOCHS,
          stop_after=None, scale_loss=True):
    """micro_bs장씩 읽고, accum_steps 묶음마다 한 번 갱신한다.

    A = (32, 1), B = (8, 1), C = (8, 4), 영상 4장 조건 = (4, 8)
    """
    model, optimizer = fresh_model(init_state)
    criterion = nn.CrossEntropyLoss()        # 묶음 안에서 평균
    n = len(X)
    assert n % (micro_bs * accum_steps) == 0, "남는 묶음이 생기지 않도록 크기를 맞추세요"

    step_count = 0
    W_first32 = None
    seen = 0
    optimizer.zero_grad()
    for _ in range(epochs):
        for k, start in enumerate(range(0, n, micro_bs)):
            xb, yb = X[start:start + micro_bs], y[start:start + micro_bs]

            loss = criterion(model(xb), yb)       # 10개 점수를 그대로 교차 엔트로피에
            if scale_loss:
                loss = loss / accum_steps         # 각 묶음이 전체 평균에서 차지하는 비중
            loss.backward()                       # 기울기를 .grad에 더한다 (누적)

            if (k + 1) % accum_steps == 0:
                optimizer.step()                  # 모인 기울기로 가중치 갱신
                step_count += 1
                optimizer.zero_grad()             # 다음 누적을 위해 기울기 지우기

            seen += len(xb)
            if seen == TARGET_BATCH and W_first32 is None:
                W_first32 = model[0].weight.detach().clone()
            if stop_after is not None and seen >= stop_after:
                return model, step_count, W_first32
    return model, step_count, W_first32


@torch.no_grad()
def evaluate(model, X, y):
    model.eval()
    correct = (model(X).argmax(dim=1) == y).sum().item()
    return correct, correct / len(y)


def max_diff(Wa, Wb):
    return (Wa - Wb).abs().max().item()


# ---------------------------------------------------------------- 실행
def run_main(X_tr, y_tr, X_te, y_te, init_state):
    # A의 첫 32장과 B·C의 첫 네 묶음이 같은 샘플인지 확인
    first_A = X_tr[0:32]
    first_BC = torch.cat([X_tr[i:i + 8] for i in range(0, 32, 8)])
    assert torch.equal(first_A, first_BC)

    configs = {"A": (32, 1), "B": (8, 1), "C": (8, 4)}
    results, W = {}, {}
    for name, (mbs, acc) in configs.items():
        model, steps, W[name] = train(init_state, X_tr, y_tr, mbs, acc)
        correct, acc_ = evaluate(model, X_te, y_te)
        results[name] = {"micro_batch": mbs, "accum_steps": acc, "steps": steps,
                         "correct": correct, "total": len(y_te), "accuracy": acc_}
    for name in configs:
        results[name]["max_diff_first32"] = max_diff(W["A"], W[name])

    print("\n방법 | 첫 32장 후 A와의 최대 차이 | 총 갱신 횟수 | 정답 수 / 517 | 정확도")
    lines = ["| 방법 | 첫 32장 후 A와의 최대 차이 | 총 갱신 횟수 | 정답 수 / 517 | 정확도 |",
             "|---|---|---|---|---|"]
    for name, r in results.items():
        d = "0 (자기 자신과 비교)" if name == "A" else f"{r['max_diff_first32']:.3e}"
        row = f"{name} | {d} | {r['steps']} | {r['correct']} / {r['total']} | {r['accuracy']:.4f}"
        print(row)
        lines.append(f"| {row} |")

    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    print(f"\n저장: {out / 'results.md'}, {out / 'results.json'}")


def run_first32(X_tr, y_tr, init_state, micro, scale_loss):
    assert TARGET_BATCH % micro == 0
    accum = TARGET_BATCH // micro
    _, steps_A, W_A = train(init_state, X_tr, y_tr, 32, 1, stop_after=32)
    _, steps, W = train(init_state, X_tr, y_tr, micro, accum,
                        stop_after=32, scale_loss=scale_loss)
    print(f"\n[처음 32장만] micro batch = {micro}장, 누적 묶음 수 = {accum}, "
          f"손실 나누기 = {'/ ' + str(accum) if scale_loss else '없음'}")
    print(f"A 갱신 횟수      : {steps_A}")
    print(f"{micro}장 갱신 횟수    : {steps}")
    print(f"A 대비 최대 차이 : {max_diff(W_A, W):.3e}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--micro", type=int, default=None, help="한 번에 처리할 장수 (예: 4)")
    p.add_argument("--first32-only", action="store_true", help="처음 32장만 실행해 A와 비교")
    p.add_argument("--no-scale", action="store_true", help="손실 나누기를 빼는 버그 재현")
    args = p.parse_args()

    X_tr, y_tr, X_te, y_te = load_data()
    print(f"train {tuple(X_tr.shape)}, test {tuple(X_te.shape)}")
    init_state = make_initial_state()

    if args.first32_only:
        run_first32(X_tr, y_tr, init_state, args.micro or 8, not args.no_scale)
    else:
        run_main(X_tr, y_tr, X_te, y_te, init_state)


if __name__ == "__main__":
    main()
