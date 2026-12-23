"""Lab 8: Quantization and export.

Quick test (random data, numbers are meaningless):  python lab8.py --smoke
Real run (downloads CIFAR-10):                      python lab8.py
"""
import argparse, copy, gzip, io, json, platform, random, time, warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune
import torchvision
import torchvision.transforms as T
from torch.ao.quantization import get_default_qconfig_mapping, quantize_dynamic
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
from torch.utils.data import DataLoader, Subset

warnings.filterwarnings("ignore")

parser = argparse.ArgumentParser()
parser.add_argument("--smoke", action="store_true")
parser.add_argument("--epochs", type=int, default=5)
args = parser.parse_args()
torch.manual_seed(0); random.seed(0); np.random.seed(0)
torch.set_num_threads(1)  # fairer latency comparison


# ---------- Model: replace with YOUR model from earlier labs ----------
def make_model(width=32):
    w = width
    return nn.Sequential(
        nn.Conv2d(3, w, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(w, 2 * w, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(2 * w * 8 * 8, 128), nn.ReLU(), nn.Linear(128, 10))


# ---------- Data ----------
tf = T.Compose([T.ToTensor(), T.Normalize((0.5,) * 3, (0.5,) * 3)])
if args.smoke:
    train_set = torchvision.datasets.FakeData(600, (3, 32, 32), 10, tf)
    test_set = torchvision.datasets.FakeData(200, (3, 32, 32), 10, tf, random_offset=1000)
    args.epochs = 1
else:
    train_set = torchvision.datasets.CIFAR10("data", True, tf, download=True)
    test_set = torchvision.datasets.CIFAR10("data", False, tf, download=True)
train_dl = DataLoader(train_set, 128, shuffle=True)
test_dl = DataLoader(test_set, 256)
calib_idx = random.sample(range(len(train_set)), 500)  # Task 3
calib_dl = DataLoader(Subset(train_set, calib_idx), 50)
example = torch.randn(1, 3, 32, 32)


def train(model, epochs, lr=1e-3, teacher=None, after_step=None):
    opt = torch.optim.Adam(model.parameters(), lr)
    model.train()
    for ep in range(epochs):
        for x, y in train_dl:
            out = model(x)
            loss = F.cross_entropy(out, y)
            if teacher is not None:  # knowledge distillation
                T_ = 4.0
                with torch.no_grad():
                    t = teacher(x)
                kd = F.kl_div(F.log_softmax(out / T_, 1), F.softmax(t / T_, 1),
                              reduction="batchmean") * T_ * T_
                loss = 0.5 * loss + 0.5 * kd
            opt.zero_grad(); loss.backward(); opt.step()
            if after_step: after_step()
        print(f"  epoch {ep + 1}/{epochs}, last loss {loss.item():.3f}")
    return model.eval()


# ---------- Task 1: manual quantization ----------
def fake_quant(W, bits, per_channel):
    qmax = 2 ** (bits - 1) - 1  # 127, 7, 1
    if per_channel:  # one scale per output channel (dimension 0)
        m = W.abs().flatten(1).max(1).values.view(-1, *[1] * (W.dim() - 1))
    else:            # one scale for the whole tensor
        m = W.abs().max()
    scale = (m / qmax).clamp(min=1e-12)
    q = torch.clamp(torch.round(W / scale), -qmax - 1, qmax)  # integers
    return q * scale                                          # back to float


def manual_quantization(model):
    W = model[0].weight.detach()
    print("\nTask 1: tensor shape", tuple(W.shape))
    print("bits | per-tensor MSE | per-channel MSE")
    for bits in (8, 4, 2):
        a = F.mse_loss(fake_quant(W, bits, False), W).item()
        b = F.mse_loss(fake_quant(W, bits, True), W).item()
        print(f"{bits:4d} | {a:14.3e} | {b:15.3e}")


# ---------- Measurements ----------
@torch.no_grad()
def accuracy(predict):
    correct = sum((predict(x).argmax(1) == y).sum().item() for x, y in test_dl)
    return 100 * correct / len(test_set)


@torch.no_grad()
def latency_ms(predict, runs=200):
    for _ in range(20): predict(example)  # warm-up
    times = []
    for _ in range(runs):
        t = time.perf_counter(); predict(example)
        times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times))


def size_mb(model, compressed=False):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    data = gzip.compress(buf.getvalue()) if compressed else buf.getvalue()
    return len(data) / 1e6


results = {}
def evaluate(name, model):
    results[name] = dict(accuracy=accuracy(model), latency_ms=latency_ms(model),
                         size_mb=size_mb(model), gzip_mb=size_mb(model, True))
    print(name, {k: round(v, 3) for k, v in results[name].items()})


# ---------- Backend ----------
arm = platform.machine().lower() in ("arm64", "aarch64")
backend = "qnnpack" if arm else "fbgemm"
torch.backends.quantized.engine = backend
print("Backend:", backend, "| CPU:", platform.machine(), "| torch", torch.__version__)


def dynamic_quant(model):  # Task 2: only Linear layers get quantized here
    return quantize_dynamic(copy.deepcopy(model), {nn.Linear}, dtype=torch.qint8)


def static_quant(model):   # Task 3: Conv and Linear get quantized
    prepared = prepare_fx(copy.deepcopy(model).eval(),
                          get_default_qconfig_mapping(backend), (example,))
    with torch.no_grad():
        for x, _ in calib_dl: prepared(x)  # calibration: record value ranges
    return convert_fx(prepared)


# ---------- Run ----------
print("\nTraining baseline")
baseline = train(make_model(), args.epochs)
torch.save(baseline.state_dict(), "baseline.pt")
manual_quantization(baseline)

print("\nPruning 50% of weights, then fine-tuning")
pruned = copy.deepcopy(baseline)
layers = [m for m in pruned if isinstance(m, (nn.Conv2d, nn.Linear))]
for m in layers:
    prune.l1_unstructured(m, "weight", amount=0.5)
train(pruned, 1 if args.smoke else 2, lr=3e-4)
for m in layers:
    prune.remove(m, "weight")  # make the zeros permanent

print("\nDistilling into a smaller student")
student = train(make_model(width=16), args.epochs, teacher=baseline)

print()
evaluate("baseline", baseline)
evaluate("pruned", pruned)
evaluate("distilled", student)
evaluate("dynamic_quant", dynamic_quant(baseline))
evaluate("static_quant", static_quant(baseline))
evaluate("pruned+quant", static_quant(pruned))
evaluate("distilled+quant", static_quant(student))

# ---------- Task 4: ONNX ----------
torch.onnx.export(baseline, (example,), "baseline.onnx", dynamo=False,
                  input_names=["input"], output_names=["output"],
                  dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}})
opts = ort.SessionOptions()
opts.intra_op_num_threads = 1
session = ort.InferenceSession("baseline.onnx", opts, providers=["CPUExecutionProvider"])
onnx_predict = lambda x: torch.from_numpy(session.run(None, {"input": x.numpy()})[0])
x, _ = next(iter(test_dl))
with torch.no_grad():
    diff = (baseline(x) - onnx_predict(x)).abs().max().item()
onnx_ms = latency_ms(onnx_predict)
print(f"\nTask 4: max difference {diff:.2e} -> {'PASS' if diff < 1e-4 else 'FAIL'}")
print(f"ONNX Runtime latency: {onnx_ms:.3f} ms")

# ---------- Table, plots, metrics.json ----------
print("\n| Variant | Accuracy % | Latency ms | Size MB | Gzip MB |\n|---|---|---|---|---|")
for n, r in results.items():
    print(f"| {n} | {r['accuracy']:.2f} | {r['latency_ms']:.3f} | "
          f"{r['size_mb']:.3f} | {r['gzip_mb']:.3f} |")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, key in zip(axes, ("latency_ms", "size_mb")):
    for n, r in results.items():
        ax.scatter(r[key], r["accuracy"], label=n)
    ax.set_xlabel(key); ax.set_ylabel("accuracy %")
axes[1].legend()
fig.tight_layout(); fig.savefig("tradeoffs.png", dpi=150)

with open("metrics.json", "w") as f:
    json.dump(dict(backend=backend, smoke_test=args.smoke, variants=results,
                   onnx=dict(max_diff=diff, latency_ms=onnx_ms)), f, indent=2)
print("\nSaved baseline.pt, baseline.onnx, tradeoffs.png, metrics.json")
