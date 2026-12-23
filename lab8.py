"""Lab 8: Quantization and export, using the Lab 7 models (FashionMNIST).

Run from the lab8 folder:   python lab8.py
"""
import copy, gzip, io, json, platform, random, time, warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.ao.quantization import get_default_qconfig_mapping, quantize_dynamic
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
from torch.utils.data import DataLoader, Subset

warnings.filterwarnings("ignore")

torch.manual_seed(0); random.seed(0); np.random.seed(0)
torch.set_num_threads(1)  # fairer latency comparison
LAB7 = Path("../lab7")


# ---------- Models from Lab 7 (same layers as baseline.py / distill.py) ----------
def make_model(c=(32, 64, 128), hidden=768):
    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(block(1, c[0]), block(c[0], c[1]), block(c[1], c[2]), nn.Flatten(),
                         nn.Linear(c[2] * 9, hidden), nn.ReLU(), nn.Linear(hidden, 10))


def load(name):
    state = torch.load(LAB7 / name, map_location="cpu")
    widths = [state[f"{i}.0.weight"].shape[0] for i in range(3)]
    model = make_model(widths, state["4.weight"].shape[0])
    model.load_state_dict(state)
    return model.eval()


# ---------- Data ----------
tf = T.ToTensor()  # same preprocessing as Lab 7
train_set = torchvision.datasets.FashionMNIST(LAB7 / "data", train=True, transform=tf, download=True)
test_set = torchvision.datasets.FashionMNIST(LAB7 / "data", train=False, transform=tf, download=True)
test_dl = DataLoader(test_set, 256)
calib_idx = random.sample(range(len(train_set)), 500)  # Task 3
calib_dl = DataLoader(Subset(train_set, calib_idx), 50)
example = torch.randn(1, 1, 28, 28)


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
    W = model[0][0].weight.detach()  # first conv layer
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
baseline = load("baseline.pt")
pruned = load("global90.pt")          # 90% of weights set to zero
structured = load("structured50.pt")  # whole filters removed
student = load("student_kd.pt")       # distilled

manual_quantization(baseline)
print()
evaluate("baseline", baseline)
evaluate("pruned", pruned)
evaluate("distilled", student)
evaluate("dynamic_quant", dynamic_quant(baseline))
evaluate("static_quant", static_quant(baseline))
evaluate("pruned+quant", static_quant(pruned))
evaluate("distilled+quant", static_quant(student))
evaluate("structured", structured)          # extra rows
evaluate("structured+quant", static_quant(structured))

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
    json.dump(dict(backend=backend, dataset="FashionMNIST", variants=results,
                   onnx=dict(max_diff=diff, latency_ms=onnx_ms)), f, indent=2)
print("\nSaved baseline.onnx, tradeoffs.png, metrics.json")