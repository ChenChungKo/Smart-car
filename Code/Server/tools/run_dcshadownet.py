#!/usr/bin/env python3
"""DC-ShadowNet (Jin, Sharma, Tan, ICCV 2021) on the 50 labelled pictures, for tools/shadow_eval.py.

Needs PyTorch and the authors' weights (not in this repository); the generator is written out here from the
authors' networks.py (same layer names, so their weights load), and the weights are read with weights_only=True (plain
tensors, nothing in the file is run):
    <venv>/bin/python tools/run_dcshadownet.py <SRD_params_0500000.pt>
The network works on 256 x 256 (as in the authors' test script). Two outputs per picture:
- dcshadownet:        the network's picture resized back to 640 x 480 (as the authors do);
- dcshadownet_ratio:  the network's change (output / input, both at 256 x 256, smoothed) applied to the full-size
                      picture, so the detail the 256 x 256 picture lost is kept.
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.nn.parameter import Parameter

SERVER = Path(__file__).resolve().parents[1]
OUT = SERVER / "route_follow_debug" / "shadow_study"


def _norm_mix(x, rho, eps):
    in_mean, in_var = x.mean(dim=[2, 3], keepdim=True), x.var(dim=[2, 3], keepdim=True)
    ln_mean, ln_var = x.mean(dim=[1, 2, 3], keepdim=True), x.var(dim=[1, 2, 3], keepdim=True)
    r = rho.expand(x.shape[0], -1, -1, -1)
    return r * (x - in_mean) / torch.sqrt(in_var + eps) + (1 - r) * (x - ln_mean) / torch.sqrt(ln_var + eps)


class ILN(nn.Module):
    def __init__(self, n, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.rho = Parameter(torch.zeros(1, n, 1, 1))
        self.gamma = Parameter(torch.ones(1, n, 1, 1))
        self.beta = Parameter(torch.zeros(1, n, 1, 1))

    def forward(self, x):
        return _norm_mix(x, self.rho, self.eps) * self.gamma + self.beta


class adaILN(nn.Module):
    def __init__(self, n, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.rho = Parameter(torch.full((1, n, 1, 1), 0.9))

    def forward(self, x, gamma, beta):
        return _norm_mix(x, self.rho, self.eps) * gamma[:, :, None, None] + beta[:, :, None, None]


class ResnetBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv_block = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3, bias=False), nn.InstanceNorm2d(dim), nn.ReLU(True),
                                        nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3, bias=False), nn.InstanceNorm2d(dim))

    def forward(self, x):
        return x + self.conv_block(x)


class ResnetAdaILNBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.pad1, self.conv1, self.norm1, self.relu1 = nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3, bias=False), adaILN(dim), nn.ReLU(True)
        self.pad2, self.conv2, self.norm2 = nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3, bias=False), adaILN(dim)

    def forward(self, x, gamma, beta):
        out = self.relu1(self.norm1(self.conv1(self.pad1(x)), gamma, beta))
        return self.norm2(self.conv2(self.pad2(out)), gamma, beta) + x


class ResnetGenerator(nn.Module):
    """The U-GAT-IT generator, light version, as in DC-ShadowNet's networks.py (output = tanh(residual + input))."""

    def __init__(self, ngf=64, n_blocks=4):
        super().__init__()
        self.n_blocks = n_blocks
        down = [nn.ReflectionPad2d(3), nn.Conv2d(3, ngf, 7, bias=False), nn.InstanceNorm2d(ngf), nn.ReLU(True)]
        for i in range(2):
            m = 2 ** i
            down += [nn.ReflectionPad2d(1), nn.Conv2d(ngf * m, ngf * m * 2, 3, stride=2, bias=False), nn.InstanceNorm2d(ngf * m * 2), nn.ReLU(True)]
        m = 4
        down += [ResnetBlock(ngf * m) for _ in range(n_blocks)]
        self.DownBlock = nn.Sequential(*down)
        self.gap_fc = nn.Linear(ngf * m, 1, bias=False)
        self.gmp_fc = nn.Linear(ngf * m, 1, bias=False)
        self.conv1x1 = nn.Conv2d(ngf * m * 2, ngf * m, 1, bias=True)
        self.relu = nn.ReLU(True)
        self.FC = nn.Sequential(nn.Linear(ngf * m, ngf * m, bias=False), nn.ReLU(True), nn.Linear(ngf * m, ngf * m, bias=False), nn.ReLU(True))
        self.gamma = nn.Linear(ngf * m, ngf * m, bias=False)
        self.beta = nn.Linear(ngf * m, ngf * m, bias=False)
        for i in range(n_blocks):
            setattr(self, f"UpBlock1_{i + 1}", ResnetAdaILNBlock(ngf * m))
        up = []
        for i in range(2):
            m = 2 ** (2 - i)
            up += [nn.Upsample(scale_factor=2, mode="nearest"), nn.ReflectionPad2d(1), nn.Conv2d(ngf * m, ngf * m // 2, 3, bias=False), ILN(ngf * m // 2), nn.ReLU(True)]
        up += [nn.ReflectionPad2d(3), nn.Conv2d(ngf, 3, 7, bias=False)]
        self.UpBlock2 = nn.Sequential(*up)

    def forward(self, inp):
        x = self.DownBlock(inp)
        gap = x * self.gap_fc.weight[:, :, None, None]
        gmp = x * self.gmp_fc.weight[:, :, None, None]
        x = self.relu(self.conv1x1(torch.cat([gap, gmp], 1)))
        x_ = self.FC(torch.nn.functional.adaptive_avg_pool2d(x, 1).flatten(1))
        gamma, beta = self.gamma(x_), self.beta(x_)
        for i in range(self.n_blocks):
            x = getattr(self, f"UpBlock1_{i + 1}")(x, gamma, beta)
        return (self.UpBlock2(x) + inp).tanh()


def main():
    weights = Path(sys.argv[1])
    net = ResnetGenerator(ngf=64, n_blocks=4)
    params = torch.load(weights, map_location="cpu", weights_only=True)
    net.load_state_dict(params["genA2B"])
    net.eval()
    torch.set_num_threads(4)
    lab = json.loads((OUT / "labels50.json").read_text())
    for name in ("dcshadownet", "dcshadownet_ratio"):
        (OUT / name).mkdir(parents=True, exist_ok=True)
    times = []
    for key in lab["looks"]:
        run, f = key.split("/")
        bgr = cv2.imread(str(SERVER / "route_follow_debug/patrol" / run / "looks" / f"{f}.jpg"))
        small = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0).permute(2, 0, 1)[None]
        x = (x - 0.5) / 0.5
        t = time.time()
        with torch.no_grad():
            y = net(x)
        times.append(time.time() - t)
        out = ((y[0].permute(1, 2, 0).numpy() * 0.5 + 0.5).clip(0, 1) * 255.0).astype(np.float32)
        out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        big = cv2.resize(out, (640, 480), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(OUT / "dcshadownet" / f"{run}_{f}.jpg"), np.clip(big, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])
        ratio = (cv2.GaussianBlur(out, (0, 0), 2.0) + 4.0) / (cv2.GaussianBlur(small.astype(np.float32), (0, 0), 2.0) + 4.0)
        ratio = cv2.resize(ratio, (640, 480), interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(str(OUT / "dcshadownet_ratio" / f"{run}_{f}.jpg"), np.clip(bgr * ratio, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"{key} {times[-1]:.2f} s", flush=True)
    print(f"mean {np.mean(times):.2f} s per picture (256 x 256, 4 threads)")


if __name__ == "__main__":
    main()
