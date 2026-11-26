#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A09：真实退化条件下图像超分辨率的域偏移分析与方法改进。

运行步骤见 README_中文步骤.md；直接试运行：python a09_sr.py demo
本文件实现 RCAN 结构、退化生成、训练、评估、三种子统计和真实图片推理。
这是独立实验实现，不附预训练权重，不冒充论文数值复现。
模拟退化不是实际相机采集；0.3 dB 是待检验目标，不是保证。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import random
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr

try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = None

VERSION = "1.0"
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
LEVELS = ("bicubic", "mild", "medium", "severe")
PRESETS = {
    "tiny": dict(features=16, groups=1, blocks=2, reduction=4),
    "small": dict(features=48, groups=3, blocks=5, reduction=16),
    "full": dict(features=64, groups=10, blocks=20, reduction=16),
}
PROTOCOL = "RGB8_round_Y_BT601_PSNRrange1_SSIM11sigma1.5_shave_scale_v1"


def json_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def json_load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def csv_save(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig 便于 Windows Excel 正确打开中文。
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def image_files(folder):
    folder = Path(folder)
    if folder.is_file() and folder.suffix.lower() in EXTENSIONS:
        return [folder]
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXTENSIONS and p.is_file())
    if not files:
        raise ValueError(f"没有图片：{folder}。请先解压图片，不能直接使用 ZIP。")
    return files


def read_rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def new_directory(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"输出文件夹非空：{path}。请换一个名称，避免混用旧实验。")
    path.mkdir(parents=True, exist_ok=True)
    return path


def require_torch():
    if torch is None:
        raise RuntimeError("尚未安装 PyTorch。先执行：python -m pip install torch")


def select_device(name):
    require_torch()
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA 不可用。请安装匹配显卡的 PyTorch，或使用 --device cpu。")
    return torch.device(name)


def seed_everything(seed):
    require_torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def environment():
    import PIL
    import scipy
    return {"python": platform.python_version(), "system": platform.platform(),
            "torch": str(torch.__version__) if torch else None,
            "cuda_available": bool(torch and torch.cuda.is_available()),
            "numpy": np.__version__, "Pillow": PIL.__version__, "scipy": scipy.__version__,
            "code_version": VERSION, "code_sha256": file_hash(__file__)}


# -------------------- 1. 退化模型：模糊 -> 下采样 -> 噪声 -> JPEG --------------------
def level_parameters(level, strength=None):
    if level == "bicubic":
        return dict(blur=0.0, gaussian=0.0, poisson=0.0, jpeg=100)
    if strength is None:
        strength = {"mild": 0.25, "medium": 0.6, "severe": 1.0}[level]
    t = float(strength)
    return dict(blur=2.0*t, gaussian=6.0*t, poisson=200.0/(t*t) if t else 0.0,
                jpeg=int(round(100-50*t)))


def real_level_parameters(level, strength=None):
    """真实相机管线参数：光学PSF -> 传感器采样 -> 光子散粒+读出噪声 -> 相机内JPEG。

    与 level_parameters 的模拟退化不同，这里强调：
    1) 光学模糊幅度更小但始终存在（镜头PSF+抗混叠低通，0.5~1.4 像素）；
    2) 传感器噪声按"曝光/光子数"建模，泊松峰值随强度下降（低光更噪）；
    3) 读出噪声为 8bit 灰度单位的小幅高斯噪声；
    4) 相机内 JPEG 质量较高（70~92），色度子采样 4:2:2/4:2:0。
    """
    if level == "bicubic":
        return dict(blur=0.0, poisson=0.0, gaussian=0.0, jpeg=100, subsampling=0)
    if strength is None:
        strength = {"mild": 0.25, "medium": 0.55, "severe": 1.0}[level]
    t = float(strength)
    # 光学模糊 sigma（像素）：0.5（好镜头/亮光）~ 1.4（轻微失焦/低光抗混叠）
    blur = 0.5 + 0.9*t
    # 光子峰值（等效 8bit 曝光电子数）：3000（明亮）~ 750（暗光），越暗泊松越强
    poisson = 3000.0/(1.0+3.0*t)
    # 读出噪声（8bit 灰度单位）：0.5 ~ 3.0
    gaussian = 0.5 + 2.5*t
    # 相机内 JPEG：质量 92（mild）~ 70（severe）；severe 使用 4:2:0 色度子采样
    jpeg = int(round(95-25*t))
    subsampling = 2 if t >= 0.5 else 1
    return dict(blur=blur, poisson=poisson, gaussian=gaussian, jpeg=jpeg, subsampling=subsampling)


def degrade_real(hr, scale, params, rng):
    """真实相机管线退化：光学PSF模糊 -> 传感器采样 -> 泊松+高斯传感器噪声 -> 相机内JPEG。

    blur 单位为像素（高斯PSF sigma）；poisson 是光子峰值（越小散粒噪声越强）；
    gaussian 是 0~255 灰度单位读出噪声；subsampling 为 JPEG 色度子采样（0=4:4:4, 1=4:2:2, 2=4:2:0）。
    """
    # 1) 光学PSF：镜头衍射/失焦 + 抗混叠低通，在采样前发生
    im = hr.filter(ImageFilter.GaussianBlur(params["blur"])) if params["blur"] else hr
    # 2) 传感器采样：像素合并/去马赛克后等效双三次下采样
    im = im.resize((hr.width//scale, hr.height//scale), Image.Resampling.BICUBIC)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    # 3) 传感器噪声：泊松光子散粒噪声（低光更强）+ 高斯读出噪声
    if params["poisson"] > 0:
        peak = params["poisson"]
        arr = rng.poisson(np.clip(arr, 0, 1)*peak).astype(np.float32) / peak
    if params["gaussian"] > 0:
        arr = arr + rng.normal(0, params["gaussian"]/255.0, arr.shape)
    im = Image.fromarray(np.rint(np.clip(arr, 0, 1)*255).astype(np.uint8))
    # 4) 相机内JPEG编码（含色度子采样），模拟相机DSP输出
    if params["jpeg"] < 100:
        buffer = io.BytesIO()
        im.save(buffer, format="JPEG", quality=params["jpeg"], subsampling=params["subsampling"] or 0)
        buffer.seek(0)
        with Image.open(buffer) as encoded:
            im = encoded.convert("RGB")
    return im


def random_parameters(rng, ablation="all"):
    # 各退化独立启用/关闭；固定物理顺序，随机组合与强度，不是随机打乱顺序。
    p = dict(blur=float(rng.uniform(0.2, 2.4)) if rng.random() < 0.8 else 0.0,
             gaussian=float(rng.uniform(0, 8)) if rng.random() < 0.8 else 0.0,
             poisson=float(rng.uniform(120, 4000)) if rng.random() < 0.5 else 0.0,
             jpeg=int(rng.integers(40, 101)) if rng.random() < 0.8 else 100)
    if ablation == "no-blur":
        p["blur"] = 0.0
    elif ablation == "no-noise":
        p["gaussian"] = p["poisson"] = 0.0
    elif ablation == "no-jpeg":
        p["jpeg"] = 100
    return p


def degrade(hr, scale, params, rng):
    """gaussian 是 0~255 灰度单位；poisson 越小，散粒噪声越强。"""
    im = hr.filter(ImageFilter.GaussianBlur(params["blur"])) if params["blur"] else hr
    im = im.resize((hr.width//scale, hr.height//scale), Image.Resampling.BICUBIC)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    if params["poisson"] > 0:
        peak = params["poisson"]
        arr = rng.poisson(np.clip(arr, 0, 1)*peak).astype(np.float32) / peak
    if params["gaussian"] > 0:
        arr = arr + rng.normal(0, params["gaussian"]/255.0, arr.shape)
    im = Image.fromarray(np.rint(np.clip(arr, 0, 1)*255).astype(np.uint8))
    if params["jpeg"] < 100:
        buffer = io.BytesIO()
        im.save(buffer, format="JPEG", quality=params["jpeg"], subsampling=2)
        buffer.seek(0)
        with Image.open(buffer) as encoded:
            im = encoded.convert("RGB")
    return im


def split_holdout(source, out, val_count, seed):
    files = image_files(source)
    if not 1 <= val_count < len(files):
        raise ValueError("val-count 必须大于 0 且小于图片总数。")
    out = new_directory(out)
    order = np.random.default_rng(seed).permutation(len(files))
    rows = []
    for i, index in enumerate(order):
        p = files[int(index)]
        split = "val_hr" if i < val_count else "test_hr"
        name = f"{i:04d}_{p.name}"
        dst = out / split / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
        rows.append(dict(source=str(p.resolve()), split=split, path=f"{split}/{name}", sha256=file_hash(p)))
    json_save(out / "split.json", dict(seed=seed, files=rows))
    print(f"划分完成：验证集 {val_count} 张，测试集 {len(files)-val_count} 张。", flush=True)


def prepare_suite(hr_dir, out, split, scale=4, seed=2026, limit=0, scan_points=0):
    if scale not in (2, 3, 4):
        raise ValueError("scale 只支持 2、3、4。")
    if scan_points == 1 or scan_points < 0:
        raise ValueError("scan-points 应为 0 或至少 2。")
    files = image_files(hr_dir)
    files = files[:limit] if limit else files
    out = new_directory(out)
    conditions = [(x, level_parameters(x)) for x in LEVELS]
    conditions += [(f"scan_{i:02d}", level_parameters("scan", i/(scan_points-1)))
                   for i in range(scan_points)]
    rows, hashes = [], []
    for i, p in enumerate(files):
        hr = read_rgb(p)
        # 只裁去右边和下边不足 scale 整数倍的像素，不缩放 HR。
        hr = hr.crop((0, 0, hr.width//scale*scale, hr.height//scale*scale))
        if min(hr.size) < max(32, 2*scale+11):
            raise ValueError(f"图片太小，无法使用规定的 SSIM 窗口：{p}")
        key = f"{i:05d}"
        hr_path = out / "hr" / f"{key}.png"
        hr_path.parent.mkdir(parents=True, exist_ok=True)
        hr.save(hr_path)
        source_hash = file_hash(p)
        hashes.append(source_hash)
        for j, (level, params) in enumerate(conditions):
            # RNG 不使用 Python hash，保证跨进程固定；每个图片/档位有固定随机种子。
            local_seed = int(seed + i*1009 + j*9176)
            lr = degrade(hr, scale, params, np.random.default_rng(local_seed))
            lr_path = out / "lr" / level / f"{key}.png"
            lr_path.parent.mkdir(parents=True, exist_ok=True)
            lr.save(lr_path)
            rows.append(dict(image=key, level=level, hr=f"hr/{key}.png", lr=f"lr/{level}/{key}.png",
                             source_name=p.name, source_sha256=source_hash, seed=local_seed, params=params,
                             hr_sha256=file_hash(hr_path), lr_sha256=file_hash(lr_path)))
    manifest = dict(version=VERSION, split=split, scale=scale, seed=seed,
                    description="程序生成的配对模拟退化；不是实际相机采集",
                    source_hashes=hashes, environment=environment(), rows=rows)
    json_save(out / "manifest.json", manifest)
    print(f"{split} 数据完成：{len(files)} 张 HR × {len(conditions)} 个条件 -> {out}", flush=True)
    return out


def prepare_real_suite(hr_dir, out, split="test", scale=4, seed=2026, limit=0):
    """构造真实退化配对测试集（与 prepare_suite 同构的 manifest/hr/lr 输出）。

    对同一批 HR 图片施加贴近真实相机管线的退化（光学PSF/传感器噪声/相机内JPEG，
    按 mild/medium/severe 强度分档），输出 manifest.json 的 split 默认为 "test"，
    因此现有 evaluate 命令可直接对真实退化档计算 PSNR/SSIM。
    注意：bicubic 档与 prepare_suite 完全一致（无退化），供 predict_shift 使用
    双三次 PSNR 作为预测器输入；真实退化套件必须与合成退化套件使用相同 HR 图片，
    才能进行合成→真实域偏移预测闭环验证。
    """
    if scale not in (2, 3, 4):
        raise ValueError("scale 只支持 2、3、4。")
    files = image_files(hr_dir)
    files = files[:limit] if limit else files
    out = new_directory(out)
    conditions = [(x, real_level_parameters(x)) for x in LEVELS]
    rows, hashes = [], []
    for i, p in enumerate(files):
        hr = read_rgb(p)
        # 与 prepare_suite 相同的裁剪规则：只裁去不足 scale 整数倍的下边/右边，不缩放 HR。
        hr = hr.crop((0, 0, hr.width//scale*scale, hr.height//scale*scale))
        if min(hr.size) < max(32, 2*scale+11):
            raise ValueError(f"图片太小，无法使用规定的 SSIM 窗口：{p}")
        key = f"{i:05d}"
        hr_path = out / "hr" / f"{key}.png"
        hr_path.parent.mkdir(parents=True, exist_ok=True)
        hr.save(hr_path)
        source_hash = file_hash(p)
        hashes.append(source_hash)
        for j, (level, params) in enumerate(conditions):
            local_seed = int(seed + i*1009 + j*9176)
            lr = degrade_real(hr, scale, params, np.random.default_rng(local_seed))
            lr_path = out / "lr" / level / f"{key}.png"
            lr_path.parent.mkdir(parents=True, exist_ok=True)
            lr.save(lr_path)
            rows.append(dict(image=key, level=level, hr=f"hr/{key}.png", lr=f"lr/{level}/{key}.png",
                             source_name=p.name, source_sha256=source_hash, seed=local_seed, params=params,
                             hr_sha256=file_hash(hr_path), lr_sha256=file_hash(lr_path)))
    manifest = dict(version=VERSION, split=split, scale=scale, seed=seed,
                    description="程序生成的模拟真实相机管线退化配对；不是实际相机采集",
                    pipeline="real_camera_pipeline", source_hashes=hashes,
                    environment=environment(), rows=rows)
    json_save(out / "manifest.json", manifest)
    print(f"{split} 真实退化数据完成：{len(files)} 张 HR × {len(conditions)} 个条件 -> {out}", flush=True)
    return out


def load_suite(path):
    path = Path(path)
    m = json_load(path / "manifest.json")
    if not m["rows"]:
        raise ValueError("评估数据为空。")
    # 验证冻结图片未被更换，防止不同模型使用不同测试输入。
    checked = set()
    for row in m["rows"]:
        for kind in ("hr", "lr"):
            relative = row[kind]
            if relative not in checked:
                if file_hash(path / relative) != row[f"{kind}_sha256"]:
                    raise ValueError(f"评估图片已经变化：{relative}。请重新 prepare 到新目录。")
                checked.add(relative)
    m["suite_id"] = file_hash(path / "manifest.json")
    return m


def check_disjoint(train_hashes, val, test=None):
    a, b = set(train_hashes), set(val["source_hashes"])
    if a & b:
        raise ValueError("发现训练集与验证集重复图片。请按原始图片划分后再生成退化。")
    if test is not None:
        c = set(test["source_hashes"])
        if (a | b) & c:
            raise ValueError("发现测试集与训练/验证集重复图片，存在数据泄漏。")


# -------------------- 2. RCAN：残差通道注意力 + 残差组 + PixelShuffle --------------------
def build_model(config):
    require_torch()
    f, groups, blocks, r, scale = (config[k] for k in ("features", "groups", "blocks", "reduction", "scale"))

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(f, max(1, f//r), 1),
                                     nn.ReLU(inplace=True), nn.Conv2d(max(1, f//r), f, 1), nn.Sigmoid())

        def forward(self, x):
            return x * self.net(x)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(nn.Conv2d(f, f, 3, padding=1), nn.ReLU(inplace=True),
                                      nn.Conv2d(f, f, 3, padding=1), Attention())

        def forward(self, x):
            return x + self.body(x)

    class Group(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(*[Block() for _ in range(blocks)], nn.Conv2d(f, f, 3, padding=1))

        def forward(self, x):
            return x + self.body(x)

    class RCAN(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mean", torch.tensor([0.4488, 0.4371, 0.4040]).view(1, 3, 1, 1))
            self.head = nn.Conv2d(3, f, 3, padding=1)
            self.body = nn.Sequential(*[Group() for _ in range(groups)], nn.Conv2d(f, f, 3, padding=1))
            upsample = []
            for s in ([2, 2] if scale == 4 else [scale]):
                upsample += [nn.Conv2d(f, f*s*s, 3, padding=1), nn.PixelShuffle(s)]
            self.tail = nn.Sequential(*upsample, nn.Conv2d(f, 3, 3, padding=1))

        def forward(self, x):
            h = self.head(x - self.mean)
            return self.tail(h + self.body(h)) + self.mean

    return RCAN()


ESRGAN_PRESETS = {
    "tiny": dict(features=16, blocks=2, growth=16, dense_layers=3, beta=0.2),
    "small": dict(features=48, blocks=5, growth=32, dense_layers=4, beta=0.2),
    "full": dict(features=64, blocks=23, growth=32, dense_layers=5, beta=0.2),
}


def build_esrgan(config):
    """ESRGAN 生成器基线：RRDB（残差密集块）+ PixelShuffle 上采样。

    与 RCAN 的残差通道注意力不同，RRDB 使用密集连接块 + 残差缩放 beta，
    是 ESRGAN 论文提出的主干结构。本程序只用 L1 损失训练（不包含对抗/感知损失），
    作为与 RCAN 对照的第二基线。
    """
    require_torch()
    f, blocks, scale = (config[k] for k in ("features", "blocks", "scale"))
    growth = config.get("growth", 32)
    dense_layers = config.get("dense_layers", 5)
    beta = config.get("beta", 0.2)

    class DenseLayer(nn.Module):
        def __init__(self, in_ch):
            super().__init__()
            self.conv = nn.Sequential(nn.Conv2d(in_ch, growth, 3, padding=1), nn.ReLU(inplace=True))

        def forward(self, x):
            return torch.cat([x, self.conv(x)], dim=1)

    class DenseBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList()
            in_ch = f
            for _ in range(dense_layers):
                self.layers.append(DenseLayer(in_ch))
                in_ch += growth
            self.conv = nn.Conv2d(in_ch, f, 1)

        def forward(self, x):
            out = x
            for layer in self.layers:
                out = layer(out)
            return x + beta*self.conv(out)

    class RRDB(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(*[DenseBlock() for _ in range(3)], nn.Conv2d(f, f, 3, padding=1))

        def forward(self, x):
            return x + beta*self.body(x)

    class Generator(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mean", torch.tensor([0.4488, 0.4371, 0.4040]).view(1, 3, 1, 1))
            self.head = nn.Conv2d(3, f, 3, padding=1)
            self.body = nn.Sequential(*[RRDB() for _ in range(blocks)], nn.Conv2d(f, f, 3, padding=1))
            upsample = []
            for s in ([2, 2] if scale == 4 else [scale]):
                upsample += [nn.Conv2d(f, f*s*s, 3, padding=1), nn.PixelShuffle(s)]
            self.tail = nn.Sequential(*upsample, nn.Conv2d(f, 3, 3, padding=1))

        def forward(self, x):
            h = self.head(x - self.mean)
            return self.tail(h + self.body(h)) + self.mean

    return Generator()


def build_by_config(model_cfg):
    """按 model_config 中的 model_type 选择 RCAN 或 ESRGAN 结构。"""
    if model_cfg.get("model_type") == "esrgan":
        return build_esrgan(model_cfg)
    return build_model(model_cfg)


def image_tensor(im):
    arr = np.asarray(im, dtype=np.float32).transpose(2, 0, 1).copy() / 255.0
    return torch.from_numpy(arr)


def tensor_image(x):
    arr = x.detach().cpu().squeeze(0).clamp(0, 1).permute(1, 2, 0).numpy()
    return Image.fromarray(np.rint(arr*255).astype(np.uint8))


class TrainingPatches:
    """每个样本由 seed 和绝对 index 确定，基线和改进使用相同裁剪与翻转。"""
    def __init__(self, files, cfg, start=0):
        self.files, self.cfg, self.start = files, cfg, start
        patch = cfg["patch_size"]
        for p in files:
            with Image.open(p) as im:
                if min(im.size) < patch:
                    raise ValueError(f"{p} 小于训练裁剪尺寸 {patch}，请减小 --patch-size。")

    def __len__(self):
        return self.cfg["steps"]*self.cfg["batch_size"] - self.start

    def __getitem__(self, offset):
        index = offset + self.start
        cfg = self.cfg
        # 独立 RNG 避免退化参数消耗随机数后改变下一张训练图片。
        crop_rng = np.random.default_rng(np.random.SeedSequence([cfg["seed"], index, 1]))
        deg_rng = np.random.default_rng(np.random.SeedSequence([cfg["seed"], index, 2]))
        hr = read_rgb(self.files[int(crop_rng.integers(len(self.files)))])
        p = cfg["patch_size"]
        x = int(crop_rng.integers(hr.width-p+1))
        y = int(crop_rng.integers(hr.height-p+1))
        hr = hr.crop((x, y, x+p, y+p))
        if crop_rng.random() < 0.5:
            hr = hr.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        hr = hr.rotate(int(crop_rng.integers(4))*90)
        params = level_parameters("bicubic")
        if cfg["mode"] == "augmented" and deg_rng.random() >= cfg["clean_prob"]:
            params = random_parameters(deg_rng, cfg["ablation"])
        lr = degrade(hr, cfg["scale"], params, deg_rng)
        return image_tensor(lr), image_tensor(hr)


# -------------------- 3. 统一评价：Y 通道、裁去 scale 边缘、逐图平均 --------------------
def y_channel(im):
    rgb = np.asarray(im, dtype=np.float64) / 255.0
    return (rgb @ np.array([65.481, 128.553, 24.966]) + 16.0) / 255.0


def psnr_ssim(sr, hr, scale):
    if sr.size != hr.size:
        raise ValueError(f"SR/HR 尺寸不匹配：{sr.size} vs {hr.size}")
    a, b = y_channel(sr), y_channel(hr)
    a, b = a[scale:-scale, scale:-scale], b[scale:-scale, scale:-scale]
    if min(a.shape) < 11:
        raise ValueError("裁边后图像不足 11 像素，不能计算规定的 SSIM。")
    mse = float(np.mean((a-b)**2))
    # 返回 inf 是 PSNR 的数学定义；JSON 汇总时统一写为字符串 Infinity。
    psnr = float(-10*np.log10(mse)) if mse > 0 else float("inf")
    mu_a = gaussian_filter(a, 1.5, truncate=3.5)
    mu_b = gaussian_filter(b, 1.5, truncate=3.5)
    va = gaussian_filter(a*a, 1.5, truncate=3.5) - mu_a*mu_a
    vb = gaussian_filter(b*b, 1.5, truncate=3.5) - mu_b*mu_b
    cov = gaussian_filter(a*b, 1.5, truncate=3.5) - mu_a*mu_b
    score = ((2*mu_a*mu_b+0.01**2)*(2*cov+0.03**2) /
             ((mu_a*mu_a+mu_b*mu_b+0.01**2)*(va+vb+0.03**2)))
    return psnr, float(score[5:-5, 5:-5].mean())


def infer_one(model, lr, device, scale):
    if model is None:
        return lr.resize((lr.width*scale, lr.height*scale), Image.Resampling.BICUBIC)
    model.eval()
    with torch.inference_mode():
        return tensor_image(model(image_tensor(lr).unsqueeze(0).to(device)))


def evaluate_rows(model, suite_path, manifest, device, out=None, source_limit=0):
    rows = []
    selected = {r["image"] for r in manifest["rows"]}
    if source_limit:
        selected = set(sorted(selected)[:source_limit])
    for row in manifest["rows"]:
        if row["image"] not in selected:
            continue
        hr, lr = read_rgb(Path(suite_path)/row["hr"]), read_rgb(Path(suite_path)/row["lr"])
        sr = infer_one(model, lr, device, manifest["scale"])
        psnr, ssim = psnr_ssim(sr, hr, manifest["scale"])
        rows.append(dict(image=row["image"], source_name=row["source_name"], level=row["level"],
                         psnr=psnr, ssim=ssim))
        if out is not None:
            dest = Path(out)/row["level"]/f'{row["image"]}.png'
            dest.parent.mkdir(parents=True, exist_ok=True)
            sr.save(dest)
    return rows


def summarize_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["level"]].append(row)
    result = {}
    for level, items in groups.items():
        p = float(np.mean([r["psnr"] for r in items]))
        result[level] = dict(psnr=p if math.isfinite(p) else "Infinity",
                             ssim=float(np.mean([r["ssim"] for r in items])), images=len(items))
    return result


def safe_checkpoint(path):
    require_torch()
    # 只加载此程序保存的普通字典和张量；不使用 weights_only=False。
    return torch.load(path, map_location="cpu", weights_only=True)


def load_model(path, device):
    ckpt = safe_checkpoint(path)
    model = build_by_config(ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


# -------------------- 4. 基线/改进训练与断点续训 --------------------
def train_model(cfg, train_hr, val_suite, out, device, workers=0, resume=False, cached=None):
    from torch.utils.data import DataLoader
    if cfg["patch_size"] % cfg["scale"] or cfg["patch_size"] < 16:
        raise ValueError("patch-size 必须不小于 16，且能被 scale 整除。")
    if cfg["steps"] < 1 or cfg["batch_size"] < 1 or cfg["val_every"] < 1:
        raise ValueError("steps、batch-size、val-every 必须大于 0。")
    if not 0 <= cfg["clean_prob"] <= 1:
        raise ValueError("clean-prob 必须在 0~1 之间。")
    files = image_files(train_hr)
    val = cached["val"] if cached else load_suite(val_suite)
    train_hashes = cached["train_hashes"] if cached else [file_hash(p) for p in files]
    if val["split"] != "validation" or val["scale"] != cfg["scale"]:
        raise ValueError("val 必须是相同 scale 的 validation 数据，不能用测试集选择模型。")
    check_disjoint(train_hashes, val)
    out = Path(out)
    if not resume:
        new_directory(out)
    elif not (out/"last.pt").exists():
        # experiment --resume 也能继续尚未开始的下一个种子。
        new_directory(out)
    seed_everything(cfg["seed"])
    if cfg["model_type"] == "esrgan":
        model_cfg = dict(ESRGAN_PRESETS[cfg["preset"]], scale=cfg["scale"], model_type="esrgan")
        model = build_esrgan(model_cfg).to(device)
    else:
        model_cfg = dict(PRESETS[cfg["preset"]], scale=cfg["scale"], model_type="rcan")
        model = build_model(model_cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.999))
    start, best = 0, -float("inf")
    if resume and (out/"last.pt").exists():
        old = safe_checkpoint(out/"last.pt")
        if old["train_config"] != cfg or old["val_suite_id"] != val["suite_id"] or old["train_hashes"] != train_hashes:
            raise ValueError("续训配置/图片与原实验不同。请恢复原参数，或换新输出目录。")
        model.load_state_dict(old["model"])
        optimizer.load_state_dict(old["optimizer"])
        start, best = old["step"], old["best_score"]
        log_file = out/"training.csv"
        if log_file.exists():
            with log_file.open(encoding="utf-8-sig", newline="") as f:
                kept = [r for r in csv.DictReader(f) if int(r["step"]) <= start]
            # 未保存断点后的日志将重算，先移除，避免续训后出现重复 step。
            csv_save(log_file, kept)
    if start >= cfg["steps"]:
        print(f"已完成，复用已训练模型：{out}", flush=True)
        return out/"best.pt"
    json_save(out/"config.json", dict(training=cfg, model=model_cfg, environment=environment(),
                                    train_hr=str(Path(train_hr).resolve()), val_suite=str(Path(val_suite).resolve()),
                                    selection="验证集 bicubic/mild/medium/severe 平均 PSNR 最大"))
    dataset = TrainingPatches(files, cfg, start=start*cfg["batch_size"])
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=False, num_workers=workers,
                        pin_memory=device.type == "cuda", drop_last=False)
    print(f"训练 {cfg['mode']} seed={cfg['seed']} preset={cfg['preset']} "
          f"参数量={sum(p.numel() for p in model.parameters()):,} 设备={device}", flush=True)
    log_path = out/"training.csv"
    with log_path.open("a" if start else "w", encoding="utf-8", newline="") as log:
        writer = csv.DictWriter(log, fieldnames=["step", "loss_l1", "lr", "val_score", "best_score"])
        if start == 0:
            writer.writeheader()
        for step, (lr_image, hr_image) in enumerate(loader, start=start+1):
            model.train()
            lr_value = cfg["lr"] * 0.5**((step-1)//max(1, cfg["steps"]//3))
            for group in optimizer.param_groups:
                group["lr"] = lr_value
            optimizer.zero_grad(set_to_none=True)
            pred = model(lr_image.to(device))
            loss = torch.nn.functional.l1_loss(pred, hr_image.to(device))
            if not torch.isfinite(loss):
                raise RuntimeError("训练损失出现 NaN/Inf，停止保存；请检查学习率和输入。")
            loss.backward()
            optimizer.step()
            val_score = ""
            if step % cfg["val_every"] == 0 or step == cfg["steps"]:
                val_rows = evaluate_rows(model, val_suite, val, device, source_limit=cfg["val_limit"])
                summary = summarize_rows(val_rows)
                val_score = float(np.mean([float(summary[x]["psnr"]) for x in LEVELS]))
                if not math.isfinite(val_score):
                    raise RuntimeError("验证分数非有限值，请检查验证图片。")
                improved = val_score > best
                best = max(best, val_score)
                checkpoint = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                  model_config=model_cfg, train_config=cfg, step=step, best_score=best,
                                  train_hashes=train_hashes, val_hashes=val["source_hashes"],
                                  val_suite_id=val["suite_id"], protocol=PROTOCOL)
                # 先写临时文件，再替换，减少中断时损坏上一次断点的风险。
                torch.save(checkpoint, out/"last.tmp")
                (out/"last.tmp").replace(out/"last.pt")
                if improved:
                    torch.save(checkpoint, out/"best.tmp")
                    (out/"best.tmp").replace(out/"best.pt")
                print(f"  step {step}/{cfg['steps']} L1={loss.item():.5f} 验证PSNR={val_score:.3f}", flush=True)
            elif step % 100 == 0:
                print(f"  step {step}/{cfg['steps']} L1={loss.item():.5f}", flush=True)
            writer.writerow(dict(step=step, loss_l1=float(loss.item()), lr=lr_value,
                                 val_score=val_score, best_score=best if math.isfinite(best) else ""))
            log.flush()
    return out/"best.pt"


def predict_shift(val_rows, test_rows, out):
    """在验证图片上拟合：退化PSNR = a + b*双三次PSNR；只在独立测试图片上打分。"""
    def paired(rows, level):
        lookup = {(r["image"], r["level"]): r for r in rows}
        pairs = []
        for row in rows:
            base = lookup.get((row["image"], "bicubic"))
            if row["level"] == level and base:
                if math.isfinite(row["psnr"]) and math.isfinite(base["psnr"]):
                    pairs.append((row["image"], base["psnr"], row["psnr"]))
        return pairs
    report, predictions = {}, []
    for level in LEVELS[1:]:
        train, test = paired(val_rows, level), paired(test_rows, level)
        if len(train) < 10 or len(test) < 3 or np.std([r[1] for r in train]) < 1e-8:
            report[level] = dict(status="未拟合：至少需10张验证图、3张测试图及非恒定分数")
            continue
        x = np.array([[1.0, r[1]] for r in train])
        y = np.array([r[2] for r in train])
        coeff = np.linalg.lstsq(x, y, rcond=None)[0]
        actual = np.array([r[2] for r in test])
        estimated = np.array([[1.0, r[1]] for r in test]) @ coeff
        error = estimated-actual
        denominator = float(np.sum((actual-actual.mean())**2))
        rho = None
        if np.std(estimated) > 1e-8 and np.std(actual) > 1e-8:
            rho = float(spearmanr(estimated, actual).statistic)
        report[level] = dict(status="仅预测该固定模型在不同图片上的配对模拟退化PSNR",
                             validation_images=len(train), test_images=len(test), intercept=float(coeff[0]),
                             slope=float(coeff[1]), mae=float(np.mean(abs(error))),
                             rmse=float(np.sqrt(np.mean(error**2))),
                             r2=1-float(np.sum(error**2))/denominator if denominator > 0 else None,
                             spearman=rho)
        for item, pred in zip(test, estimated):
            predictions.append(dict(image=item[0], level=level, bicubic_psnr=item[1],
                                    degraded_psnr=item[2], predicted_psnr=float(pred)))
    json_save(Path(out)/"prediction_metrics.json", report)
    csv_save(Path(out)/"predictions.csv", predictions)


def _paired_shift(rows, level):
    """抽取 (image, bicubic_psnr, degraded_psnr) 配对；同一图片需有 bicubic 档。"""
    lookup = {(r["image"], r["level"]): r for r in rows}
    pairs = []
    for row in rows:
        base = lookup.get((row["image"], "bicubic"))
        if row["level"] == level and base:
            if math.isfinite(row["psnr"]) and math.isfinite(base["psnr"]):
                pairs.append((row["image"], base["psnr"], row["psnr"]))
    return pairs


def _score_shift(coeff, pairs):
    actual = np.array([r[2] for r in pairs])
    estimated = np.array([[1.0, r[1]] for r in pairs]) @ coeff
    error = estimated - actual
    rho = None
    if np.std(estimated) > 1e-8 and np.std(actual) > 1e-8:
        rho = float(spearmanr(estimated, actual).statistic)
    return dict(images=len(pairs), intercept=float(coeff[0]), slope=float(coeff[1]),
                mae=float(np.mean(abs(error))), rmse=float(np.sqrt(np.mean(error**2))),
                spearman=rho)


def predict_shift_cross(val_rows, synth_test_rows, real_test_rows, out):
    """合成→真实域偏移预测闭环验证。

    用合成退化档（验证集）拟合 predict_shift 预测器（退化PSNR = a + b*双三次PSNR），
    分别对合成退化测试集（域内）和真实退化测试集（跨域）打分，
    输出预测误差（MAE/RMSE）与 Spearman 相关系数，量化合成→真实的域偏移。
    """
    report, predictions = {}, []
    for level in LEVELS[1:]:
        train = _paired_shift(val_rows, level)
        synth_test = _paired_shift(synth_test_rows, level)
        real_test = _paired_shift(real_test_rows, level)
        if len(train) < 10 or len(synth_test) < 3 or len(real_test) < 3 or np.std([r[1] for r in train]) < 1e-8:
            report[level] = dict(status="未拟合：至少需10张验证图、3张合成与真实测试图及非恒定分数")
            continue
        coeff = np.linalg.lstsq(np.array([[1.0, r[1]] for r in train]),
                                np.array([r[2] for r in train]), rcond=None)[0]
        report[level] = dict(fit_images=len(train), fit_domain="合成退化验证集",
                             domain_in=dict(status="合成退化测试集（域内）", **_score_shift(coeff, synth_test)),
                             cross_domain=dict(status="真实退化测试集（跨域）", **_score_shift(coeff, real_test)))
        for item, pred in zip(real_test, np.array([[1.0, r[1]] for r in real_test]) @ coeff):
            predictions.append(dict(image=item[0], level=level, bicubic_psnr=item[1],
                                    real_degraded_psnr=item[2], predicted_psnr=float(pred)))
    json_save(Path(out)/"shift_metrics.json", report)
    csv_save(Path(out)/"real_predictions.csv", predictions)


def shift_check(checkpoint, synth_val, synth_test, real_test, out, device):
    """合成→真实域偏移预测闭环验证命令：同一模型评估三个套件并输出预测误差。"""
    model, ckpt = load_model(checkpoint, device)
    scale = ckpt["model_config"]["scale"]
    val, test, real = load_suite(synth_val), load_suite(synth_test), load_suite(real_test)
    if val["split"] != "validation" or val["scale"] != scale:
        raise ValueError("synth-val 必须是相同 scale 的 validation 数据（用于拟合预测器）。")
    if test["split"] != "test" or test["scale"] != scale:
        raise ValueError("synth-test 必须是相同 scale 的 test 数据。")
    if real["split"] != "test" or real["scale"] != scale:
        raise ValueError("real-test 必须是相同 scale 的 test 数据。")
    if set(test["source_hashes"]) != set(real["source_hashes"]):
        raise ValueError("真实退化套件与合成退化套件必须使用相同 HR 图片，才能配对预测。")
    check_disjoint(ckpt["train_hashes"], val, test)
    check_disjoint(ckpt["train_hashes"], val, real)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    val_rows = evaluate_rows(model, synth_val, val, device)
    test_rows = evaluate_rows(model, synth_test, test, device)
    real_rows = evaluate_rows(model, real_test, real, device)
    csv_save(out/"synth_val.csv", val_rows)
    csv_save(out/"synth_test.csv", test_rows)
    csv_save(out/"real_test.csv", real_rows)
    predict_shift_cross(val_rows, test_rows, real_rows, out)
    print(f"域偏移预测闭环完成：{out}。shift_metrics.json 含 MAE/RMSE/Spearman。", flush=True)
    return out


def evaluate_model(checkpoint, suite, out, device, val_suite=None, save_images=False, cached_test=None):
    test = cached_test if cached_test else load_suite(suite)
    if test["split"] != "test":
        raise ValueError("evaluate 的 suite 必须是 test；validation 仅用于选模型和拟合预测器。")
    if checkpoint is None:
        model, ckpt, method, seed = None, None, "bicubic_interpolation", -1
    else:
        model, ckpt = load_model(checkpoint, device)
        cfg = ckpt["train_config"]
        if test["scale"] != cfg["scale"]:
            raise ValueError("模型倍率与评估数据倍率不一致。")
        if set(test["source_hashes"]) & set(ckpt["train_hashes"] + ckpt["val_hashes"]):
            raise ValueError("测试图片与模型训练/验证图片重复。")
        method, seed = cfg["mode"], cfg["seed"]
        if method == "augmented" and cfg["ablation"] != "all":
            method += "_" + cfg["ablation"]
        if cfg.get("model_type") == "esrgan":
            method += "_esrgan"
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = evaluate_rows(model, suite, test, device, out/"images" if save_images else None)
    csv_save(out/"per_image.csv", rows)
    result = dict(method=method, seed=seed, protocol=PROTOCOL, suite_id=test["suite_id"],
                  scale=test["scale"], metrics=summarize_rows(rows), environment=environment(),
                  train_config=ckpt["train_config"] if ckpt else None,
                  model_config=ckpt["model_config"] if ckpt else None,
                  val_suite_id=ckpt["val_suite_id"] if ckpt else None,
                  train_data_id=hashlib.sha256("\n".join(ckpt["train_hashes"]).encode()).hexdigest() if ckpt else None,
                  selected_step=ckpt["step"] if ckpt else None,
                  checkpoint_sha256=file_hash(checkpoint) if checkpoint else None)
    json_save(out/"summary.json", result)
    if val_suite is not None:
        val = load_suite(val_suite)
        if val["split"] != "validation" or val["scale"] != test["scale"]:
            raise ValueError("预测器验证集的 split/scale 不正确。")
        check_disjoint(ckpt["train_hashes"] if ckpt else [], val, test)
        val_rows = evaluate_rows(model, val_suite, val, device)
        csv_save(out/"predictor_validation.csv", val_rows)
        predict_shift(val_rows, rows, out)
    print(f"评估完成：{method}, seed={seed} -> {out}", flush=True)
    return result


def analyze_results(results, out):
    summaries = []
    for p in sorted(Path(results).rglob("summary.json")):
        d = json_load(p)
        d["folder"] = str(p.parent)
        summaries.append(d)
    if not summaries:
        raise ValueError("找不到评估结果 summary.json。")
    if len({(x["suite_id"], x["protocol"]) for x in summaries}) != 1:
        raise ValueError("结果来自不同测试集/指标协议，不能直接汇总。")
    indexed = {(x["method"], x["seed"]): x for x in summaries}
    if len(indexed) != len(summaries):
        raise ValueError("相同 method/seed 有重复实验，请分开汇总，避免将重复结果当作独立种子。")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    def mean_sd(values):
        a = np.array(values, dtype=float)
        return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0
    grouped = defaultdict(list)
    for d in summaries:
        for level, metrics in d["metrics"].items():
            grouped[(d["method"], level)].append(metrics)
    table = []
    for (method, level), data in sorted(grouped.items()):
        pm, ps = mean_sd([x["psnr"] for x in data])
        sm, ss = mean_sd([x["ssim"] for x in data])
        table.append(dict(method=method, level=level, seed_count=len(data),
                          psnr_mean=pm, psnr_std=ps, ssim_mean=sm, ssim_std=ss))
    csv_save(out/"summary.csv", table)
    gains, failures, gaps = [], [], []
    methods = sorted({x["method"] for x in summaries if x["method"].startswith("augmented")})
    for method in methods:
        matches = []
        for (name, seed), alt in indexed.items():
            base = indexed.get(("baseline", seed))
            if base is None and method.endswith("_esrgan"):
                base = indexed.get(("baseline_esrgan", seed))
            if name == method and base:
                if (base["train_data_id"], base["val_suite_id"], base["model_config"]) != (alt["train_data_id"], alt["val_suite_id"], alt["model_config"]):
                    raise ValueError("配对基线和改进实验的训练数据、验证数据或网络结构不同。")
                for key in ("preset", "steps", "batch_size", "patch_size", "scale", "lr", "val_every", "val_limit"):
                    if base["train_config"][key] != alt["train_config"][key]:
                        raise ValueError(f"baseline 与 {method} 的 {key} 不同，训练预算/协议不公平。")
                matches.append((seed, base, alt))
        for level in summaries[0]["metrics"]:
            deltas = [float(a["metrics"][level]["psnr"])-float(b["metrics"][level]["psnr"])
                      for _, b, a in matches]
            if deltas:
                avg, sd = mean_sd(deltas)
                gains.append(dict(method=method, level=level, paired_seeds=len(deltas),
                                  gain_db_mean=avg, gain_db_std=sd,
                                  target_0_3db_observed=avg >= 0.3,
                                  at_least_3_seeds=len(deltas) >= 3))
        for seed, base, alt in matches:
            def get_rows(item):
                with (Path(item["folder"])/"per_image.csv").open(encoding="utf-8-sig", newline="") as f:
                    return {(r["image"], r["level"]): r for r in csv.DictReader(f)}
            b_rows, a_rows = get_rows(base), get_rows(alt)
            for key in sorted(b_rows.keys() & a_rows.keys()):
                b, a = b_rows[key], a_rows[key]
                delta = float(a["psnr"])-float(b["psnr"])
                failures.append(dict(method=method, seed=seed, image=key[0], level=key[1],
                                     source_name=b["source_name"], baseline_psnr=b["psnr"],
                                     augmented_psnr=a["psnr"], gain_db=delta))
    csv_save(out/"paired_gain.csv", gains)
    csv_save(out/"per_image_gain_sorted.csv", sorted(failures, key=lambda x:x["gain_db"]))
    for d in summaries:
        for level in LEVELS[1:]:
            gaps.append(dict(method=d["method"], seed=d["seed"], level=level,
                             domain_gap_db=float(d["metrics"]["bicubic"]["psnr"])-float(d["metrics"][level]["psnr"])))
    csv_save(out/"domain_gap.csv", gaps)
    # 不把同一图片的不同退化版本当作独立随机种子。
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for condition_names, filename in [(list(LEVELS), "severity_curve.png"),
                                      (sorted(x for x in summaries[0]["metrics"] if x.startswith("scan_")), "scan_curve.png")]:
        if not condition_names:
            continue
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for method in sorted({x["method"] for x in table}):
            entries = {x["level"]:x for x in table if x["method"] == method}
            ax.errorbar(range(len(condition_names)), [entries[x]["psnr_mean"] for x in condition_names],
                        yerr=[entries[x]["psnr_std"] for x in condition_names], marker="o", capsize=3, label=method)
        ax.set_xticks(range(len(condition_names)), condition_names)
        ax.set_ylabel("PSNR (dB), mean +/- sample SD over seeds")
        ax.set_xlabel("Simulated degradation condition")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out/filename, dpi=180)
        plt.close(fig)
    lines = ["A09 自动分析（仅当前数据与当前训练预算）", "",
             "paired_gain.csv：相同种子的改进减基线；均值≥0.3 dB 仅表示当前观察满足数值目标。",
             "至少3种子是重复实验要求，不等于统计显著；少于3种子不能作为正式重复实验。",
             "per_image_gain_sorted.csv：从收益最差到最好排列，负数是失败案例。",
             "domain_gap.csv：双三次条件PSNR减去退化条件PSNR。",
             "prediction_metrics.json 在每个 evaluation 子目录；预测器只在验证图片拟合。",
             "模拟退化结果不能直接证明真实拍摄效果。NIQE与主观观察需另行报告。"]
    (out/"结果解读.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"分析完成：{out}", flush=True)


# -------------------- 5. 真实无配对图片：超分输出与可选 NIQE --------------------
def infer_folder(checkpoint, source, out, device, niqe=False):
    model, ckpt = load_model(checkpoint, device)
    scale = ckpt["model_config"]["scale"]
    files = image_files(source)
    out = new_directory(out)
    metric = None
    if niqe:
        try:
            import pyiqa
        except ImportError as exc:
            raise RuntimeError("NIQE 为可选功能，请先执行 python -m pip install pyiqa") from exc
        metric = pyiqa.create_metric("niqe", device=device)
    rows = []
    for p in files:
        lr = read_rgb(p)
        sr = infer_one(model, lr, device, scale)
        bicubic = lr.resize(sr.size, Image.Resampling.BICUBIC)
        relative = p.relative_to(source) if Path(source).is_dir() else Path(p.name)
        dest = out/"sr"/relative.parent/f"{relative.name}_x{scale}.png"
        dest.parent.mkdir(parents=True, exist_ok=True)
        sr.save(dest)
        base_dest = out/"bicubic"/relative.parent/dest.name
        base_dest.parent.mkdir(parents=True, exist_ok=True)
        bicubic.save(base_dest)
        row = dict(image=str(relative), width=sr.width, height=sr.height,
                   sr_niqe="", bicubic_niqe="", status="NIQE 未启用")
        if metric is not None:
            if min(sr.size) < 192:
                row["status"] = "跳过NIQE：图像太小（本程序要求短边至少192像素）"
            else:
                try:
                    with torch.inference_mode():
                        a = float(metric(image_tensor(sr).unsqueeze(0).to(device)).item())
                        b = float(metric(image_tensor(bicubic).unsqueeze(0).to(device)).item())
                    if not math.isfinite(a) or not math.isfinite(b):
                        raise ValueError("非有限NIQE分数，图片可能过小或缺少纹理")
                    row.update(sr_niqe=a, bicubic_niqe=b, status="ok")
                except Exception as exc:
                    row["status"] = f"NIQE失败：{type(exc).__name__}: {exc}"
        rows.append(row)
    csv_save(out/"real_images.csv", rows)
    json_save(out/"inference_config.json", dict(scale=scale, checkpoint_sha256=file_hash(checkpoint),
                                               niqe=niqe, environment=environment(),
                                               note="无配对真实图片不计算PSNR/SSIM；NIQE越低通常越好，需结合主观观察"))
    print(f"真实图片推理完成：{out}。NIQE 成功 {sum(r['status']=='ok' for r in rows)}/{len(rows)} 张。", flush=True)


def training_config(args, mode=None, seed=None):
    keys = ("preset", "scale", "steps", "batch_size", "patch_size", "lr", "clean_prob",
            "ablation", "val_every", "val_limit", "model_type")
    cfg = {k:getattr(args, k) for k in keys}
    cfg["mode"] = mode if mode is not None else args.mode
    cfg["seed"] = seed if seed is not None else args.seed
    if cfg["mode"] == "baseline":
        cfg["ablation"] = "all"
    return cfg


def experiment(args):
    device = select_device(args.device)
    out = Path(args.out)
    if not args.resume:
        new_directory(out)
    else:
        out.mkdir(parents=True, exist_ok=True)
    seeds = list(dict.fromkeys(int(x.strip()) for x in args.seeds.split(",")))
    if not seeds or min(seeds) < 0:
        raise ValueError("seeds 需为非负整数，如 0,1,2。")
    if len(seeds) < 3:
        print("提示：当前不足3个种子，仅适合流程检查。", flush=True)
    val, test = load_suite(args.val), load_suite(args.test)
    if val["split"] != "validation" or test["split"] != "test":
        raise ValueError("val/test 的 split 标记错误。")
    if val["scale"] != args.scale or test["scale"] != args.scale:
        raise ValueError("实验 scale 与数据倍率不一致。")
    hashes = [file_hash(p) for p in image_files(args.train_hr)]
    check_disjoint(hashes, val, test)
    cached = dict(val=val, train_hashes=hashes)
    evaluate_model(None, args.test, out/"evaluations"/"bicubic", device, cached_test=test)
    for seed in seeds:
        for mode in ("baseline", "augmented"):
            cfg = training_config(args, mode, seed)
            tag = mode if mode == "baseline" or args.ablation == "all" else mode+"_"+args.ablation
            name = f"{tag}_seed{seed}"
            checkpoint = train_model(cfg, args.train_hr, args.val, out/"models"/name,
                                     device, args.workers, args.resume, cached)
            evaluate_model(checkpoint, args.test, out/"evaluations"/name, device,
                           args.val, args.save_images, test)
    analyze_results(out/"evaluations", out/"analysis")


def demo(args):
    # 自造彩色纹理只验证软件流程，不能替代 DIV2K 或用来支持研究结论。
    root = new_directory(args.out)
    for split, count, seed in [("train_hr", 8, 150), ("val_hr", 10, 250), ("test_hr", 4, 350)]:
        folder = root/"data"/split
        folder.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(seed)
        yy, xx = np.mgrid[:64, :64]
        for index in range(count):
            phase = rng.uniform(0, 6.28, 3)
            arr = np.stack([125+55*np.sin(xx/(3+index%5)+phase[k])+45*np.cos(yy/(5+k)+phase[k])
                            for k in range(3)], axis=-1)
            im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
            draw = ImageDraw.Draw(im)
            x, y = int(rng.integers(2, 30)), int(rng.integers(2, 30))
            draw.rectangle((x, y, x+20, y+15), outline=tuple(int(v) for v in rng.integers(0, 256, 3)), width=2)
            im.save(folder/f"{index:03d}.png")
    prepare_suite(root/"data"/"val_hr", root/"validation", "validation", seed=2026)
    prepare_suite(root/"data"/"test_hr", root/"test", "test", seed=2027, scan_points=3)
    options = argparse.Namespace(train_hr=str(root/"data"/"train_hr"), val=str(root/"validation"),
                                 test=str(root/"test"), out=str(root/"runs"), device=args.device,
                                 preset="tiny", scale=4, steps=8, batch_size=2, patch_size=48,
                                 lr=1e-4, clean_prob=0.2, ablation="all", val_every=4, val_limit=2,
                                 seeds="0,1,2", workers=0, resume=False, save_images=True,
                                 model_type="rcan")
    experiment(options)
    (root/"仅用于流程验证.txt").write_text("本目录使用人工纹理和每模型8步训练，仅检查代码流程。不能作为A09实验结果。", encoding="utf-8")
    print("DEMO 完成。这不是正式训练结果；正式步骤见 README_中文步骤.md。", flush=True)


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", type=int, default=4, help="CPU线程数；全局选项放在子命令之前")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="查看环境与CUDA可用情况")
    p = sub.add_parser("split", help="把独立HR集合划分为验证集和内部测试集")
    p.add_argument("--source", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--val-count", type=int, default=50)
    p.add_argument("--seed", type=int, default=2026)
    p = sub.add_parser("prepare", help="固定生成双三次与多档模拟退化配对数据")
    p.add_argument("--hr", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--split", choices=["validation", "test"], required=True)
    p.add_argument("--scale", type=int, choices=[2, 3, 4], default=4)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--limit", type=int, default=0, help="0代表使用全部原图")
    p.add_argument("--scan-points", type=int, default=0, help="额外的连续强度扫描点数，0为关闭")
    p = sub.add_parser("prepare-real", help="构造真实相机管线退化配对集（光学PSF/传感器噪声/相机内JPEG）")
    p.add_argument("--hr", required=True, help="必须与合成退化套件使用相同 HR 目录，才能配对预测")
    p.add_argument("--out", required=True)
    p.add_argument("--split", choices=["validation", "test"], default="test")
    p.add_argument("--scale", type=int, choices=[2, 3, 4], default=4)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--limit", type=int, default=0, help="0代表使用全部原图")

    def training_arguments(p):
        p.add_argument("--train-hr", required=True)
        p.add_argument("--val", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--preset", choices=PRESETS, default="small")
        p.add_argument("--scale", type=int, choices=[2, 3, 4], default=4)
        p.add_argument("--steps", type=int, default=1000)
        p.add_argument("--batch-size", type=int, default=4)
        p.add_argument("--patch-size", type=int, default=96)
        p.add_argument("--lr", type=float, default=1e-4)
        p.add_argument("--clean-prob", type=float, default=0.2)
        p.add_argument("--ablation", choices=["all", "no-blur", "no-noise", "no-jpeg"], default="all")
        p.add_argument("--model-type", choices=["rcan", "esrgan"], default="rcan", help="基线结构：RCAN 或 ESRGAN(RRDB)")
        p.add_argument("--val-every", type=int, default=250)
        p.add_argument("--val-limit", type=int, default=0, help="每档验证图上限；0为全量")
        p.add_argument("--workers", type=int, default=0, help="Windows先用0，GPU/Linux可酌情增加")
        p.add_argument("--device", default="auto", help="auto/cpu/cuda/cuda:0")
        p.add_argument("--resume", action="store_true", help="按原配置从last.pt继续")
    p = sub.add_parser("train", help="训练单个模型")
    training_arguments(p)
    p.add_argument("--mode", choices=["baseline", "augmented"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("experiment", help="一条命令完成两组训练、三个种子、评估和汇总")
    training_arguments(p)
    p.add_argument("--test", required=True)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--save-images", action="store_true")
    p = sub.add_parser("evaluate", help="对冻结测试集计算PSNR/SSIM")
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--checkpoint")
    choice.add_argument("--bicubic", action="store_true")
    p.add_argument("--suite", required=True)
    p.add_argument("--validation", help="可选：仅在此验证集拟合域偏移预测器")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--save-images", action="store_true")
    p = sub.add_parser("shift-check", help="合成→真实域偏移预测闭环：合成验证拟合预测器，真实退化测试打分")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--synth-val", required=True, help="合成退化验证集（拟合 predict_shift 预测器）")
    p.add_argument("--synth-test", required=True, help="合成退化测试集（域内打分基准）")
    p.add_argument("--real-test", required=True, help="真实退化配对测试集（跨域打分；HR 须与合成测试相同）")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="auto")
    p = sub.add_parser("analyze", help="汇总已有的同一测试集评估结果")
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("infer", help="处理真实图片，可选NIQE；无GT不算PSNR")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--niqe", action="store_true")
    p = sub.add_parser("demo", help="无需下载数据的极小规模流程检查")
    p.add_argument("--out", default="a09_demo")
    p.add_argument("--device", default="cpu")
    return parser


def main():
    args = make_parser().parse_args()
    if args.threads < 1:
        raise ValueError("threads 必须大于 0。")
    if torch is not None:
        torch.set_num_threads(args.threads)
    if args.command == "doctor":
        print(json.dumps(environment(), ensure_ascii=False, indent=2))
    elif args.command == "split":
        split_holdout(args.source, args.out, args.val_count, args.seed)
    elif args.command == "prepare":
        prepare_suite(args.hr, args.out, args.split, args.scale, args.seed, args.limit, args.scan_points)
    elif args.command == "prepare-real":
        prepare_real_suite(args.hr, args.out, args.split, args.scale, args.seed, args.limit)
    elif args.command == "train":
        device = select_device(args.device)
        train_model(training_config(args), args.train_hr, args.val, args.out, device, args.workers, args.resume)
    elif args.command == "experiment":
        experiment(args)
    elif args.command == "evaluate":
        evaluate_model(args.checkpoint, args.suite, args.out, select_device(args.device), args.validation, args.save_images)
    elif args.command == "shift-check":
        shift_check(args.checkpoint, args.synth_val, args.synth_test, args.real_test,
                    args.out, select_device(args.device))
    elif args.command == "analyze":
        analyze_results(args.results, args.out)
    elif args.command == "infer":
        infer_folder(args.checkpoint, args.input, args.out, select_device(args.device), args.niqe)
    elif args.command == "demo":
        require_torch()
        demo(args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("已中断。若已生成 last.pt，可用完全相同的命令加 --resume 继续。")
        raise SystemExit(130)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        raise SystemExit(f"错误：{exc}") from exc
