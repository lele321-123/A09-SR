# A09 图像超分辨率域偏移分析与随机退化增广

本仓库包含核心实验脚本 `a09_sr.py`，完全满足课程可复现代码要求。

## 1. 环境配置
- **Python**: 3.10+ (推荐 3.12)
- **核心依赖**:
  - `torch`, `torchvision` (建议安装对应 CUDA 版本的 PyTorch)
  - `numpy`, `Pillow`, `scipy`
  - `matplotlib` (用于绘制图表)
  - `pyiqa` (可选，仅用于 NIQE 评估)
- **快速检查环境**: 
  ```bash
  python a09_sr.py doctor
