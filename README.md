# 台球击球动作分析框架（插件化可扩展版）

本仓库采用**感知层与指标层解耦 + 插件自动注册 + 配置驱动**的架构，支持各指标并行开发、按需启用与独立评测，同时兼容**单张图片**与**视频序列**、预留**多机位**扩展。

> 原有传统视觉原型 [analyze_rear_view.py](analyze_rear_view.py) 保留作参考对照。

## 1. 快速开始

### 安装依赖（推荐 `uv` 或 `pip`）
```powershell
uv venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```
默认姿态后端为 **`rtmlib`（Halpe26 / `BodyWithFeet`，ONNXRuntime CPU 即可运行，原生输出脚跟、大脚趾、小脚趾）**。首次运行会自动下载轻量 ONNX 权重。

### 1) 从现有视频抽取干净的单帧测试图
```powershell
.\.venv\Scripts\python.exe scripts/extract_samples.py --input "C后面" --output "datasets/m6_foot_align/images"
```

### 2) 运行 `M6 脚踩进球线`（单图或目录）
```powershell
# 跑整个目录并生成拼图 grid.jpg
.\.venv\Scripts\python.exe scripts/run_metric.py --metric m6_foot_align --input "datasets/m6_foot_align/images" --output "output_v2/m6" --draw-pose --grid

# 跑任意一张新图片
.\.venv\Scripts\python.exe scripts/run_metric.py --metric m6_foot_align --input "path/to/new_photo.jpg" --output "output_v2/single" --draw-pose
```

### 3) 用人工标注进球线解耦调试 M6（不依赖自动球杆检测）
复制 `datasets/m6_foot_align/labels.example.json` 为 `labels.json` 并填好标注后：
```powershell
.\.venv\Scripts\python.exe scripts/run_metric.py --metric m6_foot_align --input "datasets/m6_foot_align/images" --cue-backend mock_gt --gt-file "datasets/m6_foot_align/labels.json"
```

### 4) 批量评测与自动导出 Badcase
```powershell
.\.venv\Scripts\python.exe scripts/eval_metric.py --metric m6_foot_align --dataset "datasets/m6_foot_align" --output "output_eval/m6"
```

## 2. 如何并行新增一个指标？

只需在 `src/billiards/metrics/` 下新建一个文件，继承 `BaseMetric` 并加上 `@register_metric`（**无需修改 `pipeline.py`**）：

```python
from billiards.core.registry import register_metric
from billiards.core.schema import AnalysisContext, MetricResult
from billiards.metrics.base import BaseMetric

@register_metric
class M4ForearmAngle(BaseMetric):
    id = "m4_forearm_angle"
    name = "小臂垂直偏角 (M4)"
    mode = "frame"                  # "frame"（单图）或 "sequence"（视频）
    supported_views = ("rear",)     # 适用机位
    requires = ("pose",)            # 只声明所需感知能力，框架自动按需调度

    def compute(self, ctx: AnalysisContext) -> MetricResult:
        ...

    def draw(self, vis, result, ctx):
        ...
```

随后在 `configs/default.yaml` 的 `metrics.enabled` 中加入 `m4_forearm_angle`，并在 `configs/thresholds.yaml` 中补充评分规则即可。
