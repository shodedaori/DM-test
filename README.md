# diffusion_bench

实验框架：对比不同扩散模型 + Scheduler 组合，用奖励模型（ImageReward、HPSv2 等）打分，输出分数分布可视化。

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# （可选）安装 HPSv2
bash setup_hps.sh

# 查看实验组合数，不实际运行
python cli.py run config/example.yaml --dry-run

# 运行实验
python cli.py run config/example.yaml
```

## 目录结构

```
cli.py          # CLI 入口
experiment.py   # 主循环：生成 → 打分 → 保存
generator.py    # Pipeline 缓存 + Scheduler 切换 + 推理
scorers.py      # 可插拔打分器
results.py      # CSV/JSON 保存 + 可视化

config/
└── example.yaml    # 示例配置

outputs/<experiment_name>/
├── images/         # 生成的图片（文件名编码所有元数据）
├── results.csv
├── results.json
└── plots/          # violin / box / heatmap 图表
```

## 配置说明

编辑 `config/example.yaml`（或新建自己的配置文件）：

```yaml
experiment:
  name: "my_sweep"
  output_dir: "./outputs"

models:
  - id: "stabilityai/stable-diffusion-xl-base-1.0"
    alias: "sdxl"
    dtype: "float16"
    device: "cuda"

schedulers:
  - ddim
  - dpm++_2m
  - euler
  - euler_a
  - unipc

prompts:
  - "a golden retriever in a sunflower field"

seeds: [42, 123, 7, 999]

generation:
  num_inference_steps: 30
  guidance_scale: 7.5
  width: 1024
  height: 1024

scorers:
  - image_reward   # pip install image-reward
  # - hpsv2        # bash setup_hps.sh

results:
  generate_plots: true
  plot_types: [violin, box, heatmap]
```

## 支持的 Scheduler

| 配置键 | 类 |
|---|---|
| `ddim` | DDIMScheduler |
| `dpm++_2m` | DPMSolverMultistepScheduler |
| `dpm++_sde` | DPMSolverSDEScheduler |
| `euler` | EulerDiscreteScheduler |
| `euler_a` | EulerAncestralDiscreteScheduler |
| `pndm` | PNDMScheduler |
| `unipc` | UniPCMultistepScheduler |
| `lms` | LMSDiscreteScheduler |

## 支持的打分器

| 配置键 | 安装 |
|---|---|
| `image_reward` | `pip install image-reward` |
| `hpsv2` | `bash setup_hps.sh` |

## CLI 参数

```bash
python cli.py run <config.yaml> [选项]

  --dry-run              打印组合数量，不生成图片
  --scorers S1 S2 ...    覆盖配置中的 scorers 列表
  --verbose / -v         开启 DEBUG 日志
```

## 扩展：添加新打分器

在 `diffusion_bench/scorers.py` 中：

```python
class MyScorer(BaseScorer):
    name = "my_scorer"

    def load(self) -> None:
        import my_package
        self._model = my_package.load(...)

    def score(self, image: Image.Image, prompt: str) -> float:
        return float(self._model.score(image, prompt))

# 注册到 registry
_SCORER_REGISTRY["my_scorer"] = MyScorer
```

然后在 YAML 的 `scorers` 列表中加上 `my_scorer` 即可。
