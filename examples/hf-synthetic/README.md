# 用 Hugging Face 合成数据批量定位 100 个事件

这个实例使用公开归档中的带噪声 FMM 定位测试集和配套的 `time.v1.0` P/S 走时模型。归档修订为 `6c31829582fe7db45beab0aa56c5a1d8afa3e0e7`。原数据由 Ziye Yu、Xin Liu、Yuqi Cai、Zemin Liu、Pingping Wu、Jiayan Tan 和 Jinqing Sun 发布，许可为 CC BY 4.0。[归档 DOI](https://doi.org/10.57967/hf/10360) · [固定版本测试数据](https://huggingface.co/cangyeone/robust_bayes_location/blob/6c31829582fe7db45beab0aa56c5a1d8afa3e0e7/data/synthetic/loc.synth_arrivals_skfmm_noise.new.txt) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

从原始文件里筛出至少有四个不同台站位置的 2,998 个事件，再按出现顺序等分并取每段的中点，共选 100 个。保留选中事件的全部 2,817 条 P/S 拾取，包括原数据施加的粗差。源文件的合成秒轴以 `2022-09-05T00:00:00Z` 为统一锚点。P 相以 Unix 秒编码，S 相以带小数秒的 ISO 8601 编码。已知震源位置、深度和发震时刻只用于结果对照。

| 文件 | 内容 |
|---|---|
| [stations.jsonl](stations.jsonl) | 去重后的台站目录，一行一个台站，包含台站 ID 和经纬度 |
| [events.jsonl](events.jsonl) | 一行一个事件，包含事件 ID、震相和到时，拾取通过 `station_id` 引用目录 |
| [locator-options.json](locator-options.json) | 独立的定位参数，包含搜索深度、多起点、步长和异常 Z 开关 |
| [result.jsonl](result.jsonl) | 实际 CPU 运行的 100 条结果，一行一个事件，含模型元数据、定位、椭球和逐台逐相误差 |
| [summary.json](summary.json) | 运行统计、输入校验值和真值对照摘要 |
| [accuracy/events.jsonl](accuracy/events.jsonl) | 同一批事件的逐事件真值、C++ CUDA 与旧 Python CUDA 定位解和误差 |
| [accuracy/summary.json](accuracy/summary.json) | 两版绝对误差统计、逐事件胜负计数和输入输出校验值 |

## 直接运行

从仓库根目录运行。全批共享同一台站目录。定位程序把多个事件的候选点对合并推理，按事件逐行写入结果。只定位一个事件时，可从事件文件取一行传入同一个接口，台站目录照常加载。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
mkdir -p .cache/hf-synthetic
build/seismicx-locate --model-config models/time.v1.0.model.json \
  --locator-config examples/hf-synthetic/locator-options.json \
  --stations examples/hf-synthetic/stations.jsonl \
  --events examples/hf-synthetic/events.jsonl --device cpu \
  > .cache/hf-synthetic/result.jsonl
```

```bash
head -n 1 examples/hf-synthetic/events.jsonl \
  | build/seismicx-locate --preset time.v1.0 \
    --locator-config examples/hf-synthetic/locator-options.json \
    --stations examples/hf-synthetic/stations.jsonl --events -
```

可用 jq 从结果文件中读取定位和拾取字段。例如查看第一条结果，或筛出该事件被 Z 排除的拾取。

```bash
head -n 1 examples/hf-synthetic/result.jsonl \
  | jq '{id, metadata, event, error_ellipsoid, used_station_count}'
head -n 1 examples/hf-synthetic/result.jsonl \
  | jq '.arrivals[] | select(.z_excluded) |
        {station_id, phase, observed_travel_time_s, travel_time_s, residual_s, z_exclusion_probability}'
```

## 实测结果

CPU 单次读取了 100 个事件、2,817 条拾取和 2,453 个去重后的台站，全部 100 个事件均给出定位和误差椭球。若每个事件各带台站表，共需 2,686 条台站记录。共 145 次定位及 Z 重定位推理，均合入多个事件。一批最多 24,576 个震源–台站点对，另用一次推理求局部走时差分。此次运行约 18 秒，实际使用台站数的中位数为 22，Z 排除了 372 条拾取。

与真值对照，水平、深度和发震时刻绝对误差的中位数分别为 **2.742 km、3.035 km、0.309 s**。水平误差按球面大圆距离计算。Z 概率是给定初始稳健解的混合模型条件概率。误差椭球是名义 95% 的局部线性近似。[输出字段与参数](../../docs/user-guide.zh-CN.md)

## C++ 与旧 Python 的 CUDA 定位精度

复用同一张 RTX 5090 上的测速输出。两版都使用相同的 100 个事件、2,817 条带噪声 P/S 拾取和 `time.v1.0` 权重，均定位了全部事件。C++ 使用提交 `5e45c9a` 的 ONNX 导出，按本目录参数进行多起点搜索及 Z 重定位。旧 Python 使用原 PyTorch 权重，取 `student_t_z` 模式三条采样链的后验均值。每条链共 4,000 步，丢弃前 2,000 步，每隔两步保留一组样本，保留 1,000 组。两版共用 AEQD 投影中心和 0–50 km 深度区间，水平搜索范围由各自的定位流程决定。[旧 Python 提交](https://github.com/cangyeone/bayes_location/tree/00f18c4b65412fe559ba9eef68bfb1ee0933ab06) · [C++ 定位参数](locator-options.json)

| 绝对误差 | C++ 中位数 | Python 中位数 | C++ P90 | Python P90 | C++ MAE | Python MAE |
|---|---:|---:|---:|---:|---:|---:|
| 震中距离（km） | 2.704 | 1.563 | 101.385 | 6.640 | 28.379 | 6.814 |
| 深度（km） | 3.353 | 3.144 | 26.456 | 11.448 | 9.091 | 4.872 |
| 发震时间（s） | 0.314 | 0.208 | 18.750 | 0.640 | 4.105 | 0.434 |

旧 Python 的三项误差中位数均较低。震中误差超过 50 km 的事件，C++ 有 20 个，旧 Python 有 1 个。发震时间误差超过 5 秒的也是这批事件。旧 Python 的最大震中误差为 394.626 km（事件 1216），C++ 的最大震中误差为 291.568 km（事件 3789）。这些事件均纳入统计。

对照脚本按事件 ID 对齐档案真值和两版输出。震中误差为经纬度间的球面大圆距离，地球半径取 6,371 km。深度和发震时间在逐事件文件中保留“估计值减真值”的符号，汇总表使用绝对值。P90 在排序后的绝对误差间线性插值。时间统一换算为 UTC Unix 秒，沿用合成数据的时间锚点。

已有两版定位输出时，可从仓库根目录重新计算这两份对照文件。

```bash
python3 examples/hf-synthetic/compare_accuracy.py \
  --source .cache/hf-synthetic/public-arrivals.txt \
  --cpp .cache/hf-synthetic/cpp-cuda.jsonl \
  --python .cache/hf-synthetic/python-cuda/catalog.csv \
  --out-dir .cache/hf-synthetic/accuracy
```

## 从归档再生成

以下命令核对固定版本的源文件 SHA-256，重新生成两份输入 JSONL，启动定位器，再输出 `result.jsonl` 和逐事件真值对照 `comparison.json`。已有源文件时，可直接把它传给脚本。

```bash
mkdir -p .cache/hf-synthetic
curl -fL \
  'https://huggingface.co/cangyeone/robust_bayes_location/resolve/6c31829582fe7db45beab0aa56c5a1d8afa3e0e7/data/synthetic/loc.synth_arrivals_skfmm_noise.new.txt' \
  -o .cache/hf-synthetic/public-arrivals.txt
python3 examples/hf-synthetic/run.py .cache/hf-synthetic/public-arrivals.txt
```
