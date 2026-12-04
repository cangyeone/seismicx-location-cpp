# 用 Hugging Face 合成数据批量定位 1,000 个事件

这个实例使用公开归档中的带噪声 FMM 定位测试集和配套的 `time.v1.0` P/S 走时模型。归档修订为 `6c31829582fe7db45beab0aa56c5a1d8afa3e0e7`。原数据由 Ziye Yu、Xin Liu、Yuqi Cai、Zemin Liu、Pingping Wu、Jiayan Tan 和 Jinqing Sun 发布，许可为 CC BY 4.0。[归档 DOI](https://doi.org/10.57967/hf/10360) · [固定版本测试数据](https://huggingface.co/cangyeone/robust_bayes_location/blob/6c31829582fe7db45beab0aa56c5a1d8afa3e0e7/data/synthetic/loc.synth_arrivals_skfmm_noise.new.txt) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

从原始文件中按出现顺序筛出至少有四个不同台站位置的 2,998 个事件，再按等宽分段的中点取 1,000 个。请求保留选中事件的全部 29,059 条 P/S 拾取，包括原数据施加的走时粗差。源文件中的合成秒轴以 `2022-09-05T00:00:00Z` 为统一锚点，转换为绝对到时。P 写为 Unix 秒，S 写为带小数秒的 ISO 8601。已知震源位置、深度和发震时刻只在结果对照中使用。

## 直接运行

从仓库根目录运行。C++ CLI 一次读取一个请求文件，结果也写入一个 JSON。独立的参数文件设置搜索深度 0–50 km、初始深度步长 12.5 km、8 轮粗搜细化、最多 4 个起点，并启用异常指示变量 Z。水平中心和半径按每个事件的台网自动确定。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
mkdir -p .cache/hf-synthetic
build/seismicx-locate --model-config models/time.v1.0.model.json \
  --locator-config examples/hf-synthetic/locator-options.json \
  --input examples/hf-synthetic/request.json --device cpu \
  > .cache/hf-synthetic/result.json
```

每个事件携带自己的台站表和拾取。搜索设置统一放在 [locator-options.json](locator-options.json)，需要按 ID 覆盖时，可在该参数文件中增加 `event_search`。[1,000 事件原始请求](request.json)

以下命令从同一个结果 JSON 提取推理合批统计，以及文件中间的事件 `3179` 的定位、误差椭球和逐拾取 Z 判定。查看其他事件时可按 `.id` 筛选。

```bash
jq '.inference' .cache/hf-synthetic/result.json
jq '.events[] | select(.id == 3179) | {id, event, error_ellipsoid, used_station_count, station_errors}' \
  .cache/hf-synthetic/result.json
jq '.events[] | select(.id == 3179) | .arrivals[] |
  {station_id, phase, travel_time_s, observed_travel_time_s, residual_s,
   z_excluded, z_exclusion_probability, exclusion_reason}' \
  .cache/hf-synthetic/result.json
```

## 实测结果

本次 CPU 运行从一个 JSON 读入 **1,000 个事件、29,059 条拾取**，全部返回位置。程序使用 8 个内部事件窗口，单次最多把 24,576 个震源–台站点对交给 ONNX。全部 1,479 次定位和 Z 重定位推理都混合了多个事件，另用 8 次推理计算局部走时差分。此次运行耗时约 156 秒。

| 指标 | 实测值 |
|---|---:|
| 实际使用台站数的中位数 | 24 |
| Z 实际排除的拾取 | 3,884 |
| 输出误差椭球的事件 | 996 |
| 水平定位绝对误差中位数 | 1.813 km |
| 深度绝对误差中位数 | 2.414 km |
| 发震时刻绝对误差中位数 | 0.255 s |

例如事件 `3179` 使用 27 个台站，Z 排除了 3 条拾取。水平误差为 0.168 km，误差椭球的三根半轴约为 5.327、3.093 和 1.950 km。4 个未能稳定计算椭球的事件仍保留了定位结果和对应警告。[本次运行摘要](summary.json)

## 从归档再生成并对照真值

以下命令重新读取源文件，核对 SHA-256 后生成同一规则的批量请求，启动 C++，并输出全量 `result.json` 和逐事件真值对照 `comparison.json`。已有下载文件时，可直接把它传给脚本。

```bash
mkdir -p .cache/hf-synthetic
curl -fL \
  'https://huggingface.co/cangyeone/robust_bayes_location/resolve/6c31829582fe7db45beab0aa56c5a1d8afa3e0e7/data/synthetic/loc.synth_arrivals_skfmm_noise.new.txt' \
  -o .cache/hf-synthetic/public-arrivals.txt
python3 examples/hf-synthetic/run.py .cache/hf-synthetic/public-arrivals.txt
```

脚本计算球面水平距离误差、深度绝对误差和发震时刻绝对误差。Z 排除概率是给定初始稳健解的混合模型条件概率。误差椭球由保留拾取的走时差分计算，采用名义 95% 的局部线性近似。半轴过长表示局部台网几何约束弱，例如事件 `950` 的最大半轴超过其搜索半径。有关字段、配置和几何条件见 [中文使用指南](../../docs/user-guide.zh-CN.md)。
