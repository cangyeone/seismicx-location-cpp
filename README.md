# SeismicX Location C++

C++20 近震定位库和 JSON 命令行工具。加载一个 ONNX 文件后，可批量查询震源到台站的走时，也可根据台站到时反演单个或多个事件的位置和发震时刻。定位接收独立的台站和事件 JSONL，事件中的拾取引用台站 ID。输出每行对应一个事件，带定位结果与模型元数据。模型描述 JSON 记录 ONNX 路径、适用范围、投影、震相和误差，独立的定位参数 JSON 控制搜索范围、步长、多起点、深度反演和异常指示变量 Z。

[详细中文使用指南](docs/user-guide.zh-CN.md) · [查询示例](examples/predict.json) · [JSONL 事件示例](examples/events.jsonl) · [100 个公开合成事件及实测结果](examples/hf-synthetic/README.md)

## 构建和运行

依赖 CMake 3.20+、C++20 编译器、PROJ、nlohmann/json 和 ONNX Runtime C/C++ 1.20+。

```bash
# macOS
brew install cmake proj nlohmann-json onnxruntime
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Linux 上安装 PROJ 和 nlohmann/json 开发包，将 `-DONNXRUNTIME_ROOT=/path/to/onnxruntime` 加到配置命令。这个目录应包含 ONNX Runtime 的 `include/` 和 `lib/`。CUDA 构建需要匹配该 ONNX Runtime 发行包的 CUDA、cuDNN 和驱动。 [ONNX Runtime CUDA 配置](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)

```bash
build/seismicx-locate --preset ak135 --input examples/predict.json
build/seismicx-locate --preset ak135 --stations examples/stations.jsonl \
  --events examples/events.jsonl > location-result.jsonl
build/seismicx-locate --preset prem-aeqd-m --info
build/seismicx-locate --model-config models/ak135.model.json \
  --locator-config examples/locator-options.json \
  --stations examples/stations.jsonl --events examples/events.jsonl
build/seismicx-locate --list-devices
```

`--preset` 默认为 `ak135`，优先加载对应的 `.model.json`。显式指定时用 `--model-config`，兼容直接用 `--model` 加载 ONNX。`--locator-config` 可省略，也可传空文件或空对象 `{}` 使用默认参数。`--info` 显示加载后的模型边界、相序、误差和定位参数。[模型描述示例](models/prem.model.json) · [定位参数示例](examples/locator-options.json)

模型描述中的投影、震相顺序和台站 Z 约定必须与 ONNX 内嵌值一致。超出模型范围的预测或定位点对在推理前筛掉，输出 `warnings`，拾取结果仍保留排除原因。定位器从粗网格选择若干相互分开的高分候选，各自细化，默认每轮最多保留 7 个起点。

设备可选 `cpu`（默认）、`cuda:0`、`cuda:1` 等、`coreml` 及 `auto`。`auto` 依次尝试 CUDA、CoreML 和 CPU。显式设备无法初始化时输出 JSON 错误并以非零状态退出。[CoreML 执行提供程序](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html)

### C++ 接口

```cpp
#include <seismicx/location.hpp>

#include <fstream>
#include <iostream>

seismicx::Locator locator("models/ak135.model.json", "cpu");
std::ifstream stations("examples/stations.jsonl"), events("examples/events.jsonl");
locator.locate_jsonl(stations, events, std::cout);
const nlohmann::json metadata = locator.metadata();
```

同一个 `Locator` 可以处理多个请求。`locate_jsonl` 读写流并逐行输出定位结果，`run(const nlohmann::json&)` 支持 JSON 走时查询以及原来的一体式定位请求。安装后可用 `find_package(SeismicXLocation CONFIG REQUIRED)`，然后链接 `SeismicX::location`。

```bash
cmake --install build --prefix "$PWD/install"
```

## 预设模型

| 模型 | 震相 | 坐标 |
|---|---|---|
| `ak135`、`iasp91`、`prem` | P、S、Pg、Sg、Pn、Sn | 原始经纬度和深度 |
| 各预设的 `-aeqd-km`、`-aeqd-m` 版本 | 同上 | 以 102.5°E、27.5°N 为中心的球面 AEQD，三轴使用 km 或 m |
| `time.v1.0`、`time.real.v1.0` | P、S | 原模型的 WGS84 AEQD，km |
| `time.real.pnsn.switch.v1.1` | Pg、Sg、Pn、Sn | 原模型的 WGS84 AEQD，km |
| `regional-hybrid` | P、S、Pg、Sg、Pn、Sn | 同一 ONNX 图中按震相输出两个实测检查点的原始预测 |

三个层状模型的标签由 SeismicX CUDA TauP 0.1.0 生成。每套用 95,161 个训练样本和 7,360 个独立留出样本。三维经纬深点对在图内转换为震中距和震源深度，二维网络预测各相走时及接收端垂向慢度。台站深度由垂向慢度及浅层直达波几何项修正。每个 ONNX 对应一份模型描述。P/S 为各自区域候选射线的最早到时，Pg/Sg 包括上行直达支和地壳内转向支，Pn/Sn 为莫霍面首波。 [SeismicX GRTM Community CUDA TauP 发行版](https://github.com/cangyeone/seismicx-grtm-community/releases/tag/cuda-taup-v0.1.0)

预设适用震中距 0–350 km、震源深度 0–30 km、台站深度 −3 至 +1 km（正值向下）。走时超出范围或模型判定该射线不存在时，返回 `available: false` 和 `travel_time_s: null`。相位可达性基于海平台站的距离—深度网格，分支边界附近可能出现误判。接收端修正在深度 0.15–1 km 的独立 TauP 样本上检验，地表以上高程使用浅层外推。旧检查点沿用各自的台站坐标定义及输出，训练区域和适用性以原检查点为准。

| 预设 | P MAE | S MAE | Pg/Sg/Pn/Sn MAE 范围 |
|---|---:|---:|---:|
| ak135 | 8.4 ms | 11.4 ms | 2.8–7.7 ms |
| iasp91 | 8.1 ms | 11.5 ms | 2.1–6.9 ms |
| PREM | 6.6 ms | 9.0 ms | 1.9–8.3 ms |

表中为海平台站留出集上 TauP 和模型均判定可达的走时误差。各相的第 95 百分位误差、最大误差、可达性错判数和井下台站结果见 [ak135](models/ak135.validation.json)、[iasp91](models/iasp91.validation.json)、[PREM](models/prem.validation.json)。

## JSON 字段

- `stations[]` 每项含唯一 `id`、`longitude`、`latitude`，以及可选的 `elevation_m`（向上为正）或 `depth_km`（向下为正）。经纬度为十进制度。省略高程字段时使用海平面。
- `operation: "predict"` 需要 `event.longitude`、`event.latitude` 和 `event.depth_km`。可用 `phases` 选择输出相，也可用 `picks` 针对单个台站查询和比较。省略两者时输出所有模型震相。提供 `event.origin_time` 时，输出含 `predicted_time`。
- `stations.jsonl` 每行一个台站，含唯一 `id`、经纬度及可选高程或埋深。`events.jsonl` 每行一个事件，含 `id` 和 `picks[]`。每条拾取用 `station_id` 引用台站，可传震相、绝对到时 `time` 或相对走时 `travel_time_s`。
- 搜索范围通过 `--locator-config` 的 `search` 设置，`event_search` 可按事件 ID 覆盖。单事件和多事件使用同一接口，批量定位内部按最多 128 个事件的窗口合并 ONNX 推理。
- 每条结果含 `id` 和 `metadata`。成功时还有位置、误差椭球、台站数、各台逐相走时误差及 Z 排除信息。坏事件在对应行返回 `error`。[台站文件](examples/stations.jsonl) · [事件文件](examples/events.jsonl) · [已发布的 100 事件结果](examples/hf-synthetic/result.jsonl)

## 从速度结构训练和导出走时模型

Python 用于生成走时标签、训练和导出。定位时加载同目录下的 `.model.json` 和 `.onnx`。以 Python 3.12 为例。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r tools/requirements.txt

for preset in ak135 iasp91 prem; do
  python tools/sample_presets.py "$preset" ".cache/$preset.npz" --backend obspy
  python tools/train_preset.py ".cache/$preset.npz" --output .cache/retrained
done

python tools/sample_grid.py velocity.npz .cache/grid-pairs.npz --geometry geometry.json
python tools/train_grid.py train .cache/grid-pairs.npz --output .cache/retrained --device cpu

build/seismicx-locate --model-config .cache/retrained/velocity.model.json --info
```

一维流程支持自定义 `.nd`、`.tvel` 和 TauP `.npz`，输出 P、S、Pg、Sg、Pn、Sn。三维流程接受规则 Vp/Vs 网格，通过 FMM 生成 P/S 首波标签。两条流程均可保存检查点并重新导出。模型 JSON 记录投影、可用范围、震相顺序和各相在留出集上的走时 MAE。[训练、重导出和旧检查点转换](docs/user-guide.zh-CN.md#8-采样训练与重新导出)

一维采样可切换到 SeismicX CUDA TauP 后端。训练设备独立选择，可传 `--device cuda:0` 或 `--device mps`。[CUDA TauP 下载](https://github.com/cangyeone/seismicx-grtm-community/releases/tag/cuda-taup-v0.1.0)
