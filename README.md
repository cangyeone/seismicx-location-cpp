# SeismicX Location C++

C++20 近震定位库和 JSON 命令行工具。加载一个 ONNX 文件后，可批量查询震源到台站的走时，也可根据台站到时反演单个或多个事件的位置和发震时刻。调用方统一传入经纬度。模型描述 JSON 记录 ONNX 路径、适用范围、投影、震相和误差，独立的定位参数 JSON 控制搜索范围、步长、多起点、深度反演和异常指示变量 Z。

[详细中文使用指南](docs/user-guide.zh-CN.md) · [查询示例](examples/predict.json) · [批量定位示例](examples/locate-batch.json) · [1,000 个公开合成事件](examples/hf-synthetic/README.md)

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
build/seismicx-locate --preset ak135 --input examples/locate.json
build/seismicx-locate --preset ak135 --input examples/locate-batch.json > locate-batch-result.json
cat examples/locate.json | build/seismicx-locate --preset iasp91 --device cpu
build/seismicx-locate --preset prem-aeqd-m --info
build/seismicx-locate --model-config models/ak135.model.json \
  --locator-config examples/locator-options.json --input examples/locate.json
build/seismicx-locate --list-devices
```

`--preset` 默认为 `ak135`，优先加载对应的 `.model.json`。显式指定时用 `--model-config`，兼容直接用 `--model` 加载 ONNX。`--locator-config` 可省略，也可传空文件或空对象 `{}` 使用默认参数。`--info` 显示加载后的模型边界、相序、误差和定位参数。[模型描述示例](models/prem.model.json) · [定位参数示例](examples/locator-options.json)

模型描述中的投影、震相顺序和台站 Z 约定必须与 ONNX 内嵌值一致。超出模型范围的预测或定位点对在推理前筛掉，输出 `warnings`，拾取结果仍保留排除原因。定位器从粗网格选择若干相互分开的高分候选，各自细化，默认每轮最多保留 7 个起点。

设备可选 `cpu`（默认）、`cuda:0`、`cuda:1` 等、`coreml` 及 `auto`。`auto` 依次尝试 CUDA、CoreML 和 CPU。显式设备无法初始化时输出 JSON 错误并以非零状态退出。[CoreML 执行提供程序](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html)

### C++ 接口

```cpp
#include <seismicx/location.hpp>

seismicx::Locator locator("models/ak135.model.json", "cpu", "examples/locator-options.json");
const std::string response = locator.run_json(request_json_string);
const nlohmann::json metadata = locator.metadata();
```

同一个 `Locator` 可以处理多个请求。`run(const nlohmann::json&)` 可直接收发 JSON 对象，输入或模型加载出错时由 C++ 接口抛出异常。安装后可用 `find_package(SeismicXLocation CONFIG REQUIRED)`，然后链接 `SeismicX::location`。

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
- `operation: "locate"` 需要至少四个不同位置的台站。每个 `picks[]` 项含 `station_id` 和 `time`（可选 `phase`、`sigma_s`、`id`）。省略 `phase` 时，定位过程根据到时在可用震相中匹配。也可统一用 `travel_time_s` 输入相对发震时刻的秒数。带标签和无标签的拾取可以混用。绝对到时自动识别 Unix 秒、常见的 13 位 Unix 毫秒和带时区的 ISO 8601，可在同一个事件中混用。输出绝对时刻为 Unix 秒。
- 搜索范围通过 `--locator-config` 的 `search` 设置，`event_search` 可按事件 ID 覆盖。拾取 JSON 中的 `event` 可提供已知发震时刻和可选震源初值。定位通过多起点搜索和 Huber 损失估计震源。
- `operation: "locate_batch"` 在一个输入文件中接收最多 1,000 个事件，内部按窗口合并 ONNX 推理，输出仍是一个 JSON。每个事件返回已使用台站数、名义 95% 局部误差椭球和逐台 RMS。每条拾取含震相、走时误差和排除原因。启用 `use_outlier_z` 时还给出 `z_excluded` 和 `z_exclusion_probability`。

[查询示例](examples/predict.json) · [独立 TauP 合成到时定位示例](examples/locate.json)

## 再训练和旧检查点导出

Python 仅用于训练、验证和导出。以 Python 3.12 为例：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r tools/requirements.txt

for preset in ak135 iasp91 prem; do
  python tools/sample_presets.py "$preset" ".cache/$preset.npz" --backend obspy
  python tools/train_preset.py ".cache/$preset.npz" --output models
done

python tools/export_legacy.py /path/to/time.v1.0.pt models/time.v1.0.onnx
python tools/export_legacy.py /path/to/time.real.v1.0.pt models/regional-hybrid.onnx \
  --combine /path/to/time.real.pnsn.switch.v1.1.pt
```

要使用发布模型的标签后端，请安装 SeismicX CUDA TauP 的 Linux x86-64 / CPython 3.13 wheel，并在采样命令中将 `--backend obspy` 改为 `--backend seismicx-cuda --device cuda:0`。发布模型使用 PyTorch 2.10.0+cu128、ObsPy 1.4.2 和 NumPy 2.2.6，可用 `train_preset.py --device cuda:0` 复现训练设备设置。 [CUDA TauP 下载](https://github.com/cangyeone/seismicx-grtm-community/releases/tag/cuda-taup-v0.1.0)

采样也接受用 ObsPy 从自定义层状速度剖面构建的 TauP `.npz`。自定义剖面应包含地表 P/S 速度、可计算的地壳支和莫霍面首波。
