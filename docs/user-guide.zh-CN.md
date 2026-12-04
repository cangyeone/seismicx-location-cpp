# SeismicX Location C++ 使用与模型说明

SeismicX Location C++ 用于批量计算震源到台站的走时，也可以用多个台站的到时估计地震的震中、震源深度和发震时刻。单个文件可包含多个事件，多个事件的候选震源可以合并到同一次 ONNX 推理批次。接入时给程序一个 ONNX 模型文件和一个 JSON 请求。JSON 统一使用经纬度，C++ 根据模型内嵌的坐标约定转换震源和台站。

## 1. 从数据选择操作

| 手上的数据 | 操作 | 返回 |
|---|---|---|
| 已知震源经纬度和深度，只想看台站各相走时 | `predict`，用 `phases` 选相，或按台站传入 `picks` | 各相走时和可达性 |
| 已知震源和发震时刻，想核对观测到时 | `predict`，传 `event.origin_time` 和带 `time` 的 `picks` | 预测到时、匹配震相、观测减预测残差 |
| 已有关联到同一事件的台站到时，想估计位置和发震时刻 | `locate`，在各拾取中传 `time` | 事件坐标、发震时刻、逐条残差 |
| 已知各拾取相对发震时刻的走时，想只反演位置 | `locate`，在各拾取中传 `travel_time_s` | 事件坐标、逐条残差 |
| 已把同一份目录中的拾取按事件分组，想同时定位多次地震 | `locate_batch`，传入 `events[]` | 一个 JSON 中按事件分组的位置、台站误差与震相排除状态 |
| 想核对 ONNX 的相序、投影、适用范围和设备 | `--info` 或 `{"operation":"info"}` | 模型元数据 |

`locate` 处理单个已关联事件，`locate_batch` 处理多个已关联事件。输入是台站坐标和按事件分组的拾取列表。绝对到时可以带震相标签，也可以只给时间戳。

## 2. 构建和快速运行

需要 CMake 3.20+、支持 C++20 的编译器、PROJ、nlohmann/json 3.10+ 和 ONNX Runtime 的 C/C++ 发行包。下面的仓库命令从项目根目录运行。

### macOS

```bash
brew install cmake proj nlohmann-json onnxruntime
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### Linux

在 Debian 或 Ubuntu 上可用 `build-essential`、`cmake`、`libproj-dev` 和 `nlohmann-json3-dev` 安装编译及依赖包。确认发行版提供的 CMake 和编译器满足上面的版本要求。下载与机器架构及所需执行提供程序匹配的 ONNX Runtime C/C++ 包，解压后将包含 `include/` 和 `lib/` 的目录传给 CMake。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DONNXRUNTIME_ROOT=/path/to/onnxruntime
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### 跑通两类请求

```bash
build/seismicx-locate --preset ak135 --device cpu --input examples/predict.json
build/seismicx-locate --preset ak135 --device cpu --input examples/locate.json
build/seismicx-locate --preset ak135 --device cpu --input examples/locate-batch.json
build/seismicx-locate --preset ak135-aeqd-m --info
build/seismicx-locate --list-devices
```

定位示例由 ObsPy TauP 的 ak135 模型生成，设定震源为 **102.5°E、27.5°N、12 km**，发震时刻为 `2026-01-01T00:00:00.125Z`。随仓库提供的 ak135 ONNX 和 CPU 示例使用了全部 16 条拾取，返回约 `102.50016°E、27.50005°N、12.024 km`，走时残差 RMS 约为 `0.0043 s`。数值末位可随设备变化。[查询示例](../examples/predict.json) · [定位示例](../examples/locate.json)

### 命令行参数

| 参数 | 用法 |
|---|---|
| `--preset NAME` | 用文件名选随仓库提供的模型，省略时使用 `ak135` |
| `--model FILE` | 用路径指定 ONNX 模型，与 `--preset` 二选一 |
| `--models-dir DIR` | 给 `--preset` 指定模型目录 |
| `--input FILE` | 从文件读取一个 JSON 请求，`-` 或省略表示标准输入 |
| `--device NAME` | 选择 `cpu`、`cuda`、`cuda:N`、`coreml` 或 `auto` |
| `--info` | 加载选定模型并输出元数据 |
| `--list-devices` | 列出当前 ONNX Runtime 提供的执行后端 |
| `--help` | 查看命令参数 |

`cpu` 是默认值。CUDA 编号从 0 开始，`cuda` 等同于 `cuda:0`。`auto` 按 CUDA 0、CoreML、CPU 的顺序尝试初始化，并在响应的 `device` 中返回实际选择。后端可能只接管模型的部分算子。用具体的 `--device` 验证所需设备能否加载模型。CUDA 的驱动和库版本应与所链接的 ONNX Runtime 构建匹配。[ONNX Runtime CUDA](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) · [ONNX Runtime CoreML](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html)

CLI 在标准输出写一个 JSON 对象。正常退出码为 0，失败时输出 `{"error":"..."}` 并返回 1。运行时诊断可能写到标准错误。输入可以直接用管道传递。

```bash
cat examples/predict.json | build/seismicx-locate --model models/ak135.onnx --input -
```

## 3. 坐标和时间约定

| 数据 | JSON 字段 | 单位和方向 |
|---|---|---|
| 经度 | `longitude` | 十进制度，东经为正，范围 −180 至 180 |
| 纬度 | `latitude` | 十进制度，北纬为正，范围 −90 至 90 |
| 震源深度 | `event.depth_km` | km，以海平面为零，向下为正 |
| 台站高程 | `stations[].elevation_m` | m，以海平面为零，向上为正 |
| 台站埋深 | `stations[].depth_km` | km，以海平面为零，向下为正 |
| 发震时刻和拾取绝对到时 | `event.origin_time`、`picks[].time` | Unix 秒或带时区的 ISO 8601 |
| 走时、时间残差和拾取误差尺度 | `travel_time_s`、`residual_s`、`sigma_s` | 秒 |

台站的 `elevation_m` 与 `depth_km` 二选一。例如海拔 400 m 可以写成 `"elevation_m": 400` 或 `"depth_km": -0.4`。两个字段都省略时取海平面。震源深度使用非负的 `depth_km`。即使选用名字以 `-aeqd-m` 结尾的模型，JSON 里的震源深度仍使用 km。

`1767225600.125`、`"2026-01-01T00:00:00.125Z"` 和 `"2026-01-01T08:00:00.125+08:00"` 表示同一时刻。API 输出的 `predicted_time` 和 `event.origin_time` 为 Unix 秒，保留小数秒。将毫秒时间戳除以 1000 后再传入。

## 4. JSON 输入与输出

### 4.1 按震相查询走时

```json
{
  "operation": "predict",
  "event": {
    "longitude": 102.5,
    "latitude": 27.5,
    "depth_km": 12,
    "origin_time": "2026-01-01T00:00:00.125Z"
  },
  "stations": [
    {"id": "A", "longitude": 102.71, "latitude": 27.61, "elevation_m": 400}
  ],
  "phases": ["Pg", "Sg", "Pn", "Sn"]
}
```

`operation` 省略时默认为 `predict`。`event` 需提供经纬度和深度。`stations` 含 1 至 4,096 个台站，每个 `id` 是唯一的非空字符串。提供 `phases` 时，按台站输入顺序依次输出所列震相。省略 `phases` 和 `picks` 时，输出模型元数据中的全部震相。

可用 `picks` 代替 `phases`，按拾取顺序逐条查相或核对到时。每条拾取必须通过 `station_id` 引用 `stations` 里的台站。下面同一个请求里，一条用于查 Pn 走时，一条用于比较实际到时并推断震相。

```json
{
  "operation": "predict",
  "event": {"longitude": 102.5, "latitude": 27.5, "depth_km": 12,
            "origin_time": "2026-01-01T00:00:00.125Z"},
  "stations": [
    {"id": "B", "longitude": 103.70, "latitude": 27.52}
  ],
  "picks": [
    {"id": "query-pn", "station_id": "B", "phase": "Pn"},
    {"id": "observed-1", "station_id": "B", "time": "2026-01-01T00:00:20.750Z"}
  ]
}
```

`predict` 最多接受 8,192 条拾取。绝对 `time` 需要同时给出 `event.origin_time`。若观测已经减去发震时刻，可直接传 `travel_time_s`，此时也能计算残差。未给震相且有观测时间时，程序选绝对时间残差最小的可用震相。震相和观测时间都省略时选最早的可用到时。

### 4.2 用到时定位

`locate` 需要至少四个不同位置的台站提供拾取，每次接受最多 512 条拾取。拾取可带 `phase`，也可令其为空或省略。台站在震源周围有良好的方位覆盖时，对震中和深度的约束更强。可以先运行仓库的完整示例，再替换台站和拾取数据。

| 拾取字段 | 含义 |
|---|---|
| `station_id` | 必填，引用台站的 `id` |
| `phase` | 可选，震相名区分大小写。模型缺少该相时会将该拾取标记为排除 |
| `time` | 绝对到时，支持 Unix 秒和带时区的 ISO 8601 |
| `travel_time_s` | 相对发震时刻的非负走时，单位秒 |
| `sigma_s` | 可选，拾取时间的误差尺度，默认 0.5 s，范围 0.001–60 s |
| `id` | 可选，原样附在该拾取对应的输出行上 |

同一个定位请求中的拾取统一使用绝对 `time` 或相对 `travel_time_s`。对绝对到时，可省略 `event.origin_time` 以联合估计时刻。传入已知值时，定位过程固定发震时刻。对相对走时，请省略 `event.origin_time`，结果只包含震源位置和相对时间残差。

`search` 和 `event` 均可省略。搜索中心的优先顺序是 `search.center`、`event` 中的经纬度、参与定位的台站几何中心。若 `event` 同时提供 `depth_km`，且该初值在搜索域内，程序会加测这一点。

| 搜索字段 | 含义 |
|---|---|
| `search.center.longitude`、`search.center.latitude` | 可选，指定圆形搜索区的中心 |
| `search.radius_km` | 搜索半径，允许大于 0 且不超过 1,000 km。默认取最远参与台站到中心距离的 1.25 倍，并限制在 25–250 km |
| `search.min_depth_km`、`search.max_depth_km` | 搜索深度边界，默认使用模型的 `source_depth_km`。元数据没有该项时，定位器用 0–70 km 作为搜索默认值。上下限相等时固定深度 |

把示例中的震相标签移除，便可运行仅有绝对时间戳的定位。以下两条命令需要 jq。

```bash
jq 'del(.picks[].phase)' examples/locate.json \
  | build/seismicx-locate --preset ak135

jq '.picks |= map(.travel_time_s = (.time - 1767225600.125) | del(.time))' \
  examples/locate.json | build/seismicx-locate --preset ak135
```

### 4.3 从一个文件批量定位多个事件

在批量请求中设置 `"operation": "locate_batch"`，把 1–128 个事件放进同一个 `events` 数组。每个事件需要自己的 `picks`，可选填 `id`、`event` 和 `search`，字段用法与单事件定位一致。台站可以放在顶层 `stations` 中供各事件共用。某个事件也可以在自身的 `stations` 里给完整台站表，供该事件使用。每个事件分别遵守四个不同台站位置和最多 512 条拾取的约束，同一批可混合绝对到时事件和相对走时事件。

仓库的批量示例包含两个合成地震。第一个有震相标注，其中刻意加了一条近台 Pn 用来演示排除标记。第二个只提供时间戳。以下命令把两个事件的定位结果写入同一个 JSON 文件。

```bash
build/seismicx-locate --preset ak135 --device cpu --input examples/locate-batch.json \
  > locate-batch-result.json

jq '{inference, events: [.events[] | {id, event, rms_s, used_picks, error}]}' \
  locate-batch-result.json
```

输出的顶层 `events[]` 与输入顺序一致。每项包含对应的定位结果和可选 `id`。某个事件的输入不完整或在搜索域内无法定位时，该项返回 `error`，其他事件仍有自己的结果。生产任务应逐项检查 `events[].error`。顶层 JSON 格式、共享台站表或模型推理失败时，CLI 返回整批错误。[可运行的双事件请求](../examples/locate-batch.json)

同一批使用一个模型和一个设备。每一轮搜索从多个事件交错取出候选震源，把候选震源与各自台站的点对合并后调用 ONNX，一次最多 24,576 个点对。推理结果按事件分回，各自拟合时刻、匹配震相和更新候选位置。批量返回的 `inference.runs` 是 ONNX 调用数，`inference.mixed_event_runs` 是实际包含多个事件的调用数，`inference.max_rows` 是一次调用中最大的点对数量。用这三个字段可以确认合批是否发生，耗时还取决于每个事件的台站数、搜索设置、模型和设备。

### 4.4 如何读返回值

`predict` 和 `locate` 在顶层返回 `arrivals`，`locate_batch` 在各 `events[]` 项里返回 `arrivals`。每一行对应一个台站的一个预测震相或一条输入拾取。

| 字段 | 含义 |
|---|---|
| `station_id` | 台站 ID |
| `requested_phase` | 调用方指定的震相。无显式标签时省略 |
| `phase` | 实际使用的模型震相。无可用走时时为 `null` |
| `available` | 当前模型是否为该震源、台站和震相提供有效走时 |
| `travel_time_s` | 预测走时。无可用走时时为 `null` |
| `predicted_time` | 发震时刻加上预测走时，使用 Unix 秒。计算绝对到时时出现 |
| `observed_travel_time_s` | 观测到时减去发震时刻，或者直接使用输入的相对走时。有观测时间时出现 |
| `residual_s` | 观测走时减预测走时。正值表示观测偏晚。有观测但无可用预测时返回 `null` |
| `absolute_error_s` | `residual_s` 的绝对值。有观测但无可用预测时返回 `null` |
| `excluded` | 定位时该拾取是否因无可用走时或模型缺少该相而排除 |
| `exclusion_reason` | 模型缺少指定震相时为 `unsupported_phase`，模型有该相但无法给出有效走时时为 `unavailable_travel_time` |
| `downweighted` | 定位时若走时可用且绝对残差大于 `1.5 × sigma_s`，标记为 Huber 降权。该拾取仍计入 `used_picks` |

每个定位事件的 `station_errors[]` 按台站汇总，包含 `station_id`、`used_picks`、`excluded_picks` 和 `rms_s`。台站 RMS 在该台有可用走时的拾取上计算，全部排除时为 `null`。事件还返回 `event`、`used_picks`、`total_picks`、`rms_s` 和 `objective`。`rms_s` 是有可用走时的拾取的未加权残差均方根，单位秒。`objective` 是优化使用的无量纲损失，包含按 `sigma_s` 标准化后的 Huber 残差损失和无有效预测时的惩罚。在比较不同模型或设置时，同时看参与拾取数和逐条残差。

程序在三维候选位置上批量运行 ONNX，再从评分较好的若干位置继续细化。发震时刻未知时，对每个候选位置稳健拟合发震时刻。对无标签拾取，在拟合时根据残差匹配可用的震相。因此，无标签输出的 `phase` 是拟合结果。结果提供一个最佳位置，`rms_s` 衡量到时拟合程度。真实定位误差还受台站覆盖、拾取质量、相位歧义和地下速度结构影响。

## 5. 如何选走时模型

| 模型 | 建议起点 | 震相和坐标 |
|---|---|---|
| `ak135` | 首次接入、跑通示例 | 六震相，直接经纬度 |
| `iasp91`、`prem` | 对比不同层状速度剖面对结果的影响 | 六震相，直接经纬度 |
| `<层状模型>-aeqd-km`、`<层状模型>-aeqd-m` | 系统内部需要统一到中心投影三维坐标 | 同一套网络的两种 AEQD 输入，三轴用 km 或 m |
| `regional-hybrid` | 沿用实测区域 P/S 与地方相，同时加载一份模型 | 六震相，WGS84 AEQD，km |
| `time.v1.0`、`time.real.v1.0` | 对照原 P/S 检查点 | P、S，WGS84 AEQD，km |
| `time.real.pnsn.switch.v1.1` | 对照原四震相检查点 | Pg、Sg、Pn、Sn，WGS84 AEQD，km |

层状预设中的 P/S 表示各自区域候选射线的最早到时。Pg/Sg 包含上行直达支和地壳内转向支，Pn/Sn 表示莫霍面首波。对只有四个地方相的旧模型，如果请求通用的 `P` 或 `S`，程序选相应 Pg/Pn 或 Sg/Sn 中最早的可用值，并在 `phase` 中返回实际使用的相。指定的其他震相若缺少对应模型列，走时查询会报错，定位会标记该拾取为排除。

层状预设的适用范围为震中距 **0–350 km**、震源深度 **0–30 km**、台站深度 **−3 至 +1 km**。最后一个范围等价于相对海平面最高 3 km 或最深 1 km。超出范围时，该震源到台站的走时返回不可用。范围内也可能因射线分支不存在而返回不可用，短距离的 Pn/Sn 就是常见情形。接近分支边界时，海平台站的可达性网格和实际射线可能出现偏差。

`regional-hybrid` 按震相拼接两个原检查点。P/S 来自 `time.real.v1.0`，四个地方相来自 `time.real.pnsn.switch.v1.1`。旧模型沿用各自的训练坐标和原输出。旧模型元数据中的 `training_xy_km_limit` 为训练范围参考，运行时可达性规则与层状预设不同。`time.v1.0` 的 `station_z: "zero"` 表示模型把台站垂向坐标置零。

### 如何解释验证报告

每套层状模型有 95,161 个训练点对和 7,360 个独立留出点对。下表为地理坐标版本在海平台站的每相 MAE。统计对象是物理求解器和 ONNX 都判定该相可达的点对。

| 模型 | P | S | Pg | Sg | Pn | Sn |
|---|---:|---:|---:|---:|---:|---:|
| ak135 | 8.4 ms | 11.4 ms | 4.5 ms | 7.7 ms | 2.8 ms | 3.2 ms |
| iasp91 | 8.1 ms | 11.5 ms | 4.0 ms | 6.9 ms | 2.1 ms | 3.3 ms |
| PREM | 6.6 ms | 9.0 ms | 5.5 ms | 8.3 ms | 1.9 ms | 2.7 ms |

每份报告按坐标版本记录 `mae_s`、`p95_s`、`max_s`，以及对比样本数 `compared`、误报可达数 `false_available`、漏报数 `false_unavailable`。`buried_receiver_phases` 对应 0.15–1.0 km 深的井下台站测试。海平面以上的台站高程使用浅层近似外推。表中的误差衡量网络对层状介质 TauP 标签的复现程度，实际台网使用时仍需用本地目录和已知事件评估定位表现。[ak135 验证报告](../models/ak135.validation.json) · [iasp91 验证报告](../models/iasp91.validation.json) · [PREM 验证报告](../models/prem.validation.json)

## 6. 坐标投影和 ONNX 接口

```mermaid
flowchart LR
    A["JSON 经纬度与深度"] --> B["C++ 读取投影和垂向约定"]
    B --> C["ONNX 接收 source 和 station 三维坐标"]
    C --> D["层状模型图内计算震中距和震源深度"]
    D --> E["二维网络和台站深度修正"]
    E --> F["走时、可达性与定位结果"]
```

- `geographic/degrees` 的张量为 `[经度°、纬度°、Z km]`。层状模型在图内计算球面大圆弧长。
- `aeqd/km` 和 `aeqd/m` 使用方位等距投影，X 向东、Y 向北。层状版本以 102.5°E、27.5°N 为中心，元数据含球半径，图内用两个投影点重建球面点后计算大圆弧长。旧检查点使用其元数据中的 WGS84 AEQD 中心。
- 震源 Z 向下为正。台站 Z 遵循 `station_z`，支持 `depth`、`elevation` 或 `zero`。

层状走时网的二维自变量是震中距和震源深度。台站垂向坐标用于图内的接收端垂向慢度修正，浅源近场还考虑直达波几何项。搜索器使用独立的搜索中心来生成候选震源，传给模型的坐标仍按模型元数据转换。

自定义 ONNX 需要名为 `seismicx.model` 的自定义元数据项，其值是 JSON 字符串。必需字段为 `version: 1`、`name`、`projection`、`station_z` 和有序的 `phases`。两个输入张量必须是 float32 的 `source[N,3]` 和 `station[N,3]`，行数 `N` 为动态批大小。输出必须是 float32 的 `travel_time_s[N,震相数]`，列与 `phases` 一一对应，单位秒。返回负值或非有限数表示不可用走时。AEQD 元数据需提供 `lon0`、`lat0` 和 `units`，球面投影还应给出 `radius_km`。可选的 `source_depth_km` 为定位器提供搜索深度上下限。[模型加载和校验](../src/model.cpp) · [ONNX 导出脚本](../tools/onnx_io.py)

## 7. 嵌入 C++ 应用

安装到本地前缀后，可直接运行安装目录中的 CLI，模型位于 `share/seismicx-location/models`。

```bash
cmake --install build --prefix "$PWD/install"
install/bin/seismicx-locate --preset ak135 --input examples/predict.json
```

在调用方的 `CMakeLists.txt` 中导入安装目标。

```cmake
cmake_minimum_required(VERSION 3.20)
project(LocationClient LANGUAGES CXX)
find_package(SeismicXLocation CONFIG REQUIRED)
add_executable(location-client main.cpp)
target_link_libraries(location-client PRIVATE SeismicX::location)
```

调用方配置时将安装前缀加入 `CMAKE_PREFIX_PATH`。以下完整 `main.cpp` 接收两个命令行参数，分别是 ONNX 和请求文件路径。

```cpp
#include <seismicx/location.hpp>

#include <exception>
#include <fstream>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: location-client MODEL.onnx REQUEST.json\n";
        return 2;
    }
    try {
        seismicx::Locator locator(argv[1], "cpu");
        std::ifstream input(argv[2]);
        if (!input) throw std::runtime_error("cannot open request file");
        const auto request = nlohmann::json::parse(input);
        std::cout << locator.run(request).dump(2) << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
```

`Locator::run` 直接收发 JSON 对象，`run_json` 收发 JSON 字符串。`metadata()` 返回已加载模型和实际设备，`Locator::available_devices()` 返回后端列表。应用处理连续请求时可以复用已经加载的 `Locator`。换模型或设备时构造新的实例。[公开头文件](../include/seismicx/location.hpp)

## 8. 采样、训练与重新导出

### 8.1 层状模型训练

采样脚本在球面上生成三维震源和台站点对。TauP 根据源深、接收深度和角距求出各震相的到时及入射角。训练数据在海平台站上学习六相走时和垂向慢度。接收端深度变化另用留出样本验证。距离网格的步长为 1 km，深度网格的步长为 0.25 km。距震中 25 km 内另有更密集的训练点。

以下以 Python 3.12 和 ObsPy CPU 采样复现完整流程。输出单独写入 `.cache/retrained`，随仓库提供的 ONNX 可继续用作对照。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r tools/requirements.txt

for preset in ak135 iasp91 prem; do
  python tools/sample_presets.py "$preset" ".cache/${preset}.npz" \
    --backend obspy --workers 6 --seed 2913
  python tools/train_preset.py ".cache/${preset}.npz" \
    --output .cache/retrained --epochs 160 --seed 822
done
build/seismicx-locate --models-dir .cache/retrained --preset ak135 --info
```

要使用发布模型的采样后端，在支持的 Linux x86-64 和 CPython 3.13 环境中安装 SeismicX CUDA TauP 0.1.0 wheel。采样使用 `--backend seismicx-cuda --device cuda:0`，训练可独立选择 `--device cuda:0`。发布模型使用 PyTorch 2.10.0+cu128、ObsPy 1.4.2 和 NumPy 2.2.6。两个后端使用同一采样布局，环境和设备不同可能影响复现权重的数值。[SeismicX CUDA TauP 下载](https://github.com/cangyeone/seismicx-grtm-community/releases/tag/cuda-taup-v0.1.0)

每次训练输出三个 ONNX 坐标版本和一份 `.validation.json`。导出时检查 ONNX 图，并对照 PyTorch 结果验证可达性和走时数值。自定义层状速度剖面可先用 ObsPy 构建成 TauP `.npz`，将其路径传给 `sample_presets.py`。剖面应包含地表 P/S 速度，并根据所需震相提供可追踪的地壳支和莫霍面首波。[采样脚本](../tools/sample_presets.py) · [训练脚本](../tools/train_preset.py)

### 8.2 导出原 PyTorch 检查点

发布仓库已提供原检查点的 ONNX 版本。重新导出需要源 `.pt` 文件，以及其中的模型权重和投影元数据。

```bash
python tools/export_legacy.py /path/to/time.v1.0.pt .cache/retrained/time.v1.0.onnx

python tools/export_legacy.py /path/to/time.real.v1.0.pt \
  .cache/retrained/regional-hybrid.onnx \
  --combine /path/to/time.real.pnsn.switch.v1.1.pt
```

`--combine` 要求各检查点的投影、单位和台站 Z 约定一致，且震相列互不重叠。导出后的列顺序以元数据为准。[旧模型导出脚本](../tools/export_legacy.py)

## 9. 常见问题

| 现象 | 排查方法 |
|---|---|
| CMake 找不到 ONNX Runtime | 检查 `ONNXRUNTIME_ROOT` 是否指向同时包含头文件和库的解压目录。使用新的构建目录重新配置可避开旧的 CMake 缓存 |
| 找不到预设 | 检查模型文件名和目录。用 `--models-dir` 或绝对 `--model` 路径确认加载的是预期文件 |
| `--list-devices` 有 CUDA，但模型加载失败 | 用 `--device cuda:0 --info` 查看初始化错误。核对 ONNX Runtime、CUDA、cuDNN 和驱动的兼容性，并确认所需动态库可被加载 |
| 输出中的走时为 `null` | 核对经纬度、震源深度、台站垂向单位和该震相在对应距离内的可达性。用 `--info` 确认当前模型及适用范围 |
| 请求某个震相后直接报错 | 对照 `--info` 中的震相列，并检查大小写。只有 P/S 的旧模型需要切换到四相、六相或层状预设后才能查具体地方相 |
| 批量请求中单个事件返回 `error` | 从输出中取该事件的 `id`，检查对应拾取和台站。其余事件的定位结果仍可使用 |
| 定位找不到四个有可用走时的台站 | 确认有四个不同的台站位置。检查震相标注、台站垂向范围和搜索区的位置与深度覆盖 |
| 深度贴到搜索边界或换预设后位置差异较大 | 检查逐条残差和参与拾取数，确认台网的方位覆盖、搜索设置及区域速度结构是否支持该解 |
| 绝对时刻解析失败或相差整小时 | 确认 Unix 时间戳用秒，或在 ISO 8601 字符串中写明 `Z` 或 UTC 偏移量 |
