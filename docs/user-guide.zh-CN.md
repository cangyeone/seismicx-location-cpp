# SeismicX Location C++ 使用与模型说明

SeismicX Location C++ 用于批量计算震源到台站的走时，也可以用多个台站的到时估计地震的震中、震源深度和发震时刻。单个文件可包含多个事件，多个事件的候选震源可以合并到同一次 ONNX 推理批次。定位时提供台站目录 JSONL 和事件拾取 JSONL，再选择模型描述 JSON。定位参数 JSON 可选。程序核对模型描述与 ONNX 的坐标约定后转换震源和台站，输出一行一个事件。

## 1. 从数据选择操作

| 手上的数据 | 操作 | 返回 |
|---|---|---|
| 已知震源经纬度和深度，只想看台站各相走时 | `predict`，用 `phases` 选相，或按台站传入 `picks` | 各相走时和可达性 |
| 已知震源和发震时刻，想核对观测到时 | `predict`，传 `event.origin_time` 和带 `time` 的 `picks` | 预测到时、匹配震相、观测减预测残差 |
| 已有关联到同一事件的台站到时，想估计位置和发震时刻 | 两份 JSONL，事件文件只有一条记录 | 事件坐标、发震时刻、逐条残差 |
| 已知各拾取相对发震时刻的走时，想只反演位置 | 两份 JSONL，在各拾取中传 `travel_time_s` | 事件坐标、逐条残差 |
| 已把同一份目录中的拾取按事件分组，想同时定位多次地震 | 两份 JSONL，事件文件每行一个事件 | 按事件逐行输出的位置、台站误差与震相排除状态 |
| 想核对 ONNX 的相序、投影、适用范围和设备 | `--info` 或 `{"operation":"info"}` | 模型元数据 |

单事件和多事件定位共用同一组台站与事件 JSONL 接口。绝对到时可以带震相标签，也可以只给时间戳。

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
build/seismicx-locate --preset ak135 --device cpu --stations examples/stations.jsonl \
  --events examples/events.jsonl > location-result.jsonl
build/seismicx-locate --preset ak135-aeqd-m --info
build/seismicx-locate --list-devices
```

定位示例由 ObsPy TauP 的 ak135 模型生成，设定震源为 **102.5°E、27.5°N、12 km**，发震时刻为 `2026-01-01T00:00:00.125Z`。随仓库提供的 ak135 ONNX 和 CPU 示例使用了全部 16 条拾取，应得到接近设定值的位置与深度。数值末位可随设备变化。[查询示例](../examples/predict.json) · [台站 JSONL](../examples/stations.jsonl) · [事件 JSONL](../examples/events.jsonl)

### 命令行参数

| 参数 | 用法 |
|---|---|
| `--preset NAME` | 用文件名选预设，默认 `ak135`。优先加载相应的 `.model.json` |
| `--model-config JSON` | 显式加载模型描述，里面的相对 ONNX 路径以这份描述所在目录为基准 |
| `--model FILE` | 兼容旧调用，接受模型描述 JSON 或直接接受带内嵌约定的 ONNX |
| `--locator-config JSON` | 可选，加载独立定位参数。省略、传空文件或 `{}` 均使用默认值 |
| `--models-dir DIR` | 给 `--preset` 指定模型目录 |
| `--stations FILE` | 定位所用的台站目录 JSONL，加载一次并复用投影坐标 |
| `--events FILE` | 事件拾取 JSONL。用 `-` 从标准输入读取，结果 JSONL 写到标准输出 |
| `--input FILE` | 从文件读取一个走时查询 JSON 或原来的一体式定位 JSON，`-` 或省略表示标准输入 |
| `--device NAME` | 选择 `cpu`、`cuda`、`cuda:N`、`coreml` 或 `auto` |
| `--info` | 加载选定模型并输出元数据 |
| `--list-devices` | 列出当前 ONNX Runtime 提供的执行后端 |
| `--help` | 查看命令参数 |

`cpu` 是默认值。CUDA 编号从 0 开始，`cuda` 等同于 `cuda:0`。`auto` 按 CUDA 0、CoreML、CPU 的顺序尝试初始化，并在响应的 `device` 中返回实际选择。后端可能只接管模型的部分算子。用具体的 `--device` 验证所需设备能否加载模型。CUDA 的驱动和库版本应与所链接的 ONNX Runtime 构建匹配。[ONNX Runtime CUDA](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) · [ONNX Runtime CoreML](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html)

走时查询输出一个 JSON 对象。定位 JSONL 每个非空事件行对应一条结果，包括带 `error` 的事件。无法读取文件或模型等整批错误写到标准错误，退出码为 1。输入可以直接用管道传递。

```bash
cat examples/predict.json | build/seismicx-locate --model models/ak135.onnx --input -
```

## 3. 坐标和时间约定

| 数据 | JSON 字段 | 单位和方向 |
|---|---|---|
| 经度 | `longitude` | 十进制度，东经为正，范围 −180 至 180 |
| 纬度 | `latitude` | 十进制度，北纬为正，范围 −90 至 90 |
| 震源深度 | `event.depth_km` | km，以海平面为零，向下为正 |
| 台站高程 | 台站记录的 `elevation_m` | m，以海平面为零，向上为正 |
| 台站埋深 | 台站记录的 `depth_km` | km，以海平面为零，向下为正 |
| 发震时刻和拾取绝对到时 | `event.origin_time`、`picks[].time` | 自动识别 Unix 秒、常见的 13 位 Unix 毫秒或带时区的 ISO 8601 |
| 走时、时间残差和拾取误差尺度 | `travel_time_s`、`residual_s`、`sigma_s` | 秒 |

台站的 `elevation_m` 与 `depth_km` 二选一。例如海拔 400 m 可以写成 `"elevation_m": 400` 或 `"depth_km": -0.4`。两个字段都省略时取海平面。震源深度使用非负的 `depth_km`。即使选用名字以 `-aeqd-m` 结尾的模型，JSON 里的震源深度仍使用 km。

同一个事件里的不同拾取可以混用绝对时间格式。比如 `1767225620.75`、`1767225620750`、`"1767225620.75"` 和 `"2026-01-01T00:00:20.750000Z"` 表示同一时刻。ISO 字符串须带时区，可使用 `Z` 或 `+08:00` 这类偏移量。程序按 Unix 秒解析通常的数字值，并把绝对值处于 `[10¹², 10¹³)` 的数字解析为常见的 13 位毫秒时间戳。位数不明确的毫秒值应先换算成秒。API 输出的 `predicted_time` 和 `event.origin_time` 统一为 Unix 秒，保留小数秒。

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

### 4.2 定位的两份 JSONL

JSONL 每个非空行放一个 JSON 对象。一份台站目录可供整个事件文件使用，程序只读取、投影和索引一次。

`stations.jsonl` 的每行包含唯一的非空字符串 `id`、`longitude` 和 `latitude`，可选 `elevation_m` 或 `depth_km`。重复的台站 ID 或格式错误会中止定位。

```json
{"id":"STA1","longitude":102.78,"latitude":27.61,"elevation_m":300}
{"id":"STA2","longitude":102.38,"latitude":27.97}
```

`events.jsonl` 的每行包含唯一的 `id` 和 `picks`。事件 ID 可为非空字符串或整数。每个事件需要四个不同位置的台站提供拾取，允许最多 512 条拾取。下面是格式片段，完整示例包含满足定位要求的更多台站。[台站示例](../examples/stations.jsonl) · [两事件示例](../examples/events.jsonl)

```json
{"id":"EQ-001","picks":[{"station_id":"STA1","phase":"Pg","time":1767225605.72197},{"station_id":"STA2","time":"2026-01-01T00:00:09.583170Z"}]}
```

| 拾取字段 | 含义 |
|---|---|
| `station_id` | 必填，引用台站文件中的 `id` |
| `phase` | 可选，震相名区分大小写。省略时定位器按到时匹配 |
| `time` | 绝对到时，自动识别 ISO 8601、Unix 秒和常见的 13 位 Unix 毫秒 |
| `travel_time_s` | 相对发震时刻的非负走时，单位秒 |
| `sigma_s` | 可选，拾取时间误差尺度，默认 0.5 s |
| `id` | 可选，随对应拾取回传 |

同一个事件统一使用绝对 `time` 或相对 `travel_time_s`。绝对到时事件可选在行内用 `event.origin_time` 提供已知时刻。省略时程序联合估计发震时刻。相对走时事件返回位置和相对残差。搜索范围和每个事件的搜索覆盖留在 `--locator-config`，台站坐标留在台站目录。

### 4.3 多事件合批和输出

```bash
build/seismicx-locate --preset ak135 --stations examples/stations.jsonl \
  --events examples/events.jsonl > location-result.jsonl
```

单事件使用同一条命令，将事件文件换成一个仅含一行的文件即可。也可以走标准输入。

```bash
head -n 1 examples/events.jsonl \
  | build/seismicx-locate --preset ak135 --stations examples/stations.jsonl --events -
```

C++ 边读边处理，每个窗口最多 128 个事件。定位器交错取出多个事件的候选震源，最多将 24,576 个震源–台站点对拼入一次 ONNX 调用。每个窗口完成后按输入顺序逐行写结果。台站文件读入的公共索引可复用整个事件流。

每行 `metadata` 包含格式版本、模型、ONNX 文件名、设备、投影、输出时间单位、输入行号以及处理窗口的推理统计。`metadata.inference.window` 是窗口编号，同一窗口的行共享统计，其中 `runs` 是定位及 Z 重定位的 ONNX 调用数、`mixed_event_runs` 是跨事件合批的调用数、`diagnostic_runs` 是计算误差椭球所需的调用数。汇总整批时可先按窗口编号去重。

单个无效事件、重复事件 ID 或找不到引用的台站会在对应行输出 `error`，其余事件仍继续定位。无法解析的事件行返回 `id: null` 并保留输入行号。`--input` 仍兼容原一体式 JSON 的 `locate` 和 `locate_batch`。[100 事件输入与实测结果](../examples/hf-synthetic/README.md)

### 4.4 如何读返回值

走时查询在 JSON 顶层返回 `arrivals`，定位在每个事件结果行里返回 `arrivals`。数组里的每项对应一个台站的一个预测震相或一条输入拾取。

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
| `exclusion_reason` | 排除原因，例如 `unsupported_phase`、`unavailable_travel_time` 或具体的越界代码 |
| `unavailable_reason` | 走时查询中因模型范围或投影问题未计算时的具体原因 |
| `effective_sigma_s` | 定位实际使用的误差尺度，默认将拾取 `sigma_s` 与对应模型震相 MAE 以平方和开根号合并 |
| `z_excluded` | 异常指示变量 Z 是否实际从拟合中排除了该拾取 |
| `z_exclusion_probability` | 在初始稳健位置和匹配相条件下，该拾取属于粗差组 `Z=0` 的概率。关闭 Z 或缺少有效走时时为 `null` |
| `downweighted` | 定位时若走时可用且绝对残差大于 `1.5 × effective_sigma_s`，标记为 Huber 降权。该拾取仍计入 `used_picks` |

每个定位事件的 `station_errors[]` 按台站汇总，包含 `station_id`、`used_picks`、`excluded_picks` 和 `rms_s`。台站 RMS 在该台有可用走时的拾取上计算，全部排除时为 `null`。事件的 `event` 给出位置、深度和可估计的发震时刻。`used_station_count` 统计实际有拾取参与拟合的台站，`total_station_count` 统计有输入拾取的台站。事件还返回 `used_picks`、`total_picks`、`z_excluded_picks`、`rms_s` 和 `objective`。`rms_s` 是有可用走时的拾取的未加权残差均方根，单位秒。`objective` 是优化使用的无量纲损失，包含按 `effective_sigma_s` 标准化后的 Huber 残差损失和无有效预测时的惩罚。在比较不同模型或设置时，同时看参与拾取数和逐条残差。

误差椭球放在 `error_ellipsoid` 中，包含中心、名义置信水平、主轴半长（km）和每根轴的东、北、下方向。程序用震源附近的走时差分估计局部信息矩阵，联合估计的发震时刻作为干扰参数消除。固定深度时输出二维水平误差椭圆。有效几何不足时返回 `null` 并输出 `error_ellipsoid_unavailable`。该椭球是名义 95% 的局部线性近似，实际覆盖率需要独立检验。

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

`regional-hybrid` 按震相拼接两个原检查点。P/S 来自 `time.real.v1.0`，四个地方相来自 `time.real.pnsn.switch.v1.1`。旧模型沿用各自的训练坐标和原输出。实测旧检查点沿用其记录的投影 XY 窗口，描述文件把旧定位默认的 0–70 km 明确为部署搜索深度限制。合成旧模型 `time.v1.0` 的模型描述采用原训练文件中实际出现的经纬度和震源深度外包范围。旧检查点缺少同口径的留出集 MAE，模型描述把这些误差保留为 `null`。`time.v1.0` 的 `station_z: "zero"` 表示模型把台站垂向坐标置零。

### 如何解释验证报告

每套层状模型有 95,161 个训练点对和 7,360 个独立留出点对。下表为地理坐标版本在海平台站的每相 MAE。统计对象是物理求解器和 ONNX 都判定该相可达的点对。

| 模型 | P | S | Pg | Sg | Pn | Sn |
|---|---:|---:|---:|---:|---:|---:|
| ak135 | 8.4 ms | 11.4 ms | 4.5 ms | 7.7 ms | 2.8 ms | 3.2 ms |
| iasp91 | 8.1 ms | 11.5 ms | 4.0 ms | 6.9 ms | 2.1 ms | 3.3 ms |
| PREM | 6.6 ms | 9.0 ms | 5.5 ms | 8.3 ms | 1.9 ms | 2.7 ms |

每份报告按坐标版本记录 `mae_s`、`p95_s`、`max_s`，以及对比样本数 `compared`、误报可达数 `false_available`、漏报数 `false_unavailable`。`buried_receiver_phases` 对应 0.15–1.0 km 深的井下台站测试。海平面以上的台站高程使用浅层近似外推。表中的误差衡量网络对层状介质 TauP 标签的复现程度，实际台网使用时仍需用本地目录和已知事件评估定位表现。[ak135 验证报告](../models/ak135.validation.json) · [iasp91 验证报告](../models/iasp91.validation.json) · [PREM 验证报告](../models/prem.validation.json)

## 6. 模型描述、定位参数和坐标投影

### 6.1 模型描述 JSON

每个 `.model.json` 指向一份 ONNX，供定位器读取部署范围和走时误差。`.validation.json` 保存完整验证明细，供查看原始指标。[PREM 模型描述](../models/prem.model.json) · [PREM 验证明细](../models/prem.validation.json)

| 字段 | 含义 |
|---|---|
| `version`、`onnx` | 描述格式版本为 1，ONNX 路径相对描述文件所在目录，也可使用绝对路径 |
| `projection`、`station_z` | 训练时使用的坐标方式和垂向约定，须与 ONNX 元数据一致 |
| `phases` | ONNX 的有序震相列，按张量列校验 |
| `domain.distance_km` | 允许的震中距下限和上限，常用形式如 `[0, 350]` |
| `domain.longitude_deg`、`domain.latitude_deg` | 可选，经纬度覆盖范围，同时筛选震源和台站。经度若下限大于上限，表示跨越日界线，例如 `[170, -170]` |
| `domain.source_depth_km`、`domain.station_depth_km` | 震源深度和可选的台站埋深范围，单位 km，向下为正 |
| `domain.projected_xy_limit_km` | 可选的投影平面矩形范围。用于原实测检查点，要求震源和台站均满足 `abs(X)`、`abs(Y)` 不超过该值 |
| `domain.projected_x_km`、`domain.projected_y_km` | 投影后的 X、Y 范围，单位 km，适用于按投影坐标训练的三维模型。分别检查震源和台站 |
| `travel_time_error_s.mae`、`travel_time_error_s.phase_mae` | 总体和各相走时 MAE，单位秒。层状模型取海平台站留出测试，总体按各相可对比样本数加权。缺少可信数值时填 `null` |

模型描述可以把 ONNX 自带的适用范围收紧，已有的边界继续生效。例如可以同时限制震中距、经纬度和深度。层状模型用与 TauP 一致的球面大圆弧长检查震中距，使用椭球投影的其他模型按 WGS84 地表距离检查。

### 6.2 独立定位参数 JSON

```bash
build/seismicx-locate --model-config models/ak135.model.json \
  --locator-config examples/locator-options.json \
  --stations examples/stations.jsonl --events examples/events.jsonl
```

省略 `--locator-config`、给空文件或给 `{}` 都会使用默认参数。设置作用于本次调用中所有事件。共享范围写入参数文件的 `search`。对单个事件的覆盖写入 `event_search`，以事件 ID 作键。拾取文件中的 `search` 会报错并提示迁移。用 `--info` 可核对参数加载情况。[固定深度参数示例](../examples/locator-options.json)

| 参数 | 默认 | 含义 |
|---|---|---|
| `horizontal_step_km` | 搜索半径 / 4 | 初始网格的水平步长上限，随后逐轮缩小 |
| `depth_step_km` | 深度搜索跨度 / 6 | 初始深度步长上限，只在自由搜索深度时使用 |
| `use_z` | `true` | 是否反演震源深度。关闭后仍按模型配置转换台站 Z |
| `fixed_depth_km` | 可省略 | `use_z: false` 时可指定固定深度，省略时取有效搜索深度下限 |
| `rounds` | 12 | 搜索轮数，允许 1–64 |
| `max_starts` | 7 | 每轮最多保留的局部细化起点数，允许 1–64 |
| `use_model_error` | `true` | 把匹配震相的 MAE 用作定位误差尺度的一部分，缺少相别 MAE 时尝试总体 MAE |
| `use_outlier_z` | `false` | 开启异常指示 Z。达到概率阈值的拾取从局部重定位中移除。若移除后不足四个独立台站位置，保留原拟合并给出警告 |
| `outlier_prior`、`outlier_threshold` | 0.10、0.90 | 粗差混合分量的先验比例和排除阈值 |
| `outlier_scale_p_s`、`outlier_scale_s_s` | 15、20 | P 类和 S 类粗差高斯分量的尺度，单位秒。正常分量使用自由度 4 的 Student-t |
| `search.center` | 参与台站的几何中心 | 圆形搜索区中心，含 `longitude` 与 `latitude` |
| `search.radius_km` | 最远参与台站到中心距离的 1.25 倍，限制在 25–250 km | 允许大于 0 且不超过 1,000 km |
| `search.min_depth_km`、`search.max_depth_km` | 模型约定的深度范围 | 与模型范围取交集，上下限相等时固定深度 |
| `event_search` | 空对象 | 按事件 ID 覆盖对应的 `search` 字段，例如 `{"EQ-001":{"radius_km":110}}` |

`use_z` 控制是否反演震源深度，`use_outlier_z` 控制异常拾取指示变量。粗差概率是给定初始解和配置的混合模型条件概率。达到阈值并通过台站数检查后，定位器对保留拾取重新拟合，原始残差行仍保留在输出中。

多起点在 C++ 定位程序中执行。第一轮给初始网格上的候选震源批量算走时并打分，后续从得分较好的候选中取相互分开的若干点进行局部细化，直到到达轮数上限或无可用候选。成功结果的 `search.rounds` 和 `search.max_retained_starts` 给出执行情况。ONNX 图按输入震源和台站计算走时。

### 6.3 越界筛选和警告

程序在调用 ONNX 前剔除超出模型范围的候选震源和震源–台站点对。预测在顶层返回 `warnings`，批量定位在各事件里返回各自的警告。无法匹配的拾取仍保留在输出中，其走时和误差为 `null`。

| 警告代码 | 触发条件 |
|---|---|
| `longitude_out_of_range`、`latitude_out_of_range` | 震源或台站超出配置的经纬度 |
| `source_depth_out_of_range`、`station_depth_out_of_range` | 震源深度或台站深度越界 |
| `projected_xy_out_of_range`、`projection_failed` | 超出投影平面范围或无法转换坐标 |
| `epicentral_distance_out_of_range` | 震源与台站间的震中距越界 |
| `search_depth_clipped` | 输入深度区间与模型区间有部分重叠，定位器用交集搜索 |
| `search_domain_filtered` | 搜索过程中有候选或点对被筛掉，`by_reason` 按原因统计 |
| `fewer_than_four_eligible_stations` | 筛选后不足四个不同台站位置可参与定位 |

### 6.4 投影和 ONNX 接口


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
- 其他投影可以用 `proj/km` 或 `proj/m`。在 `projection.crs` 中给出训练采用的 PROJ 投影坐标系，例如 UTM 的 EPSG 代码。投影水平坐标转换到约定单位后传给 ONNX。
- 震源 Z 向下为正。台站 Z 遵循 `station_z`，支持 `depth`、`elevation` 或 `zero`。

层状走时网的二维自变量是震中距和震源深度。台站垂向坐标用于图内的接收端垂向慢度修正，浅源近场还考虑直达波几何项。搜索器使用独立的搜索中心来生成候选震源，传给模型的坐标仍按模型元数据转换。

自定义 ONNX 需要名为 `seismicx.model` 的自定义元数据项，其值是 JSON 字符串。一个 ONNX 对应一种训练投影。换投影需要对应的模型文件，程序在加载时会拒绝坐标约定不一致的描述。必需字段为 `version: 1`、`name`、`projection`、`station_z` 和有序的 `phases`。两个输入张量必须是 float32 的 `source[N,3]` 和 `station[N,3]`，行数 `N` 为动态批大小。输出必须是 float32 的 `travel_time_s[N,震相数]`，列与 `phases` 一一对应，单位秒。返回负值或非有限数表示不可用走时。AEQD 元数据需提供 `lon0`、`lat0` 和 `units`，球面投影还应给出 `radius_km`。可选的 `source_depth_km` 为定位器提供搜索深度上下限。[模型加载和校验](../src/model.cpp) · [ONNX 导出脚本](../tools/onnx_io.py)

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

调用方配置时将安装前缀加入 `CMAKE_PREFIX_PATH`。以下完整 `main.cpp` 接收模型路径、台站 JSONL 和事件 JSONL 三个参数，结果写到标准输出。

```cpp
#include <seismicx/location.hpp>

#include <exception>
#include <fstream>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: location-client MODEL STATIONS.jsonl EVENTS.jsonl\n";
        return 2;
    }
    try {
        seismicx::Locator locator(argv[1], "cpu");
        std::ifstream stations(argv[2]), events(argv[3]);
        if (!stations || !events) throw std::runtime_error("cannot open a JSONL input");
        locator.locate_jsonl(stations, events, std::cout);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
```

可给构造函数传入第三个参数指定定位设置文件。`Locator::locate_jsonl` 接受 C++ 输入和输出流，台站坐标按模型元数据读取和投影。`run` 和 `run_json` 继续支持走时查询和原一体式请求。同一个实例可处理连续请求。[公开头文件](../include/seismicx/location.hpp)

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

每次训练默认导出原始经纬度、球面 AEQD km、球面 AEQD m 三个坐标版本及各自的 `.model.json`，同时生成一份 `.validation.json`。各版本共用同一套二维网络权重。导出时检查 ONNX 图，并对照 PyTorch 结果验证可达性和走时数值。[采样脚本](../tools/sample_presets.py) · [训练脚本](../tools/train_preset.py)

自定义层状剖面可直接传入 TauP 的 `.nd` 或 `.tvel`，也可传入已构建的 TauP `.npz`。剖面的深度单位为 km，Vp、Vs 的单位为 km/s。用完整球状模型的最后一行指定球体半径，地表应有正的 P/S 速度。需要 Pg/Sg、Pn/Sn 时，剖面要包含能产生相应射线的地壳和莫霍面。留出集无可对比射线时，模型 JSON 对应相位的误差为 `null`。[ObsPy 自定义 TauP 模型](https://docs.obspy.org/packages/obspy.taup.html#building-custom-models)

```bash
python tools/sample_presets.py velocity.nd .cache/region-1d.npz \
  --name region-1d --backend obspy \
  --max-distance-km 300 --max-source-depth-km 30 \
  --distance-step-km 1 --depth-step-km 0.25
python tools/train_preset.py .cache/region-1d.npz \
  --output .cache/retrained --checkpoint .cache/region-1d.pt \
  --projection aeqd-km --center 102.5 27.5 --device cpu
build/seismicx-locate --model-config .cache/retrained/region-1d-aeqd-km.model.json --info
```

可以用同一检查点和原采样文件重新导出其他投影。

```bash
python tools/train_preset.py .cache/region-1d.npz \
  --from-checkpoint .cache/region-1d.pt --output .cache/retrained \
  --projection geographic
```

### 8.2 三维速度结构训练

准备直角坐标系中的规则速度网格。三条轴可有不同间距，每条轴需等间距。支持两种格式。

| 输入 | 约定 |
|---|---|
| `velocity.npz` | `x_km`、`y_km`、`z_km` 为一维坐标轴。三轴各至少三个节点。`vp`、`vs` 是 `[Nz, Ny, Nx]` 数组，单位 km/s |
| `velocity.csv` | 表头为 `x_km,y_km,depth_km,vp_km_s,vs_km_s`，每个规则网格节点出现一次，行顺序任意 |

网格坐标和训练域始终用 km，深度向下为正，台站高程字段以 m 输入定位器。定位器按 `projection.units` 把三维坐标传给 ONNX。投影必须对应构建网格时使用的坐标系。支持 WGS84 AEQD，也支持 `{"type":"proj","crs":"EPSG:32648","units":"m"}` 一类的投影 CRS。经纬度速度剖面可以先用 `bayesloc build-grid` 重采样到规则 AEQD 网格，生成的 NPZ 包含 `geometry_json`，可直接用于三维采样。[经纬度剖面重采样](https://github.com/cangyeone/bayes_location/blob/00f18c4b65412fe559ba9eef68bfb1ee0933ab06/bayesloc/velocity.py)

没有内嵌 `geometry_json` 时，单独提供 `geometry.json`。以下示例的坐标范围需要与速度网格匹配。

```json
{
  "projection": {"type": "aeqd", "units": "km", "lon0": 102.5, "lat0": 27.5},
  "source_bounds_km": [[-30, 30], [-25, 25], [0, 25]],
  "receiver_bounds_km": [[-30, 30], [-25, 25], [0, 0]],
  "vertical_datum": "mean_sea_level"
}
```

每组范围依次是 X、Y 和 Z。源和台站的范围可独立设置。示例把台站放在 `z=0` 层，对应零高程台站。若需计算实际的台站高程，网格和台站深度范围应覆盖这些位置，例如高程 1 km 对应 `z=-1` km。采样使用所选范围内的实际网格节点。留出集与训练集采用不同震源节点。

```bash
python tools/sample_grid.py velocity.npz .cache/region-3d.npz \
  --name region-3d --geometry geometry.json \
  --train-sources 512 --validation-sources 96 --receivers-per-source 128
python tools/train_grid.py train .cache/region-3d.npz \
  --output .cache/retrained --epochs 160 --device cpu
build/seismicx-locate --model-config .cache/retrained/region-3d.model.json --info
```

三维采样用 CPU 的 `scikit-fmm` 分别解 Vp、Vs 的首波程函方程，每个震源在网格节点设置零走时。网络保留震源和台站的绝对三维位置与相对位移，以学习横向速度变化。FMM 标签是 P、S 首波，带分支标识的 Pg/Sg/Pn/Sn 可用一维 TauP 流程生成。训练设备可选 `cpu`、`cuda:0` 或 `mps`，由 PyTorch 环境决定。[FMM 接口](https://scikit-fmm.readthedocs.io/en/master/) · [三维采样脚本](../tools/sample_grid.py) · [三维训练脚本](../tools/train_grid.py)

三维训练保存 `region-3d.pt`、`region-3d.onnx`、`region-3d.model.json` 和 `region-3d.validation.json`。部署需要 ONNX 与模型 JSON。模型 JSON 记录投影、投影平面覆盖范围、源深和台站深度范围，以及留出集逐相 MAE。ONNX 内部也检查震源和台站各自的训练范围。训练检查点保留独立留出样本，支持独立重导出。

```bash
python tools/train_grid.py export .cache/retrained/region-3d.pt \
  .cache/exported/region-3d.onnx
build/seismicx-locate --model-config .cache/exported/region-3d.model.json \
  --device cpu --locator-config examples/locator-options.json \
  --stations stations.jsonl --events events.jsonl > result.jsonl
```

### 8.3 导出原 PyTorch 检查点

发布仓库已提供原检查点的 ONNX 版本。重新导出需要源 `.pt` 文件，以及其中的模型权重和投影元数据。

```bash
python tools/export_legacy.py /path/to/time.v1.0.pt .cache/retrained/time.v1.0.onnx

python tools/export_legacy.py /path/to/time.real.v1.0.pt \
  .cache/retrained/regional-hybrid.onnx \
  --combine /path/to/time.real.pnsn.switch.v1.1.pt
```

`--combine` 要求各检查点的投影、单位和台站 Z 约定一致，且震相列互不重叠。导出后的列顺序以元数据为准。导出脚本同时写入模型描述，可按独立验证数据补充 MAE 和适用区域。[旧模型导出脚本](../tools/export_legacy.py)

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
| 绝对时刻解析失败或相差整小时 | 确认 Unix 时间戳的单位，或在 ISO 8601 字符串中写明 `Z` 或 UTC 偏移量 |
