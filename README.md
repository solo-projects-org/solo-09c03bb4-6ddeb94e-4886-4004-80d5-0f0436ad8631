# GSB 按特征选模路由网关 (Feature-Routing Gateway)

面向「网关按特征选模」场景的路由 API：贝叶斯线性回归选模、槽位（并发额度）
约束、模型热调与启停、订单全生命周期、标签隔离与**零漂移冲正**、不占槽的
定种抽样胜率查询。纯 Python 标准库实现（无第三方依赖），可用 Docker Compose
一键启动。

## 启动

```bash
docker compose up --build -d
# 健康检查
curl http://localhost:8080/health
# 交互式 API 目录（HTML）与 OpenAPI
open http://localhost:8080/          # 或 curl http://localhost:8080/
curl http://localhost:8080/openapi.json
```

服务同时监听容器内 `8080 / 8000 / 5000`，Compose 已把三个端口都发布到宿主
（主端口 **8080**）。也可以直接运行：

```bash
python3 server.py                     # 默认 0.0.0.0:8080,8000,5000
PORTS=18080 DIM=2 LAMBDA=1 SIGMA=1e-200 python3 server.py
```

环境变量：`HOST`、`PORTS`（逗号分隔；`PORT` 也识别）、`DIM`、`LAMBDA`、
`SIGMA`（仅初始配置；运行期可用 `POST /api/config` 热改并重置状态）、
`LOG_REQUESTS=1`。

## 数学模型

- 维度 `D≥1`，超参 `λ>0`、`σ>0`。
- 每个模型 `m` 的参数独立先验：`θ_m ~ N(0, (σ²/λ) I_D)`。
- 回报模型：`y ~ N(x·θ_m, σ²)`。
- 模型 `m` 的活动观测充分统计量：

  ```
  A = λ I + Σ x xᵀ        (D×D, 对称正定)
  b =      Σ x y          (D)
  μ = A⁻¹ b               (后验均值)
  ```

- 给定查询特征 `x`：

  ```
  均值  mean = x·μ
  标准差 std = σ · sqrt( xᵀ A⁻¹ x ) = σ · ||L⁻¹x||   (A = L Lᵀ)
  ```

  **标准差始终按 `σ·√q` 计算**，绝不先算 `σ² q`：当 `σ=1e-200` 时
  `σ²=1e-400` 在 float64 下下溢为 0，会导致标准差整体归零、胜率退化为
  均值比较。
- 路由得分：`score = mean + β · std`，`β≥0`。
- 选模：在「已登记 + 启用 + 有空闲槽（occupied < slots）」的模型中取
  得分最大者；**完全同分按模型号升序**（数字 id 按数值，如 `1 < 2 < 10`；
  非数字 id 按字典序，如 `a < b`）。

### 零漂移冲正

巨大回执（如 `x=1e9, y=-1e9`）与小噪声（`σ=1e-200`、`y=2e-200`）同库时，
若把 `x xᵀ` 直接累加进 `A` 再原地减去，`1e18` 的量级会把 `λI` 与小观测的
贡献在 float64 舍入中吞掉（`2 + 1e18 → 1e18`，再减 `1e18 → 0`），造成
冲正后矩阵塌缩、结果漂移。

本实现把每条观测同时计入模型的**按标签块**统计量
`Block(label) = (Σ xxᵀ, Σ xy, n)`；隔离标签 `L` 时：

1. 把 `L` 加入隔离集合（此后携带 `L` 的新完成单一律拦截，不入后验）；
2. 删除各模型的 `L` 标签块，并由「`λI` + 其余所有标签块」**重建** `A,b`
   （O(标签数·D²)，与总单数无关）；
3. 缓存的 Cholesky/均值因子失效重算。

因此冲正后后验与「该脏回执从未发生」逐位同阶（验收容差 `1e-205`）。

### 定种抽样胜率

`POST /api/query` 不占槽，对每个可用模型返回解析均值/标准差，并用固定种子的
`random.Random(seed)` 抽样后验线性得分
`s_m = mean_m + std_m · z`（`z~N(0,1)`，等价于抽样 `θ_m` 后计算 `x·θ_m`），
统计：

- 任意模型两两胜率 `pairwise[*].win_rate_a`；
- 多次抽样中各模型成为最大值的频率 `argmax_win`；
- 附解析胜率 `Φ((mean_a-mean_b)/sqrt(σ²(q_a+q_b)))`（同样用 `q` 稳定计算）。

同一种子 + 同一请求确定性复现；2 万抽下 `a vs b` 的胜率在题设场景为
`0.70351`（蒙特卡洛约 `0.7035 ± 0.02`）。

### 尺度不变性

所有训练/查询特征 `x → c·x` 且 `λ → c²λ`（回报 `y` 与 `σ` 不变）时，
路由量 `x·μ` 与 `σ√(xᵀA⁻¹x)` 不变（相对差 ≤ `1e-9`，实测 ~`1e-16` 或 0）。

## HTTP API

所有请求/响应均为 JSON（`Content-Type: application/json; charset=utf-8`）。
成功返回 HTTP 200 与 `"ok": true`；失败返回 4xx/5xx 与
`{"ok": false, "reason": <code>, "error": <msg>}`。

为兼容不同调用习惯，每个动作都提供多组路径与字段别名（大小写不敏感，并接受
`单号/特征/回报/标签/种子/抽样数` 等中文字段）。下表给出规范接口。

### 1. 配置超参（重置全部状态）

```
POST /api/config
{"d": 2, "lambda": 1.0, "sigma": 1e-200}
→ {"ok":true,"config":{"d":2,"lambda":1.0,"sigma":1e-200,...}}
```

`d` 为 1..512 整数；`lambda/sigma` 必须为正有限数。别名：
`POST /config`、`/api/v1/config`、`/setup`、`/api/setup`、`/init`。
`GET /api/config` 读取当前配置。`POST /api/reset` 在不变更超参的情况下清空
模型/工单/标签状态。

### 2. 登记 / 热调模型

```
POST /api/models
{"id":"a","slots":1,"enabled":true}
→ {"ok":true,"model":{"id":"a","slots":1,"enabled":true,"occupied":0,
                      "free_slots":1,"observations":0,...}}
```

- `id`：字符串或数字（数字 `1` 与 `"1"` 等价；重复登记同 id 为 upsert）。
- `slots`：槽上限（非负整数，默认 1）；`enabled` 默认 true。
- 别名路径：`POST /models`、`/api/v1/models`、`/register`、`/api/register`。
- `GET /api/models` 列出全部模型（按小号序）。
- 热调槽上限 / 启停（**不中断在途工单**，`occupied` 计数保持）：

  ```
  PUT  /api/models/a            {"slots":2}            # 也接受 enabled
  POST /api/models/a/slots      {"slots":2}
  POST /api/models/a/enable     {}
  POST /api/models/a/disable    {}
  POST /api/models/a/start | /stop | /status
  ```

  当新上限小于在途数时允许超订（在途单继续），但新路由只看
  `free = max(0, cap - occupied)`。

### 3. 路由（占 1 槽）

```
POST /api/route
{"ticket":"T1","x":[1,0],"beta":1.0}
→ 200 {"ok":true,"ticket":"T1","model":"a","score":2.2247e-200,
       "mean":1e-200,"std":1.22474e-200,
       "slot":{"cap":1,"occupied":1,"free":0},
       "candidates":[{"model":"a","score":...,"mean":...,"std":...}, ...]}
```

- `ticket`（别名 `ticket_id/order_id/order/id/单号/票号/订单号`）：非空唯一
  单号；**重号一律 409 `duplicate_ticket`，状态不变**（含已完成/已中止的单号）。
- `x`（别名 `features/vector/特征`）：长度恰为 `D` 的有限数数组；字符串
  `"1,0"` 亦可。非法 → 400 `invalid_request`，状态不变。
- `beta`（别名 `β/explore/ucb`）：≥0 有限数，缺省 0。
- 无启用且有槽模型 → 409 `no_available_model`，不建工单、不占槽。
- 成功后工单状态 `routed`，对应模型 `occupied += 1`。
- 别名路径：`/route`、`/api/v1/route`、`/routing`、`/dispatch`、
  `/orders`、`/order`。

### 4. 中止（退槽，不入后验）

```
POST /api/abort  {"ticket":"T1"}
POST /api/tickets/T1/abort
→ {"ok":true,"status":"aborted","model":"a",
   "slot":{"cap":1,"occupied":0,"free":1}}
```

仅 `routed` 工单可中止；未知单号 404 `ticket_not_found`；非在途 409
`ticket_not_in_flight`。

### 5. 完成（带回报与标签，退槽并入后验）

```
POST /api/complete
{"ticket":"T1","reward":2e-200,"label":"好"}
→ {"ok":true,"status":"completed","posterior_updated":true,
   "model":"a","observations":1,"slot":{...}}
```

- `reward`（别名 `y/value/回报/奖励/收益/回执`）：有限数（允许 `±1e9` 等
  大值）。
- `label`（别名 `tag/labels/标签`）：任意字符串，缺省 `"default"`。
- 完成即释放槽位；若标签**未被隔离**，观测以 O(D²) 增量并入 `A,b` 与该标签
  块，后验因子失效。
- 若标签**已隔离**：工单置 `blocked`，返回
  `{"blocked":true,"quarantined":true,"posterior_updated":false}`，槽位照常
  释放，观测进入拦截计数而**不进后验**。
- 路径别名：`/complete`、`/settle`、`/completion`、
  `/api/tickets/T1/complete`。

### 6. 隔离标签（拦新结 + 零漂移冲正）

```
POST /api/quarantine {"label":"脏"}
→ {"ok":true,"label":"脏","quarantined":true,
   "reversed_observations":1,
   "reversed_models":[{"model":"a","reversed_observations":1}]}
```

- 支持 `{"labels":["脏","x"]}` 批量；路径形式
  `POST /api/labels/脏/quarantine`（中文需 URL 编码，客户端通常自动处理）。
- 重复隔离同一标签返回 `already:true`。
- `GET /api/quarantine` 列出隔离标签；`POST /api/labels/unquarantine`
  解除隔离（此前被拦截的完成单不会自动重放）。

### 7. 不占槽定种抽样查询

```
POST /api/query
{"x":[1,1],"seed":42,"draws":20000,"models":["a","b"]}
```

也支持 GET：`GET /api/query?x=1,1&seed=42&draws=20000&models=a,b`。

返回（摘）：

```json
{
  "ok": true, "seed": 42, "draws": 20000,
  "model_list": ["a", "b"],
  "models": {
    "a": {"mean": 1e-200, "std": 1.2247448713915889e-200, "q": 1.5,
          "enabled": true, "occupied": 0, "slots": 1, "observations": 1},
    "b": {"mean": 0.0, "std": 1.414213562373095e-200, "q": 2.0, ...}
  },
  "win_rate": 0.70125,
  "pairwise": [{"a":"a","b":"b","win_rate_a":0.70125,
                "analytic_win_rate_a":0.70350995}],
  "argmax_win": {"a": 0.70125, "b": 0.29875}
}
```

`seed` 缺省为固定常数（仍可复现）；`draws` 缺省 20000、上限 2e6；
`models` 缺省为全部启用模型。查询全程不修改槽位/工单/后验。

### 8. 状态与指标

- `GET /api/state[?tickets=1]`：配置、模型列表（含槽位/占用/观测数）、
  隔离标签；`tickets=1` 时附全部工单。
- `GET /api/tickets/{id}`：单个工单。
- `GET /api/metrics`：计数与内存（`VmRSS` 字节/KiB、`ru_maxrss`、
  `under_64mib`）。
- `GET /health`（`/healthz`、`/ready`、`/api/health`）。

## 验收场景复现

`tests/selfcheck.py` 会自行拉起服务（或对 `BASE_URL` 已运行的服务）执行
题设全部数值与生命周期断言：

```bash
python3 tests/selfcheck.py                 # 自动起临时服务
BASE_URL=http://localhost:8080 python3 tests/selfcheck.py
```

关键断言：

- `POST /api/config {d:2,lambda:1,sigma:1e-200}`；登记 `a,b` 各 1 槽；
- `t1` 路由 `[1,0]`（β=0，先验同分 → a）并完成 `(2e-200, 好)`；
- `t2` 路由 `[1e9,0]` 并完成 `(-1e9, 脏)`；
- `POST /api/quarantine {"label":"脏"}` 冲正；
- `POST /api/query {x:[1,1],seed:42,draws:20000}`：
  `a.mean = 1e-200`、`a.std = 1.224745e-200`（绝对差 ≤ `1e-205`），
  `win_rate ∈ [0.6835, 0.7235]`（`0.7035±0.02`），解析值 0.70351；
- β=1 连续两次 `/api/route`（x=`[1,1]`）依次返回 `a`、`b`；
- 尺度不变性 c=1e3 / 1e-3 / 7.5，相对差 ≤ 1e-9；
- 重号/非法/无槽拒收保原态、中止退槽、隔离标签拦新结、热调不断在途、
  数字 id 同分小号先，共 81 项检查全部通过。

性能与内存：`tests/perf_check.py` 在 D=16、1000 标签、8 模型、60000 单
（route+complete 循环）下测量吞吐、里程碑路由延迟、隔离耗时、2 万抽样耗时
与 RSS（断言 ≤ 64 MiB）：

```bash
python3 tests/perf_check.py 60000
```

实测（本机，单客户端 keep-alive）：6 万循环约 126 s（~476 循环/s）；路由
中位 ~1 ms、p95 ~1.2 ms，在第 1k/20k/50k/60k 单处延迟基本不变；隔离一个
含 60 笔回执、横跨 8 模型的标签约 0.37 s；8 模型 2 万抽查询约 0.2 s；
**6 万单后服务进程 VmRSS = 51.8 MiB**（< 64 MiB）。设计上路由复杂度为
`O(候选模型数 · D²)`（因子按版本缓存，完成才失效），隔离重建为
`O(该标签涉及模型数 · 标签块数 · D²)`，均**不随总单数线性增长**；内存紧凑
措施包括：工单使用 `__slots__`、工单特征向量入库后立即释放、标签字符串全局
驻留复用、标签块对称矩阵只存上三角（`D(D+1)/2` 个 double）、工单 x 用
`array('d')` 存储。`GET /api/metrics` 可随时查看 `VmRSS` 与计数。

## 项目结构

```
server.py            # 入口
gateway_core.py      # 配置校验、线性代数、后验/ sufficient stats、状态机、抽样
gateway_http.py      # HTTP 路由/别名/JSON 规范化/文档/多端口启动
Dockerfile           # python:3.11-slim，无 pip 依赖，非 root，healthcheck
docker-compose.yml   # 8080/8000/5000 端口、健康检查、日志轮转
tests/selfcheck.py   # 81 项端到端合规检查（题设数值）
tests/perf_check.py  # 16 维 / 千标签 / 6 万单性能与 64MiB 内存检查
```

## 实现备注

- 仅使用 Python 标准库（`http.server.ThreadingHTTPServer` + 线程锁），
  镜像无需联网装包，构建可复现；请求处理在全局 `RLock` 下完成状态变更，
  抽样只在锁内取矩快照、锁外做 Monte Carlo，避免阻塞路由。
- 所有写操作先校验、后变更；拒收路径不产生任何状态修改。
- 已对 localhost keep-alive 的 Nagle/延迟 ACK ~40ms 停顿做处理
  （accepted socket 设置 `TCP_NODELAY`），高并发小请求下延迟稳定在亚毫秒级
  （本机实测路由中位 ~1ms，含 JSON 序列化与 8 模型打分）。
