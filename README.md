# BatteryLand-server

BatteryLand 的联邦学习服务端。它负责开房间、发放加入凭证和训练许可、按轮调度、校验客户端上传的模型、调用服务端聚合算法、在验证集和测试集上评估、选择最佳轮次，并写出结果。

客户端是独立项目 [BatteryLand](../BatteryLand)，运行在用户自己的设备上：客户端负责本地数据、模型、训练和上传，服务端不接触数据，也不运行训练代码。两个项目分开开发、分开部署，只通过本项目的 HTTP 协议相连。

当前没有前端；操作员使用 HTTP 接口或脚本管理房间。服务端在内存中保存房间，重启后房间不恢复；恢复训练（resume）尚未实现。

## 与客户端的关系

- 本仓库的 `batteryland_server/protocol.py` 是线协议的权威定义。
- 客户端仓库的 `batteryland_federated/protocol.py` 暂时镜像客户端需要的子集，字段名、错误符号、数字码和包络形状必须一致。本项目发布独立协议包后，客户端会改为依赖它。
- 算法分两半：客户端仓库拥有 `ClientStrategy` 和本地训练；本项目拥有 `ServerStrategy`（初始化、客户端上下文、聚合）。两边的数学实现保持逐位一致，由 `tests/unit/test_parity.py` 校验。
- 支持 `fedavg`、`fedprox`、`fedopt` 和 `scaffold`。策略参数与服务端注册表示例如下。

## 快速开始

要求 Python 3.14 及以上的 [uv](https://docs.astral.sh/uv/)。

```bash
cd ~/code/BatteryLand-server
uv sync
uv run batteryland-server
```

没有传操作员令牌时，启动会生成一个令牌并打印一次：

```
operator token: <随机令牌>
```

把它保存在安全的地方；之后创建房间、查看进度和中止房间都需要 `Authorization: Bearer <操作员令牌>`。默认监听 `127.0.0.1:8317`（刻意避开 BatteryLand 的 8000/5173 和常见的 8080）。房间产物默认写到 `var/rooms/`。

客户端加入示例（加入密钥只在创建房间的响应中出现一次）：

```bash
curl -sS -X POST http://127.0.0.1:8317/api/v1/rooms/<room_id>/join \
  -H 'Content-Type: application/json' \
  -d '{
    "join_secret": "<join_secret>",
    "client_name": "site-a",
    "signature": {
      "w": {"shape": [2], "dtype": "float32"},
      "b": {"shape": [1], "dtype": "float32"}
    }
  }'
```

创建房间使用 multipart：`spec` 是 JSON 文本，`model` 是 safetensors 文件。

```bash
curl -sS -X POST http://127.0.0.1:8317/api/v1/operator/rooms \
  -H "Authorization: Bearer $OPERATOR_TOKEN" \
  -F 'spec={
        "name": "demo",
        "rounds": 2,
        "local_epochs": 1,
        "expected_clients": 3,
        "min_updates": 3,
        "max_concurrent": 3,
        "join_timeout_seconds": 120,
        "round_timeout_seconds": 300,
        "poll_seconds": 1.0,
        "strategy": {"name": "fedavg", "parameters": {}},
        "evaluation": {}
      }' \
  -F 'model=@initial.safetensors'
```

## 项目布局

```
src/batteryland_server/                 # 命名空间包，不放 __init__.py
  protocol.py                           # 权威线协议：客户端模型 + 操作员模型
  contract.py                           # ServerStrategy 协议和共享记录
  signature.py                          # 模型签名、比较、指纹
  parameters.py                         # safetensors 编解码、有限值、策略上下文编解码
  strategies/
    base.py                             # 后端无关的辅助函数、FedAvg 服务端半边
    fedprox.py                          # FedProx 服务端半边
    fedopt.py                           # FedOpt 服务端半边（adam/sgd/yogi/adagrad）
    scaffold.py                         # SCAFFOLD 服务端半边
    registry.py                         # 策略注册和参数 Schema 校验
  rooms/                                # 命名空间包，不放 __init__.py
    clock.py                            # 可注入时钟
    evaluation.py                       # 评估器协议、空评估器、指标清洗
    artifacts.py                        # 原子产物写入
    room.py                             # 房间状态机、超时、许可、聚合、评估
    manager.py                          # 进程配置和房间集合
  server/
    app.py                              # FastAPI 应用和全部 HTTP 端点
    cli.py                              # batteryland-server 命令行入口
tests/
  unit/                                 # 签名、编解码、策略、房间状态机、客户端数学对照
  integration/                          # ASGITransport 脚本客户端和真实客户端库联调
```

房间实现按 `batteryland_server.rooms.manager`、`batteryland_server.rooms.room` 等子模块导入；`batteryland_server.rooms` 本身仍是可导入的命名空间包。

## HTTP 协议

路径前缀是 `/api/v1`。成功响应：

```json
{"code": 0, "message": "ok", "data": {}}
```

失败响应（HTTP 状态码和 `data.error` 固定配对）：

```json
{
  "code": 2005,
  "message": "客户端模型与服务端参考模型不一致",
  "data": {"error": "model_mismatch", "details": {"differences": ["..."]}}
}
```

| 错误符号 | 数字码 | HTTP | 含义 |
|---|---:|---:|---|
| `invalid_input` | 2001 | 422 | 请求参数、房间配置或初始模型无效 |
| `not_found` | 2002 | 404 | 房间、模型版本或最佳轮次不存在 |
| `unauthorized` | 2003 | 401 | 加入密钥、客户端令牌或操作员令牌错误 |
| `conflict` | 2004 | 409 | 房间状态不允许、名称被占用、轮次已关闭、没有训练许可 |
| `model_mismatch` | 2005 | 409 | 模型签名不一致，`details.differences` 列出中文差异 |
| `invalid_update` | 2006 | 422 | 上传无法解码、包含非有限值、样本数非正或上下文无效 |
| `internal` | 2007 | 500 | 服务端内部错误 |

请求和响应模型都禁止未知字段和非有限数字。

### 客户端端点

| 方法 | 路径 | 请求 | 成功 | 主要错误 |
|---|---|---|---|---|
| POST | `/rooms/{room_id}/join` | JSON：`join_secret`、`client_name`、`signature` | 201：`client_id`、`client_token`、`rounds`、`local_epochs`、`strategy`、`poll_seconds` | 401 密钥错、409 名称占用/房间已满/状态冲突、409 `model_mismatch` |
| GET | `/rooms/{room_id}/task?wait_seconds=` | 长轮询，Bearer 客户端令牌 | 200：`waiting` / `train` / `completed` / `failed` | 401、404 |
| GET | `/rooms/{room_id}/model?version=` | Bearer 客户端令牌 | 200：`application/octet-stream` 的 safetensors | 401、404 |
| PUT | `/rooms/{room_id}/rounds/{round}/update` | multipart：`weights` 文件 + `meta` JSON | 200：`{"accepted": true, "round": n}` | 401、409、422 |

`train` 任务包含轮次、模型版本、本地轮数、本轮剩余秒数和策略上下文。`completed` 包含 `best_round`；`failed` 包含原因 `join_timeout`、`too_few_updates`、`aborted` 或 `error` 和中文详情。客户端令牌通过 `Authorization: Bearer <client_token>` 发送。

### 操作员端点

全部要求 `Authorization: Bearer <操作员令牌>`；除权重文件外都返回成功包络。

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/v1/operator/rooms` | multipart `spec` + `model` 创建房间，201 返回 `room_id` 和**唯一一次**的 `join_secret` |
| GET | `/api/v1/operator/rooms` | 房间摘要列表 |
| GET | `/api/v1/operator/rooms/{room_id}` | 进度：状态、轮次、已加入客户端、当前上传/许可数、拒绝记录、剩余时间、失败原因 |
| GET | `/api/v1/operator/rooms/{room_id}/result` | 结果：已完成轮次、每轮客户端指标和验证/测试指标、最佳轮次、失败原因 |
| GET | `/api/v1/operator/rooms/{room_id}/weights/best` | 最佳轮次模型，safetensors |
| GET | `/api/v1/operator/rooms/{room_id}/weights/last` | 最后（当前）模型，safetensors；第一轮前是初始模型 |
| POST | `/api/v1/operator/rooms/{room_id}/abort` | 中止仍在等待或训练的房间，返回进度；已结束返回 409 |

## 房间配置

`POST /api/v1/operator/rooms` 的 `spec` 字段：

| 字段 | 默认值 | 说明 |
|---|---|---|
| `name` | `""` | 显示名称 |
| `rounds` | 必填 | 总轮数，≥1 |
| `local_epochs` | 必填 | 每轮客户端本地训练轮数，≥1 |
| `expected_clients` | 必填 | 目标客户端数，≥1 |
| `min_updates` | 等于 `expected_clients` | 关闭一轮所需的最少上传数，不能超过目标客户端数 |
| `max_concurrent` | 等于 `expected_clients` | 同时发出的训练许可上限，不能超过目标客户端数 |
| `join_timeout_seconds` | `120` | 等待加入的截止时间 |
| `round_timeout_seconds` | `300` | 单轮截止时间 |
| `poll_seconds` | `1.0` | 下发给客户端的建议轮询间隔 |
| `strategy.name` | 必填 | `fedavg`、`fedprox`、`fedopt`、`scaffold`（大小写不敏感） |
| `strategy.parameters` | `{}` | 见下节 |
| `evaluation` | `{}` | 不透明配置，创建房间时交给评估器工厂 |
| `best_metric` | `loss` | 用验证集上的哪个指标选择最佳轮次 |
| `best_mode` | `min` | `min` 或 `max` |

策略参数：

- `fedavg`：无。
- `fedprox`：`mu`（≥0，必填，与客户端仓库的 Schema 一致）。
- `fedopt`：`server_optimizer`（`adam`/`sgd`/`yogi`/`adagrad`，默认 `yogi`）、`server_lr`（默认 `0.01`）、`server_beta1`（默认 `0.9`）、`server_beta2`（默认 `0.99`）、`server_tau`（默认 `0.01`）。
- `scaffold`：`scaffold_server_lr`（默认 `1.0`）。

创建时还会：解码初始模型并要求非空、所有值有限；从初始模型生成参考签名；校验策略名和参数；调用评估器工厂。任何一步失败返回 `invalid_input`。

## 房间流程和超时

1. **创建**：校验初始模型和策略，生成参考签名和加入密钥。加入密钥只出现在创建响应中，进度和结果接口永远不会返回它。
2. **加入**：先常数时间校验加入密钥；密钥错误无论房间处于等待、训练还是已满状态都返回 401 `unauthorized`，客户端不会把它当作可重试错误。认证通过后才检查房间状态、名称占用、空位和签名；正确密钥但房间已满或已开始训练返回 409 `conflict`。签名不一致返回 `model_mismatch` 409，`details.differences` 是中文差异列表。未知房间返回 404 `not_found`，不会检查密钥。加入成功返回 `client_id`（`client-1`、`client-2`……）和随机客户端令牌。
3. **开始训练**：最后一个目标客户端加入后立即调用策略的 `initialize`，进入第 1 轮。超过 `join_timeout_seconds` 仍未满员，房间以 `join_timeout` 失败，所有等待的客户端在下一次长轮询得到 `failed`。
4. **训练许可**：每轮最多同时存在 `max_concurrent` 个许可。客户端长轮询 `task`；无许可时等待房间事件，状态一变化就返回。同一个持有许可的客户端再次轮询会重新拿到同一个任务（响应丢失也不会卡死）。
5. **下载与上传**：`train` 给出 `model_version`；第 1 轮是 0，之后第 r 轮聚合后模型版本为 r。服务端保留本房间的所有版本，旧版本仍可下载。上传必须是 multipart：`weights` 是 safetensors，`meta` 含样本数、指标和策略上下文（二进制张量 + JSON 树）。
6. **上传校验**：先校验签名，再要求所有值有限，样本数必须为正。失败释放许可并记录拒绝，返回 409 `model_mismatch` 或 422 `invalid_update`；客户端可以再次申请许可重试。成功的上传会立即返回接受。
7. **关闭一轮**：收到 `min_updates` 份上传时立即关闭；否则等到 `round_timeout_seconds`。关闭时不足 `min_updates`，房间以 `too_few_updates` 失败。
8. **聚合与评估**：在 worker 线程调用服务端策略的 `aggregate`，检查结果有限，编码成 safetensors，然后对**验证集**和**测试集**分别调用评估器，记录每轮指标并更新最佳轮次。还有轮次就发下一轮，否则房间 `completed`。
9. **最佳轮次**：默认比较验证集的 `loss`，越小越好；可用 `best_metric` / `best_mode` 改。若没有任何一轮产生可比较的该指标，最佳轮次回退为最后一轮，保证结果总有一个可用的最佳模型。
10. **中止**：操作员可以中止等待或训练中的房间，房间以 `aborted` 失败；已经完成或失败的房间返回 409。

失败原因固定为 `join_timeout`、`too_few_updates`、`aborted`、`error`。聚合、评估或写产物抛异常时房间以 `error` 失败，详情带中文错误。

所有超时使用单调时钟；房间状态机接受可注入的 `Clock`，生产入口使用 `SystemClock`。

## 聚合与客户端上下文

服务端实现与客户端仓库逐位一致：

- **FedAvg**：样本数加权平均。
- **FedProx**：聚合与 FedAvg 相同；近端项在客户端。
- **FedOpt**：服务器保留轮次开始参数和优化器缓冲，用 `w_start - w_avg` 作为伪梯度走一步服务器优化器（`adam`、`sgd` 动量、`yogi`、`adagrad`）。
- **SCAFFOLD**：服务器保留全局控制变量和每个客户端自己的控制变量；`client_context` 只返回服务器变量和该客户端自己的变量，绝不泄露其他客户端的控制变量。

`tests/unit/test_parity.py` 在设置 `BATTERYLAND_CLIENT_SRC` 时把同样的随机张量同时输入本项目服务端半边和客户端仓库服务端半边，对四种算法比较初始化、每个客户端上下文、两轮聚合参数、策略状态和保存/恢复结果。

## 评估器工厂

命令行 `--evaluator module:factory`（环境变量 `BATTERYLAND_SERVER_EVALUATOR`）解析一个可导入模块和工厂函数。工厂在**创建每个房间时**调用，参数是该房间的 `evaluation` 字典；它返回带以下方法的对象：

```python
class Evaluator:
    def evaluate(self, parameters, stage) -> dict:
        """stage 是 "validation" 或 "test"。"""
```

`parameters` 是参数名到 NumPy 数组（或安装了 torch 时的 torch 张量）的映射。返回映射中的有限数值（`int` / `float`）条目成为该阶段 `validation` 或 `test` 的指标；字符串、布尔值、非有限值等条目会被忽略，并记录一条包含被忽略键名的 warning，房间继续运行。空映射表示本轮不报告指标。非映射返回值、评估器抛异常、或非空映射中没有任何可用数值指标，会使房间以 `error` 失败并带上清晰详情。验证集指标用于选择最佳轮次。

示例模块：

```python
# my_evaluator.py
import numpy as np


class LossEvaluator:
    def __init__(self, spec):
        self.dataset = spec.get("dataset", "default")

    def evaluate(self, parameters, stage):
        total = sum(float(np.sum(np.abs(np.asarray(value)))) for value in parameters.values())
        return {"loss": total}


def build(spec):
    return LossEvaluator(spec)
```

```bash
PYTHONPATH=/path/to/modules uv run batteryland-server --evaluator my_evaluator:build
```

未提供评估器时使用空评估器：每个阶段返回 `{}`，结果里没有指标，最佳轮次回退到最后一轮。模块无法导入、工厂不存在或不可调用时，启动阶段直接报错；工厂在处理某个房间时抛异常则创建该房间返回 `invalid_input`。

## 认证和 TLS

- **操作员令牌**：创建、查看、读结果、读权重、中止都要求 Bearer 操作员令牌。未通过 `--operator-token`/`BATTERYLAND_SERVER_OPERATOR_TOKEN` 提供时自动生成并只打印一次。
- **加入密钥**：创建房间时生成，只在创建响应里返回一次。加入时常数时间比较；错误返回 401 `unauthorized`。
- **客户端令牌**：加入成功后生成，客户端放在 `Authorization: Bearer <client_token>` 中访问 task、model 和 update。令牌只存在内存里，不写日志、不进进度响应。
- **传输安全**：本服务默认 HTTP。生产部署应在前置反向代理终止 TLS，或者给 uvicorn 传证书：

```bash
uv run batteryland-server --ssl-certfile /path/cert.pem --ssl-keyfile /path/key.pem
```

对应环境变量是 `BATTERYLAND_SERVER_SSL_CERTFILE` 和 `BATTERYLAND_SERVER_SSL_KEYFILE`。

## 命令行与配置

| 选项 | 环境变量 | 默认值 |
|---|---|---|
| `--host` | `BATTERYLAND_SERVER_HOST` | `127.0.0.1` |
| `--port` | `BATTERYLAND_SERVER_PORT` | `8317` |
| `--operator-token` | `BATTERYLAND_SERVER_OPERATOR_TOKEN` | 自动生成并打印一次 |
| `--artifact-root` | `BATTERYLAND_SERVER_ARTIFACT_ROOT` | `var/rooms` |
| `--evaluator` | `BATTERYLAND_SERVER_EVALUATOR` | 空评估器 |
| `--max-poll-seconds` | `BATTERYLAND_SERVER_MAX_POLL_SECONDS` | `30` |
| `--ssl-certfile` | `BATTERYLAND_SERVER_SSL_CERTFILE` | 无 |
| `--ssl-keyfile` | `BATTERYLAND_SERVER_SSL_KEYFILE` | 无 |

`--max-poll-seconds` 是服务端对客户端 `wait_seconds` 的上限；客户端请求更长也会被截断。`--artifact-root` 是唯一允许写产物的根目录；房间只能写自己 `<root>/<room_id>/` 下的文件。

## 产物

配置了产物根目录时，每个房间写：

```
<artifact-root>/<room_id>/
  rounds/round-0001/model.safetensors   # 第 1 轮聚合后的模型
  rounds/round-0002/model.safetensors
  rounds.jsonl                          # 每轮一行：客户端、样本数、指标
  best/model.safetensors                # 最佳轮次
  last/model.safetensors                # 最后一轮
  result.json                           # 状态、轮次、每轮结果、最佳轮次、失败原因
```

文件先写同目录临时文件、`fsync`，再用 `os.replace` 原子替换；路径解析后检查必须位于配置根目录内。写产物失败会让房间以 `error` 失败。

## 测试

```bash
uv sync --locked
.venv/bin/ruff check src tests
.venv/bin/ruff format --check src tests
.venv/bin/ty check
.venv/bin/pytest -q
```

不装 torch，测试全部使用 NumPy；需要 safetensors 的 bfloat16 参数时安装可选依赖：`uv sync --extra torch`。

### 服务端仿真测试

`tests/integration/test_app.py` 用 `httpx.ASGITransport` 直接驱动应用，客户端是普通 httpx 调用而不是客户端库：三个客户端使用不同数据集完成两轮 FedAvg 和 SCAFFOLD，并覆盖加入密钥错误 401、名称占用 409、加入时模型不一致 409、非有限上传 422 后重试、客户端不上传导致 `too_few_updates`、加入超时、操作员中止、长轮询及时返回、长轮询上限和操作员令牌。

`tests/unit/test_rooms.py` 直接驱动房间 API，使用短真实超时（≤0.5 秒）覆盖许可上限、关闭条件、拒绝后重试和最佳轮次选择。

### 和真实客户端联调

设置 `BATTERYLAND_CLIENT_SRC` 指向客户端仓库的 `src` 目录（只读；不要把客户端包装进本项目的环境）：

```bash
BATTERYLAND_CLIENT_SRC=/home/choco/code/BatteryLand/src \
  .venv/bin/pytest -q tests/integration/test_real_client.py
```

这个测试把客户端仓库加入 `sys.path`，用三个不同的 NumPy 数据集运行真实的 `FederatedSession`，在本应用上各跑两轮 FedAvg 和 SCAFFOLD，断言完成、最佳轮次和每轮的客户端/验证/测试指标。

同样的变量也启用策略数学对照测试：

```bash
BATTERYLAND_CLIENT_SRC=/home/choco/code/BatteryLand/src \
  .venv/bin/pytest -q tests/unit/test_parity.py
```

不设置变量时这两个测试跳过，其余测试不受影响。

## 当前范围

- 单进程内存房间，无数据库、无前端、无断点续跑。
- 房内保留全部模型版本，适合本机和局域网仿真；超大规模部署需要另加持久化和模型存储。
- 聚合是明文联邦学习，不包含加密聚合、差分隐私或安全多方计算。
- 不采用 Flower；房间、加入凭证、许可和超时都由本项目自己实现。
