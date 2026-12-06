# 选手代码模版

这是评测服务的**最小提交模版**，只提供必要的运行契约，具体代码逻辑请选手自行构建。

> 目标：防止上传的代码包因目录结构、入口、依赖声明不规范而导致服务无法运行。

## 一、代码提交包结构（必须严格遵守）

```
└── <team_name>_code_<version>.zip/        # 代码压缩包
    ├── Dockerfile                       # 必需：镜像构建定义
    ├── run.sh                           # 必需：容器执行入口
    ├── requirements.txt                 # 必需：Python 依赖声明
    ├── README.md                        # 必需：代码和说明
    ├── src/                             # 必需：源代码文件夹
    ├── config/                          # 如有：配置文件
    └── ...                              # 其余代码/文件/模型权重由选手自行组织
```

大赛测评服务运行流程：

1. 解压 zip，找到 `<team_name>_code_<version>/Dockerfile`；
2. `docker build` 构建镜像（构建阶段有网，可 `pip install` 装依赖）；
3. 以镜像 ENTRYPOINT（`/app/program/solution/run.sh`）运行容器，并追加 `--task` 等参数（镜像内路径固定为 `/app/program/solution/`，与压缩包目录名无关）。

## 二、运行契约

| 项 | 约定 |
|---|---|
| 入口 | 镜像 ENTRYPOINT = `/app/program/solution/run.sh`（由 Dockerfile 的 `COPY . /app/program/solution/` 决定） |
| 输入 | 只读挂载到 `/input`（环境变量 `DATA_ROOT=/input`） |
| 输出 | 结果写到 `--out-dir`（即 `/output`，环境变量 `OUTPUT_DIR`） |
| 参数 | 由服务追加到 ENTRYPOINT 后，**因赛道而异**：至少含 `--task`（缺省 `all`），部分赛道还传 `--test` / `--out-dir /output` |

> 不同赛道的输入文件、输出文件、`--task` 取值各不相同，请以**各赛道题目说明**为准。
> 本模版不绑定任何具体赛道。**代码务必对缺省参数给默认值**（尤其 `--out-dir` 默认 `/output`）。

## 三、内置大模型（部分赛道提供）

**并非所有赛道都提供内置大模型**，是否提供、模型名、限流等以**各赛道题目说明**为准。

提供内置大模型的赛道，模型（`qwen3.8-27b`）由主办方统一提供，**选手不需要、也不允许自带模型或密钥**，
只读取容器内已注入的环境变量调用（未提供的赛道这些变量不存在）：

| 变量 | 含义 |
|---|---|
| `LLM_BASE_URL` | 模型网关地址（OpenAI 兼容 `/v1`） |
| `LLM_API_KEY` | 本队调用令牌（服务自动注入，非真实外网 key） |
| `LLM_MODEL` | 模型名（`qwen3.8-27b`） |
| `LLM_USE_JSON_SCHEMA` | 是否支持 JSON Schema（`1`/`0`） |
| `LLM_ENABLE_THINKING` | 是否开启思考链（`1`/`0`） |

调用方式（OpenAI 兼容 `chat/completions`）：

```python
import os, requests

resp = requests.post(
    f"{os.environ['LLM_BASE_URL']}/chat/completions",
    headers={"Authorization": f"Bearer {os.environ['LLM_API_KEY']}"},
    json={"model": os.environ["LLM_MODEL"],
          "messages": [{"role": "user", "content": "……"}]},
    timeout=120,
)
print(resp.json()["choices"][0]["message"]["content"])
```

要点：

- `model` 填 `LLM_MODEL` 即可，**网关会强制锁定为官方模型**，传别的也会被忽略；
- 支持 `stream: true`（SSE 流式）；
- 每队限流 **120 次/分钟**，超限返回 `429`；
- 用 `requests` 需在 `requirements.txt` 加一行 `requests`。

红线：不写死模型名/地址/key、不自建 `.env`、不携带第三方 key、不绕网关直连外部平台。

> **评测服务会检测代码中是否写死模型名 / API 地址 / key、是否直连外部平台或调用非官方模型，一经发现该赛道结果判为无效（0 分）。**

## 四、GPU（各服务器均提供）

> **服务器 GPU 统一为 CUDA 12.8（驱动 ≥570），torch 请使用 `+cu128` 版本**（CUDA 必须为 12.8，torch 版本 >= 2.9.0，推荐 `torch==2.9.0+cu128`），需要 torch 的赛道（B02、C01）。

需要 torch 的赛道（B02、C01），torch 的获取**两种方式任选其一**（不影响评分，仅影响构建速度）：

- **方式 A（可选，构建更快）**：Dockerfile 首行用 `FROM torch-base-cu128-py312:latest`——主办方在算力服务器上预构建、已内置 `torch==2.9.0+cu128`（Python 3.12）的基础镜像。此时 `requirements.txt` 里的 `torch==2.9.0+cu128` 即使保留，pip 也会判定「已安装（Requirement already satisfied）」并自动跳过，不再重复下载。
- **方式 B**：Dockerfile 首行用 `FROM python:3.11-slim`，在 `requirements.txt` **开头加一行 `--extra-index-url https://download.pytorch.org/whl/cu128`**（官方源，下载更快），再声明 `torch==2.9.0+cu128` 由 pip 在线安装。不依赖预构建镜像，但每次构建都要在线下载 torch（较慢）。

## 五、本地调试

```bash
# 1. 准备测试输入（模拟 /input）
mkdir -p /tmp/input
cp 你的测试数据 /tmp/input/...

# 2. 直接跑入口
DATA_ROOT=/tmp/input python3 <team_name>_code_<version>/src/main.py --task all --test --out-dir /tmp/output

# 3. 检查输出
find /tmp/output
```

## 六、常见「服务无法使用」的坑

1. **run.sh 没有可执行权限**：Windows 打包易丢失，Dockerfile 里已 `chmod +x`，请保持 `#!/bin/bash` 首行。
2. **依赖没写进 requirements.txt**：容器是干净环境，只会安装你声明的依赖。
3. **入口路径写死**：统一用 `$DATA_ROOT`（=/input）读输入、`--out-dir`（=/output）写输出，不要硬编码本地路径。
4. **大模型打进提交包**：大权重/大数据请运行时联网下载，不要塞进提交包，否则包太大、上传超时或带宽扛不住；小模型若赛题要求选手提供，则随代码提交即可。
5. **超时/内存限制**：请留意赛道规定的运行时间与内存上限，避免无谓重复计算。
6. **输出格式不符**：即使分数低，也要保证输出内容是合法结果，否则评分为 0。
