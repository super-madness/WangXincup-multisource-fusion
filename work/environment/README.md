# B04 本地容器环境与验收记录

更新：2026-12-06（北京时间）。本地环境已可用，已实际构建镜像并运行比赛数据。未上传官网、未推送镜像。

## 已安装和验证的环境

| 项目 | 实测状态 |
| --- | --- |
| Windows | 系统版本 10.0.26200.9974，DisplayVersion 25H2 |
| Docker Desktop | 4.101.0，按当前用户安装 |
| Docker Engine | 29.10.1，服务端 linux/amd64 |
| WSL | 3.0.5.0，默认版本 2，Linux 内核 6.18.58.1-1 |
| Linux 环境 | Docker 管理的 docker-desktop 发行版已运行，WSL2 |
| 引擎可见资源 | 16 个逻辑 CPU，约 15.37 GiB 内存；不是实测峰值占用 |
| 本地镜像 | b04-fusion:v4-local |

Docker Desktop 安装位置：`C:\Users\WangZichao\AppData\Local\Programs\DockerDesktop`。
命令行位置：`C:\Users\WangZichao\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe`。

使用前启动 Docker Desktop。在新开的 PowerShell 中运行 `docker version`，同时看到 Client 和 Server 才表示引擎就绪。安装前已打开的程序可能尚未刷新 PATH；可重开终端，或使用上述完整路径。本次验收脚本会自动补充本进程的 Docker 路径，包括凭据辅助程序。

本任务使用 Linux 容器，不需要额外安装 Ubuntu、WSL1 或 CUDA。WSL 提示“未启用 WSL1”不影响已验证的 WSL2 运行方式。

## 真实 Docker 构建

构建输入是已有 `work/03_submission/抗扰智构_code_v4.zip` 的解压副本；本次没有修改这份代码包或替换其中的模型。

- 代码包 SHA-256：`552C173585C388B89D1338AA1FC353C77DE9330C445F3C24B906952ECAEA62B5`。
- 镜像 ID：`sha256:05e6267456f7e8e8dd25e1db2b6f567c703944274e2d073d27d4503f2f3d5b1c`。
- 使用包内 Dockerfile、Python 3.14 基础镜像和固定的主要依赖版本构建成功。
- [完整构建日志](runs/20261206-003538-V2/build.log)。

## 真实容器试跑

| 检查 | 输入规模 | 结果 | 证据目录 |
| --- | ---: | --- | --- |
| V2 正常入口 | 526,199 条脉冲 | 4 个对象；全量校验通过；退出码 0 | [V2 运行](runs/20261206-003538-V2) |
| P1A 正式测试集正常入口 | 8,600,592 条脉冲 | 14 个对象；全量校验通过；退出码 0 | [P1A 运行](runs/20261206-004241-P1ATest) |
| V2 容器内模拟网关 | 526,199 条脉冲 | 结构化计划协议、真实算法和全量校验通过；退出码 0 | [模拟网关运行](runs/20261206-004605-V2) |

正常入口测试执行镜像的 `run.sh`，只读挂载 `/input`，将两张固定名称的 CSV 写入 `/output`，日志保存在 `/output/evidence`。V2 测试另外只读挂载之前训练的 V2 临时模型，避免将 P1A 模型的时间解析方式用于 V2。

每个成功运行目录包含 `manifest.json`、`docker-version.log`、`build.log`、`container.log`、两张 CSV，以及 `validation.log`、`run.json`、`agent_trace.json` 等证据。

P1A 本次记录的预测用时为 62.93 秒、校验用时为 91.05 秒；只代表本机这次运行，不能视为官方时限保证。

V2 和 P1A 的两张容器输出与对应 Windows 历史输出，统一换行符后均逐字节一致。原始 SHA-256 不同，原因是 Windows/Linux 换行差异；见 [内容对照记录](container-output-comparison.json)。

## Qwen 验证边界

- 本机未配置官方 `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL`，正常入口测试走的是明确记录的 `fallback`。
- 模拟测试在容器内部启动 localhost HTTP 服务，检查环境变量透传和 JSON Schema 请求，再执行真实算法与校验器；它没有运行 Qwen，也没有调用第三方模型。
- 当前代码将成功解析的 HTTP 计划标记为 `source=qwen`，这个字段本身不能证明对端是官方 Qwen；模拟运行另有 [mock_verification.json](runs/20261206-004605-V2/output/mock_verification.json)，明确记录 `real_llm=false`。
- 真实 Qwen 推理仍需官方网关配置。获得配置后通过环境变量注入，不将密钥写入代码、文档或 ZIP。正式联调应设置 `LLM_AGENT_REQUIRED=1`，避免服务失败时误把降级结果当作模型联调成功。
- 这些检查验证运行环境和结果格式，没有评估新模型的独立准确率，没有新增官方成绩。代码包仍沿用 v3 的传统模型，不代表第四轮开发模型已部署。

## 复跑方法

在项目根目录的 PowerShell 7 或当前 Codex 运行环境中执行：

```powershell
# 从代码 ZIP 构建镜像并运行 V2。
& 'work/environment/test-b04-container.ps1' -Dataset V2

# 复用已记录为成功的同一镜像，运行完整 P1A 测试数据。
& 'work/environment/test-b04-container.ps1' -Dataset P1ATest -SkipBuild

# 容器内模拟网关测试，不是真实 Qwen。
& 'work/environment/test-b04-container.ps1' -Dataset V2 -SkipBuild -MockGateway
```

脚本会建立新的运行目录；`-SkipBuild` 会检查现有镜像 ID 和代码 ZIP 哈希是否与成功记录一致。若环境中提供完整 LLM 配置，正常入口测试会透传这些变量并强制使用模型；模拟测试始终使用内部假服务，不传入真实密钥。

## 安装过程与问题处理

1. Docker Desktop 已通过官方安装包按用户安装；机器级安装曾失败，不能据此认定所有安装模式都必须管理员权限。
2. Docker 最初报告 WSL 未安装。Windows 虚拟机平台已经启用，缺少的是 WSL 运行组件。
3. WSL 在线安装入口返回 HTTP 403；改用微软官方发布的离线 MSIX Bundle，核对 winget 清单 SHA-256 后安装。
4. WSL 安装确实需要 Windows 管理员授权，已由用户完成；安装成功后 `wsl --version` 和 `wsl --status` 正常。
5. Docker 重启后引擎正常。第一次构建因旧进程 PATH 缺少凭据辅助程序失败，补充进程 PATH 后构建成功。
6. 基础镜像和依赖下载中出现过中断，下载恢复后构建完成；未关闭证书校验或修改 Windows 安全设置。

安装脚本、官方离线安装包及安装日志保留在本目录，仅供本地维护，不应混入比赛代码提交包。当前环境已经安装完成，无需重复运行安装脚本。

## v5 发布验证（2026-12-06）

已从 `抗扰智构_code_v5.zip` 解包构建 `b04-fusion:v5-local`，完成 8,600,592 条 P1A 测试脉冲的容器运行和严格校验；与主机两张 CSV 的全部内容在统一换行后一致。另用测试文件前 50,000 条观测完成容器内模拟网关协议测试，真实 Qwen 服务仍未联调。记录见 `../04_report/v5_container_verification.json`。

完整复跑：`./work/environment/test-b04-container.ps1 -Dataset P1ATest -PackageVersion v5`（从项目根目录执行）。加入 `-SkipBuild -MockGateway` 可在已有已验证镜像上跑完整模拟网关测试；本次实际协议测试采用上面的 50,000 条子集。
