# ColabGlide

[English](./README.md) | 中文

跨过 Google Colab 12 小时/24 小时时长限制，在 H100、G4、A100、L4 或 T4 上无人值守跑完多天连续训练，同时防孤儿显卡暗扣算力点。

ColabGlide 是一个纯 Rust（零 `unsafe`）命令行工具，发布版单个可执行文件约 `1.1 MiB`，直接建立在 Google 官方 [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli) 之上。它负责把一个连续训练任务拆成多代自动接力：实时回传训练日志、通过 SSH 拉取校验过的断点权重、到期前优雅保存退出、确认旧卡退租后再自动拉起下一张新卡续训。

## 环境准备

1. 安装并登录 Google 官方 Colab 命令行（只需一次）：
   ```bash
   uv tool install google-colab-cli
   colab login
   ```
2. 编译安装 `colabglide`（需要 Rust 1.89+）：
   ```bash
   cargo install --path .
   colabglide doctor
   ```

## 快速上手

ColabGlide 不绑定任何训练框架，支持 PyTorch、JAX、Julia 或任意可执行脚本。每一代虚拟机启动时，都会自动注入 6 个环境变量：

| 环境变量 | 说明 |
| :--- | :--- |
| `COLABGLIDE_GENERATION` | 当前是第几代虚拟机（`1`、`2`、`3`...） |
| `COLABGLIDE_EPOCH` | 单调递增的代际编号，用于防止旧实例覆盖新断点 |
| `COLABGLIDE_RESUME` | 首次启动为 `0`，恢复断点续训时为 `1` |
| `COLABGLIDE_CKPT_DIR` | 虚拟机内的断点保存目录（默认 `/content/checkpoints`） |
| `COLABGLIDE_DRAIN_FILE` | 计划交接发送 `SIGTERM` 前创建的标记文件 |
| `COLABGLIDE_DONE_FILE` | 可选标记文件：训练彻底完成后创建该文件，即使恰逢交接也会直接结束任务 |

示例：优先申请 H100，拿不到自动顺延降级，要求真显存不少于 80 GiB，余额低于 20 算力点自动止损：

```bash
colabglide relay \
  --job llama-sft \
  --gpus H100,G4,A100:hm,A100,L4 \
  --min-vram-gb 80 \
  --code ./src \
  --setup-cmd "pip install -q -r requirements.txt" \
  --cmd "python3 -u train.py --ckpt-dir \$COLABGLIDE_CKPT_DIR" \
  --max-hours 11.5 \
  --cu-floor 20 \
  --max-waste-cu 1.5
```

如果首次运行和续训需要不同命令，可以额外传 `--resume-cmd`。当训练脚本在未收到交接信号时正常返回 `0`（或写出了 `$COLABGLIDE_DONE_FILE`），ColabGlide 会拉回最终断点、确认退租并结束任务。若脚本在交接时捕获 `SIGTERM`、保存断点后返回 `0`，ColabGlide 会识别为优雅交接，立即释放当前卡并拉起下一代显卡续跑。

## 核心防烧钱与防丢断点机制

1. **防幽灵孤儿卡（强制 `COLAB_CLI_ASSIGN_RETRIES=0`）**
   Colab 分配接口偶尔在后台已经开出计费实例后才返回 HTTP `503` 或超时。ColabGlide 彻底关闭客户端隐藏重试，分配前先快照已有实例，遇到异常后在 `5s / 15s / 35s` 核对晚到实例，并按底层端点 ID（`m-s-...`）强停且二次复核消失。仅在确认同一账号没有他人在手动开卡时，再开启 `--exclusive-account` 自动清理未命名实例。

2. **真实 `nvidia-smi` 显存验真与单形态防护**
   在请求前就拦截 `H100`、`G4`、`L4` 上会导致 400 报错的 `:hm` 参数。开机后立刻调用 `nvidia-smi` 验真显存，如果指定了 `--min-vram-gb 80` 却分到 40 GiB A100，立即退租并切回候选队列。

3. **虚拟机内单调时钟失联自毁（Dead-Man's Switch）**
   每个实例内部都挂着一个纯标准库看门狗，基于单调时钟 `time.monotonic()` 计时。哪怕本地电脑合盖休眠、断网或死机，只要心跳中断超过按当前烧币速率动态算出的租约上限（默认最多允许浪费 `1.5` 算力点，上限 `1800` 秒），实例会自动向本机 `http://$TBE_RUNTIME_ADDR/unassign` 发退租请求，把最大损失锁死。

4. **全校验 SSH 断点传输（零 `rclone` 风险）**
   代码与断点直接走 `colab ssh` 管道流式传输，且禁用 `--proxy-mode`（防止会话失效时静默新开一张计费卡）。上传端带 76 字节 SHA-256 尾部校验，先核验再解包。拉取端自动跳过 `.tmp`/`.part` 临时文件与符号链接，本地按 `(epoch, seq)` 单调递增账本原子提交。

5. **1 小时令牌刷新自动重连**
   Colab 代理令牌大约每小时轮换一次，可能引起日志流中断。遇到未收到退出回执的断流，ColabGlide 会先查 `colab sessions`，只要原实例仍在线就直接重新挂载日志流，绝不重复开新卡。

## 常用子命令

```bash
colabglide doctor                      # 检查官方 colab CLI、登录状态、算力点余额与在线实例
colabglide usage                       # 查看当前算力点余额、消耗速率与活跃实例
colabglide status --state-dir <DIR>    # 查看接力状态、当前代际与最新已提交断点
colabglide reap --state-dir <DIR>      # 停止并确认清理该任务记录的活跃实例
colabglide reap --target <ID>          # 按会话名或底层端点 ID 停止指定实例
colabglide reap --all-unnamed          # 清理账号下所有未命名 `[?]` 孤儿实例
```

## 边界说明

ColabGlide 仅通过官方 `google-colab-cli` 编排你自己的单个已认证 Google Colab 账号，不做多账号轮换，不绕过官方配额限制，也不在 Colab 内调用 `rclone`。

## 许可证

MIT
