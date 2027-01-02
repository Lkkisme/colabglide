# ColabGlide

[English](./README.md) | 中文

跨过 Google Colab 12 小时/24 小时时长限制，在 H100、G4、A100、L4 或 T4 上无人值守跑完多天连续训练。

ColabGlide 是一个纯 Rust（零 `unsafe`）命令行工具，Windows 发布版单个可执行文件约 `1.2 MiB`，直接建立在 Google 官方 [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli) 之上。它负责把单个连续训练任务拆成多代自动接力：实时回传训练日志、通过 SSH 增量拉取校验过的断点权重并在本地硬链接去重、到期前确认保存退出、核实旧卡退租后再自动拉起下一张新卡续训。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/colabglide-relay-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="./assets/colabglide-relay-light.png">
    <img src="./assets/colabglide-relay-light.png" alt="ColabGlide 超过 24 小时多代 GPU 自动接力、SHA-256 增量硬链接同步与失联自毁看门狗架构图" width="820">
  </picture>
</p>

## 环境准备与安装

1. **安装并登录 Google 官方 Colab 命令行（只需一次）**：
   - 请确认本机可用 `ssh`，且存在默认 Ed25519/ECDSA 公钥（`~/.ssh/id_ed25519.pub` 或 `id_ecdsa.pub`，官方 `colab ssh` 必需，若尚未生成可先执行一次 `ssh-keygen -t ed25519`）。Windows 用户另请确认已安装 [`uv`](https://docs.astral.sh/uv/)。
   ```bash
   uv tool install google-colab-cli
   colab login
   ```
   > **首次授权必看**：运行 `colab login` 打开 Google 授权页时，三个权限复选框**默认未勾选**。请务必把 `Google Cloud Platform`、`Colaboratory`、`Google Drive` **全部勾上**再点继续，否则查算力点会直接报 `Unauthorized`。

2. **安装 `colabglide`（免装 Rust）**：
   - 前往 [GitHub Releases](https://github.com/Lkkisme/colabglide/releases/latest) 直接下载三平台预编译单文件（发布页附带 `SHA256SUMS.txt` 校验文件）：
     - **macOS (Apple Silicon)**：
       ```bash
       mkdir -p ~/.local/bin && curl -fsSL https://github.com/Lkkisme/colabglide/releases/latest/download/colabglide-macos-arm64 -o ~/.local/bin/colabglide && chmod +x ~/.local/bin/colabglide
       ```
     - **Linux (静态 x64)**：
       ```bash
       mkdir -p ~/.local/bin && curl -fsSL https://github.com/Lkkisme/colabglide/releases/latest/download/colabglide-linux-x64 -o ~/.local/bin/colabglide && chmod +x ~/.local/bin/colabglide
       ```
     - **Windows (x64)**：下载 `colabglide-windows-x64.exe`，改名为 `colabglide.exe` 放进系统 `PATH` 即可。
   - **源码编译（Windows / Linux / macOS，需要 Rust 1.89+）**：
     ```bash
     git clone https://github.com/Lkkisme/colabglide && cd colabglide && cargo install --path .
     ```
   - 运行体检确认环境就绪：
     ```bash
     colabglide doctor
     ```

## 快速上手

ColabGlide 不绑定任何训练框架（PyTorch、JAX、Julia 或任意脚本皆可）。每一代虚拟机启动时，都会自动注入 6 个环境变量：

| 环境变量 | 说明 |
| :--- | :--- |
| `COLABGLIDE_GENERATION` | 当前是第几代虚拟机（`1`、`2`、`3`...） |
| `COLABGLIDE_EPOCH` | 单调递增的代际编号，用于防止旧实例覆盖新断点 |
| `COLABGLIDE_RESUME` | 首次启动为 `0`，恢复断点续训时为 `1` |
| `COLABGLIDE_CKPT_DIR` | 虚拟机内的断点保存目录（默认 `/content/checkpoints`） |
| `COLABGLIDE_DRAIN_FILE` | 计划交接发送 `SIGTERM` 前创建的标记文件 |
| `COLABGLIDE_DONE_FILE` | 可选标记文件：训练彻底完成后创建该文件，即使恰逢交接也会直接结束任务 |

### 示例：80 GB 多天接力训练（`H100` -> `G4` -> `A100`）

**Windows PowerShell**（`--cmd` 请使用**单引号**，确保 `$COLABGLIDE_CKPT_DIR` 在远端 Linux 虚拟机里展开，而不是被本机清空）：

```powershell
colabglide relay `
  --job llama-sft `
  --gpus "H100,G4,A100:hm,A100" `
  --min-vram-gb 80 `
  --code ./src `
  --setup-cmd "pip install -q -r requirements.txt" `
  --cmd 'python3 -u train.py --ckpt-dir $COLABGLIDE_CKPT_DIR' `
  --max-hours 11.5 `
  --cu-floor 20 `
  --max-waste-cu 1.5
```

**Linux / macOS Bash**：

```bash
colabglide relay \
  --job llama-sft \
  --gpus H100,G4,A100:hm,A100 \
  --min-vram-gb 80 \
  --code ./src \
  --setup-cmd "pip install -q -r requirements.txt" \
  --cmd "python3 -u train.py --ckpt-dir \$COLABGLIDE_CKPT_DIR" \
  --max-hours 11.5 \
  --cu-floor 20 \
  --max-waste-cu 1.5
```

*（如果模型显存在 `24 GB` 以内，改用 `--gpus L4 --min-vram-gb 20`，`16 GB` 以内可加 `T4`。想免费用 CPU 跑一遍联调，可直接传 `--gpus CPU`。）*

### 极简断点续训脚本范例

写权重时先写 `.tmp` 临时文件再 `os.replace()` 原子改名，这样周期同步永远不会拉到写了一半的文件。捕获 `SIGTERM` 后落盘正常退出即可自动交接下一张卡：

```python
import json, os, signal, time
from pathlib import Path

ckpt_dir = Path(os.environ["COLABGLIDE_CKPT_DIR"])
state_file = ckpt_dir / "state.json"
stop = False
signal.signal(signal.SIGTERM, lambda *_: globals().update(stop=True))

step = json.loads(state_file.read_text())["step"] if state_file.is_file() else 0
for s in range(step + 1, 1001):
    time.sleep(1.0)  # 替换成你的训练步逻辑
    tmp = ckpt_dir / "state.json.tmp"
    tmp.write_text(json.dumps({"step": s}))
    os.replace(tmp, state_file)  # 原子落盘，ColabGlide 自动增量同步
    if stop or Path(os.environ["COLABGLIDE_DRAIN_FILE"]).exists():
        print(f"已保存第 {s} 步，等待交接下一代 GPU", flush=True)
        raise SystemExit(0)

Path(os.environ["COLABGLIDE_DONE_FILE"]).write_text("done")
```

如果首次运行和续训命令不同，可额外传 `--resume-cmd`。运行中按一次 `Ctrl+C` 会触发优雅落盘、拉回最终断点并退租。按第二次 `Ctrl+C` 会立刻中断在途拉取并强制释放虚拟机。

## 核心防烧钱与防丢断点机制

1. **防幽灵孤儿卡（强制 `COLAB_CLI_ASSIGN_RETRIES=0`）**
   Colab 分配接口偶尔在后台已经开出计费实例后才返回 HTTP `503` 或超时。ColabGlide 彻底关闭客户端隐藏重试，分配前先快照已有实例，遇到异常后在 `5s / 15s / 35s` 核对晚到实例，并按底层端点 ID（`m-s-...`）强停且二次复核消失。仅在确认同一账号没有他人在手动开卡时，再开启 `--exclusive-account` 自动清理未命名实例。

2. **真实 `nvidia-smi` 显存验真与单形态防护**
   在请求前就拦截 `H100`、`G4`、`L4` 不支持的 `:hm` 参数。开机后立刻调用 `nvidia-smi` 验真显存，如果指定了 `--min-vram-gb 80` 却抽到 40 GB A100，立即退租并切回候选队列。

3. **虚拟机内单调时钟失联自毁（Dead-Man's Switch）**
   训练启动后，每个实例内部都会挂起纯标准库看门狗，基于单调时钟 `time.monotonic()` 计时。哪怕本地电脑合盖休眠、断网或死机，只要心跳中断超过按 `--max-waste-cu` 与当前消耗速率估算的租约上限（范围 `120–1800` 秒），实例会自动绕过代理向 `http://$TBE_RUNTIME_ADDR/unassign` 发起退租，显著压低闲置空烧风险。

4. **增量 SHA-256 SSH 断点同步 + 本地硬链接去重（不依赖 `rclone`）**
   代码与断点直接走已有会话的 `colab ssh` 管道传输（不依赖 `rclone`，也不会因会话失效静默新开计费卡）。周期与最终拉取采用内容寻址增量同步，未变化的大体积权重分片不走网络重传，直接在本地快照间硬链接零拷贝复用。上传先核对 SHA-256 再解包，恢复断点原样还原，全程挂 `180s` 字节活跃度停滞看门狗。

5. **断流自动重连与停稳确认交接**
   遇到日志流意外中断（包括约每小时一次的代理令牌轮换），ColabGlide 会先查 `colab sessions`，原实例仍在线就直接重连绝不重复开卡。定时交接时，排空指令自带退避重试并透传真实完成状态。若多次重试仍无法确认远端训练启动进程退出，会直接退租并安全报错，绝不在写盘中途拉取残缺权重。

## 常用子命令

默认情况下，`--job <NAME>` 会将本机接力状态与断点快照保存在 `.colabglide/<NAME>/`（可用 `--state-dir` 自定义）：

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
