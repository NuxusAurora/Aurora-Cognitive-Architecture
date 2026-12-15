# ACA 运行手册

原生 Linux 请先看[30B 推理试验](#原生-linux-30b-推理)。其余示例默认在项目根目录使用 PowerShell。记忆在本地运行，每个主体使用独立的 `--state` 目录。`chat` 默认允许通过本机 Codex 联网提问，完全离线时用 `chat --offline`。命令中的 `$py` 指向含以下依赖的 Python 3.10+。

## 手机聊天接口

只供本人已有的聊天软件使用。两种地址共用同一个本机进程、独立手机记忆和密钥。选择 OpenAI 兼容的 Chat Completions，模型填 `aca`。双击 [ACA-Mobile-Key.cmd](ACA-Mobile-Key.cmd) 在电脑上查看专用密钥，填在 API Key 栏。软件会自动添加 `/v1` 时，去掉地址末尾的 `/v1`。

### 腾讯云中转

手机 Base URL 填 `https://nuxusaurora.cn/aca/v1`。可用移动数据，无需安装电脑的证书。首次部署已完成。电脑需联网且保持唤醒。**没有开机自启。**

1. 重启电脑后先在本机双击 [ACA-Mobile.cmd](ACA-Mobile.cmd)，再双击 [ACA-Relay.cmd](ACA-Relay.cmd)。已在运行时无需重复启动。保留两个运行窗口。本机服务退出后，中转会随之结束。
2. 在项目目录执行 `.\ACA-Mobile.cmd status` 检查本机，再执行 `.\ACA-Relay.cmd status` 检查公网证书、目标 IP 和带密钥的模型列表。手机发「你好」可验证聊天。返回 401 时检查 Key，404 时检查路径和协议，503 时检查电脑、网络与证书。当前转发进程会在连接断开时重试，最长等待 30 秒再发起下一次连接。
3. `.\ACA-Relay.cmd stop` 单独停止中转。停手机服务或轮换密钥沿用下方命令，之后重启两个入口。仅更换 API Key 无需向云端同步新 Key。

**信任范围**　上海 Nginx 终止公网 TLS，能看到请求头、对话及应答。该路由关闭访问日志和代理缓存，不向电脑转发 Cookie。请求经专用 SSH 回环隧道，另用电脑签发的证书验证 HTTPS 回源。即使使用 `/问`，经公网发出的内容也会经过上海。希望流量留在局域网时选直连。仅支持原生客户端的模型列表与聊天，不开放浏览器跨站请求和管理接口。

**维护**　[中转程序](mobile/relay.py)使用系统 OpenSSH、已核对的主机指纹和 `%LOCALAPPDATA%\ACA\mobile\relay_ed25519`。私钥仅保留在本机。上海 `/etc/ssh/sshd_config.d/82-aca-relay.conf` 使用[受限账号规则](deploy/tencent/82-aca-relay.conf)。`aca-relay` 仅能反向监听 `127.0.0.1:28443`，公钥位于 `/var/lib/aca-relay/authorized_keys`。在 `/etc/nginx/sites-available/aurora-domain.conf` 的主域 443 段引入 `/etc/nginx/snippets/aca-relay.conf`，另有 [限流配置](deploy/tencent/aca-rate.conf) 放在 `/etc/nginx/conf.d/`。参考 [Nginx 回源验证](https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_ssl_verify) 和 [OpenSSH 监听范围](https://man.openbsd.org/sshd_config#PermitListen)。

**电脑换 IP 或换证书**　停止中转，重启本机服务并核对 `status`。仅将公开的 `ACA-Mobile.cer` 由 DER 转 PEM 放到服务器 `/etc/nginx/snippets/aca-mobile-ca.pem`。将[路由模板](deploy/tencent/aca-relay.conf.in)中的 `@ACA_IP@` 替换为本机新 IPv4，更新上述路由文件。执行 `sudo nginx -t && sudo systemctl reload nginx`，核对两端公开证书的 DER 摘要一致后，将小写十六进制 SHA-256 以 ASCII 写入本机 `%LOCALAPPDATA%\ACA\mobile\relay\ca.sha256`。重启中转并验证两条状态命令。不要关闭回源校验。手机公网地址不变。

**下线与回退**　先停止中转，仅移除主域 443 段的 ACA 引用及独立限流文件。校验 Nginx 后平滑重载并复测原站点。要完全停用，先撤销专用公钥，核对回环监听已消失，再移除专用账号和 SSH 配置，执行 `sudo sshd -t && sudo systemctl reload ssh`。原局域网入口和记忆文件不依赖这些配置。

### 局域网直连

Windows 电脑和手机需能在同一局域网互访。仅直连时只需运行本机服务。

1. 在电脑双击 [ACA-Mobile.cmd](ACA-Mobile.cmd) 启动。若已运行，在项目目录执行 `.\ACA-Mobile.cmd status` 查看本机实际地址。默认自动选当前 Wi-Fi 的私有 IPv4 和端口 `18443`。有多个网卡时可运行 `.\ACA-Mobile.cmd serve --host 本机IPv4`。服务只绑定所选地址，仅接受同网段的 HTTPS 直连。
2. 把 `status` 指出的 **ACA-Mobile.cer** 通过可信方式复制到手机。让聊天软件信任这份公开证书。只复制这一份，勿传整个目录。签发时只生成该地址的服务器证书，不保存签发私钥。地址改变或临近过期时，重启会重新签发，需重新导入。部分 [Android 客户端](https://developer.android.com/privacy-and-security/security-config) 不采用用户安装的证书。[iOS 手动信任说明](https://support.apple.com/en-us/102390) 可供核对。若软件不支持这类证书，请保留证书校验，勿改用明文传密钥。
3. Base URL 填电脑显示的 `https://本机IPv4:18443/v1`。不要把 Key 放进 URL、消息或日志。服务不提供网页，浏览器直接打开地址无法检查问答。
4. 先发「你好」确认连通。可用虚构内容试「我的昵称是小禾。」和「我的昵称是什么？」。说「我们只测了登录，重启还没测。」再问「先核对什么？」。普通知识问题可试「意大利的首都是哪里？」。本机冷启动和 Codex 调用都可能需要等待，建议软件超时至少 110 秒。
5. 在电脑用 `.\ACA-Mobile.cmd stop` 或前台按 Ctrl+C 停止。关闭手机软件不会停止电脑服务。无开机自启。密钥泄露时先停止，再依次运行 `.\ACA-Mobile.cmd rotate` 和 `.\ACA-Mobile.cmd`，在手机更新密钥。停用时可从手机移除该信任证书。

### 手机记忆与协议

**手机报错排查**　连接测试能列出 `aca` 只表明模型列表可用。若「你好」报错，请核对客户端使用 Chat Completions 的 `POST /aca/v1/chat/completions`。聊天软件附带可选工具时，[协议解析](mobile/protocol.py) 接受默认、`auto` 和 `none`，始终选文字回答，忽略工具定义。上一轮错误留下的空助手回复中断会话连续性，可以直接重试。强制调用、工具结果、结构化或音频输出仍会返回 400，需选择文字模式。支持范围参照[工具选择说明](https://developers.openai.com/api/docs/guides/function-calling#tool-choice)与[本机回归测试](tests/test_mobile.py)。

**记忆与外发**　[手机会话](mobile/chat.py) 只将最后一条用户消息交给 [PersonalSession](brain/personal_session.py)。记忆在 CPU 上运行。默认文件为 `state/mobile/memory.safetensors`，独立于桌面和命令行。历史只用于确认上一轮是否连续，重开一个对话仍用同一份手机记忆。可用 `/问` 强制本地查询，`/依据` 在连贯对话中查看来源。需要撤销或遗忘时，先停手机服务，再用 `& $py -B main.py --weights state/mobile/memory.safetensors chat --learn --personalize --offline` 在本机操作。

仅通过现有公开问题检查的单个问题交给[本机 Codex](#通过本机-codex-提问)，使用原登录与账户额度。不附加历史、记忆文件或 API Key。私人问题、未命中的记忆查询和含个人信息的混合问题按规则留在本地。识别有局限，敏感输入请用 `/问`。手机接口不开放强制外发、工具调用、外部模型配置、删除、撤销或服务管理。Codex 失败时可以继续用本机记忆。持有 Key 的客户端能使用这个主体和问答额度，不可多人共用。

**协议**　[服务接口](mobile/api.py) 使用 `Authorization: Bearer <Key>`。仅提供 `GET /v1/models` 与 `POST /v1/chat/completions`。只接受文字，最后一条须为用户消息，最多 2000 字，请求体最多 64 KiB。每次处理一个请求，每分钟至多 30 次聊天。支持普通 JSON 和 `stream: true` 的 SSE 格式，等待时发送保活注释，完成后发送完整答复和结束标记。没有逐词元输出，采样参数不影响本地选择。相同 `Idempotency-Key` 可在同一进程内重取近期相同请求的答复，最多 64 项、10 分钟，重启后失效。连接中断时正在处理的请求仍可能完成，重复提交前先核对结果。

**运行与复测**　启动器优先使用 `ACA_MOBILE_PYTHON`，其次为当前 Windows 用户的 Python 3.14，最后是 PATH 中的 Python。新环境安装 [requirements-mobile.txt](requirements-mobile.txt)，公共问答还要能运行 `codex login status`。访问密钥用 Windows 当前用户的 DPAPI 保护，TLS 文件和控制信息放在 `%LOCALAPPDATA%\ACA\mobile`。专门测试可用 `.\ACA-Mobile.cmd serve --host 127.0.0.1 --port 28443 --data-dir <新临时目录>`，同目录参数也适用于 `status`、`key`、`stop` 和 `rotate`。用该 Python 执行 `-B -m unittest discover -s tests -p "test_mobile*.py"`。故障时先查 `status`，再核对两端实际网络、路由器的设备隔离和证书信任。不要关闭防火墙。

## 桌面记忆工作台

Windows 双击 [ACA-Harness.cmd](ACA-Harness.cmd)，或在项目根目录运行 `& $py -B -m harness`。启动器依次查找 `ACA_PYTHON`、项目虚拟环境、本机已有的便携 Python 和 PATH 中的 Python。新环境先按[准备环境与底座](#准备环境与底座)安装依赖。学习、回忆和评测无需下载语言模型，也无需 Node.js。

1. 在「工作台」发送「我的昵称是小禾。」，点「试着回忆」。再发送「我的昵称是小河。」，回忆后点「回忆依据」检查旧值与来源。Enter 发送，Shift 加 Enter 换行。只想提问时打开「只查询」。
2. 在「记忆库」搜索「昵称」，可遗忘匹配的记录或撤销最近一次更新。变更记录和上一步副本可能仍保留旧内容。遗忘不能代替数据擦除。
3. 「新对话」清空当前对话和临时选择。刷新页面也会清空显示的最近 32 轮对话。已保存的记忆保留。多个标签页共享同一主体，换页写入或释放记忆进程会结束上一段待确认的操作。
4. 在「运行设置」查看进程内存、显存和文件大小。记忆和本地生成按需分别加载，默认各自空闲 180 秒后回收。点「释放模型」可立即回收，下次使用需要重新加载。页面底部可暂停动画。
5. 点「运行设置」里的「退出工作台」或在终端按 Ctrl+C 停掉服务。仅关闭浏览器标签页，服务与临时模型连接仍会保留。

```powershell
& $py -B -m harness --offline
& $py -B -m harness --offline --state state/harness-demo
& $py -B -m harness --personalize --offline
& $py -B -m harness --weights state/harness/memory.safetensors --offline
```

默认写入 `state/harness/memory.safetensors`。`--personalize` 启用 v4 个人学习和字符反馈，默认使用 `state/harness-personal`，可试试「我们只测了登录，重启还没测。」和「先核对什么？」。两种模式各用独立目录，同一文件只启一个写入服务。上面的 `--weights` 示例需先保存过记忆，支持只读打开已有的 `aca-content-v1` 到 `v4` 内容权重，不加载旧 SQLite、概念快照或局部迁移权重。单独复制权重可以回忆，缺少配套历史时无法复核原始来源。

服务只监听 `127.0.0.1`，默认自动选端口并打开桌面浏览器。用 `--no-open` 仅打印地址，`--port` 指定端口，`--idle-seconds` 指定 1 到 86400 秒的回收时间。适用于本人控制的电脑，本机进程能够访问服务。不要转发端口或在多人共享的机器上输入隐私资料。

### 接入问答模型

点「切换模型」选择本地语言模型、已登录的 Codex，或在「扩展」中点「接入模型」。本地生成默认读取 `.models/qwen2.5-0.5b-instruct`，可用 `--model-dir` 或 `ACA_MODEL_DIR` 更换本地目录，用 `--device auto`、`cpu`、`cuda` 选择设备。`--offline` 关闭 Codex 和全部 HTTP 模型连接。

兼容服务使用 [Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) 或 [Responses](https://developers.openai.com/api/reference/resources/responses/methods/create) 的单次纯文本问答。填入服务提供的基础地址、模型名和所需密钥。远程地址要求 HTTPS，仅本机回环可用 HTTP。每次运行可添加一个临时连接，各标签页共享。移除连接或退出服务即可清除应用内的临时配置。

也可在启动前设置 `ACA_HARNESS_MODEL`、`ACA_HARNESS_BASE_URL`（默认 `https://api.openai.com/v1`）、`ACA_HARNESS_PROTOCOL`（`chat` 或 `responses`）和 `ACA_HARNESS_API_KEY`。只有设置模型名才会启用这组配置。不要把密钥写入仓库或启动器。

选中的模型只回答一次，成功后自动切回 ACA。每次外发前先核对主机、模型和提问原文。开启「对照记忆」时，ACA 在本机单独查询，工作台不会自动附带记忆、历史或对照结果。模型回复不写回权重。外部服务可能留存输入或计费，停止等待无法撤回已发出的请求。Codex 复用[原有问答入口](#通过本机-codex-提问)，最长等待 90 秒。

### 隔离评测与性能复测

「评测」可运行全部、单组或自定义用例，停止时会先完成当前步骤。每组使用新临时主体，逐题重新打开文件，并核对查询前后权重摘要。导出的 JSON 含原文，请妥善保管。命令行示例可用于自动回归。

```powershell
& $py -B -m harness check
& $py -B -m harness check --case association
& $py -B -m harness check --case-file case.json
& $py -B -m harness bench --rounds 100
& $py -B -m harness bench --with-local --device cuda
```

`check` 的内置用例有 `correction`、`preferences`、`association`、`abstain`。可将下面一行保存为 UTF-8 的 `case.json`。`lessons` 最多 12 条单行陈述，每条最多 300 字。`expected` 精确匹配一个读出值，留空代表应拒答。否定偏好设 `negative` 为 `true`。退出码 0 表示全部通过，1 表示有断言未通过，2 表示参数或执行出错。

```json
{"lessons":["我喜欢围棋。"],"question":"我喜欢什么？","expected":"围棋","negative":false}
```

`bench` 离线测量首次写入、重复查询同一昵称的中位数和第 95 百分位、释放后重读，`--with-local` 另测本地模型两次生成。报告时间单位为毫秒，内存和文件大小单位为字节。RSS 为采样值，未计浏览器，共享页可能重复统计。`check` 和 `bench` 都不接受个人状态路径。

开发验证用 `& $py -B -m unittest discover -s tests -p "test_harness*.py"`。可选桌面验收使用 Node.js 20 以上和 Playwright，在项目根目录运行 `$env:ACA_PYTHON=$py`，再运行 `node tests/harness_ui.mjs`。可用 `ACA_PLAYWRIGHT` 指向 Playwright 模块的文件 URL，`CHROME_PATH` 指向浏览器，`ACA_TEST_LOCAL_GENERATION=1` 增测本地模型，`ACA_TEST_OUTPUT` 指定临时截图目录。浏览器验收用本机临时接口和虚构数据。

## 分开测试记忆参数与底座规模

先看[对照条件与实测结果](docs/experiments/parameter-scale.md)。在 PowerShell 7 中执行。两组均在临时目录用合成材料训练、复制和只读评估，无需指定个人主体。以下命令把结果保存在新的临时目录 `$run`。实验单段不能用作日常权重。

```powershell
$run = New-Item -ItemType Directory -Path (Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString('N')))
& $py -B -u -m experiments.memory_scale | Set-Content -Encoding utf8 "$run/memory.jsonl"
& $py -B -m experiments.memory_scale --summary "$run/memory.jsonl"
& $py -B -m experiments.memory_scale_trace --widths 192 384 576 768 1536 3072 --details | Set-Content -Encoding utf8 "$run/trace.jsonl"
& $py -B -u -m experiments.memory_scale_updates | Set-Content -Encoding utf8 "$run/append.jsonl"
```

只测记忆无需下载底座。小规模自检可给前两条 `memory_scale` 命令同时加 `--counts 60 --widths 192 384 --seeds 33`。汇总时须沿用采样参数，漏项或重复会报错。追试参数见[实验记录](docs/experiments/parameter-scale.md#追试约定)。

底座对照沿用[已准备的 0.5B](#准备环境与底座)。另两套权重合计约 9.3 GB，下载前查看 [1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) 和 [3B](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) 各自的许可证。按顺序运行，每次退出后再加载下一个。以下三次都用 CUDA FP16。若改用 CPU，请三次都改用 `--device cpu`，在 FP32 下另作比较。

```powershell
& $py -B tools/fetch_model.py --model qwen2.5-1.5b-instruct --out "$run/1.5b"
& $py -B tools/fetch_model.py --model qwen2.5-3b-instruct --out "$run/3b"
& $py -B -m experiments.backbone_scale --device cuda --details --model-dir .models/qwen2.5-0.5b-instruct | Set-Content -Encoding utf8 "$run/05.json"
& $py -B -m experiments.backbone_scale --device cuda --details --model-dir "$run/1.5b" | Set-Content -Encoding utf8 "$run/15.json"
& $py -B -m experiments.backbone_scale --device cuda --details --model-dir "$run/3b" | Set-Content -Encoding utf8 "$run/3.json"
& $py -B -m experiments.backbone_scale --compare "$run/05.json" "$run/15.json" "$run/3.json"
```

逐题对照均以最小底座为参照。`gain`、`loss` 分别统计由错转对、由对转错，反例单列正确拒绝。

快速记忆的全量追试用 `& $py -B -m experiments.fast_capacity --device cuda --suite confirm --all-queries --model-dir .models/qwen2.5-0.5b-instruct`，将 `--model-dir` 依次指向上述三个模型。每个种子的 `competitive8.missed_queries` 按记录顺序列出首位未命中的问法，从 0 开始，序号除以 2 取整得到记录下标，余数为问法下标。

查号误拒追试用 `& $py -B -m experiments.backbone_ledger --device cuda --model-dir .models/qwen2.5-0.5b-instruct`，同样逐个更换目录。两套题中 `last` 将作答要求放在末尾，`first` 放在开头。同一位置的 `materials_sha256` 应在三档间一致，`false_unknown` 只统计有号码却回答「未知」的问题。

检查结束后，确认 `$run` 下的模型和报告无需继续使用，再清理本次目录。

## 原生 Linux 30B 推理

**接手入口**　用有权访问私有仓库的 Git 账号克隆到 Linux 本地文件系统。首次运行下列 Bash 命令需要已登录的 Codex CLI。已有副本直接在其目录执行最后一行。也可以把引号中的指令交给能操作本机终端的 ChatGPT。

```bash
git clone --single-branch --branch main https://github.com/NuxusAurora/Aurora-Cognitive-Architecture.git "$HOME/Aurora-Cognitive-Architecture" &&
cd "$HOME/Aurora-Cognitive-Architecture" &&
codex -C "$PWD" '请用中文接手 ACA。先读 AGENTS.md、HANDOFF.md 的「原生 Linux 接手」、RUNBOOK.md 的「原生 Linux 30B 推理」和工作登记，核对 Git 状态。按该节实测 30B 混合推理，报告结果和限制。保留 Windows 原目录和真实记忆，不推送、不部署。'
```

若只能访问已挂载的 D 盘，用 `findmnt -o TARGET,SOURCE,FSTYPE` 确认挂载点，从其下的 `Code/codex/codex-work/remember` 只读查看交接。推理试验可在 Linux 的独立目录运行。不要跨系统清理 Windows worktree，也不要把 GitHub 的首次压缩提交直接拉进原目录。Linux 的模型缓存和临时状态单独存放，训练与评估分目录。

**先查环境**　在 Linux 终端运行。检查驱动、可用显存、系统内存、缓存盘空间和 [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/tools/cli/README.md) 的 CUDA 设备列表。缺少工具时先准备支持本机显卡的 CUDA 版 llama.cpp。确认 `llama-cli --help` 支持下列参数。

```bash
free -h
nvidia-smi
df -h "$HOME"
llama-cli --version
llama-cli --list-devices
```

**单轮起点**　首次使用会下载[官方 Qwen3-30B-A3B GGUF](https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF) 的 Q4_K_M 权重，约 18.6 GB。已有同版权重可用 `-m` 加本地文件路径替代 `-hf` 和仓库名。以下参数尚未在该机 Linux 实测。

```bash
llama-cli -hf Qwen/Qwen3-30B-A3B-GGUF:Q4_K_M \
  -ngl all --n-cpu-moe 40 -c 4096 -b 256 -ub 128 \
  -st -n 128 -p '合成记录：青组复核码原为 734，后改为 219。蓝组未登记。用中文给出两组最新记录，未知项不要猜测。 /no_think'
```

前 40 层的专家权重留在 CPU 侧。检查加载日志中的 CUDA、CPU 缓冲和实际分配，单看显存占用不能证明并行加速。显存不足时尝试 44 或 48 层，保持输入不变。首次下载和冷启动分开计时。记录青组是否为 219、蓝组是否保持未知，分别记录提示处理与生成速度。用 `nvidia-smi`、`free` 和 `vmstat 1` 采样，观察可用内存、显存及持续换页。保留可复跑的版本和简短结论，注明未解决的问题。

## 从改口中学习

**可选研究模式，默认关闭。** 先运行演示。它用两个临时主体模拟四天，结束时自动清理。只需原有的 PyTorch、NumPy 和 safetensors。不会改系统时钟、读取个人主体或下载语言模型。

```powershell
$py = 'D:\tool\hunyuan3d\Hunyuan3D2_WinPortable\python_standalone\python.exe'
& $py -B -m experiments.interaction_demo
```

两边都听到「翻翻手账」「翻翻手账看看书签」「看看书签」。甲每次改问下一步，乙每次改问进度。到第四天首次听到「再看看书签」，甲乙得到不同建议。演示还会移去第二天的证据、恢复、确认、改动进度并撤销。详见[实际回答、对照与局限](docs/experiments/interaction-discovery.md)。

**保存自己的观察**　使用新的独立目录。下面的命令会把符合条件的短句及后续选择写入 `state/discovery-v03/memory.safetensors`。可在 `chat` 前加 `--state 另一个目录`。学习、个人试用和评估请分开。旧程序不认识 `repair` 记录，请勿覆盖日常权重。

```powershell
& $py -B main.py chat --learn --personalize --offline --semantics chars --discover
```

第一天可先说「我们只测了登录，重启还没测。」再说「翻翻手账」。若它请你换个说法，在同一会话 120 秒内改问「接下来做什么？」。第二个 UTC 日期再试「翻翻手账看看书签」和「下一步怎么走？」。第三个 UTC 日期再试「看看书签」和「先核对什么？」。同日重复不会多算一天。遇到不同项目，先用明确的项目名核对进度。跨日积累后，直接输入「再看看书签」。`/理解` 保留[原有显式教学](#离线学习个人表达)的独立检查方式。

| 想做什么 | 操作与结果 |
| --- | --- |
| 跳过 | 没听懂时不会展示预测。`/取消` 或退出会清除待观察内容。成功记录时屏幕会显示提示。没回复、接受提议和外部回答都不算作新证据 |
| 核对 | `/依据` 给出日期数、预先猜中和猜错的天数、分差及事件来源。`/依据 接下来做什么？` 核验该次后一句的原输入摘要。`/关联 翻翻手账｜看看书签` 分开显示明确教学和首句联想的相似度。`--jsonl` 可查看记录编号和编码器签名 |
| 采用 | `/采用` 只用一次。收到改口建议后，单独回复「确认」会采用并记住这句。以后同一规范化表达仍须通过原学习层的分数和冲突检查。其他新表达仍需询问 |
| 纠正 | 「拒绝」停用这句。「不对」同时提供一个可阻止相似误判的反例，也可在采用后立即说。带问号不会确认或否决。用 `/反馈 进度` 等更正具体选择。可选进度、下一步、单次简短和单次详细，另有无关反馈 |
| 移除 | `/忘表达 看看书签` 从当前权重中移除涉及该句的观察、反馈和成对关系。`/撤销` 可恢复上一次可撤销写入。30 天是提议使用的观察窗口，过期记录仍在权重中，原句拒绝会保留。可恢复的上一版可能包含已移除内容 |

**只读复查**　退出后执行下面的命令。可以询问或只采用一次。关闭 `--discover` 不再使用改口联想，已明确确认的表达仍可由 `--semantics` 读取。只复制权重时没有原始历史可供核验。

```powershell
& $py -B main.py --weights state/discovery-v03/memory.safetensors chat --offline --semantics chars --discover
```

当前只在命令行的独立离线会话启用，不能搭配 `--linked`。桌面工作台没有开启这项观察。已有[本地底座](#准备环境与底座)时可把 `chars` 改成 `context`。改口记录按编码器版本隔离。切换表示后要在该表示下另行积累。

另加 `--local-answers` 才会实际生成公共问题的回答。同时开启 `--discover` 时，最多生成 192 个词元，还受剩余上下文限制。模型没有发出结束标记时会报告未完成。正常结束的原答仍可能重复或出错，见[本地模型抽查](docs/experiments/interaction-discovery.md#本地模型抽查)。

自动观察只考虑短句，排除命令、已知资料及部分敏感、转述或否定表达。明确的 `/进度` 等选择可以提供后果，不保留命令文字。过滤有遗漏，权重能还原记录，试用时请用虚构材料。现有进度与详略识别仍有规则，系统不能可靠识别随意换题。

## 离线学习个人表达

**实验功能，默认关闭。** 建议先用新的虚构主体。[离线会话](brain/meaning_session.py)和[局部学习层](brain/meaning.py)使用 `chars` 时只需已有的 PyTorch、NumPy 和 safetensors。下面的演示不下载也不加载语言模型。状态默认放在 `state/meaning-v03/memory.safetensors`，可用全局 `--state` 更换目录。

```powershell
$py = 'D:\tool\hunyuan3d\Hunyuan3D2_WinPortable\python_standalone\python.exe'
& $py -B main.py chat --learn --personalize --offline --semantics chars
```

依次输入以下内容。稍后可重启同一命令，或用 `--weights state/meaning-v03/memory.safetensors chat --offline --semantics chars` 只读核对。

```text
我们只测了登录，重启还没测。
/理解 开工指针
/同义 补漏指南
/关联 开工指针｜再看补漏指南吧
/依据
/理解 再看补漏指南吧
/反馈 下一步 开工指针
再看补漏指南吧
/采用
/依据
/反馈 进度 开工指针
再看补漏指南吧
/采用
/撤销
再看补漏指南吧
/采用
/退出
```

在空主体实测，两句相似度从 0.079 变为 0.588。此时只学了关系，还不会选行为。教过「开工指针」后，另一种说法的变体会得到「下一步」候选。`/采用` 后显示「先测试重启，这项还没测。」改教「进度」后显示「已测登录。重启还没测。」撤销后恢复为建议。

| 想做什么 | 操作 |
| --- | --- |
| 检查学习结果 | `/理解 原句` 单独使用学习层。直接输入时仍优先处理既有写入、个人查询、权限和项目范围。未识别的简短表达可触发询问。有直接反馈且得分足够时，已教原句可以直接生效。新候选需要 `/采用`，只用一次，不保存 |
| 教一个行为 | `/反馈 下一步 原句`，选项有进度、下一步、简短、详细、无关。省略原句时使用上一轮待确认的表达。`/反馈 对` 确认建议或本轮识别的进度、详略选择。看到单次回答或指定项目后的结果也可以确认。保存最初的请求，不保存回答正文。更正时再给一次明确反馈 |
| 只教关系 | `/理解 第一句` 后用 `/同义 第二句`。两句次序不影响关系。`/关联 第一句｜第二句` 只比较相似度，数值不能证明同义。表达规范化全半角并忽略大小写和首尾句末标点，限 120 字，不能使用命令 |
| 查看或回退 | `/依据` 显示选择、门槛及逐条去掉反馈重学的估算。可加原始命令核验摘要。`/取消` 放弃待处理内容。`/忘表达 原句` 一次移除这句的反馈和所有直接关联。`/撤销` 只回退最近一次可恢复写入。加 `--jsonl` 可核对分数、版本、编码和依据编号 |

已有[本地底座](#准备环境与底座)时，将 `chars` 改成 `context`，使用冻结的 0.5B 提取上下文特征。若要试用单次详略，另加 `--local-answers`，输入 `/反馈 简短 电报模式`、`电报模式`、`什么是递归？`。详略只改变原答的呈现。换编码会用原有反馈重新计算，分数和候选可能变化。两种模式都必须离线，不能使用 `--linked`、`--policy off` 或概念快照。

**数据和兼容性**　权重保存可还原的规范化原句、对应说法或行为及事件信息。历史、撤销副本和 JSON 输出也须当作私人资料。只复制权重可以重算，不能核实完整来源。请勿直接在旧主体上试用，旧版程序不识别新增的 `meaning` 记录。去掉 `--semantics` 可用新版程序按原逻辑打开同一份 v0.3 文件，回到日常入口请使用原来的命令和目录。未迁移已有数据。参见[对照试验、失败案例与复跑](docs/experiments/meaning-feedback.md)。

## v0.3 个人学习试用

普通 `chat` 和原来的 `chat --learn` 继续使用各自的状态。以下命令为选择启用，示例使用单独目录。首次创建不导入其他主体，不能将旧权重原地升级为 v0.3。直接运行本地学习、查询、撤销和固定答复追踪只需要现有的 PyTorch、NumPy、safetensors。**不需下载语言模型**。建议先用离线模式和虚构数据。

```powershell
$py = 'D:\tool\hunyuan3d\Hunyuan3D2_WinPortable\python_standalone\python.exe'
$weights = 'state/trial-v03/memory.safetensors'
& $py -B main.py --weights $weights chat --learn --personalize --offline
```

依次输入以下内容。用 `/退出` 结束后重复启动同一命令，或用 `--weights $weights chat --offline` 打开只读会话。不指定文件时，`chat --learn --personalize` 写入 `state/learning-v03/memory.safetensors`。显式指定 `--state 目录` 时文件在该目录内，不能同时指定 `--weights`。

```text
我的昵称是小禾。
我喜欢简短回答，但讨论架构时我需要详细解释。
我们只测了登录，重启还没测。
先核对什么？
/依据
/退出
```

再次启动后问「先核对什么？」应建议测重启。说「重启刚测完，结果还没出来。」后改为建议核对重启的结果。只作单项建议，不执行操作。可用「晨光项目：我们只测了导入，打包还没测。」区分项目。多项目未指明时会询问一次，可回复项目名。输入 `/进度 晨光` 查看摘要，`/下一步 晨光` 查看建议。命令后的项目名须完整匹配，未指定名称的进度可用 `/进度 未命名` 查询。

### 查看回答变化

退出会话，用固定答复做离线对照。默认采用本人给出的明确偏好。查 `answer.message`、`answer.decision`、`sources` 和 `focus`。下列命令不访问真实问答服务，样例中的昵称供无关字段干预对照使用。

```powershell
& $py -B main.py --weights $weights ask '我喜欢什么？'
$answer = '递归是函数调用自身。必须有终止条件。例如，阶乘可用较小的阶乘来计算。'
& $py -B main.py --weights $weights explain '什么是递归？' --sample-reply $answer --intervene --control '我的昵称是什么？'
```

简短模式会尝试去掉独立且可安全分离的例句，保留定义、否定和必要条件。此次应显示前两句。难以安全分离时保留完整答复，`presentation=unsafe`。详细模式保留来源全文，不补造原答缺失的事实、条件或例子。呈现规则只覆盖有限中文格式，不能保证开放文本中的每个例子都能安全删除。

如果已有兼容的本地模型，可加 `--local-answers` 实际问答。模型目录优先使用全局 `--model-dir` 或 `ACA_MODEL_DIR`，否则用[已安装的默认底座](#准备环境与底座)。

```powershell
& $py -B main.py --weights $weights chat --learn --personalize --offline --local-answers
```

- 先问「什么是递归？」，再输入「这次只给结论。」或「这次详细回答。」后连问两次。也可用「这次只给结论，什么是递归？」。本次要求优先于场景例外和一般偏好，仅适用于紧接的相关请求。说「太长了」可尝试重新呈现上一条原答，不重新提问。输入 `/取消`、换题、调用失败、版本变化或退出会清除待处理状态。
- `/依据` 核对最近选择，`/依据 原始输入` 核验指定原句的摘要，标点也要一致。`/偏好` 显示当前权重仍保有的回答偏好记录，不能用来证明完整历史。`/问 问题` 只查本地记忆。离线且没有本地问答模型时，公共知识问题可能无法回答。
- 只有去掉 `--offline` 才可调用[本机 Codex](#通过本机-codex-提问)。自动问答仅提交通过本地筛选的单个公共问题，历史、偏好和证据编号不会附加。混合输入、已知个人值和无法分离的请求留在本地。启用 `--local-answers` 后自动问答改用本地模型。在线时手动 `/GPT 正文` 会将指定正文直接发给 Codex，绕过自动筛选和个性化呈现。敏感材料请使用 `--offline`，有限模式匹配不能识别任意隐私。模型输出不会写入个人记忆。
- `--policy off` 关闭个性化回答和候选，保留当轮要求、隐私筛选及用户主动陈述的写入。`--policy rules` 是试用默认值，同一选项用相同措辞跨日计数。合并不同措辞的做法只保留在[研究对照](docs/experiments/learning-brain.md)，不开放给聊天命令。`--no-render` 不调整原答和简报排序，`--no-habits` 停用简报候选和应用，`--all-days` 用全部日期替代近 30 天。可加 `--jsonl` 查看实际选择、版本、来源和发布结果。写入对照实验务必分开目录。

### 更正、遗忘和习惯

| 输入示例 | 边界 |
| --- | --- |
| `我不再喜欢简短回答。`、`撤回架构例外。`、`我重新喜欢详细回答。` | 否定保留证据。撤回场景例外不改变一般设置。仅凭转述、条件句或一次抱怨不会设为长期偏好 |
| `/补录 2026-06-01T09:00:00+08:00 我喜欢详细回答。`、`/补录 未知 我喜欢简短回答。` | 时间必须带时区。迟到的旧偏好不覆盖新决定。时间未知或同刻冲突时最多问一次，回复“默认”可跳过。普通个人字段拒绝时间不明或更旧的改写 |
| `/确认偏好 简短回答`、`/确认偏好 架构 详细回答` | 本人明确消解同一范围的长期冲突。回答一次澄清只决定本轮 |
| `/请求 action-7 先看失败项。` | 同一学习主体的写入请求编号不能重复用于不同输入。重试不重复计入经历。带编号且没有可删除内容的请求仍发布去重回执 |
| `/忘记 这项偏好`、`/忘记 晨光项目的进度`、`/忘记 失败项`、`/撤销` | 从当前权重移除指定内容。仅可撤销最近一次可恢复发布，恢复后推进版本并保留请求回执。不会销毁历史副本、已有备份或其他主体的数据 |

在三个不同 UTC 日期主动说「先看改动摘要。」才有机会收到询问。默认窗口含当天和前 29 天。同日重复只算一天，当天选择冲突不计。可用 `/选择 失败项` 明确本次选择。收到询问后回复「确认」或「拒绝」。沉默不算确认，拒绝或停止后旧证据不能再次触发同一提议。用 `/习惯` 区分重复选择与已确认习惯，`/停止` 停用当前习惯。停止后不自动恢复更早的选择。遗忘简报顺序后，不能补录发生在遗忘时及以前或时间不明的长期顺序。可直接说「以后先看失败项。」来明确当前选择。以下简报只重排用户给出的三段内容，默认概况在前。

```text
/简报 概况：试用中｜改动摘要：增加导入｜失败项：导出超时
```

### 显式绑定普通主体

先在不同目录分别建立学习主体和普通主体。以下用纯记忆模式建立普通主体，进入后输入 `/退出`。已有日常主体应先核对目录、身份和底座，省略 `--memory-only` 时需使用建立该主体的原底座。绑定预览不写入数据。请核对两侧身份、路径、底座、版本、共享范围和 `legacy_review` 所列旧事件编号，确认要共享后再提交核对码。

`legacy_conflicts` 只列出可能冲突的旧事件编号。它核对所选范围内可比较的个人字段、同一喜好的相反陈述，以及明确写成“简短回答”或“详细回答”的一般偏好。历史上已被更正的记录也可能列出。不会推断自由文本、场景例外或进度是否冲突。需要查看原记录时，可在本机运行 `& $py -B main.py @ordinary history --id 事件编号`。

```powershell
$ordinary = @('--memory-only', '--state', 'state/ordinary-v03')
& $py -B main.py @ordinary chat --offline
$preview = & $py -B main.py @ordinary bind-learning $weights | ConvertFrom-Json
$preview | Format-List
```

```powershell
& $py -B main.py @ordinary bind-learning $weights --confirm $preview.confirm
& $py -B main.py @ordinary chat --linked $weights --offline
```

默认范围为回答偏好 `style`、测试进度 `progress`、简报选择 `habits` 及原学习会话支持的个人字段 `profile`。只共享部分内容时，预览和确认两次加上相同的 `--share style progress` 等参数。范围内只写学习权重，不从旧库补回已撤回的值。范围外的普通会话内容仍按原入口处理。不会合并旧资料。部分绑定不能撤销完整学习主体，请回学习入口操作。

退出后可预览解绑。检查无误后执行最后一条命令。变更共享范围须先解除旧绑定。省略 `--linked` 即独立打开普通会话，解绑则会同时使旧客户端的授权失效，保留两侧数据。

```powershell
$unlink = & $py -B main.py @ordinary unbind-learning $weights | ConvertFrom-Json
$unlink | Format-List
& $py -B main.py @ordinary unbind-learning $weights --confirm $unlink.confirm
```

权重旁的 `<文件名>.history` 存放本地更新摘要、写锁、上一步恢复文件和绑定信息。只读使用可只复制权重，缺少历史时不能核对原句、原绑定或完整时间线。不要在写入期间移动或替换文件。核对码和摘要用于发现不匹配，不提供加密或对持有文件写权限者的防护。发生不匹配时保留现场，先用只读命令核对，勿删除历史强行继续。详见[复验协议、运行命令和实测限制](docs/experiments/learning-brain.md)。

## 对话中持续学习

在项目根目录用 PowerShell 运行。只需 PyTorch、NumPy 和 safetensors。第一次无需准备数据库或权重，后续运行同一命令会接着上次的记忆学习。

```powershell
$py = 'D:\tool\hunyuan3d\Hunyuan3D2_WinPortable\python_standalone\python.exe'
& $py -B main.py chat --learn --offline
```

下面是可替换的示例。使用自己的信息时请直接换成真实陈述。想单独试验可在 `chat` 前指定 `--state state/learning-demo`。

```text
我叫小林，喜欢玩星际争霸。
以后叫我小禾。
不对，是小河。
我的昵称是什么？
我也喜欢围棋。
我不再喜欢星际争霸了。
我还喜欢星际争霸吗？
我们一起调试了记忆系统。
我们上次做了什么？
/退出
```

确认「已记住」表示权重已经写入，可以立即查询或退出，无需再运行 `consolidate`。默认文件为 `state/learning/memory.safetensors`。切换 `--state` 目录可建立独立主体，第一次有效写入前不会创建模型。

```powershell
# 在新进程只读查询
& $py -B main.py --weights state/learning/memory.safetensors ask "我还喜欢星际争霸吗？"
# 允许普通问题交给本机 Codex
& $py -B main.py chat --learn
# 接着已有的独立文件学习，会更新指定文件
& $py -B main.py --weights state/portable/v1.safetensors chat --learn --offline
```

**文件选择**　使用 `--weights` 时直接更新该文件。若想保留原快照，请先复制到新位置再指定副本。不要同时使用 `--state` 和 `--weights`。只带主权重文件到一个新目录即可继续学习，原位置的撤销记录不会随之迁移。这个入口不读取旧训练主体或本程序之外的对话。

**哪些内容会被记住**　[本地识别规则](brain/observations.py)接受明确的个人属性、偏好、共同经历及部分口语表达。同一行有多条陈述时一起核验，有无法识别的部分就整行跳过。提问、常见不确定表达和普通知识陈述不会主动当成事实学习。该规则会漏判或误判，个人叙述也可能含知识性文字。相同属性或偏好不会重复训练，经历按输入顺序追加，重复叙述视作不同场次。没有自动换算相对日期。

| 输入 | 行为 |
| --- | --- |
| `/问 我的名字是什么？` | 强制本地查询，无记忆时返回未知 |
| `/探索` | [主动求证](#主动求证)，从现有观察中选一问，`/停止` 暂停 |
| `/证伪` | [主动证伪与纠错](#主动证伪与纠错)，重查已有判断或寻找反例 |
| `/记住 我的昵称是小禾。` | 明确提交个人陈述，仍需通过相同检查 |
| `不对，是小河。` | 仅紧接上一轮成功更新的单个属性时可简写。多项、偏好、经历、其他会话或版本变化时请完整重述 |
| `/忘记 我喜欢围棋` | 从当前模型移除该对象的偏好。说「我不喜欢围棋」则会记住否定偏好 |
| `/忘记 我的昵称` | 清空该字段。`/忘记 我们的经历` 会移除该主体的全部经历 |
| `/撤销` | 恢复同一文件最近一次成功更新之前的版本，只保留一步 |
| `/压缩` | 试着把非空旧权重转成 v3，仅在校验通过且主文件变小时替换。可立即撤销 |
| `/GPT 问题` | 在线时只发送本次问题，回复不会进入学习。禁用自动和手动外部提问请用 `--offline` |

**隐私与恢复**　主权重可还原个人内容。旁边的 `memory.safetensors.history` 目录保存写入锁、来源、时间、变更字段、版本摘要和至多一步常规回滚权重。变更记录不写入陈述原文，`--source` 只填来源名称。遗忘会重建当前权重，仍可从上一步或以前留存的副本恢复，不能当作彻底擦除。普通回忆和重放都不从历史记录读取答案。

**学习和验证**　[更新逻辑](brain/learning.py)临时解码已有内容，在副本上继续训练。增量更新未通过校验时，使用同一批有效内容重新训练。新旧字段、否定、顺序和空字段全部通过才会[原子替换](brain/live_weights.py)。超限、无法解码或最终校验失败时保留旧权重。用 `chat --learn --offline --jsonl` 可查看本轮重放、重建和权重摘要。测试只操作独立临时主体。

```powershell
& $py -B -m unittest discover -s tests -p test_learning.py -v
```

## 主动证伪与纠错

已经知道答案，也可以再查一遍。在学习会话输入 `/证伪` 让 ACA 自选问题，`/证伪 《海岸》` 只看一个对象，`/证伪 《海岸》有联机、语音吗？` 复查指定问题。想一启动就检查记忆，用 `--challenge`。它与第十阶段的 `--active` 二选一，进入对话后用 `/探索` 或 `/证伪` 切换并开始新一轮。

在 PowerShell 7 按上文设置好 `$py`。新建一个临时主体，比较同一项疑点的两种结果。

```powershell
$demo = Join-Path $env:TEMP ("aca-challenge-" + [guid]::NewGuid().ToString("N"))
$learner = "$demo/person"
& $py -B main.py --state $learner chat --learn --offline --challenge --budget 1
```

以下逐行输入。第一行的五条观察一起提交。两次复核各用一次撤销恢复到原始状态。

```text
我喜欢苹果。我观察到《甲》有存档、联机、语音。我观察到《乙》有存档、联机、语音。我观察到《丙》有存档、联机、语音。我观察到《海岸》有存档、语音。我观察到《海岸》没有联机、分屏
/为什么
/复核 有
《海岸》有联机吗？
《海岸》有分屏吗？
/撤销
/证伪 《海岸》
/复核 没有
/撤销
/退出
```

ACA 应主动问「《海岸》有联机吗？」。甲乙丙都有存档、语音和联机。海岸也有前两项，却明确记为没有联机。第一种答复推翻旧记录，只更正联机，分屏仍为否。第二种答复确认原记录，海岸就成为这两条概括的反例。要单独演示检验猜想，请换一个新目录，把最后一句改为「我观察到《海岸》没有分屏」。此时联机尚未测过，ACA 会先提出假设。只看问题或跳过都不会把猜想写入记忆。

- **提问和停止。** 启动、学到新经历或复核后，最多给出一问。`/为什么` 显示依据和推翻条件。`不知道`、`不确定` 或 `/跳过` 不写入，仍计入本轮预算。默认 3 问，`--budget` 可设为 1 至 32。`/停止`、`/取消` 暂停，换题、退出或更换权重后旧问题不能再用短答复核。只接受当前问题的 `/复核 有` 和 `/复核 没有`。普通的「有」「没有」及 `/答` 不会修改旧判断。会话只在显式 `/GPT` 时允许外部问答，`--offline` 连这项也禁用。没有后台任务。
- **范围。** [选题](brain/falsification.py)只看可读出的明确属性，名称与属性用词限制同[主动求证](#主动求证)。最多比较 128 个对象、256 种属性。会重查与同伴规律相反的记录，或优先核实影响多项推测的线索。没有测过的属性需要有尚无例外的规律才能进入证伪。需要直接补查缺项或处理本地冲突时用 `/探索`。有明确复核的项不会自动重问。本人可用「我复核了《海岸》确认有联机」再修订，新的相反观察也能重新引发冲突。
- **查看判断。** 加 `--jsonl` 查看 `inquiry.basis` 里的原判断 `claim`、推翻条件 `refuted_by`、参照和例外。影响范围 `impact` 只用于排序。复核后 `recheck.action` 区分更正、确认和新测量，`rule_checks` 逐条报告规律是否首次遇到反例。一次符合不能证明整个规律。输出可能含个人记录。

### 用审核过的本地参考复核

继续使用上面的 `$demo` 和 `$learner`。下面创建两份可读的练习参考，先让 ACA 自己选题，再比较两份答案，最后明确应用、核对来源并撤销。实际使用时只传入允许读取且已审核的独立主文件或含细节的 `aca-dual-v1` 快照。

```powershell
"我观察到《海岸》有联机、私有项", "/退出" | & $py -B main.py --state "$demo/a" chat --learn --offline
"我观察到《海岸》有联机、分屏", "/退出" | & $py -B main.py --state "$demo/b" chat --learn --offline
$q = "《海岸》有联机吗？"
$plan = & $py -B main.py --state $learner explore --challenge | ConvertFrom-Json
$plan.steps.question
$checks = @('--state', $learner, 'explore', '--challenge', '--budget', '1',
    '--reviewed', "$demo/a/memory.safetensors", '--source', '复查簿',
    '--witness', "$demo/b/memory.safetensors", '--witness-source', '第二簿')
$preview = & $py -B main.py @checks | ConvertFrom-Json
$preview.steps | Format-Table question,origin_check,outcome,would
$r = & $py -B main.py @checks --apply | ConvertFrom-Json
$r.steps | Format-Table question,action,recheck
$why = & $py -B main.py --state $learner explain $q | ConvertFrom-Json
$why.sources.facts.revision | Format-List source,reference_sha256,witness
$why.sources.excluded
& $py -B main.py --weights "$learner/memory.safetensors" ask "《海岸》有私有项吗？"
"/撤销", $q, "/退出" | & $py -B main.py --state $learner chat --learn --offline
```

- **只读与应用。** 无参考时只预览首问。加 `--reviewed` 和 `--source` 后模拟一轮，`would` 表示预计动作。证伪模式要加 `--apply` 才发布本轮结果。应用时会按当时的文件重新选题核实，预览不会锁定下一轮。第十阶段的 `explore` 仍沿用原行为，传入审核参考和来源就会更新。可选 `--target 海岸` 或 `--question $q`，两者互斥。指定组合问题时，即使已经有结论也可逐项检查。
- **逐项判断。** 单份参考可用。另加 `--witness` 和 `--witness-source` 后，只有两份实测一致才接纳。未知、冲突、同源重复或两份不一致时跳过该项。其他已核实项仍可一起写入。文件变动、无法可靠读出、重载后单项或原问题不符会放弃整轮。成功时 `acquired` 含确认、纠正和新测量，`corrected` 只算纠正，`readings` 计实际查答数。上例应读两次，改正联机一项，私有项仍未知。撤销后联机再次为否。
- **来源与恢复。** [查证](brain/investigation.py)拒绝当前文件、回滚目录和相同内容的参考副本。重查旧项时用本地记录比对来源摘要，命中原参考时标为 `same_reference`。若 `origin_check` 为 `unavailable`，原记录无法完全追溯，仍可按指定参考复核。摘要不同不能证明来源独立。自动查证会解码参考内容，只把被问到的实测项写成「参考复核《海岸》确认有联机」这样的经历。旧依据可在 `explain` 的 `sources.excluded` 核对。可用 `/忘记 参考复核《海岸》确认有联机` 单独移除这条经历，之前的判断会重新生效。只保留一步撤销。仅带走主权重仍可读到复核结论，详细来源和撤销依赖本地历史。之前导出的独立快照不会自动更新。

### 复跑第十一阶段

```powershell
& $py -B -m unittest discover -s tests -v
& $py -B -m experiments.challenge_memory
& $py -B -m experiments.challenge_memory --transfer
& $py -B -m experiments.challenge_memory --choice
& $py -B -m experiments.interpretability
$data = 'state/research/evidence-3d2c8284/inputs'
$digits = Join-Path (Split-Path $py) 'Lib/site-packages/sklearn/datasets/data/digits.csv.gz'
& $py -B -m experiments.challenge_memory --zoo "$data/zoo.data"
foreach ($name in 'active_falsification','early_errors','global_review','counterexample_search') {
    foreach ($suite in 'dev','confirm','replication') {
        & $py -B -m "experiments.$name" --suite $suite
    }
    foreach ($file in "$data/zoo.data","$data/flag.data",$digits) {
        & $py -B -m "experiments.$name" --file $file
    }
}
foreach ($suite in 'bridge','bridge-sparse') {
    & $py -B -m experiments.early_errors --suite $suite
}
foreach ($suite in 'confirm','replication') {
    & $py -B -m experiments.active_falsification --current --suite $suite
}
```

前两次 `challenge_memory` 分别演示同一疑点的两种处理，以及第十阶段的三条答复如何触发复查。`--choice` 交换两件作品的相反线索，检查 ACA 会先问哪一件。`--zoo` 使用已核对的 Zoo 原始文件。外部回归换机时替换本地路径。给 `active_falsification` 的 `--suite` 或 `--file` 命令加 `--current` 可按当前完整策略复查首版实验。研究脚本输出 JSON，实测权重在临时目录自动清理。[试验条件和计分](docs/experiments/active-falsification.md) · [验收与限制](HANDOFF.md#第十一阶段主动证伪与纠错)

## 主动求证

普通学习会话默认不追问。临时启用可直接输入 `/探索` 或 `/探索 《海岸》`。希望 ACA 在启动时就检查已有记忆，用下面的命令。新主体还没线索，先输入一行观察。这个演示用独立临时目录。

```powershell
$demo = Join-Path $env:TEMP ("aca-inquiry-" + [guid]::NewGuid().ToString("N"))
& $py -B main.py --state "$demo/person" chat --learn --offline --active --budget 2
```

按行输入。第一行是一批观察。后面两次短答分别对应 ACA 自己提出的问题。

```text
我喜欢苹果。我观察到《甲》有存档、联机、语音、匹配。我观察到《甲》没有分屏。我观察到《乙》有存档、联机、语音。我观察到《乙》没有匹配、分屏。我观察到《丙》有存档、分屏。我观察到《丙》没有联机、语音、匹配。我观察到《丁》有存档。我观察到《丁》没有联机、语音、匹配、分屏。我观察到《海岸》有存档
/为什么
有
没有
《海岸》有联机、匹配吗？
《海岸》有语音吗？
/停止
我观察到《海岸》没有联机
/探索 《海岸》
/为什么
/复核 有
/停止
/撤销
《海岸》有联机吗？
/退出
```

第一问应为「《海岸》有联机吗？」。四个参照对象中有两个明确肯定、两个明确否定，样本太小，关联未经验证。答「有」后问匹配。换一个新目录，首答改为「没有」就会改问分屏。上面这次复问确认有联机、没有匹配。语音仍未知。后半段故意制造冲突，复核后只恢复联机这一项的判断，撤销后再次显示矛盾。

| 操作 | 作用 |
| --- | --- |
| `/为什么` | 看待答问题的依据。重看同一题不增加问数 |
| `有`、`没有` | 仅答当前属性，也可用 `/答 有` 或 `/答 没有`。跨日重复活动是否为习惯用 `是` 或 `不是` |
| `/复核 有`、`/复核 没有` | 在 `/探索` 模式只用于待复核的冲突。保留两种经历及本次复核。新的相反观察可重新引发冲突 |
| `不知道`、`不确定`、`/跳过` | 跳过这一项，不训练，本轮不再问同一项 |
| `/停止` 或 `/取消` | 暂停求证并解除短答绑定。仍可用完整陈述学习 |
| `/探索` 或 `/探索 《名称》` | 重开一轮，重置预算与跳过项。带名称时只比较该对象 |
| `/问 《海岸》有联机、匹配吗？` | 遇到缺项或矛盾时，优先补查原问题。每次答完复问，已有结论就停止 |

**何时提问。** 启动、学到新经历、得到明确反馈或遇到上述属性问题时，最多给出一问。默认每轮 3 问。`--budget` 取 1 到 32，跳过也占一次。读取不可靠、对象从未出现、找不到可比线索或没有合适问题时会停下。全局属性比较最多 128 个对象、256 种属性。冲突和明确问题可单独处理。用原词陈述，名称及单项属性各限 1 至 32 个汉字、英文字母、数字、间隔号或短横线。不确定、敏感或有歧义的输入还须通过学习会话的检查。

**会话范围。** 短答只绑定当前问题和提问时的权重版本。换话题、退出或权重变化后，请重新 `/探索`。预算、跳过项和待答问题不写入权重，重启后按现有观察重算。开启求证后本次会话的普通输入只在本地处理，暂停也不自动转发。显式 `/GPT` 仍遵守 `--offline`。没有常驻进程。短答按一次更新撤销。

加 `--jsonl` 可看 `inquiry.basis` 中各参照权重、两种答案各自的影响、关联检查及备选问题。回答后看 `recheck`、`goal` 和 `inquiry_stop`。区分性提问的 `reduction_bits` 可为负，表示收到这个答案后对参照对象反而更不确定。预测和分数只用于选问。输出可能包含私人记录。用 `explain "《海岸》有联机吗？" --verify-input "有"` 核对本地短答时，需要指定对应的 `--state` 并保留历史目录。

### 自主查证本地参考

用 `explore` 预览下一问，不会改写记忆。无参数时由 ACA 选对象和问题，`--target 海岸` 只限定对象，`--question` 只查指定问题还缺的项。后两个选项互斥。要自动取得答案并学习，同时提供 `--reviewed` 和 `--source`，可选 `--budget` 限制本次检查次数。参考必须是另一个已经人工审核的主权重或带细节的 `aca-dual-v1` 文件。不要使用当前文件、链接或回滚目录中的副本。

在 PowerShell 7 运行。每次都创建两个独立主体。先预览，再核实鸭嘴兽是否既产卵又哺乳，最后查看来源并撤销。

```powershell
$demo = Join-Path $env:TEMP ("aca-inquiry-" + [guid]::NewGuid().ToString("N"))
$learner = "$demo/learner"
$other = "$demo/reviewed"
"我观察到《鸭嘴兽》有哺乳。", "/退出" | & $py -B main.py --state $learner chat --learn --offline
"我观察到《鸭嘴兽》有产卵、游泳。", "/退出" | & $py -B main.py --state $other chat --learn --offline
$q = "鸭嘴兽既产卵又哺乳吗？"
$plan = & $py -B main.py --state $learner explore --question $q | ConvertFrom-Json
$plan.steps.question
$result = & $py -B main.py --state $learner explore --question $q --reviewed "$other/memory.safetensors" --source 观察簿 | ConvertFrom-Json
$result.steps | Format-Table question,outcome,recheck
$result.goal.result.reason
& $py -B main.py --weights "$learner/memory.safetensors" ask "《鸭嘴兽》有游泳吗？"
$why = & $py -B main.py --state $learner explain "《鸭嘴兽》有产卵吗？" | ConvertFrom-Json
$why.sources.facts.revision | Format-List source,reference_sha256
"/撤销", $q, "/退出" | & $py -B main.py --state $learner chat --learn --offline
```

应只查「《鸭嘴兽》有产卵吗？」。`outcome` 和 `recheck` 均为 `observed`。原问题变为 `observed`，游泳仍为 `unmeasured`。撤销后又缺少产卵。要允许主体自行选问，用同样的 `--reviewed` 和 `--source` 去掉 `--question $q`，主体须有其他可比较的对象。可用下方 `experiments.active_memory` 复现完整自动过程。

**只接纳直接检查。** 每次先按主体已有观察选一项，再查参考文件。参考答未知或冲突时不补写、不当成否定。若本地需要复核冲突或确认个人习惯，交给本人。已取得的明确观察一起训练，重载逐项复问并核对版本后一次发布。`/撤销` 回退整轮。参考本身不变。主权重中的经历以「参考记录显示」开头，可以用 `/忘记 参考记录显示《鸭嘴兽》有产卵` 精确移除。

**来源范围。** 读取参考时进程可以解码其中的完整经历，请只指定允许读取的文件。参考路径和未问的属性不会写入主体。日志保存来源名、文件 SHA-256 和变更摘要。摘要不能验证来源真实可靠，误报也可能被记住。只复制主权重会失去日志和撤销能力。

### 复跑第十阶段

```powershell
& $py -B -m unittest discover -s tests -v
& $py -B -m experiments.active_memory
& $py -B -m experiments.interpretability
foreach ($suite in 'confirm','replication','check','repeat') {
    & $py -B -m experiments.active_inquiry --screen --suite $suite
}
$data = 'state/research/evidence-3d2c8284/inputs'
& $py -B -m experiments.active_platypus "$data/zoo.data"
& $py -B -m experiments.active_inquiry --screen --file "$data/zoo.data"
& $py -B -m experiments.active_inquiry --screen --file "$data/flag.data"
$digits = Join-Path (Split-Path $py) 'Lib/site-packages/sklearn/datasets/data/digits.csv.gz'
& $py -B -m experiments.active_inquiry --screen --file $digits
```

[实验设计与数据来源](docs/experiments/active-inquiry.md) · [实测与失败条件](HANDOFF.md#第十阶段主动求证)。外部回归只读取已核对的原始文件，换机器时替换路径。手写数字只需数据文件。学习会话不依赖 scikit-learn 或 SciPy。`--screen` 评估当前策略并保留首版对照，去掉这个参数可按首版重新计分。控制组中的 `shuffle` 逐列打乱参照，`misled` 故意反转第一次答复。看各条件最后一行的 `summary`。不提问的目标也在分母中。

## 同时查询概括和细节

用新目录建立一个独立主体。日常学习和提问只需主记忆。下面的七条观察是为了演示两种问法而选的示例，换一批对象或属性，相似对象也可能改变。

```powershell
$dir = "state/dual-$([guid]::NewGuid().ToString('N'))"
& $py -B main.py --state $dir chat --learn --offline
```

```text
我观察到《水獭》有毛发、哺乳、游泳。我观察到《海狸》有毛发、哺乳、游泳。我观察到《黑鸭》有羽毛、产卵、游泳。我观察到《白鸭》有羽毛、产卵、游泳。我观察到《鸭嘴兽》有毛发、哺乳、游泳。我观察到《鸭嘴兽》有产卵。我观察到《鸭嘴兽》没有羽毛。
鸭嘴兽整体像什么？
鸭嘴兽既产卵又哺乳吗？
《水獭》有产卵吗？
《鸭嘴兽》有羽毛吗？
/忘记 我观察到《鸭嘴兽》有产卵
鸭嘴兽既产卵又哺乳吗？
鸭嘴兽整体像什么？
/撤销
鸭嘴兽既产卵又哺乳吗？
/退出
```

第一问应同时提到水獭、海狸和三项共同特征，并指出只有鸭嘴兽在这三个对象中有产卵记录。第二问应确认产卵和哺乳。水獭的产卵情况未测，鸭嘴兽的羽毛有明确否定。移除产卵这条经历后，整体相似性仍在，两项能否同时成立变为未知。撤销后恢复确认。

- **记录。** 支持「我观察到《名称》有甲、乙」「我观察到《名称》没有丙」和「我观察到鸭嘴兽既产卵又哺乳」。旧的「我测试了《名称》的甲、乙」「我测试了《名称》确认不支持丙」仍然可用。名称含“有”等分隔词时加书名号。每句至多 16 项，使用顿号。相反的两条观察都会保留，冲突项暂停判断。核对后可写「我复核了《名称》确认没有甲」只修订甲，保留旧记录和乙。也可用 `/忘记` 移除有误的整条经历。
- **概括。** 也可问「《鸭嘴兽》有哪些特点？」。按至少两件对象有记录的肯定属性比较，至少两项相同，交集占并集一半以上（含一半）才列出最相似的对象。并列时都列出。单独出现的属性也会保留。证据不足时只列直接记录。
- **核对。** 可问「《鸭嘴兽》会产卵吗？」或「《鸭嘴兽》有产卵、哺乳吗？」。多项问句要求全部成立。未记录的属性不会从同伴身上补入。词语按原文匹配，暂不自动合并同义词。

### 带到独立文件

沿用上面的 `$dir`。保留主记忆以便继续学习、核对来源和更正。要单文件只读查询时，训练一份新快照。

```powershell
$q = '鸭嘴兽既产卵又哺乳吗？'
$net = "$dir/read/dual.safetensors"
& $py -B main.py --state $dir explain $q
& $py -B main.py --state $dir consolidate-concepts $net --self-supervised --evidence --corroborate --details
& $py -B main.py --concepts $net ask '鸭嘴兽整体像什么？'
& $py -B main.py --concepts $net chat --offline
# 在对话中用 /退出 返回 PowerShell
$r = & $py -B main.py --concepts $net explain $q --intervene --control '《水獭》有游泳吗？' | ConvertFrom-Json
$r.decision.candidates
$r.focus
$r.intervention | ConvertTo-Json -Depth 12
```

主记忆的 `sources.facts` 可核对原来的两条经历。快照中 `history` 为 `unavailable`。用 `--sequence 1` 选择本题第二项“哺乳”，用 `--position 0` 选择该词的首个 UTF-8 字节，`--units` 选择要在副本中屏蔽的连接列。检查 `before`、`changed`、`restored` 的目标和对照分差、读数核对结果及答复。对照题必须指向另一个对象的不同属性。

`--details` 要与 `--self-supervised --evidence` 合用。加上 `--corroborate` 后可对只有一条重复线索的已知对象尝试推测分组，提示归属待核实。问「《名称》可能属于哪几类？」可看已学名单。可用「《新对象》有甲、乙，可能属于哪几类？」试探新对象，单条线索不足。示例的五个对象没有学出可靠的分组，仍可比较整体和核实细节。

新版 `aca-dual-v1` 最多 128 个对象和 256 项不同属性，每个对象最多 64 项肯定记录。对象名和属性名各有 4096 字节的拼写预算，含分隔符与结束标志。少量记录可只导出细节，属性矛盾或复算失败时取消导出。旧快照不能还原已经省去的细节，需要从主记忆另行导出。文件只读，不能覆盖已有目标。**主记忆的更正、遗忘和撤销不会修改已经导出的副本。** 快照可恢复对象名、属性及其对应关系，请按原始记录保护和管理。

### 复跑第九阶段

完整记录演示和留出分类分开运行。前者使用 [UCI Zoo](https://archive.ics.uci.edu/dataset/111/zoo) 中全部对象的属性，后者只向独立读出层提供训练标签。另用 [UCI Flags](https://archive.ics.uci.edu/dataset/40/flags) 的 `flag.data` 和 [UCI MONK’s Problems](https://archive.ics.uci.edu/dataset/70/monk%2Bs%2Bproblems) 的原始 ZIP。前两份文件本机可复用第八阶段输入，其他机器请换成原始数据路径。下例将 MONK’s 压缩包放在系统临时目录中，文件名为 `monks.zip`。

```powershell
& $py -B -m unittest discover -s tests -v
& $py -B -m experiments.interpretability
foreach ($suite in 'smoke','confirm','replication') {
    & $py -B -m experiments.dual_memory --suite $suite
}
$data = 'state/research/evidence-3d2c8284/inputs'
& $py -B -m experiments.dual_platypus "$data/zoo.data"
& $py -B -m experiments.dual_labels "$data/zoo.data"
& $py -B -m experiments.dual_labels "$data/flag.data"
& $py -B -m experiments.dual_labels "$env:TEMP/monks.zip"
```

实验自动分开训练与冷读目录，结束后删除临时权重。`confirm` 核对孤例互换和单线索回归。`replication` 在新主体上比较真实、公共和错配的线索。末行 `summary` 汇总各条件，`known` 中的 `one_group_wrong` 是误归类数。运行成功仅说明实验执行完整。请结合[试验协议](docs/experiments/dual-memory.md)和[命中、错答与限制](HANDOFF.md#第九阶段概括和细节)解读。

## 关联回忆和压缩

用一个新目录试验。下例会生成一份独立的记忆。

```powershell
& $py -B main.py --state state/links-demo chat --learn --offline
```

```text
我喜欢苹果
我喜欢什么？
我喜欢玩什么游戏？
我喜欢玩星际争霸
我喜欢玩什么游戏？
2026-08-01我和小林在西湖跑步。
2026-08-02我和小林在西湖跑步。
2026-08-03我和小林在西湖跑步。
我和阿宁在西湖散步。
我通常和谁跑步？
我在西湖做过什么？
小林和阿宁有什么共同点？
我的昵称是小月
不对，是小海。
/退出
```

- **偏好**　只有苹果时，普通问题答苹果，游戏问题返回未知。后来能答星际争霸，依据是「玩」。这个提示也可能选中「玩沙子」。明确说「我喜欢的游戏是星际争霸」能给出更强的类别依据。否定项可按对象查询，按类别列举时只显示肯定项。旧文件丢失的类别无法从名称补出，重述一次即可补充。
- **关联**　第三天应提示同行人和地点，随后三问依次得到小林、跑步和散步、共同地点西湖。共同地点只能说明两条经历都包含西湖。支持「我和小林去过哪里」「我和谁去过西湖」及「我和小林在西湖玩了《苍穹九号》」等[有限句式](brain/encounters.py)。可用 `/忘记 我和阿宁在西湖散步` 后复问。
- **自主观察**　对同一活动，按有明确日期且记有该项的天数统计。至少三天支持且占比 ≥75% 才报告。相同日期只计一次，同日出现不同人选时这天不给任何人投票。相对日期不计票。首次达到门槛时主动提示，增加相反经历、遗忘或明确停止后会重新判断。规律不会自动变成事实。

**文件兼容性**　v1 和 v2 仍可读写。小型普通记忆可以继续使用 v1，习惯可用 v2。一次实际更新涉及可关联经历、偏好限定或累计原始内容含极性标记达到 1024 字节时进入 `aca-content-v3`。旧经历可用 `/压缩` 手动升级。仅打开旧文件不会修改内容。旧程序不能直接读 v3，需保留旧版时请先复制。主文件不含附加词表、答案、经历表或外部索引。

**容量**　每段仍为 99,331 个参数，四个张量。v3 在有收益时用 zlib 编码训练目标，FP32 训练，经 FP16 舍入后回读验证，保存 FP16，加载时恢复为 FP32。每段内容及关联线索预算 8192 个符号，另计基础字段结束符。每字段或线索每段最多 4096 个符号（含结束符），展开后每字段每段最多 32,768 字节。单条不切分，最多 4094 个 UTF-8 字节。最多 32 段，未验满载。`--jsonl` 返回 `raw_symbols`、`encoded_symbols`、`cues`、段数 `pages`、复用段数 `reused` 和总训练步数 `steps`。主文件变小不等于运行内存、日志或训练时间等比例减少。

## 解释回忆和拒答

执行上面的对话后，运行以下命令。日常默认主体可省去 `--state state/links-demo`，也可改用 `--weights 路径` 指向单个文件。

```powershell
$r = & $py -B main.py --state state/links-demo explain "小林和阿宁有什么共同点？" | ConvertFrom-Json
$r.decision
$r.sources.facts
$r.sequences | Select-Object page,key,encoding,stop,decoded,verified_evidence
$r.focus | Select-Object page,key,position,first,second,margin,reconstructed,error,tolerance
$r.focus.neurons | Sort-Object contribution -Descending | Select-Object -First 5
& $py -B main.py --state state/links-demo explain "我的生日是什么？"
& $py -B main.py --state state/links-demo explain "我的昵称是什么？" --verify-input "不对，是小海。"
$trial = & $py -B main.py --state state/links-demo explain "我的昵称是什么？" --intervene --control "我喜欢什么？" --units 0 | ConvertFrom-Json
$trial.intervention | ConvertTo-Json -Depth 10
```

- **判定与数值**　`decision` 给出匹配和停止原因。规则先拦截时没有神经元记录。`sequences` 按实际调用顺序列出字段、段、符号和概率。用 `--sequence 0 --position 1` 选取实际执行过的符号，均从 0 开始。未指定时优先定位到命中的线索或值。位置指编码符号。`signed_utf8` 的 256/257 表示肯定/否定，258 结束。`zlib` 只能整段解码，`cue_positions_le16` 用两个小端字节指向段内经历序号。解码内容另列，不能把压缩字节或神经元当成一个词的含义。
- **复算**　`focus` 的 `margin` 是该位置首选和次选的原始分数差。192 项 `activation × (first_weight − second_weight)` 之和加偏置差，须在 `0.0001 + 0.00001 × |margin|` 内复现它。每个符号概率至少 0.85，还要通过解码和规则校验才能作答。单个分差不能代表整句可信度。
- **来源**　`decoded_only` 只能说明当前参数能读出该内容。`local_record` 表示最近匹配的规范化内容摘要和权重版本链可核对。`excluded` 列出类别拒答时排除的偏好。新版写入另存整行去首尾空白后的摘要，`--verify-input` 需自行提供含标点的原句。最近一次属性更正有匹配备份时可核对前值。日志缺失、旧记录无摘要或链断裂时无法还原原话和训练过程。日志未独立签名，短内容摘要可以被猜测。解释会显示所读字段的其他内容，命令行也可能保留输入，请勿公开个人报告。
- **干预**　`--intervene` 必须配合另一个字段或线索的 `--control`。`--units 0 7` 屏蔽指定段中两个隐藏单元的全部输出连接。省略编号时按正贡献从高到低选择，尝试翻转原候选分差。仅更改内存副本。`before / changed / restored` 比较固定候选的 `fixed_margin`、实际首选和整题答案，对照也可能受影响。程序核对恢复结果和原文件 SHA-256，不会保存副本。

以下实验用临时主体，自动清理。`associative_memory` 比较同内容 v2 和 v3，检查单文件重载、撤销和屏蔽人名线索。`interpretability` 覆盖苹果反例、明确游戏、留出、去线索、更正、跨经历关联、分差复算与干预。查看 `category_generalization` 和 `non_game_sand_returned`，程序正常结束也不表示已经学会概念。

```powershell
& $py -B -m experiments.associative_memory --seed 33
& $py -B -m experiments.associative_memory --mode links --seed 1212
& $py -B -m experiments.interpretability
& $py -B -m unittest discover -s tests -q
```

## 从经历归纳同类

在新的临时主体里运行。下面的内容是合成例子。用自己的权重时只问问题即可，示例陈述会真的写入当前文件。

```powershell
& $py -B main.py --state state/group-demo chat --learn --offline
```

```text
我测试了《星岚》的存档、组队、匹配。
我测试了《北辰》的存档、组队、匹配。
我测试了《青峰》的存档、组队、联机。
我测试了《云岛》的存档、组队、联机。
我测试了《午后》的字幕、配音。
我测试了《晨光》的字幕、配音。
我测试了《日落》的字幕、配音。
我测试过的作品可以怎么分组？
《海岸》有匹配、联机，可能属于哪一类？
我还喜欢海岸吗？
我喜欢的游戏是星岚。我喜欢的游戏是青峰。
《海岸》有匹配、联机，可能属于哪一类？
《海岸》有匹配、配音，可能属于哪一类？
我喜欢海岸。我测试了《海岸》的联机、匹配。
我喜欢的作品里，哪些可能是游戏？
我喜欢什么游戏？
/退出
```

1. **发现分组。** 前七件作品分为两组，一组都有存档和组队，另一组都有字幕和配音。两组都没有名字。匹配和联机从未出现在同一件作品上，第一次问《海岸》仍能找出前四件同类作品。问句中的功能仅作假设，询问是否喜欢海岸仍应答未知。
2. **给组命名。** 两条明确的游戏偏好让第一组获得候选名称「游戏」。把联机换成配音，证据跨组，此时应拒答。只有一条明确类别、类别相互冲突或只说过「玩」时，仍可列出同类，组名保持未知。
3. **区分推测和回忆。** 最后两问分别得到推测的海岸、明确说过的星岚和青峰。推测只考察喜欢、有功能经历且尚无明确类别的作品，一次排除所有这些候选再分组。直接回忆仍保留[原来的措辞提示](#关联回忆和压缩)。用 `/忘记 我测试了《海岸》的联机、匹配` 可移除相应依据，`/撤销` 恢复上一步。

[问句与经历提取](brain/concept_queries.py)只识别「我测试了《名称》的甲、乙」和「我完成了《名称》的甲、乙」这样的个人经历。每次可列 1 至 16 项，名称及各项限 1 至 32 个汉字、英文字母、数字、间隔号或连字符。沿用原有的个人陈述筛选。同作品跨行合并，重复项只计一次。供分组的任何作品超过 64 项时停止推断。只有一个完全相同的功能组合、没有对照的样本不足以分组。

```powershell
$r = & $py -B main.py --state state/group-demo explain "《海岸》和哪些作品可能是同一类？" | ConvertFrom-Json
$r.decision.induction.groups
$r.decision.induction.targets.海岸 | ConvertTo-Json -Depth 6
$r.sources.facts | Select-Object value,origin,qualifier_origin
& $py -B -m unittest discover -s tests -p test_concepts.py -v
& $py -B -m experiments.concept_transfer
```

**复算。** `decision.induction` 中的 `training` 不含待测作品。`support` 为有该功能的作品数，`links` 列出被保留的功能对及共同出现次数，`ambiguous` 为跨组停用的功能。`targets` 中的 `coverage` 表示命中项占题中不同功能的比例，`score` 表示命中项在该组的平均出现频率。示例中两项各见于四件作品中的两件，覆盖率为 1，得分为 (2 + 2) / (4 × 2) = 0.5。该分数不表示答对概率。`anchors` 列出命名依据，`stop` 说明停止原因。[神经元分差](#解释回忆和拒答)解释的是记忆符号解码。

[复现实验](experiments/concept_transfer.py)在临时目录训练，仅复制主文件到独立目录评估。每个种子输出一行 JSON。`controlled_checks` 核对无标签分组、新组合、冲突、移交经历、打乱共现、更换类名及共享单项功能等对照，未通过时退出码为 1。另看 `overlap` 和 `two_shared_features`，后者是单独报告的压力测试，当前为假。退出码为 0 不代表通过该项或已形成抽象概念。[实验结果和限制](HANDOFF.md#第五阶段从经历归纳同类)

## 概念分层与参数巩固

以下示例使用 [同一套合成经历](tests/test_hierarchy.py)。用新的主体目录做实验，示例陈述会写入这个主体。想用已有记忆时可直接从导出开始。

```powershell
& $py -B main.py --state state/tree-demo chat --learn --offline
```

```text
我测试了《北辰》的登录、收藏、存档、组队、匹配。我测试了《星岚》的登录、收藏、存档、组队、匹配。我测试了《浮桥》的登录、收藏、存档、组队、联机。我测试了《苍山》的登录、收藏、存档、组队、联机。
我完成了《晨光》的登录、收藏、字幕、配音。我完成了《日落》的登录、收藏、字幕、配音。我完成了《晴空》的登录、收藏、字幕、配音。我完成了《晚风》的登录、收藏、字幕、配音。
我测试了《川流》的导航、离线。我测试了《林间》的导航、离线。我测试了《清泉》的导航、离线。
我测试过的作品可以怎么分层？
《海岸》有匹配、联机，可能属于哪个大类和小类？
《海岸》有登录、收藏，可能属于哪个大类和小类？
《海岸》有联机、配音，可能属于哪个大类和小类？
/退出
```

前八件作品共同支持「登录、收藏」，其中四件支持「存档、组队」，另四件支持「字幕、配音」。后三件提供对照。**匹配和联机没有在同一件作品上出现。** 问《海岸》的第一题会先列出八件作品，再缩小到北辰、星岚、浮桥、苍山。第二题只列八件。第三题因两个子类冲突而答未知。「我测试过的作品可以怎么分组？」仍走[旧的平面分组](#从经历归纳同类)。

### 导出和单文件提问

```powershell
$file = 'state/tree-read/v1.safetensors'
$q = '《海岸》有匹配、联机，可能属于哪个大类和小类？'
& $py -B main.py --state state/tree-demo consolidate-concepts $file
& $py -B main.py --concepts $file ask $q
& $py -B main.py --concepts $file chat --offline
```

在只读会话中重复三道《海岸》的题，用 `/退出` 结束。`ask` 输出 JSON，`findings[0].path` 从大类到小类列出各层所有作品。旧的「可能属于哪一类」在此入口也按层级输出。必须明确提供**新作品名和功能**。训练作品不能用来冒充新题。重建总览、核对某件旧作品或追溯来源，要回到原记忆。原记忆支持「《北辰》可能属于哪一层？」这样的留一查询，排除北辰后重新分组，证据不足也可能拒答。

- **输入**　[训练器](brain/concept_training.py)从 `--state` 下的 `memory.safetensors` 或 `--weights` 指定的主文件读出肯定经历。沿用[作品和功能拼写规则](#从经历归纳同类)，无同义词归一化。最多 128 件作品、每件 64 项、全体 1024 项不同功能。作品名编码总计最多 4096 个 UTF-8 字节位置，含分隔和结束。统计归纳允许多棵树，最多六层。缺少足够对照时不会强行分组。
- **输出**　`consolidate-concepts` 在 CPU 上训练，默认上限 180 步。打印源文件与快照的 SHA-256、格式、作品数、节点数、使用和忽略的功能数、训练步数、隐藏宽度、参数变化量和大小。只写新的 `aca-concepts-v1` 文件。候选必须完整回读，文件系统需支持同目录的硬链接。原件不改动。若拟合不足可在末尾加 `--steps 360` 重试，仍须通过同样检查。
- **更新与回退**　快照离线只读，不使用 GPT 或 `--learn`。主记忆的新增、纠正、遗忘及撤销不会修改已导出的文件。重新导出到 `v2.safetensors` 并改用新路径，回退时指定旧文件。快照能读回作品名和归纳关系，仍须按个人数据管理。希望彻底移除某条信息时也需处理旧副本。

### 核对结论和连接

```powershell
$other = '《山口》有导航、离线，可能属于哪一层？'
$raw = & $py -B main.py --state state/tree-demo explain $q | ConvertFrom-Json
$raw.decision.induction.splits
$raw.sources.facts | Select-Object value,origin
$r = & $py -B main.py --concepts $file explain $q --intervene --control $other | ConvertFrom-Json
$r.decision.checks
$r.decision.levels
$r.focus | Select-Object feature,level,title,first_logit,second_logit,margin,reconstructed,error,tolerance
$r.focus.neurons | Sort-Object contribution -Descending | Select-Object -First 5
$r.intervention | ConvertTo-Json -Depth 12
& $py -B main.py --concepts $file explain $q --intervene --control $other --units 0
& $py -B main.py --concepts $file explain '《海岸》有联机、配音，可能属于哪个大类和小类？'
```

原记忆的 `decision.induction` 显示参与分组的作品、功能支持数、候选切分、各层投票和停止原因。原始网络的分差解释经历解码。[概念解释](brain/concept_explanation.py)的 `decision.spelling` 显示作品名读出，符号 0 分隔、256 结束。`checks` 是逐功能校验，`votes` 是成员预测，`levels` 是组合判断，`stop` 指明停止位置。`sources.history` 为 `unavailable`，快照无法核对原句或修订历史。

用 `--sequence` 指定排序去重后的功能编号。`--position` 对已识别功能为 (层号 − 1) × 作品总数 + 排序后的作品编号，对陌生功能为校验位编号。除层号外编号从 0 开始。分差按[同样的公式及容差](#解释回忆和拒答)复算，按实际宽度列出单元。`--intervene` 仅在副本中屏蔽当前输出层指定列，对照需使用互不重叠的功能。`fixed_margin` 固定干预前的候选顺序，变成负数表示两者次序翻转。另查完整答案与恢复结果。

### 复跑第六阶段

```powershell
& $py -B -m unittest discover -s tests -v
& $py -B -m experiments.concept_transfer
& $py -B -m experiments.concept_hierarchy --suite regression
& $py -B -m experiments.concept_hierarchy --suite dev
& $py -B -m experiments.concept_hierarchy --suite confirm
& $py -B -m experiments.concept_stress --suite dev
& $py -B -m experiments.concept_stress --suite check
& $py -B -m experiments.latent_hierarchy
```

实验只用本地临时主体，每行输出一条 JSON。[层级实验](experiments/concept_hierarchy.py)分别给出原归纳、隔离进程的快照读出、完整路径一致数和失败类型。核心判据失败时返回 1。[缺失实验](experiments/concept_stress.py)查看 `wrong`、`refused`、`first_mask.published` 和 `agreement`。[自监督实验](experiments/latent_hierarchy.py)独立训练，`both_orders` 给出改变上层关系前后同题都排对的数量。后两项为测量，退出码 0 不表示全部成功。另参见[实验协议](docs/experiments/concept-hierarchy.md)、[原有回归命令](#解释回忆和拒答)及[首次实测与局限](HANDOFF.md#第六阶段概念层级与参数巩固)。

<details>
<summary>单独复跑缺失实验中 66009 的事后诊断</summary>

用同一个主体和固定掩码，先按默认上限训练。失败时只增加步数，复验仍需通过。此处直接用脚本调用导出函数。首次测量的成绩单独保留。

```powershell
@'
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import torch
from brain.concept_training import consolidate_concepts
from experiments.concept_cases import regression
from experiments.concept_cold import cold_answers
from experiments.concept_hierarchy import score
from experiments.concept_transfer import train

torch.set_num_threads(1)
rows, tests, _ = regression(66009, 3)
rng = Random(6600900)
rows = {k: {f for f in sorted(v) if rng.random() >= 0.2} for k, v in rows.items()}
held = [q for q in tests if q.kind == 'fine']
with TemporaryDirectory() as temp:
    source, target = Path(temp)/'train'/'memory', Path(temp)/'read'/'snapshot'
    train(source, Random(66009), rows)
    for steps in (180, 360):
        try:
            consolidate_concepts(source, target, steps=steps)
        except ValueError as error:
            print(steps, error)
            continue
        print(steps, score(held, cold_answers(target, [q.text() for q in held])))
        break
'@ | & $py -B -
```

</details>

## 从经历直接学习概念

使用[上方十一件作品的示例](#概念分层与参数巩固)。前三行经历写入 `state/tree-demo` 后即可退出，不必先问分组题。为新模型指定空闲路径。

```powershell
$net = 'state/experience-read/v1.safetensors'
$q = '《海岸》有匹配、联机，可能属于哪个大类和小类？'
$bad = '《海岸》有联机、配音，可能属于哪个大类和小类？'
$other = '《山口》有导航、离线，可能属于哪一层？'
& $py -B main.py --state state/tree-demo consolidate-concepts $net --self-supervised
& $py -B main.py --concepts $net ask $q
& $py -B main.py --concepts $net ask '《海岸》有登录、收藏，可能属于哪个大类和小类？'
& $py -B main.py --concepts $net ask $bad
& $py -B main.py --concepts $net chat --offline
```

第一问返回八件作品的大类与四件作品的小类，第二问只答八件，第三问拒答。在只读会话中用 `/退出` 结束。原记忆可改用 `--weights 路径`。移除 `--self-supervised` 仍使用第六阶段的统计分组训练。两种快照均由 `--concepts` 自动识别，不改变日常会话。

- **输入**　只使用肯定的「我测试了」「我完成了」经历。作品和功能使用[原有拼写规则](#从经历归纳同类)。4–128 件作品，每件最多 64 项功能。至少两项功能在不同作品中重复，重复功能最多 256 项。作品名合计不超过 4096 个 UTF-8 字节位置，含分隔和结束。单句和提问至多 16 项功能。不会识别同义词。
- **发布**　单线程 CPU，六种初始化，默认每次主优化 180 步。报告中的 `gain` 表示从重建观测中节省的代价，`units` 是保留的隐单元数，两者都不能作为类别数或答题准确率。候选没有取得正收益，或名称、功能校验、量化复验失败时取消导出。只创建新文件，需要同目录硬链接。主记忆、历史和旧快照不会改动。源和新文件的 SHA-256 在输出中，可随版本记录。
- **使用边界**　`aca-experience-v1` 只回答附带功能的新作品问题。结果是推测，保留在 `findings[0].path`，不写入记忆。至少两项不同的功能须被识别，已识别项须过半。冲突由相容性分判断。缺失较多时可能答错、漏掉上层或拒答。该文件可读出作品名及推测关系，应按个人数据管理。更新、遗忘或撤销后另行导出，回退可换回旧文件。彻底移除信息时须同时处理旧副本。

记录不完整时，可另选路径试用再优化。它取前三个候选，额外更新至多 75 步，再按原得分择优。输出的 `initial_gain` 与 `gain` 分别是两次选择的最佳得分。只有后者更高时才采用新候选。这个过程不读取题目或答案，不能保证填补所有漏记。

```powershell
$next = 'state/experience-read/refined.safetensors'
& $py -B main.py --state state/tree-demo consolidate-concepts $next --self-supervised --refine
& $py -B main.py --concepts $next ask $q
```

### 查看一次作答与拒答

```powershell
$yes = & $py -B main.py --concepts $net explain $q --intervene --control $other | ConvertFrom-Json
$no = & $py -B main.py --concepts $net explain $bad --intervene --control $other | ConvertFrom-Json
$yes.decision.checks
$yes.projections
$no.decision.stop
$no.focus | Select-Object left,right,score,first_logit,second_logit,margin,reconstructed,error
$no.focus.neurons | Sort-Object contribution -Descending | Select-Object -First 5
$yes.intervention | ConvertTo-Json -Depth 12
& $py -B main.py --concepts $net explain $q --intervene --units 0 --control $other
```

`decision.pairs` 记录功能对分值。默认取最低的一对，`--sequence` 可指定从零起算的编号。`projections` 给出方向和成员分差，`--position` 可指定已排序的作品位置。干预仅改副本的相容性连接，无关题须使用不同功能。比较 `before`、`changed`、`restored` 的原候选分差和完整答案。`insufficient_cues` 表示线索不足，`incompatible` 表示相容分未过零。只有快照时 `sources.history` 为 `unavailable`，核对原文、更正和关联请用[原记忆解释](#解释回忆和拒答)。

### 复跑第七阶段

```powershell
& $py -B -m unittest discover -s tests -p 'test_experience*.py' -v
& $py -B -m experiments.experience_learning --suite smoke
& $py -B -m experiments.experience_learning --suite regression
& $py -B -m experiments.experience_learning --suite dev
& $py -B -m experiments.experience_learning --suite confirm
& $py -B -m experiments.experience_learning --suite stress
& $py -B -m experiments.experience_learning --suite replication
& $py -B -m experiments.experience_learning --suite replication --refine
& $py -B -m experiments.experience_context --suite check
```

`experience_context` 是需要原始观测的附加对照，不影响 `--concepts` 的回答。按[补充检查](docs/experiments/experience-learning.md#补充的拒答与先验检查)分别核对被拦下的正确、误答与冲突题。

两次 `replication` 运行应逐个种子和处理条件核对 `observations_sha256` 一致。每行 JSON 对应一个主体，最后一行汇总。`scheduled` 是拟测数量，`cold` 是成功发布后在独立进程中读出的实际次数。`no_structure` 没有可读网络，`unpublished` 是发布错误。查看 `results` 中的 `exact`、`wrong`、`refused` 以及 `critic_rejected`。同一答案可能在多项对照中重复。计分与首次结果见[冻结协议](docs/experiments/experience-learning.md)和[交接](HANDOFF.md#第七阶段从经历学习边界层级和拒答)。

可选的[外部材料](https://archive.ics.uci.edu/dataset/111/zoo)只在获取时需要网络。解压后也可直接执行 `& $py -B -m experiments.experience_external 路径/zoo.data`。追加 `--refine` 可复跑事后的再优化。以下做法只在临时目录写一份原始数据，脚本会核对摘要。

```powershell
@'
import io, pathlib, subprocess, sys, tempfile, urllib.request, zipfile
url = "https://archive.ics.uci.edu/static/public/111/zoo.zip"
with tempfile.TemporaryDirectory() as tmp, urllib.request.urlopen(url, timeout=30) as response:
    path = pathlib.Path(tmp) / "zoo.data"
    with zipfile.ZipFile(io.BytesIO(response.read())) as archive:
        path.write_bytes(archive.read("zoo.data"))
    subprocess.run([sys.executable, "-B", "-m", "experiments.experience_external", str(path)], check=True)
'@ | & $py -B -
```

## 区分证据与学习多重归属

第八阶段沿用[独立记忆](#对话中持续学习)。新入口可学习交叉的成员名单，允许同一件作品同时出现在几份名单中。[实验方案](docs/experiments/evidence-learning.md) · [实测和失败样例](HANDOFF.md#第八阶段证据与多重归属)

### 直接试用这次保留的演示

仅本机有 `state/research/evidence-3d2c8284/`。这个目录按要求保留在 Git 之外，包含原始测评输出、输入、主记忆、来源和概念快照。以下命令只读。其他副本可从[自行生成](#自行生成一份证据快照)开始。

```powershell
$dir = 'state/research/evidence-3d2c8284'
$net = "$dir/demo/evidence-read/checked.safetensors"
$yes = '《海岸》有联机、匹配、配音、字幕，可能属于哪几类？'
$unknown = '《海岸》有配音、导航，可能属于哪几类？'
$no = '《海岸》有联机、导航，可能属于哪几类？'
$control = '《远山》有定位、地图，可能属于哪几类？'
$known = '《潮汐》可能属于哪几类？'
@($known, $yes, $unknown, $no, $control, '/退出') | & $py -B main.py --concepts $net chat --offline
```

先问已学作品《潮汐》，能读出两份同伴名单且不含自己。新作品《海岸》的第一题给出两份各六件的名单，都含《潮汐》和《灯塔》。第二题证据不足。第三题有双向检查，推测互斥。最后的对照只属于一组。

```powershell
foreach ($stage in '0-untested','1-one-way','2-both','3-witness') {
    $path = "$dir/demo/progression/$stage/network.safetensors"
    $answer = & $py -B main.py --concepts $path ask $no | ConvertFrom-Json
    "$stage  $($answer.evidence_state)  $($answer.reason)"
}
```

不做检查、只查一个方向、双向检查、再补一件共存作品。预期依次为 `insufficient`、`insufficient`、`exclusive`、`supported`。最后可确认线索有共存依据，仍不足以从两项不同类别的线索确定完整名单。

### 自行生成一份证据快照

从未用过的状态目录开始。学习会话只写入示例，随后从主权重导出一份全新的只读文件。重做时更换目录，避免向同一主体重复追加经历。

```powershell
$a = '北辰','星岚','浮桥','青石'
$b = '晚霞','晴空','暮色','秋叶'
$c = '溪流','山径','林间','白沙'
$ab = '潮汐','灯塔'
$first = '联机、匹配、组队、排行'
$second = '配音、剪辑、字幕、调色'
$lines = @(
    $a | ForEach-Object { "我测试了《$_》的$first" }
    $b | ForEach-Object { "我测试了《$_》的$second" }
    $c | ForEach-Object { "我测试了《$_》的导航、离线、定位、地图" }
    $ab | ForEach-Object { "我测试了《$_》的$first、$second" }
    $a | ForEach-Object { "我测试了《$_》确认不支持导航、离线" }
    $c | ForEach-Object { "我测试了《$_》确认不支持联机、匹配" }
)
$demo = Join-Path 'state' ('evidence-' + [guid]::NewGuid().ToString('N'))
$train = Join-Path $demo 'memory'
$net = Join-Path $demo 'read/checked.safetensors'
@(($lines -join '。'), '/退出') | & $py -B main.py --state $train chat --learn --offline --jsonl
& $py -B main.py --state $train consolidate-concepts $net --self-supervised --evidence --corroborate
& $py -B main.py --concepts $net chat --offline
```

- **记录。** 用「我测试了《作品》的甲、乙」或「我完成了《作品》的甲、乙」表示观察到功能。「我测试了《作品》确认不支持乙、丙」才算明确的缺失。没提、没测、否定整条经历都不会增加反证。相同作品上的重复检查只算一次。自相矛盾的记录会阻止发布，先在原主体核对。[拼写、容量和发布限制](#从经历直接学习概念)沿用第七阶段，只有重复出现在至少两件作品上的功能才进入词表。
- **选择。** `--evidence` 和 `--refine` 二选一，均需 `--self-supervised`。省去 `--corroborate` 可重跑首轮。加上它会复核成员和反证，`pre_recovery_gain` 是重估成员前的收益，`pruned_counters` 统计被屏蔽的强反证连接。`checked_absences` 是进入训练的作品与功能检查数，`unused_checks` 是缺少可用作品或功能的检查数。没有可复用类别时可能导出 `evidence_only=true` 的零单元快照，仍能回答直接共存和检查问题。
- **判定。** `ask` 输出 JSON。`evidence_state` 说明功能对有共存依据、尚不能判断或有互斥依据。一个实际共存例优先于反证。双向反证强才可能判互斥。看到 `mixed_evidence` 表示两类依据有分歧。`supported` 也可能没有成员名单，每类至少需要两条不同的可靠线索，多份名单还须有共同成员。已学作品只问「《名称》可能属于哪几类？」或「《名称》可能属于哪些类别？」，结果不含目标本身，也不参与新作品评估。
- **保留和回退。** 主记忆在 `$train/memory.safetensors`，旁边的 `.history/changes.jsonl` 保存来源、时间和版本摘要。`aca-evidence-v1` 的概念文件独立保存参数，离线读出不访问主记忆或 SQLite。更新主记忆后另行导出，回退可重新选择旧文件。单个概念文件没有原文、日期、训练选项或历史，`sources.history` 会标记 `unavailable`。保留训练报告中的摘要和选项便于核对。权重和日志都可能含个人信息。

### 解释证据与复现例外

使用上面的 `$net` 与题目变量。`--sequence` 选择 `decision.pairs` 中从零起算的功能对。`--position` 选择成员投影中按名称排序的作品位置。无候选时查看 `decision.stop`。干预必须提供另一道无共同功能并执行过证据判断的问题，只改变内存副本。

```powershell
$r = & $py -B main.py --concepts $net explain $yes --intervene --control $control | ConvertFrom-Json
$r.decision.pairs | Format-Table left,right,state,basis,support,counter
$r.focus | Select-Object head,left,right,score,threshold,margin,reconstructed,error
$r.projections | Select-Object cue,title,membership
$r.intervention | ConvertTo-Json -Depth 12
& $py -B main.py --concepts $net explain $no --intervene --control $control
```

核对本机演示的原始经历。`我做过什么` 查询个人经历，`我们做过什么` 查询共同经历。这里的 22 条都是个人经历。`--verify-input` 使用当时写入的整行。

```powershell
$source = "$dir/demo/evidence-demo/memory.safetensors"
$line = Get-Content -Raw -Encoding utf8 "$dir/demo/experience.txt"
$x = & $py -B main.py --weights $source explain '我做过什么？' --verify-input $line | ConvertFrom-Json
$x.sources.facts | Group-Object origin,input_matches
```

在 [Zoo 反例](experiments/evidence_exception.py)中，第一份网络从 79 条记录推测产卵与哺乳互斥。只追加「我测试了《鸭嘴兽》的产卵、哺乳」，第二份就能回答有共存依据。此时没有可靠的分类名单。屏蔽共存连接后会重现误判，恢复后复原。

```powershell
$q = '《新物种》有产卵、哺乳，可能属于哪几类？'
$z = "$dir/demo/platypus"
& $py -B main.py --concepts "$z/before/read/network.safetensors" ask $q
& $py -B main.py --concepts "$z/after/read/network.safetensors" ask $q
$r = & $py -B main.py --concepts "$z/after/read/network.safetensors" explain $q --intervene --control '《另一物种》有16594206、22645877，可能属于哪几类？' | ConvertFrom-Json
$r.intervention | ConvertTo-Json -Depth 12
```

### 复跑第八阶段

```powershell
& $py -B -m unittest discover -s tests -p 'test_evidence*.py' -v
& $py -B -m experiments.evidence_learning --suite smoke
foreach ($suite in 'confirm','stress','replication') {
    & $py -B -m experiments.evidence_learning --suite $suite
    & $py -B -m experiments.evidence_learning --suite $suite --corroborate
}
```

本机数据在 `$dir/inputs`。其他机器可从 [UCI Zoo](https://archive.ics.uci.edu/dataset/111/zoo) 和 [UCI Flags](https://archive.ics.uci.edu/dataset/40/flags) 下载并解压原始文件，替换 `$data`。脚本会核对原始摘要。`evidence_flags` 一次运行比较两种方法。`evidence_labels` 单独使用外部标签，不参与实际问答。

```powershell
$data = "$dir/inputs"
& $py -B -m experiments.evidence_external "$data/zoo.data"
& $py -B -m experiments.evidence_external "$data/zoo.data" --corroborate
& $py -B -m experiments.evidence_flags "$data/flag.data"
& $py -B -m experiments.evidence_labels "$data/zoo.data"
& $py -B -m experiments.evidence_labels "$data/flag.data"
& $py -B -m experiments.evidence_exception "$data/zoo.data" 'state/platypus-new'
```

最后一项会保留两轮权重和来源，要求输出目录不存在。其他评估各用独立临时训练和冷读目录，每行 JSON 报一组结果，末行汇总。比较方法时按种子、折和处理条件核对 `observations_sha256` 与 `checks_sha256`。`scheduled` 是安排的题数，`cold` 是实际冷读数。未发布不能算拒答。需要另外保留输出时，在命令后追加 `1> 新文件.out 2> 新文件.err`。

## 习惯与长期经历

继续用上面的 `chat --learn`。以下示例用独立目录，避免写入日常记忆。用全新的目录运行一次。

```powershell
& $py -B main.py --state state/habit-demo chat --learn --offline
```

```text
我习惯睡前读书。
2026-12-01我早上跑步。
2026-12-03我早上跑步。
2026-12-05我早上跑步。
我有哪些习惯？
我每天早上跑步。
我不再跑步了。
我还每天早上跑步吗？
我最近两次做了什么？
我有哪些关于跑步的经历？
/退出
```

- **习惯**　第一次提问应列出睡前读书，以及三个不同日期的早上跑步。后者标为「重复活动」，查询时临时计算，不会写成新的事实。只根据记录过的日期判断，重复同一天只计一次。「昨天」等相对时间可作为经历，不能单独支持这个判断。日期由用户提供，程序不核实事情是否发生。
- **更正与遗忘**　明确说「我每天早上跑步」后可直接问是否还保持该习惯。说「我不再跑步了」会停用自己各时段的跑步习惯，保留读书和其他人的活动。`/忘记 我的习惯` 清除自述及否定记录，已有经历仍可显示为重复活动。用 `/忘记 2026-12-01我早上跑步` 移除匹配经历。与之前一样，`/撤销` 只保留一步。
- **查经历**　「第一次」「上上次」「最近两次」按写入顺序选取。最近可问一到五次。「关于跑步」按文字片段筛选。更换「我」「我们」「你」会切换主体。[识别规则](brain/routines.py)只覆盖部分中文句式与活动，多种同义说法可能被分别处理。

单独复制主文件即可回忆和继续学习。新版分段实验使用当前的[压缩和兼容策略](#关联回忆和压缩)，历史对照的数字见[第三阶段结果](HANDOFF.md#第三阶段习惯与长期经历)。

```powershell
& $py -B -m unittest discover -s tests -p test_long_memory.py -v
& $py -B -m experiments.portable_capacity --mode stream
& $py -B -m experiments.portable_capacity --mode all --counts 300 480 660 900
& $py -B -m experiments.portable_capacity --mode all --counts 660 --seed 1212
```

[实验入口](experiments/portable_capacity.py)仅用临时主体。`stream` 逐轮在新加载的权重上核对有效值、顺序、极性及空字段。`all` 依次比较原宽度、两倍隐藏层宽度和按需分段。`exact_active` 表示完整恢复的非空字段数，`empty_errors` 是未正确解码为空的字段数。固定宽度对照可以失败，查看每行 `exact`。分段或连续写入校验失败会中止并返回非零退出码。

## 纯记忆模式

以下是保留来源和原文的训练方式。使用含 PyTorch、NumPy 和 safetensors 的 Python，无需下载 Qwen。`--memory-only` 默认使用 `state/personal`，不会打开原来的 `state` 主体。用 `--state` 可指定独立的训练目录。

### 记录与巩固

以下示例单独使用演示目录。在自己的主体中训练时，请替换路径和示例内容。

```powershell
$py = 'D:\tool\hunyuan3d\Hunyuan3D2_WinPortable\python_standalone\python.exe'
$training = 'state/content-demo'
$weights = 'state/portable/v1.safetensors'
& $py -B main.py --memory-only --state $training chat --offline
```

```text
我喜欢星际争霸。
今天我和你一起调试了记忆系统。
意大利的首都是罗马。
我喜欢什么游戏？
我们上次做了什么？
/退出
```

前两条带来源写入，第三条忽略。去掉 `--offline` 后，普通问题与显式 `/GPT` 交给本机 Codex，只有当前问题会被送出。自动分流采用有限的规则，私密内容用 `/问` 强制留在本地，或全程离线。外部答复不写入记忆。记忆服务不会自动读取本程序之外的对话。

```powershell
& $py -B main.py --memory-only --state $training consolidate
& $py -B main.py --memory-only --state $training export-weights $weights
```

确认巩固状态为 `promoted`，或 `unchanged` 且已有内容版本。导出只取当前已通过验证的版本，并输出版本号、文件路径、字节数和 SHA-256。目标必须是新文件，更新时请换用 `v2.safetensors` 等新路径。导出的个人记忆可被读出，请按原始记录的隐私级别保管。

### 只凭权重回忆

下面的命令可在新进程使用。只需程序、运行依赖和这一个权重文件，不要附带训练目录。按示例写入后，前两条应分别答出「星际争霸」和「今天我和你一起调试了记忆系统」。未记录的生日返回 `unknown`。

```powershell
& $py -B main.py --weights $weights ask "我喜欢什么？"
& $py -B main.py --weights $weights ask "我们上次做了什么？"
& $py -B main.py --weights $weights ask "我的生日是什么？"
& $py -B main.py --weights $weights chat --offline
```

`--weights` 在打开数据库之前进入[独立读出](brain/weights.py)。`ask` 和 `semantic` 只查询模型，`chat` 默认只读，可选本机 Codex。导出后的文件不会自动同步原主体的修订。在原主体记录后可重新巩固并导出，也可以在副本上开启[独立持续学习](#对话中持续学习)。两条路线独立更新。断库验证使用临时主体，无需删除自己的数据。

```powershell
& $py -B -m unittest discover -s tests -p test_content.py -v
```

[回归测试](tests/test_content.py)在移除临时训练目录后启动隔离解释器，禁止连接数据库、联网或启动外部进程，并核对随机内容、输出层清零、冲突时间线和错误版本保护。

### 训练范围和兼容性

- [个人记忆的范围](brain/personal.py)包括有明确主体的偏好、姓名、昵称、生日等限定属性，以及「我去了」「我们一起讨论了」「你帮我整理了」等中文经历。说话人的「我」指用户，「你」指 ACA。「你帮我」一类记录是用户报告，不能证明系统确实执行了该动作。相同叙述可以有不同时间和来源。「上次」按登记的事件时间排序，不自动把「昨天」换算成日期。可用 `remember --at` 明确事件时间。
- 普通知识陈述和无法识别的输入会被跳过，`/记住` 与 `remember --claim` 也要通过相同的检查。个人叙述中的知识性文字可能随经历一起被记住。模型不会把这些文字当作可单独查询的通用知识。
- [快速关联](brain/episodic.py)在写入后立即可用。`--memory-only ask` 按当前来源核对新旧记忆，`history` 查时间线，`recall` 检索原文。`episodes.sqlite3` 存放原文、时间、来源和快速连接。`cortex.sqlite3` 保存版本和权重。`--memory-only semantic` 从这个版本库单独读取已学内容。`versions` 与 `rollback` 支持审计和回滚，旧的独立文件不会随之改变。
- [内容训练](brain/content_training.py)由 `consolidate` 或 `worker` 触发。默认 `content` 从当前有效的个人记录全量重训，包括旧编号版本的升级。只保留较新的互斥属性值。偏好按对象分别处理肯定与否定，经历按事件时间排序。每组主体和字段最多 4096 个 UTF-8 字节及控制标记。超限会报错，未能逐字还原或无法正确拒答的候选不会替换当前版本。
- [内容模型](brain/content.py)输入由主体、字段和位置计算的固定特征，预测肯定、否定、字节和结束标记。导出文件只含四个 FP32 参数张量。低置信度、残缺或非法字节序列返回未知。旧版 `--recipe linear` 仅用于经历编号对照，无法导出内容权重。`language`、`probe`、`migrate` 和 `chat --clarify` 仅适用于原研究模式。

## 准备环境与底座

本机已经有校验过的底座和可用的 Python 3.12 CUDA 环境。在本项目根目录运行以下两行，即可查看本机显存探针，之后沿用同一个 `$py` 执行下文示例。

```powershell
$py = 'D:\tool\hunyuan3d\Hunyuan3D2_WinPortable\python_standalone\python.exe'
& $py -B main.py --device cuda probe
```

在其他机器上可新建环境。CUDA 轮子需匹配驱动及 GPU 架构。[PyTorch 2.8 安装矩阵](https://pytorch.org/get-started/previous-versions/)

```powershell
py -3.10 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu129
& $py -m pip install -r requirements.txt
& $py tools/fetch_model.py
& $py main.py --device cuda probe
```

`tools/fetch_model.py` 下载 Qwen2.5-0.5B-Instruct 的固定提交 `7ae557604adf67be50417f59c2c2f167def9a775`，校验每个文件，保留上游许可。默认目录为 `.models/qwen2.5-0.5b-instruct`。可通过 `--model-dir` 或 `ACA_MODEL_DIR` 指向已有的本地副本。CUDA 与 CPU 分别使用 FP16 与 FP32。配置、词表、权重及表示配方共同决定签名。

## 通过本机 Codex 提问

本机已验证 Codex CLI 0.177.3 的 ChatGPT 登录。单次提问只需 Python 标准库和已登录、可在 PATH 找到的 `codex`。无需另配 API 密钥。混合聊天还需上面的记忆底座。

```powershell
codex login status
& $py -B main.py gpt "6 × 7 等于多少？"
& $py -B main.py --state state chat --clarify
```

在聊天中输入下面几行。第一句写入 ACA，第二句触发记忆澄清。插问算术后回复「青原」，仍能得到「纸船」和来源。最后的地理问题会自动交给 Codex。

```text
青原的代号是纸船。
她的呼号是什么？
/GPT 6 × 7 等于多少？
青原
意大利的首都是哪里？
/退出
```

- `/记住 原文` 和 `/问 问题` 强制走本地。命令行 `remember`、`ask`、`recall`、巩固和后台任务都不调用 GPT。记忆查不到时不会把查询转发出去。
- 自动分流先在本地检查问法、个人指代、已知主体和字段。待澄清的回复留在本地。规则可能误判陌生姓名、隐私或普通知识，敏感问题用 `/问`，整场禁用外部问答用 `& $py -B main.py --state state chat --offline`。该选项同时禁用 `/GPT`。
- `/GPT 问题` 明确把命令后的文本发给 Codex，包含你在本次问题中写出的任何信息。单独的 `gpt` 命令也直接发送输入，不打开主体。两者都不附带 ACA 记录、以往对话或来源。GPT 的回答不会写入、强化或训练记忆。
- [问答适配器](codex_qa.py)在空临时目录通过标准输入调用 [Codex 非交互模式](https://developers.openai.com/codex/noninteractive)。使用只读沙箱和临时会话，跳过用户配置，禁用命令执行、插件和网页搜索。Codex 仍需联网并使用账户额度。临时会话限制本机记录，服务端数据处理按账户设置执行。
- `--jsonl` 首行的 `gpt_enabled` 表示当前会话是否允许外部问答。成功返回 `gpt` 和 `provider=codex`，失败返回 `gpt_error`。命令不可用或超过 90 秒时，仍可继续读写记忆。可用 `codex --version` 和 `codex login status` 检查环境。

## 单独使用语言模型

在项目根目录沿用上面的 `$py`。单次调用只接收本次输入和本地模型路径，输出生成文本与底座签名。它不会打开或创建主体目录，也看不到之前的对话。

```powershell
& $py -B main.py language "中国的首都是哪里？仅写城市名。"
& $py -B main.py --state state chat --clarify --offline
```

第二条命令进入记忆会话。下面的独立语言问题不消耗待补信息。最后回复姓名，仍会得到带来源的记忆答复。

```text
青原的代号是纸船。
她的呼号是什么？
/语言 中国的首都是哪里？仅写城市名。
青原
/退出
```

[独立语言模型](brain/language.py)在第一次使用 `/语言` 时另载一份冻结参数，单次贪心生成上限 128 个新词元。默认读与记忆编码器相同的本地文件，可在 `chat` 后加 `--language-model-dir 路径` 指定兼容的本地聊天模型。单次命令则在 `language` 前用全局 `--model-dir`。聊天内两份模型同时驻留会多用内存或显存。切换语言目录不会迁移主体，记忆编码器的签名要求仍然有效。

普通记忆输入继续经[中文解析与答复](brain/memory_language.py)处理。冻结语言模型只走上述显式命令，不参与 GPT 失败后的回答，也不会自动补全未知事实。`--jsonl` 中它返回 `language` 或 `language_error`，模型无法载入时仍能继续提问记忆。

## 写入、实时提问与来源

在本机指定同一状态目录，可以关闭终端后重开对话。普通可解析的陈述会写入带来源的经历，问题只触发查询。`/记住` 可以保存自由叙事，`/问` 强制按问题处理，`/退出` 结束此客户端。`--jsonl` 为每次输入输出一行 JSON。以下是 ACA 本地客户端的会话。Codex 聊天中的文字需要通过 ACA 的写入入口才能成为该主体的经历。

```powershell
& $py main.py --state state chat
```

```powershell
& $py main.py remember "我喜欢星际争霸。" --source "对话/001"
& $py main.py ask "我喜欢什么游戏？"
& $py main.py remember "用户喜欢即时战略游戏。" --source "对话/002"
& $py main.py ask "用户可能喜欢什么类型的游戏？"
& $py main.py remember "星际争霸属于即时战略游戏。" --origin reviewed --source "人工核对/游戏目录"
& $py main.py ask "用户可能喜欢什么类型的游戏？"
& $py main.py remember "我不喜欢星际争霸。" --source "对话/003"
& $py main.py ask "我还喜欢星际争霸吗？"
& $py main.py history --subject 用户 --relation 喜欢
```

`reported_fact` 表示有来源的陈述，`inference` 附带推断规则和前提 ID，`experience` 是原始经历。`supersedes` 列出被修正的历史 ID，`unverified_conflicts` 标识仍待核实的相反陈述。`ask` 优先读快速记忆；普通事实查询在快速连接衰减后可回退到长期读出，同时核对来源是否已被更正。`recall "线索"` 做原始经历的神经线索检索，`history --id 1` 可单独审阅某条记录。时间以 UTC Unix 秒保存和输出；回填事件可用 `--at 2026-06-01T09:00:00+08:00`，冲突按事件时间和登记序号处理。

每次 `remember` 输入一条经历。常见偏好、类别和「对象的属性是值」支持中文解析，其他内容仍可作为原文检索。结构化来源可直接使用 `--claim 主体 关系 值` 和可选的 `--negative`；查询对应 `ask "问法" --key 主体 关系`。偏好支持多个对象，其他属性按单值处理。通过 `--origin external|inference|simulation` 保留来源类型，人工核对后另记一条带核对来源的 `reviewed` 经历。低于 0.65 的置信度只作经历保存。

需要在中断后重试的客户端可以指定请求编号，例如 `remember "我喜欢星际争霸。" --source "桌面客户端" --request-id "消息-37"`。同一来源、编号和原始内容再次提交会返回原经历 ID。用同一编号提交不同内容会得到错误。省略编号时，每次提交都会产生独立经历。跨底座迁移也保留这些回执。

## 试用单轮澄清

用独立身份启动可选模式。下列五行输入依次写入两条记录、间接询问驻地、请求澄清和补充姓名。

```powershell
& $py -B main.py --state state/clarify-demo chat --clarify
```

```text
青原的驻地是长林。
青原的代号是纸船。
青原平常在哪儿上班？
她的呼号是什么？
青原
```

预期先答「长林」，再追问指的是谁，补充姓名后答「纸船」并引用第二条记录。也可以问「那青原呢？」再回复「驻地」。只在当前会话保留一轮待补信息，可用 `/取消` 放弃。`/GPT` 和 `/语言` 保留待补信息。新记忆问题、陈述和退出会结束原追问。用 `/问` 明确发起新问题，`/记住` 仍可显式保存原文。

`brain/inquiry.py` 依据受限中文表达和可信姓名、字段词表判断问题，覆盖代号、驻地和部分偏好问法。`brain/session.py` 接收独立的已知姓名或属性短答，补全后按当前来源查询。该模式不自动展示相似经历，未识别的问题可能返回未知或帮助提示。原文检索可另用 `recall`。配合 `--jsonl`，追问事件为 `clarify`，含 `message`、`subject`、`relation`，待补项为 `null`。取消事件为 `cancelled`。不传 `--clarify` 时沿用原会话行为。

继续输入以下内容可以检查偏好和换人。前三行写入记录。补充「青原」后只应返回对跳棋的否定记录。下一次追问用「换成白霁」补全姓名，保留所问的跳棋。最后一次改问完整问题，按新问题查询驻地。概览问题仍会列出已记录的正负偏好。

```text
青原喜欢折纸。
青原不喜欢跳棋。
白霁喜欢跳棋。
她对跳棋感兴趣吗？
青原
他还喜欢跳棋吗？
换成白霁
那白霁呢？
改问青原的驻地。
```

## 巩固、独立读出与回滚

```powershell
& $py main.py remember "云舟站的代号是青榆九号。" --source "手册/1"
& $py main.py remember "灯塔站的代号是焰石四号。" --source "手册/2"
& $py main.py consolidate
& $py main.py semantic "能告诉我云舟站用的代号吗？"
& $py main.py versions
```

`consolidate` 从当前可信陈述中选取重要性至少 0.45 的关系组，并重放已学关系和其后续修正。相同快照再次训练会返回 `unchanged`。输出包括训练损失、权重改变量、前后探针分数、语言负对数似然及门禁判定。`rejected` 的退出码为 1，原活动版本继续服务。`versions` 列出候选父版本、校验和与训练来源；使用 `rollback 版本号` 恢复已通过验收的版本。

`semantic` 直接使用长时参数。答案包含权重版本和该输出值的训练来源集合，不能把这个集合解释为单条样本对预测的因果贡献。`semantic "某人喜欢什么？" --then 类别` 可组合两次参数查询。长时读出反映该版本的训练快照。发生新的更正后可立即用 `ask` 读回，下一轮巩固再验证新的局部权重。

## 后台与遗忘实验

```powershell
& $py main.py worker --mode background --interval 60
& $py main.py worker --mode rest --once
& $py main.py weaken 1 --factor 0.5
```

第一条命令占用独立进程，按 Ctrl+C 结束。后台模式每轮最多纳入两个新关系组并重放旧组，休息模式纳入全部候选。可在另一终端继续操作同一主体。减弱实验仅改变指定经历的快速连接增益。重复读取、事件重要性和距上次使用的时间共同影响有效强度。正式实验请用独立的状态目录。

## 局部学习与迁移

新身份采用 `competitive8` 快速读出。旧版已有身份沿用原先的 `hebb`，可显式切换。长期学习默认为 `linear`。实验选项 `binding` 通过问题表示学习双路由，`typed_binding` 额外处理中文姓名及字段词。两者的答案均来自数值绑定。对新表达识别不准时，`semantic --key` 可以明确提供人物和关系；权重中仍须具有相应的值。`--update-mode local` 在绑定轴不变时只优化有新证据的值行，遇到新人物或新关系会回到完整重放。每个候选都需通过同一套发布门禁。

```powershell
& $py main.py --state state fast-readout
& $py main.py --state state fast-readout competitive8
& $py main.py --state state consolidate --recipe typed_binding --update-mode local
& $py main.py --state state semantic "读取已选字段" --key 用户 喜欢
```

迁移目标必须是源目录之外的全新路径。目标从同一身份的经历重建快速键，仅以源活动检查点的可信证据训练新权重。历史版本保存在源主体，两个目录之后可独立演化。过程中若源经历、使用状态或活动权重改变，操作终止，可重试。`migration.json` 分别记录活动版本和实际数值权重的版本号与 SHA-256。迁移阶段只需加载目标底座。

当可信陈述只改变同一组事实的佐证来源时，巩固返回 `evidence_updated`。新版本引用已有的数值权重及其摘要。`training_sources` 记录权重训练实际用过的经历，`support_sources` 记录当前支持这一判断的经历。两类版本都可回滚。值或极性发生变化时仍需梯度更新并通过发布门禁。

```powershell
& $py tools/fetch_model.py --model qwen3-0.6b
& $py main.py --state state --model-dir .models/qwen3-0.6b migrate --to state-qwen3
& $py main.py --state state-qwen3 --model-dir .models/qwen3-0.6b chat
```

连续学习的 `--key-control` 在独立进程中只给人物和关系，衡量值存储。直接运行且不传此参数时，读者只收到自然语言题面。复现实验均应使用实验入口自动生成的临时主体。

```powershell
& $py -m experiments.continual --suite replica-a --recipe typed_binding --device cuda
& $py -m experiments.continual --suite replica-a --recipe typed_binding --key-control --device cuda
& $py -m experiments.fast_capacity --suite confirm --device cuda
& $py -m experiments.narratives --device cuda
& $py -m experiments.retention --device cuda
& $py -m experiments.local_updates --device cuda
& $py -m experiments.chat_restart --device cuda
& $py -m experiments.continual --suite dev --recipe binding --device cuda --compare-device cpu
& $py -m experiments.crash_recovery --device cuda
& $py -m experiments.soak --minutes 46 --interval 12 --device cpu
& $py -m experiments.question_roles --suite v1 --device cuda
& $py -m experiments.question_roles --suite confirm --device cuda
& $py -m experiments.question_roles --suite dev2 --device cuda
& $py -m experiments.question_roles --suite check2 --device cuda
& $py -m experiments.chat_questions --device cuda
& $py -B -m experiments.chat_transfer --suite dev --device cuda
& $py -B -m experiments.chat_transfer --suite check --device cuda
& $py -m experiments.continual --suite replica-a --recipe typed_binding --resolve-roles --device cuda
& $py -m experiments.continual --suite replica-b --recipe typed_binding --resolve-roles --device cuda
```

`question_roles` 在同一份只读检查点上比较三种问法处理和显式字段对照。`resolved` 是新方案，`checks` 有未达标项时退出码为 1。`chat_questions` 用四个新身份从命令行复测快速记忆、逐题来源与追问。`continual --resolve-roles` 在四轮学习中只向独立读出进程提供自然题面，使用 `typed_binding`，不能同时指定 `--key-control`。详见[澄清实验协议](docs/experiments/question-clarification.md)。

`experiments/chat_transfer.py` 按[对话迁移协议](docs/experiments/chat-transfer.md)校验题集，每段从独立副本和新会话开始。单轮题看 `first`，两轮题分别看 `clarified`、`final` 和两轮都对的 `exact`。`misses` 按题组和序号定位失分，`violations` 统计额外事实、错引、误写和无关强化。任一 `checks` 为假时退出码为 1。两套均已公开，只作回归。

## v0.2 离线原生权重实验

在仓库根目录、同一 Python 环境和本地 Qwen2.5-0.5B-Instruct 上复跑[第一轮协议](docs/experiments/plasticity-v1.md)。前四条命令分别执行启动对照和原六项验收。检查三种方法各有四轮成绩，末条验收出现 `6_restart.detached_rollback` 并以 0 退出，再执行第五条。单次确认会依次训练 C、D 两个临时主体，并逐轮启动独立的线性读出和直接生成进程。

```powershell
& $py -B -m experiments.continual --suite bridge --device cuda
& $py -B -m experiments.continual --suite bridge --recipe typed_binding --device cuda
& $py -B -m experiments.continual --suite bridge --recipe typed_binding --update-mode local --device cuda
& $py -B -m experiments.acceptance --device cuda
& $py -B -m experiments.plasticity --device cuda
```

- [实验入口](experiments/plasticity.py)没有 `--state`。训练和冷读副本位于 `--temp-root` 下新建的临时目录，默认使用系统临时区。命令退出时清理。聊天、写入、巩固、后台任务和日常回滚都不会调用它。
- [训练进程](experiments/native_fit.py)从同一批经历取可信重放组，仅对答案及结束词元计算损失。[版本读写](experiments/native_matrix.py)用单矩阵及带来源的校验清单验证主体、签名和父版本。实验中的权重回退由加载指明版本完成，日常 `rollback` 只处理原读出库。
- [生成进程](experiments/native_read.py)不读情景或长期库。[计分](experiments/native_scoring.py)分别输出原模型 `original`、原生候选 `candidate` 与默认读出 `linear`。每个 `rounds` 条目里的 `status` 和 `active` 属于线性对照。命令向标准输出写 JSON，`--diagnostics` 增加逐题输出。两组 `eligible` 均为真时退出码为 0，有完整报告且 `eligible` 为假时退出码为 1。发生异常时检查错误流，不把中途退出当作科学结果。所有候选均不发布。

### 第二轮开发对照

在相同的本地底座和环境运行下列命令。两组经历各执行四种训练方案，每种四轮。首轮实验的五条命令仍可单独复跑。

```powershell
& $py -B -m experiments.plasticity --device cuda --controls
```

[训练对照](experiments/native_controls.py)包含原方案 `base`、增强拒答 `contrast`、投影保护 `project` 和两者合用 `combined`。同组四种配方分别从原矩阵出发，各自保存父版本链。分轮查看 `studies` 中的 `suite`、`recipe` 和 `rounds`。同一轮的线性对照只运行一次，在四份报告中复用。

- `nll_drift` 为四条原语言探针的绝对变化，`panel_drift` 为[另 12 条文本](experiments/language_panel.py)的绝对变化。`ordinary` 单列 8 道普通短答的前后答对数、由对转错和明确拒答数。加 `--diagnostics` 时，原始及原生输出列表的前 50 项是记忆题，末 8 项是普通短答。线性读出只测记忆题。
- `candidate.known_refused` 统计已知题误拒。永久未知题输出中，`unknown_with_current_label` 统计包含当前已学标签的题数，`unknown_with_retired_label` 统计包含过往曾有而当前已无的标签的题数。两者都按完整值和极性匹配，不能用来断定生成的因果来源。
- `by_recipe` 按同一配方在两套材料上是否都达到首轮标准计分。至少一种符合时退出码为 0，全部不符合且生成完整报告时为 1。新增测量不改变原阈值。C、D 已公开，开发对照即使达标也不自动启用。[协议](docs/experiments/plasticity-controls.md)

### 第三轮共享词表

沿用上面的底座、环境、临时目录和 JSON 约定。[固定配方与隔离](docs/experiments/plasticity-transfer.md) · [首次结果](docs/experiments/plasticity-transfer-results.md) · [限制答案行后的结果](docs/experiments/plasticity-bounded-results.md)

```powershell
& $py -B -m experiments.plasticity --tokens --device cuda
& $py -B -m experiments.plasticity --tokens confirm --device cuda
& $py -B -m experiments.plasticity --bounded --device cuda
& $py -B -m experiments.plasticity --bounded regression --device cuda
& $py -B -m experiments.plasticity --bounded confirm --device cuda
```

前两条按原统一限幅方案复跑 C、D 和首次确认 E、F。后三条对答案行使用更小的上限，分别运行 C、D 开发对照、E、F 回归和 G、H 第二次确认。每次只跑一种方案的两套四轮，两套各自全部通过才以 0 退出。原始 E、F 因语言漂移、第二次确认的 H 因已知题误拒，实测这两条确认命令均以 1 退出。

[第三次试验](docs/experiments/plasticity-matched-results.md)只替换训练中两种陌生字段的请求句式。开发和确认命令如下。另可用 `--matched ef` 或 `--matched gh` 在已公开题上回归。首次 I、J 确认因 J 组拒答和语言损失未达标以 1 退出。

```powershell
& $py -B -m experiments.plasticity --matched --device cuda
& $py -B -m experiments.plasticity --matched confirm --device cuda
```

[第四次试验](docs/experiments/plasticity-fields-results.md)在同一套问题池上增加字段名和别名，按位置限制改变量。以下命令分别运行 C、D 开发和 K、L 确认。可将 `confirm` 换成 `ef`、`gh` 或 `ij` 复测指定的已公开材料。

```powershell
& $py -B -m experiments.plasticity --fields --device cuda
& $py -B -m experiments.plasticity --fields confirm --device cuda
```

[第五次试验](docs/experiments/plasticity-expanded-results.md)在第四次的基础上增加通用训练问法。对应的开发组为 C、D，首次确认组为 M、N。将 `confirm` 替换成 `ef`、`gh`、`ij` 或 `kl` 可在其他已公开题上复测。训练时不传题目或成绩，两个主体都训练完毕后再读取保留题。

```powershell
& $py -B -m experiments.plasticity --expanded --device cuda
& $py -B -m experiments.plasticity --expanded confirm --device cuda
```

[第六次试验](docs/experiments/plasticity-reduced-results.md)将答案首词元的改变量上限收紧至 0.0045。第一条运行开发组 C、D，第二条运行确认组 O、P。可用 `ef`、`gh`、`ij`、`kl`、`mn` 替代 `confirm` 复测对应的公开材料。

```powershell
& $py -B -m experiments.plasticity --reduced --device cuda
& $py -B -m experiments.plasticity --reduced confirm --device cuda
```

- [重放问题](experiments/token_replay.py)只从可信经历构造训练样本。[行更新](experiments/native_tokens.py)把每轮信号写入 Qwen 共享词表，不增加词元或读出层。版本记录的 `active_rows` 为本轮允许更新的行数，`stored_rows` 为相对原底座仍有变化的行数。
- [版本文件](experiments/native_matrix.py)只含行号、原生行值与版本元数据。每版独立加载，不依赖训练目录和父版文件。按原协议回滚校验后删除临时版本。没有日常发布或聊天自动启用选项。

## 原版本存储与验收入口

- `state/episodes.sqlite3` 保存主体标识、事件时间线、来源和快速连接因子。`state/cortex.sqlite3` 独立保存长期权重、输出词表、训练来源、版本和活动指针。运行中备份使用 SQLite backup API；进程完全关闭后也可复制完整状态目录。
- `brain/backbone.py` 提供共享冻结表示。`brain/hippocampus.py` 负责快速关联和衰减。`brain/cortex.py` 定义读出、反向传播和评估。`brain/consolidation.py` 负责筛选、重放与发布协调。`brain/checkpoints.py` 管理版本和回滚。
- `tests/` 使用小型编码器替身验证存储和边界，并检查 Windows 中文输出。`experiments/acceptance.py` 使用真实冻结模型，依次运行六个实验、快速及慢速消融、退化候选、隔离情景库和新进程恢复。实验自动创建并清理独立状态。命令行重定向默认使用 UTF-8，显式设置的 `PYTHONIOENCODING` 优先。

```powershell
& $py -m unittest discover -s tests -v
& $py -m experiments.acceptance --device cuda
```

## Windows 记忆对话窗口

双击根目录的 [ACA.cmd](ACA.cmd)，或用上述含 Tk 的 Python 执行 `& $py -B desktop.py`。[桌面端](desktop.py) 使用离线字符学习，启动时打开 state/my-test，左侧列出 state 下一级含 memory.safetensors 的目录。只切换到个人学习测试主体，避免对研究数据写入。新建独立记忆请用全新名称。新对话和切换都会清空屏幕、草稿及待确认内容，保留已学习的权重，不保存可回看的对话列表。快捷键 Enter 发送，示例与命令按钮先填入输入框。验证用 `& $py -B -m unittest discover -s tests -p test_desktop.py`。

桌面输入「我是熊大」会询问是否保存名字。确认后按「我叫熊大」写入，取消则不提交该句。也可以直接说「我叫熊大」。点新对话，再问「我是谁？」核对。更新后需重新打开窗口。
