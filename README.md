# gramsrv-asr

[faster-whisper](https://github.com/SYSTRAN/faster-whisper) ASR 后端,为
[gramsrv / telesrv](https://github.com/zf-lxx/gramsrv) 的语音转写功能提供
`/inference` HTTP 服务。协议与 gramsrv `internal/app/transcription` 的实现逐行对齐:
`POST /inference`(multipart 字段 `file`)→ `{"text": "..."}`。

## 文件

| 路径 | 说明 |
|---|---|
| `adapter/` | ASR 服务(FastAPI + faster-whisper,含 Dockerfile) |
| `docker-compose.yml` | 单容器部署(含模型缓存 volume) |
| `env.ai.example` | gramsrv 的 ASR + AI provider 完整 `.env` 模板 |

# gramm ASR 后端部署与 gramsrv 对接指南

## 架构

```
Telegram 客户端(语音消息,点"转写")
   │  messages.transcribeAudio (MTProto)
   ▼
gramsrv / telesrv ── TELESRV_ASR_URL ──▶ 本 ASR 适配器 ──▶ faster-whisper(本地模型)
   ▲                                        POST /inference
   └── updateTranscribedAudio(转写文本回推客户端)   {"text": "..."}
```

协议固定为 `POST /inference` + multipart 字段 `file` + 响应 `{"text": "..."}`,
与 `internal/app/transcription/service.go` 的实现逐行对齐。

## 快速开始(3 步)

### 1. 构建并启动 ASR 服务

```bash
cd adapter
docker build -t gramsrv-asr .

# CPU 版(small 模型,首次启动会自动下载权重 ~750MB)
docker run -d --name asr \
  -p 127.0.0.1:9000:9000 \
  -e MODEL_SIZE=small \
  gramsrv-asr

# 等待就绪(首次下载权重需要几分钟)
curl http://127.0.0.1:9000/health
# {"ok": true, "model": "small", "device": "cpu"}
```

### 2. 验证转写协议(模拟 gramsrv 的请求)

```bash
# 任意一段语音/音频文件
curl -s -F "file=@test.ogg" http://127.0.0.1:9000/inference
# {"text": "你好,今天下午三点开会。"}
```

### 3. 配置 gramsrv 并重启

在 gramsrv 的 `.env` 追加:

```bash
TELESRV_ASR_URL=http://127.0.0.1:9000
TELESRV_ASR_TIMEOUT=120s
```

重启 gramsrv(Docker:`docker compose up -d`;源码:重启进程)。
客户端点语音转写即可看到文字。

> ⚠️ 地址细节:同机部署用 `127.0.0.1:9000`;gramsrv 跑在**另一个容器**里时,
> 不能写 `127.0.0.1`(那指向容器自己),要用 docker 网络别名或宿主机 IP。
> compose 场景最简单的是把两个容器放进同一 network,ASR 地址写服务名 `http://asr:9000`。

## 模型选型(CPU · int8)

| MODEL_SIZE | 磁盘 | 内存 | 速度 | 适用 |
|---|---|---|---|---|
| `tiny` | ~0.2G | ~1G | 最快 | 设备差、先跑通 |
| `base` | ~0.3G | ~1.2G | 快 | 轻量生产 |
| `small`(默认) | ~0.7G | ~2G | 中 | **推荐**:中文可用 |
| `medium` | ~1.8G | ~4G | 慢 | 更准 |
| `large-v3-turbo` | ~1.6G | ~4-6G | 中 | 接近 large 精度 |
| `large-v3` | ~3G | ~8-10G | 最慢 | 精度优先 |

GPU:启动时加 `-e DEVICE=cuda -e COMPUTE_TYPE=float16`,并确认宿主机有 NVIDIA
驱动 + nvidia-container-toolkit(`docker run --gpus all ...`)。

## 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `MODEL_SIZE` | `small` | whisper 模型档位,见上表 |
| `DEVICE` | `cpu` | `cpu` / `cuda` |
| `COMPUTE_TYPE` | `int8` | CPU 用 int8;GPU 用 float16 |
| `CONCURRENCY` | `1` | 并发推理数(CPU 建议 1-2,GPU 按显存) |
| `MAX_BYTES` | `26214400` | 上传上限,与 telesrv 的 25MB 对齐 |
| `EAGER_LOAD` | `1` | 启动时即加载模型(首个请求更快;改 0 则首请求加载) |
| `ASR_MOCK` | `0` | `1`=不加载模型,固定返回 mock 文本(**仅用于先打通链路**) |

## 先验证链路、再下模型(可选)

如果服务器配置低、想先确认 gramsrv ↔ ASR 的链路通:

```bash
docker run -d --name asr-mock -p 127.0.0.1:9000:9000 -e ASR_MOCK=1 gramsrv-asr
# gramsrv 配好 TELESRV_ASR_URL 后点转写,客户端会显示 "[mock] transcription ok, N bytes received"
# 确认链路通后:docker rm -f asr-mock,再起真模型容器
```

## 运维要点

- **客户端看到的失败**:ASR 返回非 200 或超时 → 客户端收到 `TRANSCRIPTION_FAILED`,
  上传类转写任务为终态,不会自动重试(防止单个坏文件占满全局并发槽)。
- **无配置的行为**:`TELESRV_ASR_URL` 留空时功能整体关闭,客户端明确返回
  `TRANSCRIPTION_FAILED`,不会有隐藏的外呼。
- **日志**:gramsrv 侧只记长度/状态;ASR 容器日志里有每次推理的异常栈(`docker logs asr`)。
- **磁盘**:模型权重缓存在容器层;想持久化挂 volume 到 `/root/.cache`。
