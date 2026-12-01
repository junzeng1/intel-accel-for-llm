# 多 HeadNode 跨节点共享与混合分层 KV Cache —— 使用指南

**设计文档**：[multi-headnode-hybrid-kvcache.zh-CN.md](../design/multi-headnode-hybrid-kvcache.zh-CN.md)
**适用分支**：`mix_usage`

---

## 一、运行模式总览

通过 `IAXL_RDMA_ENABLE` 与 `IAXL_DDR_POOL_SIZE_GB` 两个环境变量的组合，控制 HeadNode 的 KV Cache 运行模式：

| `IAXL_RDMA_ENABLE` | `IAXL_DDR_POOL_SIZE_GB` | 运行模式 | 说明 |
| :--- | :--- | :--- | :--- |
| `0` | `> 0` 或未设 | **纯本地模式** | 仅使用本机 DDR + 现有 LRU 淘汰，与既有行为完全一致 |
| `1` | `0` | **纯远端模式** | 跳过本地 DDR 与本机 QAT/DSA 绑核，所有读写通过 GDR 直连远端 Daemon |
| `1` | `> 0` 或未设 | **混合分层模式（Hybrid）** | 本地 DDR 为主（默认写本地、优先查本地、水线异步 Spill 压缩块到远端）；本地高水位/超容时 GDR 旁路直写远端；远端命中时 GDR 直读不回填 |

---

## 二、关键环境变量

| 变量 | 默认值 | 适用端 | 说明 |
| :--- | :--- | :--- | :--- |
| `PYTHONHASHSEED` | 无（**多机必设**） | 所有 HeadNode | **必须配置为相同值**（如 `42`），保证不同 HeadNode 生成一致的 `block_hash` |
| `IAXL_RDMA_ENABLE` | `0` | Daemon & HeadNode | 设为 `1` 开启远端 / 混合模式 |
| `IAXL_DDR_POOL_SIZE_GB` | RAM 的 80% / rank | Daemon & HeadNode | HeadNode 设为 `0` 表示纯远端；`> 0` 表示混合模式下的本地 DDR 容量/rank |
| `IAXL_RDMA_DAEMON_NIC_IPS` | 空 | Daemon & HeadNode | Daemon 节点只需填本机 RDMA IP（多网口用 `,` 分隔）；HeadNode 填所有远端 Daemon，**多台 Daemon 用 `\|` 分隔**，支持可选 `:port` |
| `IAXL_RDMA_CLIENT_NIC_IPS` | 空 | HeadNode | 本机 RDMA 网卡 IP 列表（多网口用 `,` 分隔） |
| `IAXL_CLIENT_ID` | `<hostname>_<pid>` | HeadNode | 可选，用于多 HeadNode 接入同一 Daemon 时区分 NIXL Agent 身份 |
| `IAXL_DDR_POOL_SPILL_HIGH_WATERMARK` | `0.75` | HeadNode（混合模式） | 本地 DDR 达到该比例时触发两阶段后台 Spill 到远端，且新请求直接 GDR 旁路写远端 |
| `IAXL_DDR_POOL_SPILL_LOW_WATERMARK` | `0.60` | HeadNode（混合模式） | 后台 Spill 将本地 DDR 降回该比例 |
| `IAXL_DDR_POOL_SPILL_INTERVAL_S` | `5` | HeadNode（混合模式） | 后台 Spill 检查周期（秒） |
| `IAXL_HYBRID_BYPASS_SINGLE_REQ_RATIO` | `0.30` | HeadNode（混合模式） | 单请求估算 KV 大小超过本地 DDR 池该比例时直接走 GDR 写远端 |
| `IAXL_HYBRID_PROMOTE_HIT_COUNT` | `2` | HeadNode（混合模式） | 本地块被命中达到该次数后异步镜像至远端共享池（`0` 关闭） |
| `IAXL_SCRATCH_POOL_SIZE_GB` | `8`（示例值） | Daemon | 每个 Daemon rank 的共享中转池容量；当前没有 per-HeadNode 配额隔离 |

---

## 三、部署步骤（示例：2 台 HeadNode + 2 台远端 Daemon 集群）

### 3.1 启动远端 Daemon 存储集群

在每台无 GPU 的存储节点上启动 Daemon（节点 A：`10.10.10.10`，节点 B：`10.10.10.12,10.10.11.12`）：

```bash
# ---- 存储节点 A (10.10.10.10) ----
NVIDIA_RUNTIME=none ./start.sh
# 容器内执行：
export IAXL_RDMA_ENABLE=1
export IAXL_RDMA_DAEMON_NIC_IPS=10.10.10.10
export IAXL_RDMA_DAEMON_PORT=5555
export IAXL_RDMA_TP_SIZE=4
export TP_SIZE=4
export IAXL_KV_COMPRESSION=1
export IAXL_QAT_ZIP_ENABLE=1
export KVSHRINK_QAT_DEVICES="0|1|4|5"
export IAXL_DDR_POOL_SIZE_GB=64
./examples/kvshrink-daemon.sh
```

```bash
# ---- 存储节点 B (双网口 10.10.10.12, 10.10.11.12) ----
NVIDIA_RUNTIME=none ./start.sh
# 容器内执行：
export IAXL_RDMA_ENABLE=1
export IAXL_RDMA_DAEMON_NIC_IPS=10.10.10.12,10.10.11.12
export IAXL_RDMA_DAEMON_PORT=5555
export IAXL_RDMA_TP_SIZE=4
export TP_SIZE=4
export IAXL_KV_COMPRESSION=1
export IAXL_QAT_ZIP_ENABLE=1
export KVSHRINK_QAT_DEVICES="0|1|4|5"
export IAXL_DDR_POOL_SIZE_GB=64
./examples/kvshrink-daemon.sh
```

> **提示**：Daemon 侧会自动开启共享度感知淘汰策略（`shared_mode=True`），优先保留被多个 HeadNode 频繁复用的公共 KV Cache。若只部署单台 Daemon，后续 HeadNode 侧 `IAXL_RDMA_DAEMON_NIC_IPS` 只需填写该单台节点的 IP 即可。

---

### 3.2 启动多个 HeadNode（混合分层模式）

在 HeadNode 1（`10.10.10.11`）和 HeadNode 2（`10.10.10.13`）上分别启动 vLLM 服务。**两台机器的 `MODEL`、`TP_SIZE`、`PYTHONHASHSEED` 和压缩配置必须保持一致**：

```bash
# ---- HeadNode 1 (10.10.10.11) ----
./start.sh
# 容器内执行：
export PYTHONHASHSEED=42
export MODEL=Qwen/Qwen3-32B
export TP_SIZE=4

# 开启混合分层模式：本地 DDR 16GB/rank + 远端双节点集群
export IAXL_RDMA_ENABLE=1
export IAXL_DDR_POOL_SIZE_GB=16
export IAXL_RDMA_DAEMON_NIC_IPS="10.10.10.10|10.10.10.12"
export IAXL_RDMA_CLIENT_NIC_IPS="10.10.10.11"
export IAXL_RDMA_DAEMON_PORT=5555
export IAXL_RDMA_TP_SIZE=4
export IAXL_CLIENT_ID="headnode1"

# 本地加速器与压缩配置（需与 Daemon 对齐）
export IAXL_KV_COMPRESSION=1
export IAXL_QAT_ZIP_ENABLE=1
export IAXL_DSA_GD_ENABLE=1

# 混合模式水位与 Spill 配置
export IAXL_DDR_POOL_SPILL_HIGH_WATERMARK=0.75
export IAXL_DDR_POOL_SPILL_LOW_WATERMARK=0.60
export IAXL_DDR_POOL_SPILL_INTERVAL_S=5
export IAXL_HYBRID_PROMOTE_HIT_COUNT=2

./examples/kvshrink-vllm-serve.sh
```

HeadNode 2 只需将 `IAXL_RDMA_CLIENT_NIC_IPS="10.10.10.13"` 与 `IAXL_CLIENT_ID="headnode2"` 替换后以相同方式启动即可。

> **远端可选降级**：如果未配置 `IAXL_RDMA_DAEMON_NIC_IPS` 或启动时远端 Daemon 尚未就绪，HeadNode 会自动打印告警并降级为纯本地 DDR 模式继续提供推理服务。

---

### 3.3 启动纯远端模式（可选）

如果希望 HeadNode 不占用本机 DDR 和 QAT/DSA 资源，全部 KV Cache 直接通过 GDR 存取远端共享集群，只需将 `IAXL_DDR_POOL_SIZE_GB` 设为 `0`：

```bash
export PYTHONHASHSEED=42
export IAXL_RDMA_ENABLE=1
export IAXL_DDR_POOL_SIZE_GB=0
export IAXL_RDMA_DAEMON_NIC_IPS="10.10.10.10|10.10.10.12"
export IAXL_RDMA_CLIENT_NIC_IPS="10.10.10.11"
export IAXL_RDMA_TP_SIZE=4
export TP_SIZE=4
./examples/kvshrink-vllm-serve.sh
```

---

### 3.4 无专用存储节点：多 HeadNode 对等部署（Daemon 与 vLLM 同机）

不部署专门的远端存储节点，而是在**每台 HeadNode 上同时运行一个 Daemon 和一个纯远端模式（`IAXL_DDR_POOL_SIZE_GB=0`）的 vLLM**。所有 HeadNode 的 Daemon 共同组成一个共享 KV Cache 池，各 HeadNode 的 GPU worker 通过一致性哈希把 block 分散存放到所有节点（包括本机）的 Daemon 中，从而实现跨 HeadNode 的 KV Cache 复用。

```mermaid
flowchart LR
    subgraph N1["HeadNode 1 (10.10.10.11)"]
        V1["vLLM (纯远端模式)"]
        D1["Daemon 1"]
    end
    subgraph N2["HeadNode 2 (10.10.10.13)"]
        V2["vLLM (纯远端模式)"]
        D2["Daemon 2"]
    end
    V1 <==>|"GDR (NIC loopback)"| D1
    V1 <==>|GDR| D2
    V2 <==>|GDR| D1
    V2 <==>|"GDR (NIC loopback)"| D2
```

**部署步骤**（以 2 台 HeadNode、TP=4 为例）：

1. **先在所有节点上启动 Daemon**。纯远端模式下 vLLM 启动时会连接列表中的全部 Daemon，任一节点连接失败都会导致 vLLM 启动失败（不会像混合模式那样降级为纯本地）。

   ```bash
   # ---- HeadNode 1 上的 Daemon（独立 shell / 容器，环境变量勿与 vLLM 混用）----
   export IAXL_RDMA_ENABLE=1
   export IAXL_RDMA_DAEMON_NIC_IPS=10.10.10.11      # 只填本机 RDMA IP
   export IAXL_RDMA_DAEMON_PORT=5555
   export IAXL_RDMA_TP_SIZE=4
   export TP_SIZE=4
   export IAXL_DDR_POOL_SIZE_GB=64                  # Daemon 每 rank 的共享 DDR 池容量
   export IAXL_KV_COMPRESSION=1
   export IAXL_QAT_ZIP_ENABLE=1
   # Daemon 承担全部压缩/解压，建议绑定到 vLLM 进程不使用的 CPU 与 QAT 设备
   export VLLM_CPU_OMP_THREADS_BIND="0-8|18-26|36-44|54-62"
   export KVSHRINK_CPU_OMP_THREADS_BIND="$VLLM_CPU_OMP_THREADS_BIND"
   export KVSHRINK_QAT_DEVICES="0|1|4|5"
   ./examples/kvshrink-daemon.sh
   ```

   HeadNode 2 上将 `IAXL_RDMA_DAEMON_NIC_IPS` 改为 `10.10.10.13` 后以相同方式启动。

2. **所有 Daemon 就绪后，再在每台节点上启动纯远端模式的 vLLM**：

   ```bash
   # ---- HeadNode 1 上的 vLLM ----
   export PYTHONHASHSEED=42
   export MODEL=Qwen/Qwen3-32B
   export TP_SIZE=4
   export IAXL_RDMA_ENABLE=1
   export IAXL_DDR_POOL_SIZE_GB=0                   # 纯远端：不使用本机 KVStoreLocal
   export IAXL_RDMA_DAEMON_NIC_IPS="10.10.10.11|10.10.10.13"   # 所有节点的 Daemon（含本机），各节点顺序必须一致
   export IAXL_RDMA_CLIENT_NIC_IPS="10.10.10.11"
   export IAXL_RDMA_DAEMON_PORT=5555
   export IAXL_RDMA_TP_SIZE=4
   export IAXL_CLIENT_ID="headnode1"
   ./examples/kvshrink-vllm-serve.sh
   ```

   HeadNode 2 只需将 `IAXL_RDMA_CLIENT_NIC_IPS` 与 `IAXL_CLIENT_ID` 替换为本机值，`IAXL_RDMA_DAEMON_NIC_IPS` 保持**完全相同的顺序**。

**注意事项**：

- **一致性要求**：所有节点的 Daemon 与 vLLM 的 `TP_SIZE` / `IAXL_RDMA_TP_SIZE` 必须一致；`PYTHONHASHSEED`、模型及压缩参数要求同 3.2 节。
- **端口**：Daemon 占用 `IAXL_RDMA_DAEMON_PORT` 至 `IAXL_RDMA_DAEMON_PORT + TP_SIZE`，以及管理端口 `IAXL_API_CONTROLLER_PORT`（默认 `18700`）和 `IAXL_API_WORKER_BASE_PORT + rank`（默认 `18800+`）。纯远端模式的 vLLM 不启动管理服务，因此与本机 Daemon 不冲突；此时本机 `18700` 返回的是 **Daemon** 的状态。
- **资源隔离**：纯远端模式的 vLLM 不做 iaxl 的 CPU/QAT 绑定，压缩/解压全部在 Daemon 上完成；应为 Daemon 预留独立的 CPU 核与 QAT 设备，并根据本机内存规划 `IAXL_DDR_POOL_SIZE_GB`（每 rank）与 `IAXL_SCRATCH_POOL_SIZE_GB`，避免影响 vLLM。
- **本机数据仍走 RDMA**：路由到本机 Daemon 的 block（约占 $1/N$）同样经 NIC loopback 以 GDR 读写，没有进程内的短路路径；其余 block 经网络访问其他节点。
- **故障影响**：某台 HeadNode 宕机时其 Daemon 一同下线，该节点上存放的 KV Cache 分片丢失；其余 HeadNode 对该分片的访问会失败。恢复时需按原顺序、原地址重启该节点 Daemon（见第五章限制）。

**验证结果**（`logs_multi_hn_colo_20261124_035716`）：在单台 4 GPU 主机上模拟 2 个对等节点（Daemon A + HN1 使用 GPU 0,1；Daemon B + HN2 使用 GPU 2,3；TP=2，Qwen2.5-32B，8000 token 输入，两个 HN 均为 `IAXL_DDR_POOL_SIZE_GB=0`，`IAXL_RDMA_DAEMON_NIC_IPS="10.10.10.11:5555,10.10.11.11|10.10.10.11:6555,10.10.11.11"`）：

| 用例 | 外部命中 token / 请求 | 平均 TTFT |
| :--- | :--- | :--- |
| HN2 全新请求（基线） | 0 | 5163.5 ms |
| HN1 首次计算并写入 | 0 | 5168.4 ms |
| HN2 发送与 HN1 相同的请求 | 7984 | 243.9 ms |
| HN1 再次发送相同请求 | 7984 | 232.6 ms |

两个 Daemon 分别保存了 3215 / 2773 个 group，所有日志无报错。该测试验证了同机 Daemon + 纯远端 vLLM、NIC loopback GDR 与跨 HeadNode 复用；跨主机 GDR 路径已由前面的 2 HeadNode + 1/2 Daemon 测试覆盖。

---

### 3.5 Prefill / Decode（P/D）分离部署（`MultiConnector`：`NixlConnector` + `KVShrinkConnector`）

在 Prefill/Decode 分离场景下，采用 vLLM V1 原生 `MultiConnector` 组合方式（不影响既有的非 P/D 分离部署），其中 **Decode 阶段生成 Token 的 KV Cache 存储复用作为可选特性提供，未显式配置相关参数时默认不开启**：

- **默认模式（仅复用 Prefill 历史前缀，Decode 默认不回写）**：
  - **Prefill 节点（Producer）**：挂载 `MultiConnector = [NixlConnector (kv_role=kv_producer), KVShrinkConnector (kv_role=kv_both)]`。`KVShrinkConnector` 负责跨请求历史 Prefix Cache 复用（支持纯本地、纯远端或混合分层模式）；`NixlConnector` 负责将当次请求的完整 Prompt KV 通过 1-hop GPU-to-GPU NIXL/UCX 直传给 Decode 节点。
  - **Decode 节点（Consumer）**：默认仅挂载 `NixlConnector (kv_role=kv_consumer)`，无需连接 `remote_pool.daemon`，也不需要与 Prefill 保持相同 TP 并行度。
- **可选增强模式：开启 Decode 阶段 KV Cache 存储复用（`KVSHRINK_ROLE=save_only`）**：
  - **连接与内存池配置要求**：开启 Decode KV Cache 复用时，Prefill 与 Decode 节点均需配置 `IAXL_RDMA_ENABLE=1` 连接到同一共享 `remote_pool.daemon`，其中：
    1. **Decode 节点**：固定使用纯远端模式（`IAXL_DDR_POOL_SIZE_GB=0`），计算节点不分配本地 DDR 池也不做本地压缩，压缩与 DDR Pool 管理全部由远端 Daemon 承担；
    2. **单 Prefill 实例场景**（或路由层保证同一会话固定落到同一 Prefill 实例）：Decode 侧启用 `save_only` 时，**不要求 Prefill 节点设置 `IAXL_DDR_POOL_SIZE_GB=0`**——Prefill 既可设为 `0`（纯远端模式），也可设为 `>0`（混合分层模式 `HybridKVStore`，查询时会自动拼接本地 DDR 命中的前段块与远端 Daemon 中由 Decode 回写的后段块；此时需保证 Prefill 本地与远端 Daemon 的压缩开关及参数一致）；
    3. **多 Prefill 实例负载均衡场景**：**必须保证所有 Prefill 实例同样设置 `IAXL_DDR_POOL_SIZE_GB=0`（纯远端模式）**，避免前段 Prompt KV 仅留在某个 Prefill 节点的私有本地 DDR 中，导致下一轮请求被分发到其他 Prefill 节点时出现前缀空洞、无法命中远端已保存的 Decode KV。
  - **TP 一致性要求**：开启 Decode KV Cache 复用时，**Decode 节点、Prefill 节点与远端 Daemon 三者的 `TP_SIZE`（及 `IAXL_RDMA_TP_SIZE`）必须完全一致**。
  - **工作流程**：Decode 节点同样挂载 `MultiConnector = [NixlConnector (kv_role=kv_consumer), KVShrinkConnector (kv_role=kv_producer, KVSHRINK_ROLE=save_only)]`。首步接管请求时不参与 `get_num_new_matched_tokens` 查询；在 Decode 生成过程中，每当新生成的 Token 凑满一个完整 Chunk（`KVSHRINK_SAVE_CHUNK_TOKENS`，默认 `256` tokens）时，通过 GDR 异步写回 `remote_pool.daemon`；请求结束时末尾不足一个 Chunk 的剩余部分不做补齐回写，下一轮对话调度到 Prefill 节点时命中已保存的全部 Prompt + Answer Chunk，剩余少量尾部 Token 与新问题一并由 Prefill 节点重算。
- **P/D 路由转发层（Router / Proxy）**：将客户端请求先以 `max_tokens=1, do_remote_decode=True` 发给 Prefill，拿到返回的 `kv_transfer_params` 后转发给 Decode 流式生成后续 Token。仓库提供 [`examples/pd_disagg_proxy.py`](../../examples/pd_disagg_proxy.py)，也可对接官方 `vllm-router --vllm-pd-disaggregation`。

```mermaid
flowchart LR
    Client["Client"] --> Proxy["P/D Proxy (:9000)<br/>examples/pd_disagg_proxy.py"]
    Proxy -->|"1. max_tokens=1<br/>do_remote_decode=True"| P["Prefill 集群 (:8100)<br/>MultiConnector:<br/>Nixl(producer) + KVShrink(both)"]
    P <==>|"跨请求 GDR 读写历史 KV"| Daemon["远端共享 Daemon (:5555)<br/>(QAT 压缩 + 共享 DDR/SSD)"]
    Proxy -->|"2. 原请求 + kv_transfer_params"| D["Decode 集群 (:8200)<br/>默认: 仅 Nixl(consumer)<br/>可选复用: MultiConnector + KVShrink(save_only)"]
    P ==>|"3. 当次请求 1-hop<br/>GPU-to-GPU NIXL READ"| D
    D -.->|"4. [可选 save_only, DDR=0]<br/>满 Chunk(256 tok) 异步 GDR 写回"| Daemon
```

#### （1）P/D 分离专用参数说明

| 参数 / 环境变量 | 适用端 | 示例值 | 说明 |
| :--- | :--- | :--- | :--- |
| `VLLM_NIXL_SIDE_CHANNEL_HOST` | Prefill & Decode | `10.10.10.11` | `NixlConnector` 交换显存元数据的监听/通告地址，需填写对端可达的本机 IP |
| `VLLM_NIXL_SIDE_CHANNEL_PORT` | Prefill & Decode | Prefill `5600`，Decode `5610` | `NixlConnector` 侧信道端口；**同机部署多个实例时必须错开** |
| `UCX_NET_DEVICES` | Prefill & Decode | `mlx5_1:1` | 指定 `NixlConnector` P$\leftrightarrow$D 传输使用的激活 RoCE 网口（多子网环境下避免跨子网网卡错配）；不影响 `KVShrinkConnector` 内部按 `IAXL_RDMA_CLIENT_NIC_IPS` 独立选卡 |
| `KVSHRINK_ROLE` | Decode（可选，默认空） | `save_only` | **不设置时默认不开启 Decode KV 复用**；设为 `save_only`（或在子连接器 JSON 中设 `"kvshrink_role": "save_only"`）时开启 Decode 生成期异步回写，**要求 Decode 端配置 `IAXL_RDMA_ENABLE=1` 且 `IAXL_DDR_POOL_SIZE_GB=0`**（单 Prefill 实例下不要求 Prefill 端 `IAXL_DDR_POOL_SIZE_GB=0`；多 Prefill 实例负载均衡下 Prefill 端也须设为 `0`），且 P/D 与 Daemon 的 `TP_SIZE` 必须相同 |
| `KVSHRINK_SAVE_CHUNK_TOKENS` | Decode（可选） | 默认 `256` | `save_only` 模式下触发后台 GDR 异步回写的完整 Chunk 大小（单位：tokens，未满一个 Chunk 的尾部不做补齐回写） |
| `IAXL_RDMA_UCX_TLS` | Prefill & Decode（可选） | 默认 `rc,cuda_copy,cuda_ipc` | 仅控制 `IAXL` 连接远端 Daemon 的 UCX 传输层，与进程级的 `UCX_TLS` 相互隔离 |
| `KV_TRANSFER_CONFIG` | Prefill & Decode | 见下方启动步骤 | 传给 `vllm serve --kv-transfer-config` 的 JSON 配置；未设置时 `examples/kvshrink-vllm-serve.sh` 默认沿用非 P/D 的单 `KVShrinkConnector` 配置 |

> **重要注意事项**：
> 1. **子连接器顺序**：`MultiConnector.connectors` 数组中请固定将 `NixlConnector` 放在第 1 项、`KVShrinkConnector` 放在第 2 项。
> 2. **Decode KV 复用的拓扑约束**：一旦在 Decode 端开启 `KVSHRINK_ROLE=save_only`：
>    - Decode 端必须配置 `IAXL_RDMA_ENABLE=1` 和 `IAXL_DDR_POOL_SIZE_GB=0`（纯远端模式）；
>    - Prefill 端必须配置 `IAXL_RDMA_ENABLE=1`：**单 Prefill 实例**时，不要求 Prefill 端 `IAXL_DDR_POOL_SIZE_GB=0`（可设为 `>0` 使用混合分层模式，需保证本地压缩参数与远端 Daemon 一致）；**多 Prefill 实例负载均衡**时，所有 Prefill 实例必须配置 `IAXL_DDR_POOL_SIZE_GB=0`；
>    - **Prefill、Decode、远端 Daemon 三者的 `TP_SIZE`、`PYTHONHASHSEED`、`block_size` 必须完全一致**。
> 3. **KV 布局一致性**：启用 `NixlConnector` 后，非 MLA 模型的 GPU KV 布局会自动切换为 `LBHNC`。首次从非 P/D 模式切换到 P/D 模式时，请为 Daemon 指定新的 `IAXL_CACHE_DIR`（或清空旧 `_data` 目录）。

#### （2）配置与启动步骤示例（远端存储节点 Daemon + 计算节点 Prefill & Decode）

以下示例对应典型拓扑：远端存储节点为 `10.10.10.10,10.10.11.10`，计算节点为 `10.10.10.11,10.10.11.11`（GPU 0,1 运行 TP=2 Prefill，GPU 2,3 运行 TP=2 Decode；多机部署时只需将 Decode 放到另一台 GPU 节点并替换其 IP）。

1. **在远端存储节点（`10.10.10.10`）启动共享 Daemon**：

   ```bash
   # 在存储节点的 iaxl.vllm 容器内执行
   export IAXL_RDMA_ENABLE=1
   export IAXL_RDMA_DAEMON_NIC_IPS="10.10.10.10,10.10.11.10"
   export IAXL_RDMA_DAEMON_PORT=5555
   export IAXL_RDMA_TP_SIZE=2
   export TP_SIZE=2
   export IAXL_DDR_POOL_SIZE_GB=24
   export IAXL_CACHE_DIR="_data/kvcache_pd_daemon"
   export IAXL_KV_COMPRESSION=1
   export IAXL_QAT_ZIP_ENABLE=1
   export IAXL_KV_DATA_SHUFFLE=1
   ./examples/kvshrink-daemon.sh
   ```

2. **启动 Prefill 实例（GPU 0,1）**：

   ```bash
   export PYTHONHASHSEED=42
   export MODEL="/mnt/data/models/Qwen2.5-32B-Instruct"
   export TP_SIZE=2
   export CUDA_VISIBLE_DEVICES=0,1
   export PORT=8100

   # 1) NixlConnector P->D 直传配置
   export VLLM_NIXL_SIDE_CHANNEL_HOST=10.10.10.11
   export VLLM_NIXL_SIDE_CHANNEL_PORT=5600
   export UCX_NET_DEVICES=mlx5_1:1

   # 2) IAXL 远端连接配置
   # 注：单 Prefill 实例场景下（无论 Decode 端是否开启 save_only），此处 IAXL_DDR_POOL_SIZE_GB 均可设为 >0（混合分层模式）或 0（纯远端模式）；
   # 多 Prefill 实例负载均衡且 Decode 端开启 save_only 时，此处必须设为 0（纯远端模式）。
   export IAXL_RDMA_ENABLE=1
   export IAXL_DDR_POOL_SIZE_GB=0
   export IAXL_RDMA_DAEMON_NIC_IPS="10.10.10.10,10.10.11.10"
   export IAXL_RDMA_CLIENT_NIC_IPS="10.10.10.11,10.10.11.11"
   export IAXL_RDMA_DAEMON_PORT=5555
   export IAXL_RDMA_TP_SIZE=2
   export IAXL_CLIENT_ID="pd_prefill1"
   export VLLM_CPU_OMP_THREADS_BIND="0-8|9-17"

   # 3) 挂载 MultiConnector
   export KV_TRANSFER_CONFIG='{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_load_failure_policy":"fail"},{"kv_connector":"KVShrinkConnector","kv_connector_module_path":"kvshrink.kvshrink_connector","kv_role":"kv_both"}]}}'
   export MAX_MODEL_LEN=16384
   export VLLM_LOG_FILE=log.pd-prefill
   ./examples/kvshrink-vllm-serve.sh
   ```

3. **启动 Decode 实例（GPU 2,3，二选一）**：

   - **方式 A（默认，不开启 Decode KV Cache 复用）**：

     ```bash
     export PYTHONHASHSEED=42
     export MODEL="/mnt/data/models/Qwen2.5-32B-Instruct"
     export TP_SIZE=2
     export CUDA_VISIBLE_DEVICES=2,3
     export PORT=8200

     export VLLM_NIXL_SIDE_CHANNEL_HOST=10.10.10.11
     export VLLM_NIXL_SIDE_CHANNEL_PORT=5610   # 同机部署时须与 Prefill (5600) 错开
     export UCX_NET_DEVICES=mlx5_1:1
     export VLLM_CPU_OMP_THREADS_BIND="36-44|45-53"

     vllm serve "$MODEL" \
         --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_load_failure_policy":"fail"}' \
         -tp "$TP_SIZE" \
         --trust-remote-code \
         --max-model-len 16384 \
         --port "$PORT" \
         --no-enable-prefix-caching \
         --gpu-memory-utilization 0.85 \
         2>&1 | tee log.pd-decode
     ```

   - **方式 B（可选开启 Decode KV Cache 复用：Decode 端固定 `IAXL_DDR_POOL_SIZE_GB=0`；单 Prefill 实例不要求 Prefill 端为 `0`，多 Prefill 负载均衡时 Prefill 端也须设为 `0`；三方 `TP_SIZE` 相同）**：

     ```bash
     export PYTHONHASHSEED=42
     export MODEL="/mnt/data/models/Qwen2.5-32B-Instruct"
     export TP_SIZE=2                          # 必须与 Prefill 及远端 Daemon 的 TP_SIZE 一致
     export CUDA_VISIBLE_DEVICES=2,3
     export PORT=8200

     # 1) NixlConnector 接收端配置
     export VLLM_NIXL_SIDE_CHANNEL_HOST=10.10.10.11
     export VLLM_NIXL_SIDE_CHANNEL_PORT=5610
     export UCX_NET_DEVICES=mlx5_1:1
     export VLLM_CPU_OMP_THREADS_BIND="36-44|45-53"

     # 2) 开启 Decode save_only 纯远端回写（压缩与 DDR Pool 全部由远端 Daemon 处理）
     export KVSHRINK_ROLE=save_only
     export KVSHRINK_SAVE_CHUNK_TOKENS=256
     export IAXL_RDMA_ENABLE=1
     export IAXL_DDR_POOL_SIZE_GB=0            # 固定为 0（纯远端模式）
     export IAXL_RDMA_DAEMON_NIC_IPS="10.10.10.10,10.10.11.10"
     export IAXL_RDMA_CLIENT_NIC_IPS="10.10.10.11,10.10.11.11"
     export IAXL_RDMA_DAEMON_PORT=5555
     export IAXL_RDMA_TP_SIZE=2
     export IAXL_CLIENT_ID="pd_decode1"

     export KV_TRANSFER_CONFIG='{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_load_failure_policy":"fail"},{"kv_connector":"KVShrinkConnector","kv_connector_module_path":"kvshrink.kvshrink_connector","kv_role":"kv_producer","kv_connector_extra_config":{"kvshrink_role":"save_only","save_chunk_tokens":256}}]}}'
     export MAX_MODEL_LEN=16384
     export VLLM_SERVE_EXTRA_ARGS="--gpu-memory-utilization 0.85"
     export VLLM_LOG_FILE=log.pd-decode
     ./examples/kvshrink-vllm-serve.sh
     ```

4. **启动 P/D 路由代理并发起验证请求**：

   ```bash
   # 支持传入多个 --prefill 和 --decode 实例地址实现轮询负载均衡
   python3 ./examples/pd_disagg_proxy.py \
       --host 0.0.0.0 --port 9000 \
       --prefill 127.0.0.1:8100 \
       --decode 127.0.0.1:8200

   # 发送测试请求
   curl -s http://localhost:9000/v1/chat/completions \
       -H "Content-Type: application/json" \
       -d '{"model":"/mnt/data/models/Qwen2.5-32B-Instruct","messages":[{"role":"user","content":"Hello!"}],"max_tokens":64}'
   ```

   - **观察 P$\rightarrow$D 传输生效**：Proxy 日志打印 `prefill=... -> decode=... blocks=N`，Decode 日志中无全量重算；
   - **观察 IAXL 跨请求复用生效**：重复发送长前缀请求时，Prefill 日志打印 `get_num_new_matched_tokens ... externally-cached tokens: <N>`，且 TTFT 大幅下降。

---

## 四、状态验证

在任意 HeadNode 上通过管理接口查看本地与远端混合连接状态：

```bash
curl -s http://localhost:18700/v1/cache/status | jq '.workers["0"] | {current_bytes, capacity_bytes, hybrid, remote: .remote.current_bytes}'
```

- `hybrid.remote_connected` 为 `true` 表示远端通道已就绪；`remote.current_bytes` 和 `remote.capacity_bytes` 在多 Daemon 集群中是所有节点的合计；
- 当本地 DDR 使用率达到 `0.75` 时，日志中会出现 `[spill] migrated N groups to remote DDR`，表示两阶段后台 Spill 正在将本地冷压缩块平滑迁移至远端共享池。

---

## 五、当前限制

- **不支持 Daemon 节点的动态增减**：HeadNode 只在启动时解析一次 `IAXL_RDMA_DAEMON_NIC_IPS`，并按各节点在 `|` 列表中的**位置序号**（而不是 IP）构建一致性哈希环。运行期增减 Daemon 节点无法被感知；修改列表（增加、删除或调整顺序）后必须重启所有 HeadNode。重启后部分 block 会映射到其他节点（删除中间节点会让后续节点序号整体前移，影响范围更大），原节点上已存储的 KV Cache 无法被 `has()` / `get()` 查找到，表现为命中率下降并重新计算。当前没有数据迁移 / 重平衡机制，原节点上的旧数据只能等待 LRU 淘汰。
