# mall-customer 智能客服服务

`mall-customer` 是 [mall](https://github.com/macrozheng/mall) 商城项目的独立客服子模块，基于 **FastAPI + LangGraph + SQLAlchemy(async) + DeepSeek** 实现。它不复制商城用户与订单数据，直接复用 `mall` 库中的 `ums_member`、`ums_admin`、`oms_order` 等表，并通过与 `mall-security` 完全一致的 JWT 规则共享登录态。

- 用户侧：在线咨询、历史会话、订单查询、AI 自动回复、转人工。
- 商户侧：客服工作台、会话认领/回复/关闭、AI 开关、向量知识库、订单检索、补偿审核、AI 轨迹审计。
- 智能客服：LangGraph 工作流（护栏 → 意图识别 → 消息规范化 → 订单/知识库 → 补偿决策 → 生成回复 → 发送消息），DeepSeek 不可用时自动降级为模板回复。
- 补偿协助：通过 **HTTP MCP** 查询订单快照、补偿政策并创建“待客服审核”的补偿草稿，AI 不会直接退款。

## 1. 功能清单

| 模块 | 能力 |
| --- | --- |
| 登录态 | 复用 mall-portal / mall-admin 的 JWT（Hutool 默认 HS256，兼容 HS512；毫秒级 `exp`、`Authorization: Bearer`），会员与管理员分 realm 校验 |
| 客服身份 | mall RBAC 新增“客服管理员”角色及 4 项资源；`/api/agent/**` 要求“客服管理员”或“超级管理员”角色 |
| 会话 | 会员维度自动获取/创建开放会话、消息分页、已读、关闭、重新发起 |
| 用户侧 | 发送文字消息、AI 自动回复、查看自己的订单及详情、WebSocket 实时收消息 |
| 商户侧 | 会话列表（状态/关键词/只看我的）、认领、人工回复、关闭、AI 开关、手动触发 AI、统计卡片 |
| 知识库 | 默认 11 条中文客服知识、CRUD、关键词检索 + 本地向量检索融合 |
| 向量库 | `cs_knowledge_vector` 分块存储、本地 hashing embedding（512 维、余弦相似度）、重建索引、索引状态、向量检索调试 |
| 订单 | 会员只能查自己的订单；客服可按订单号/会员名/状态检索；返回商品明细、金额、物流、收货信息 |
| 补偿协助 | 商品质量/破损/错发/少件/物流等售后问题识别、置信度评估、补偿方案（部分退款/全额退货退款/补发/不补偿）、客服人工修改确认 |
| HTTP MCP | `/mcp` JSON-RPC：`get_order_snapshot`、`get_compensation_policy`、`create_compensation_request`；仅创建待审核草稿 |
| 护栏 | 提示词注入、越权指令、系统提示探测、工具滥用、超范围问题、PII 掩码、输入长度限制 |
| AI 轨迹 | `cs_ai_run.trace` 记录用户原始反馈、规范化结果、工作流每步状态/耗时、检索、决策、MCP 调用、最终回复、token 消耗 |
| 实时 | `/ws/chat`（会员）、`/ws/agent`（客服），消息/已读/关闭事件广播 |

## 2. 架构

```text
mall-app-web / mall-admin-web
        │  (复用 mall 登录 Token)
        ▼
FastAPI (127.0.0.1:8090)
  ├─ /api/chat/**        会员侧 REST
  ├─ /api/agent/**       客服侧 REST（客服管理员 / 超级管理员）
  ├─ /mcp                HTTP MCP（内部工具调用，X-MCP-Token）
  ├─ /ws/chat|agent      WebSocket 实时消息
  ├─ LangGraph           guardrail → normalize → order/knowledge → decide → compose → send
  │     └─ MCP Client ──► /mcp ──► 订单快照 / 补偿政策 / 补偿草稿
  ├─ DeepSeek (langchain-openai, 可降级)
  └─ SQLAlchemy(async) ──► MySQL mall 库
        ├─ cs_conversation / cs_message / cs_ai_run / cs_knowledge
        ├─ cs_knowledge_vector / cs_compensation_request（v2）
        └─ ums_member / ums_admin / ums_role / ums_resource / oms_order ...（只读复用/RBAC）
```

目录结构：

```text
mall-customer/
├─ app/
│  ├─ main.py                   FastAPI 工厂、生命周期、健康检查、静态页
│  ├─ config.py                 pydantic-settings 配置
│  ├─ db.py                     异步引擎/会话/建表
│  ├─ models.py                 cs_* 模型 + mall 只读表映射
│  ├─ schemas.py                Pydantic 出入参
│  ├─ auth.py                   JWT 解析、会员/管理员认证、客服角色校验
│  ├─ ws_manager.py             WebSocket 连接池与广播
│  ├─ mcp_server.py             HTTP MCP JSON-RPC 服务端
│  ├─ api/                      auth/chat/agent/compensation/ws 路由
│  ├─ services/                 会话、订单、知识库、向量、补偿、MCP、AI、LangGraph、RBAC
│  └─ static/                   user.html / agent.html 演示页
├─ sql/schema.sql               全量建表（新库）
├─ sql/upgrade_v2.sql           v1→v2 增量 DDL
├─ scripts/upgrade_v2.py        幂等升级 + RBAC + 向量重建
├─ scripts/integration_test.py  三服务真实联调
├─ tests/                       pytest 单元/接口测试
├─ docs/进度文档.md              开发进度与代码审批待补充
├─ requirements.txt
└─ run.py
```

## 3. 快速开始

### 3.1 环境

- Python 3.11（conda 环境 `mall`）
- MySQL 8+，已存在 `mall` 库及 mall_backend 的表和数据
- Redis（mall-portal 登录依赖；地址 `E:\Developer\env\Redis-x64-5.0.14.1`）
- JDK 17+（运行 mall-admin / mall-portal，本项目联调用 JBR 21）
- 可选：DeepSeek API Key

```powershell
conda activate mall
cd E:\myProject\mall\mall-customer
pip install -r requirements.txt
```

### 3.2 配置

复制 `.env.example` 为 `.env`，至少填写数据库密码：

```ini
DB_PASSWORD=你的密码
DEEPSEEK_API_KEY_MALL=sk-xxx   # 不填则使用模板回复
```

也可以直接用系统环境变量（优先级高于 `.env`）：

```powershell
[Environment]::SetEnvironmentVariable('DB_PASSWORD', '你的密码', 'Machine')
[Environment]::SetEnvironmentVariable('DEEPSEEK_API_KEY_MALL', 'sk-xxx', 'Machine')
```

常用变量：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `HOST` / `PORT` | `127.0.0.1` / `8090` | 监听地址 |
| `DB_HOST` / `DB_PORT` / `DB_USER` / `DB_NAME` | `127.0.0.1` / `3306` / `root` / `mall` | MySQL 连接 |
| `DB_PASSWORD` | 空 | 数据库密码（必填） |
| `REDIS_URL` | `redis://127.0.0.1:6379/0` | 留空则健康检查显示 `disabled` |
| `JWT_MEMBER_SECRET` | `mall-portal-secret` | 必须与 mall-portal 一致 |
| `JWT_ADMIN_SECRET` | `mall-admin-secret` | 必须与 mall-admin 一致 |
| `AI_ENABLED` | `true` | 关闭后一律走模板回复 |
| `DEEPSEEK_API_KEY_MALL` | 空 | DeepSeek Key |
| `DEEPSEEK_MODEL` | `deepseek-chat` | 模型名 |
| `CS_AGENT_ROLES` | `客服管理员,超级管理员` | 可进入客服工作台的角色 |
| `RBAC_AUTO_SEED` | `true` | 启动时幂等补齐客服角色/资源/演示账号 |
| `CS_DEMO_ADMIN_PASSWORD` | `CsAgent@123` | 演示账号 csagent 首次创建密码 |
| `KNOWLEDGE_VECTOR_ENABLED` | `true` | 启用向量检索与索引 |
| `EMBEDDING_DIM` | `512` | 本地哈希向量维度 |
| `VECTOR_MIN_SCORE` | `0.12` | 向量召回最低余弦 |
| `COMPENSATION_MAX_AMOUNT` | `200` | 单笔补偿上限（同时不得超过订单实付） |
| `COMPENSATION_MIN_CONFIDENCE` | `0.65` | 低于该置信度不创建草稿，转人工 |
| `MCP_SHARED_SECRET` | `mall-customer-mcp-dev` | MCP 内部调用共享密钥 |
| `GUARDRAIL_ENABLED` | `true` | 提示词注入/越界/PII 护栏 |

### 3.3 升级数据库与客服 RBAC

新库可直接执行 `sql/schema.sql`；已有 v1 库执行：

```powershell
conda activate mall
cd E:\myProject\mall\mall-customer
python scripts/upgrade_v2.py
```

该脚本幂等完成：

1. 创建 `cs_knowledge_vector`、`cs_compensation_request`；
2. 为 `cs_ai_run` 补充 `trace_id/model/user_feedback/normalized/trace/token_usage/guardrail_flags`；
3. 写入“客服管理员”角色、4 项资源（`/api/agent/**`、`/api/agent/knowledge/**`、`/api/agent/compensation/**`、`/api/agent/ai-runs/**`）、角色资源关系；
4. 创建演示账号 `csagent`（密码取 `CS_DEMO_ADMIN_PASSWORD`），并分配客服角色；
5. 为默认知识库建立向量索引。

也可以用 `sql/upgrade_v2.sql` 手工执行 DDL，再调用 `POST /api/agent/knowledge/seed` 与 `POST /api/agent/vector/reindex`。

### 3.4 启动

```powershell
# 1) Redis（如未作为服务运行）
cd E:\Developer\env\Redis-x64-5.0.14.1
.\redis-server.exe redis.windows.conf

# 2) mall-admin（8080）与 mall-portal（8085）
$env:DB_PASSWORD = [Environment]::GetEnvironmentVariable('DB_PASSWORD','Machine')
$env:ALIYUN_KEY_ID = 'dev-key-id'          # admin 必填，否则启动占位符解析失败
$env:ALIYUN_KEY_SECRET = 'dev-key-secret'
java -jar E:\myProject\mall\mall_backend\mall-admin\target\mall-admin-1.0-SNAPSHOT.jar --spring.profiles.active=dev
java -jar E:\myProject\mall\mall_backend\mall-portal\target\mall-portal-1.0-SNAPSHOT.jar --spring.profiles.active=dev

# 3) 客服服务（首次启动自动创建 cs_* 表并写入默认知识库）
cd E:\myProject\mall\mall-customer
conda activate mall
python run.py
```

- 接口文档：http://127.0.0.1:8090/docs
- 会员演示页：http://127.0.0.1:8090/chat
- 客服工作台：http://127.0.0.1:8090/agent
- 健康检查：`GET /api/health`
- MCP：`POST http://127.0.0.1:8090/mcp`

## 4. 复用 mall 登录态与客服身份

服务不提供账号密码登录，直接校验 mall 已签发的 Token。

会员（mall-portal，默认 8085，**表单参数**）：

```powershell
$login = Invoke-RestMethod -Method Post -Uri http://localhost:8085/sso/login `
  -Body @{ username='test'; password='你的密码' }
$login.token
```

管理员（mall-admin，默认 8080，JSON）：

```powershell
$login = Invoke-RestMethod -Method Post -Uri http://localhost:8080/admin/login `
  -ContentType 'application/json' -Body '{"username":"csagent","password":"CsAgent@123"}'
$login.token
```

JWT 规则与 `mall-security` 保持一致：Hutool 默认 HS256（本服务同时兼容 HS512 历史 Token）、`sub`=用户名、`exp`=毫秒时间戳、请求头 `Authorization: Bearer <token>`；会员 Token 只能用会员接口，管理员 Token 只能用客服接口。

“客服管理员”是 mall RBAC 中的真实角色，不是硬编码白名单：

- 角色被禁用、账号 `status != 1`、角色不含 `客服管理员/超级管理员` 时，`/api/agent/**` 返回 **403**；
- 客服 Token 仍是 mall-admin Token，因此可以在 mall-admin 与客服工作台之间复用；
- `GET /api/auth/me` 会返回 `resources`（资源 URL 列表），演示页可据此决定入口。

## 5. API 一览

所有接口统一前缀 `/api`，除 `/api/health` 外都需要 `Authorization` 头。完整字段以 `/docs` 为准。

### 5.1 认证

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/auth/me` | 当前登录主体（会员/管理员）+ roles + resources |

### 5.2 会员侧（会员 Token）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/chat/conversations` | 我的会话列表 |
| POST | `/api/chat/conversations` | 获取/创建开放会话，可同时发送首条消息 |
| GET | `/api/chat/conversations/{id}` | 会话详情 + 消息（`before_id`/`limit`） |
| POST | `/api/chat/conversations/{id}/messages` | 发送消息，触发 AI 自动回复 |
| POST | `/api/chat/conversations/{id}/read` | 标记已读 |
| POST | `/api/chat/conversations/{id}/close` | 结束会话 |
| GET | `/api/chat/orders` | 我的订单 |
| GET | `/api/chat/orders/{order_sn}` | 我的订单详情 |

### 5.3 客服侧（客服管理员 / 超级管理员 Token）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/agent/stats` | 工作台统计 |
| GET | `/api/agent/conversations` | 会话列表（`status`/`keyword`/`assignee=me`/分页） |
| GET | `/api/agent/conversations/{id}` | 会话详情 |
| GET | `/api/agent/conversations/{id}/messages` | 消息列表 |
| POST | `/api/agent/conversations/{id}/claim` | 认领会话 |
| POST | `/api/agent/conversations/{id}/messages` | 人工回复（自动关闭该会话 AI） |
| POST | `/api/agent/conversations/{id}/read` | 标记已读 |
| POST | `/api/agent/conversations/{id}/close` | 结束会话 |
| POST | `/api/agent/conversations/{id}/ai-toggle` | 开/关 AI |
| POST | `/api/agent/conversations/{id}/ai-reply` | 手动触发一次 AI 回复 |
| GET | `/api/agent/orders` | 订单检索（`keyword`/`status`/分页） |
| GET | `/api/agent/orders/{order_sn}` | 订单详情 |
| GET/POST | `/api/agent/knowledge` | 知识库列表/新增（自动建向量） |
| PUT/DELETE | `/api/agent/knowledge/{id}` | 修改/删除（同步向量） |
| POST | `/api/agent/knowledge/seed` | 写入默认知识库并建索引 |
| GET | `/api/agent/vector/stats` | 向量索引统计 |
| POST | `/api/agent/vector/reindex` | 全量重建索引 |
| POST | `/api/agent/vector/knowledge/{id}/reindex` | 单条重建 |
| GET | `/api/agent/vector/search?q=` | 向量召回调试 |
| GET | `/api/agent/compensation` | 补偿申请列表（`status`/`keyword`/分页） |
| GET | `/api/agent/compensation/{id}` | 补偿详情 |
| POST | `/api/agent/compensation/{id}/review` | 客服修改并确认/驳回 |
| GET | `/api/agent/ai-runs` | AI 运行记录 |
| GET | `/api/agent/ai-runs/{id}` | 单次运行详情 |
| GET | `/api/agent/ai-runs/trace/{trace_id}` | 按 trace_id 查看完整决策轨迹 |

### 5.4 MCP（内部调用，`X-MCP-Token`）

`POST /mcp`，JSON-RPC 2.0：

```json
{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}
```

| 工具 | 说明 |
| --- | --- |
| `get_order_snapshot` | 按订单号/会员读取订单状态、实付、商品、物流、收货城市（脱敏） |
| `get_compensation_policy` | 返回问题类型对应的补偿政策文本 |
| `create_compensation_request` | 创建 `pending_agent_review` 草稿；校验订单归属、金额上限、全额退款状态 |

MCP 不是退款执行器：它只落“待审核草稿”，最终金额/方式由客服在 `/api/agent/compensation/{id}/review` 修改确认。

### 5.5 WebSocket

| 路径 | 鉴权 | 事件 |
| --- | --- | --- |
| `/ws/chat?token=...` | 会员 Token | `connected` / `message` / `conversation` / `conversation_closed` / `read` |
| `/ws/agent?token=...` | 客服管理员 Token | `connected` / `message` / `conversation` / `conversation_closed` / `read` |

客户端可发送 `{"type":"ping"}`、`{"type":"read","conversation_id":1}`。

## 6. AI 协助决策工作流

`app/services/agent_graph.py` 使用 LangGraph `StateGraph`：

```text
START → guardrail ─(blocked)─► guardrail_reply → send → END
             │
             └─(ok)─► normalize ─┬─ human ──────────────────────────► compose → send → END
                                  ├─ order/after_sale/订单号 ─► order_lookup → knowledge_lookup
                                  │                                      └─(需补偿且有订单)─► decide ─► compose
                                  └─ 其他 ─────────────────────► knowledge_lookup → compose → send → END
```

- **guardrail**：提示词注入、越权/系统提示探测、工具滥用、医疗/法律/编程等超范围问题；命中直接固定话术拒绝，不进入 LLM 决策，也不创建补偿草稿；手机号/身份证/银行卡在落库前掩码。
- **normalize（消息规范 Agent）**：把用户口语反馈整理为结构化 JSON：`issue_type / issue_summary / order_sn / requested_resolution / severity / evidence / confidence`；LLM 不可用时由规则兜底。
- **order_lookup**：按订单号或最近订单查当前会员订单，形成“订单事实”上下文，避免只凭用户描述决策。
- **knowledge_lookup**：关键词分 + 向量余弦融合召回。
- **decide**：将“用户反馈 + 规范化结果 + 订单事实 + 补偿政策”交给 LLM 做问题确认和方案建议；输出 `issue_confirmed / confidence / proposed_type / proposed_amount / reason / risk_flags`，并做确定性校验：
  - 置信度低于 `COMPENSATION_MIN_CONFIDENCE` → 不建草稿、转人工；
  - 部分退款不得超过实付与 `COMPENSATION_MAX_AMOUNT`；
  - 全额退货退款只允许待发货/已发货/已完成订单，金额等于实付，并强制人工复核；
  - 订单已关闭/未支付 → 不补偿。
- **MCP**：`get_compensation_policy` →（可选）`get_order_snapshot` → `create_compensation_request`，草稿状态固定 `pending_agent_review`。
- **compose**：有草稿时用确定性模板告知“已提交客服审核，最终以客服确认为准”，绝不声称“已退款”；无草稿则正常回答或转人工。
- **send**：写入 `cs_message`（`sender_type=ai`）并通过 WebSocket 推送。

### 6.1 AI 轨迹与 token

每次运行都会写入 `cs_ai_run`：

| 字段 | 内容 |
| --- | --- |
| `trace_id` | 一次决策的全局 ID，补偿草稿用它关联 |
| `user_feedback` | 用户原始反馈 |
| `normalized` | 消息规范 Agent 整理后的结构化结果 |
| `trace.steps` | 每个节点的状态、摘要、耗时 |
| `trace.guardrail` | 护栏命中项、风险等级、脱敏标记 |
| `trace.decision` | 问题确认、置信度、补偿建议、风险 |
| `trace.compensation` | MCP 草稿 ID/金额/状态 |
| `trace.final` | 最终回复与动作 |
| `token_usage` | 各次 LLM 调用的 input/output/total token 汇总 |
| `model` | 实际模型名 |
| `guardrail_flags` | 护栏标记（便于检索审计） |

客服工作台“补偿审核”里点击“轨迹”即可查看完整 JSON。

## 7. 测试

```powershell
cd E:\myProject\mall\mall-customer
conda activate mall
python -m pytest tests -q
```

- 单元/接口测试使用 SQLite + `httpx.ASGITransport`，不依赖 MySQL/Redis/DeepSeek。
- 覆盖：认证与越权、客服角色门禁、会话生命周期、会员/客服接口、订单权限、知识库 CRUD、向量索引/检索、MCP 工具与鉴权、补偿草稿/审核、护栏与注入拦截、AI 工作流幂等与降级、WebSocket 连接池。
- 当前结果：**38 passed**。

真实三服务联调（需 MySQL/Redis/admin/portal/customer 已启动）：

```powershell
conda activate mall
python scripts/integration_test.py
```

脚本会准备联调会员 `cstest` 的测试订单，验证：mall-admin 登录、mall-portal 表单登录、客服身份与资源、会员越权 401、向量检索、AI 破损补偿决策、MCP 草稿、完整轨迹、客服修改确认。当前结果：**22 checks 全部通过**。

## 8. 生产部署注意事项

1. **多 worker**：WebSocket 连接池是单进程内存实现；多 worker/多实例需改为 Redis Pub/Sub 广播。
2. **建表**：启动时 `create_all` 只适合当前阶段；生产用 `sql/schema.sql` + `scripts/upgrade_v2.py`，后续建议 Alembic。
3. **AI 异步**：自动回复运行在 FastAPI `BackgroundTasks`，进程重启会丢任务；生产建议任务队列（Celery/RQ/Arq）。
4. **MCP 暴露面**：`/mcp` 只应监听内网/本机，务必修改 `MCP_SHARED_SECRET`；不要把它暴露给公网。
5. **补偿权限**：AI 只能创建待审核草稿，退款执行仍需客服在业务系统操作；建议给审核接口加二次确认与操作日志。
6. **安全**：生产收紧 `CORS_ORIGINS`；`JWT_*_SECRET` 与 mall 后端一致并妥善保管；不要把 `.env` 提交仓库；演示账号 `csagent` 上线前改密或删除。
7. **向量模型**：默认本地 hashing 向量无需外部服务，语义泛化有限；可替换 `app/services/embedding_service.py` 为 bge/text-embedding-3 等模型，并保持 `EMBEDDING_DIM` 一致。
8. **HTTPS**：生产使用 `wss://`，页面与 API 同域或加入 CORS 白名单。

## 9. 与 mall_backend 的边界

- 本服务 **不修改** mall 的业务表结构与数据；`ums_member`、`oms_order` 等仅只读查询。
- 唯一写入 mall RBAC 的是“客服管理员”角色、资源、角色资源关系与演示账号，由 `scripts/upgrade_v2.py` / 启动种子显式、幂等完成。
- 客服数据独立存放在 `cs_*` 六张表，可随服务单独备份/迁移。
- 登录、用户、商品、订单仍以 mall_backend 为准；客服系统只做“咨询 + 订单只读查询 + 补偿草稿协助”，不执行真实退款。
