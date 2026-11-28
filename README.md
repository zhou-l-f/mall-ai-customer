# mall-customer 智能客服服务

`mall-customer` 是 [mall](https://github.com/macrozheng/mall) 商城项目的独立客服子模块，基于 **FastAPI + LangGraph + SQLAlchemy(async) + DeepSeek** 实现。它不复制商城用户与订单数据，而是直接复用 `mall` 库中的 `ums_member`、`ums_admin`、`oms_order` 等表，并通过与 `mall-security` 完全一致的 JWT 规则共享登录态。

- 用户侧：在线咨询、历史会话、订单查询、AI 自动回复、转人工。
- 商户侧：客服工作台、会话认领/回复/关闭、AI 开关、知识库管理、订单检索、实时消息。
- 智能客服：LangGraph 工作流（意图识别 → 订单查询/知识库检索 → 生成回复 → 发送消息），DeepSeek 不可用时自动降级为模板回复。

## 1. 功能清单

| 模块 | 能力 |
| --- | --- |
| 登录态 | 复用 mall-portal / mall-admin 的 JWT（Hutool 默认 HS256，兼容 HS512；毫秒级 `exp`、`Authorization: Bearer`），会员与管理员分 realm 校验 |
| 会话 | 会员维度自动获取/创建开放会话、消息分页、已读、关闭、重新发起 |
| 用户侧 | 发送文字消息、AI 自动回复、查看自己的订单及详情、WebSocket 实时收消息 |
| 商户侧 | 会话列表（状态/关键词/只看我的）、认领、人工回复、关闭、AI 开关、手动触发 AI、统计卡片 |
| 知识库 | 默认 11 条中文客服知识、CRUD、关键词检索（中文二元组 + 关键词 + 优先级打分） |
| 订单 | 会员只能查自己的订单；客服可按订单号/会员名/状态检索；返回商品明细、金额、物流、收货信息 |
| AI 工作流 | 意图分类、订单号提取、订单工具调用、知识库检索、DeepSeek 生成、资料不足转人工、运行记录 `cs_ai_run` |
| 实时 | `/ws/chat`（会员）、`/ws/agent`（客服），消息/已读/关闭事件广播 |

## 2. 架构

```text
mall-app-web / mall-admin-web
        │  (复用 mall 登录 Token)
        ▼
FastAPI (127.0.0.1:8090)
  ├─ /api/chat/**      会员侧 REST
  ├─ /api/agent/**     客服侧 REST（管理员 Token）
  ├─ /ws/chat|agent    WebSocket 实时消息
  ├─ app/services/agent_graph.py  LangGraph 工作流
  │     classify → order_lookup / knowledge_lookup → compose → send
  ├─ DeepSeek (langchain-openai, 可降级)
  └─ SQLAlchemy(async) ──► MySQL mall 库
        ├─ cs_conversation / cs_message / cs_ai_run / cs_knowledge（本服务维护）
        └─ ums_member / ums_admin / oms_order / oms_order_item（只读复用）
```

目录结构：

```text
mall-customer/
├─ app/
│  ├─ main.py              FastAPI 工厂、生命周期、健康检查、静态页
│  ├─ config.py            pydantic-settings 配置
│  ├─ db.py                异步引擎/会话/建表
│  ├─ models.py            cs_* 模型 + mall 只读表映射
│  ├─ schemas.py           Pydantic 出入参
│  ├─ auth.py              JWT 解析与会员/管理员认证
│  ├─ ws_manager.py        WebSocket 连接池与广播
│  ├─ api/                 auth/chat/agent/ws 路由
│  ├─ services/            会话、订单、知识库、AI、LangGraph
│  └─ static/              user.html / agent.html 演示页
├─ sql/schema.sql          cs_* 建表语句（服务启动也会自动建表）
├─ tests/                  pytest 单元/接口测试
├─ docs/进度文档.md         开发进度与待办
├─ requirements.txt
└─ run.py
```

## 3. 快速开始

### 3.1 环境

- Python 3.11（已有 conda 环境 `mall`）
- MySQL 8+，已存在 `mall` 库及 mall_backend 的表和数据
- Redis（可选，仅健康检查使用；地址 `E:\Developer\env\Redis-x64-5.0.14.1`）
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
| `AI_MAX_HISTORY` | `10` | 带入 Prompt 的历史消息条数 |
| `KNOWLEDGE_SCORE_THRESHOLD` | `3.0` | 知识命中阈值，低于则转人工 |

### 3.3 启动

```powershell
# 1) 启动 Redis（如未作为服务运行）
cd E:\Developer\env\Redis-x64-5.0.14.1
.\redis-server.exe redis.windows.conf

# 2) 启动客服服务（首次启动会自动创建 cs_* 表并写入默认知识库）
cd E:\myProject\mall\mall-customer
conda activate mall
python run.py
```

- 接口文档：http://127.0.0.1:8090/docs
- 会员演示页：http://127.0.0.1:8090/chat
- 客服工作台：http://127.0.0.1:8090/agent
- 健康检查：`GET /api/health`

如需手动建表，执行 `sql/schema.sql`（只包含 `cs_*`，不会动 mall 现有表）。

## 4. 复用 mall 登录态

服务不提供账号密码登录，直接校验 mall 已签发的 Token。

会员（mall-portal，默认 8085）：

```powershell
$login = Invoke-RestMethod -Method Post -Uri http://localhost:8085/sso/login `
  -ContentType 'application/json' -Body '{"username":"test","password":"你的密码"}'
$login.token
```

管理员（mall-admin，默认 8080）：

```powershell
$login = Invoke-RestMethod -Method Post -Uri http://localhost:8080/admin/login `
  -ContentType 'application/json' -Body '{"username":"admin","password":"你的密码"}'
$login.token
```

把 Token 粘贴到演示页顶部输入框即可。JWT 规则与 `mall-security` 保持一致：Hutool 默认 HS256（本服务同时兼容 HS512 历史 Token）、`sub`=用户名、`exp`=毫秒时间戳、请求头 `Authorization: Bearer <token>`；会员 Token 只能用会员接口，管理员 Token 只能用客服接口。

## 5. API 一览

所有接口统一前缀 `/api`，除 `/api/health` 外都需要 `Authorization` 头。完整字段以 `/docs` 为准。

### 5.1 认证

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/auth/me` | 当前登录主体（会员或管理员） |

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

### 5.3 客服侧（管理员 Token）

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
| GET/POST | `/api/agent/knowledge` | 知识库列表/新增 |
| PUT/DELETE | `/api/agent/knowledge/{id}` | 修改/删除 |
| POST | `/api/agent/knowledge/seed` | 写入默认知识库 |

### 5.4 WebSocket

| 路径 | 鉴权 | 事件 |
| --- | --- | --- |
| `/ws/chat?token=...` | 会员 Token | `connected` / `message` / `conversation` / `conversation_closed` / `read` |
| `/ws/agent?token=...` | 管理员 Token | `connected` / `message` / `conversation` / `conversation_closed` / `read` |

客户端可发送 `{"type":"ping"}`、`{"type":"read","conversation_id":1}`。

## 6. AI 工作流

`app/services/agent_graph.py` 使用 LangGraph `StateGraph`：

```text
START → classify ─┬─ human ───────────────► compose → send → END
                  ├─ order / 含订单号 ──► order_lookup → knowledge_lookup → compose → send → END
                  └─ 其他 ──────────────► knowledge_lookup → compose → send → END
```

- **classify**：关键词规则识别 `order / after_sale / payment / coupon / product / invoice / address / member / human / other`，并提取订单号（`SK` 前缀或 18~23 位数字）。
- **order_lookup**：查询当前会员的订单（有订单号按订单号，否则最近 3 笔），格式化为上下文。
- **knowledge_lookup**：中文二元组 + 关键词 + 优先级打分，阈值 `KNOWLEDGE_SCORE_THRESHOLD`。
- **compose**：DeepSeek 生成客服口吻回复；API 不可用时使用模板；命中“转人工/投诉/报警”等关键词直接转人工。
- **send**：写入 `cs_message`（`sender_type=ai`）并通过 WebSocket 推送——即“发送消息工作流”的落点。
- 每次运行写入 `cs_ai_run`（意图、动作、耗时、成功/失败），便于审计与后续优化。

## 7. 测试

```powershell
cd E:\myProject\mall\mall-customer
conda activate mall
python -m pytest tests -q
```

- 使用 SQLite + `httpx.ASGITransport`，不依赖 MySQL/Redis/DeepSeek。
- 当前覆盖：认证与越权、会话生命周期、会员/客服接口、订单权限、知识库 CRUD、WebSocket 连接池、AI 工作流幂等与降级。
- 最近结果：**32 passed**。

## 8. 生产部署注意事项

1. **多 worker**：WebSocket 连接池当前是单进程内存实现；多 worker/多实例需改为 Redis Pub/Sub 广播。
2. **建表**：启动时用 SQLAlchemy `create_all` 幂等建表，适合当前阶段；后续建议引入 Alembic 迁移。
3. **AI 异步**：自动回复运行在 FastAPI `BackgroundTasks` 中，进程重启会丢失未完成任务；生产建议接入任务队列。
4. **安全**：默认 `CORS_ORIGINS=*` 仅便于本地联调，生产请收紧；`JWT_*_SECRET` 必须与 mall 后端一致并妥善保管；不要把 `.env` 提交到仓库。
5. **权限**：客服侧当前只校验“管理员登录”，未细分角色；如需按角色控制，可扩展 `ums_role` 判断。
6. **HTTPS**：生产使用 `wss://`，并将会员/客服页面部署到与 API 同域或加入 CORS 白名单。

## 9. 与 mall_backend 的边界

- 本服务 **不修改** mall 现有表结构与数据；`ums_*` / `oms_*` 仅只读查询。
- 客服数据独立存放在 `cs_*` 四张表，可随服务单独备份/迁移。
- 登录、用户、商品、订单仍以 mall_backend 为准；客服系统只做“咨询 + 订单只读查询”。
