-- mall-customer v2 增量升级（已有 v1 库执行一次；新库直接执行 schema.sql）
-- 包含：向量知识库、补偿申请、AI 轨迹字段（AI 轨迹字段也可由 scripts/upgrade_v2.py 幂等添加）

CREATE TABLE IF NOT EXISTS cs_knowledge_vector (
	id BIGINT NOT NULL AUTO_INCREMENT,
	knowledge_id BIGINT NOT NULL,
	chunk_index INTEGER NOT NULL,
	content TEXT NOT NULL,
	embedding JSON,
	dim INTEGER NOT NULL,
	model VARCHAR(64) NOT NULL,
	content_hash VARCHAR(64) NOT NULL,
	created_at DATETIME NOT NULL,
	PRIMARY KEY (id),
	CONSTRAINT uk_cs_kv_knowledge_chunk UNIQUE (knowledge_id, chunk_index),
	FOREIGN KEY(knowledge_id) REFERENCES cs_knowledge (id) ON DELETE CASCADE
);
CREATE INDEX ix_cs_knowledge_vector_content_hash ON cs_knowledge_vector (content_hash);
CREATE INDEX ix_cs_knowledge_vector_knowledge_id ON cs_knowledge_vector (knowledge_id);

CREATE TABLE IF NOT EXISTS cs_compensation_request (
	id BIGINT NOT NULL AUTO_INCREMENT,
	trace_id VARCHAR(36),
	conversation_id BIGINT NOT NULL,
	message_id BIGINT,
	member_id BIGINT NOT NULL,
	order_id BIGINT,
	order_sn VARCHAR(64),
	issue_type VARCHAR(32) NOT NULL,
	issue_summary TEXT NOT NULL,
	evidence TEXT,
	confidence FLOAT NOT NULL,
	proposed_type VARCHAR(32) NOT NULL,
	proposed_amount NUMERIC(10, 2),
	reason TEXT,
	risk_flags JSON,
	status VARCHAR(32) NOT NULL,
	reviewed_by BIGINT,
	reviewed_by_name VARCHAR(64),
	review_note TEXT,
	final_type VARCHAR(32),
	final_amount NUMERIC(10, 2),
	created_at DATETIME NOT NULL,
	reviewed_at DATETIME,
	PRIMARY KEY (id)
);
CREATE INDEX ix_cs_compensation_request_order_sn ON cs_compensation_request (order_sn);
CREATE INDEX ix_cs_compensation_request_member_id ON cs_compensation_request (member_id);
CREATE INDEX ix_cs_compensation_request_created_at ON cs_compensation_request (created_at);
CREATE INDEX ix_cs_compensation_request_trace_id ON cs_compensation_request (trace_id);
CREATE INDEX ix_cs_compensation_request_conversation_id ON cs_compensation_request (conversation_id);
CREATE INDEX ix_cs_compensation_request_status ON cs_compensation_request (status);

-- 已有 cs_ai_run 表时执行以下语句（scripts/upgrade_v2.py 会先检查再执行）：
ALTER TABLE cs_ai_run ADD COLUMN trace_id VARCHAR(36) NULL;
ALTER TABLE cs_ai_run ADD COLUMN model VARCHAR(64) NULL;
ALTER TABLE cs_ai_run ADD COLUMN user_feedback TEXT NULL;
ALTER TABLE cs_ai_run ADD COLUMN normalized JSON NULL;
ALTER TABLE cs_ai_run ADD COLUMN trace JSON NULL;
ALTER TABLE cs_ai_run ADD COLUMN token_usage JSON NULL;
ALTER TABLE cs_ai_run ADD COLUMN guardrail_flags JSON NULL;
CREATE INDEX ix_cs_ai_run_trace_id ON cs_ai_run (trace_id);

-- RBAC 数据由 scripts/upgrade_v2.py / app.services.rbac_service 幂等写入：
-- 角色：客服管理员；资源：/api/agent/**、/api/agent/knowledge/**、/api/agent/compensation/**、/api/agent/ai-runs/**

-- 列表查询复合索引（scripts/upgrade_v2.py 会检查后再创建，可重复执行）
CREATE INDEX idx_cs_message_conversation_id_id ON cs_message (conversation_id, id);
CREATE INDEX idx_cs_ai_run_conversation_created ON cs_ai_run (conversation_id, created_at);
CREATE INDEX idx_cs_compensation_request_status_created ON cs_compensation_request (status, created_at);
