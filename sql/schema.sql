-- mall-customer 客服库表结构（MySQL 8+/9，utf8mb4）
-- 由 app/models.py 生成，包含 v2 向量库、补偿申请与 AI 轨迹字段

CREATE TABLE cs_ai_run (
	id BIGINT NOT NULL AUTO_INCREMENT,
	trace_id VARCHAR(36),
	conversation_id BIGINT NOT NULL,
	member_id BIGINT NOT NULL,
	message_id BIGINT,
	intent VARCHAR(32),
	action VARCHAR(32),
	confidence FLOAT,
	reply TEXT,
	tool_calls JSON,
	model VARCHAR(64),
	user_feedback TEXT,
	normalized JSON,
	trace JSON,
	token_usage JSON,
	guardrail_flags JSON,
	latency_ms INTEGER,
	success BOOL NOT NULL,
	error VARCHAR(500),
	created_at DATETIME NOT NULL,
	PRIMARY KEY (id)
);
CREATE INDEX ix_cs_ai_run_conversation_id ON cs_ai_run (conversation_id);
CREATE INDEX idx_cs_ai_run_conversation_created ON cs_ai_run (conversation_id, created_at);
CREATE INDEX ix_cs_ai_run_created_at ON cs_ai_run (created_at);
CREATE INDEX ix_cs_ai_run_member_id ON cs_ai_run (member_id);
CREATE INDEX ix_cs_ai_run_trace_id ON cs_ai_run (trace_id);

CREATE TABLE cs_compensation_request (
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
CREATE INDEX ix_cs_compensation_request_trace_id ON cs_compensation_request (trace_id);
CREATE INDEX ix_cs_compensation_request_conversation_id ON cs_compensation_request (conversation_id);
CREATE INDEX ix_cs_compensation_request_created_at ON cs_compensation_request (created_at);
CREATE INDEX ix_cs_compensation_request_status ON cs_compensation_request (status);
CREATE INDEX idx_cs_compensation_request_status_created ON cs_compensation_request (status, created_at);
CREATE INDEX ix_cs_compensation_request_order_sn ON cs_compensation_request (order_sn);
CREATE INDEX ix_cs_compensation_request_member_id ON cs_compensation_request (member_id);

CREATE TABLE cs_conversation (
	id BIGINT NOT NULL AUTO_INCREMENT,
	conversation_no VARCHAR(32) NOT NULL,
	member_id BIGINT NOT NULL,
	member_username VARCHAR(64) NOT NULL,
	member_nickname VARCHAR(64),
	status VARCHAR(16) NOT NULL,
	ai_enabled BOOL NOT NULL,
	assignee_id BIGINT,
	assignee_username VARCHAR(64),
	last_message VARCHAR(500),
	last_message_at DATETIME,
	unread_for_member INTEGER NOT NULL,
	unread_for_agent INTEGER NOT NULL,
	created_at DATETIME NOT NULL,
	updated_at DATETIME NOT NULL,
	closed_at DATETIME,
	PRIMARY KEY (id)
);
CREATE INDEX ix_cs_conversation_status ON cs_conversation (status);
CREATE INDEX idx_cs_conversation_member_status ON cs_conversation (member_id, status);
CREATE INDEX ix_cs_conversation_member_id ON cs_conversation (member_id);
CREATE UNIQUE INDEX ix_cs_conversation_conversation_no ON cs_conversation (conversation_no);
CREATE INDEX ix_cs_conversation_member_username ON cs_conversation (member_username);

CREATE TABLE cs_knowledge (
	id BIGINT NOT NULL AUTO_INCREMENT,
	title VARCHAR(200) NOT NULL,
	category VARCHAR(64) NOT NULL,
	question TEXT NOT NULL,
	answer TEXT NOT NULL,
	keywords VARCHAR(500),
	priority INTEGER NOT NULL,
	enabled BOOL NOT NULL,
	created_at DATETIME NOT NULL,
	updated_at DATETIME NOT NULL,
	PRIMARY KEY (id)
);
CREATE INDEX ix_cs_knowledge_category ON cs_knowledge (category);
CREATE INDEX ix_cs_knowledge_enabled ON cs_knowledge (enabled);

CREATE TABLE cs_knowledge_vector (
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
CREATE INDEX ix_cs_knowledge_vector_knowledge_id ON cs_knowledge_vector (knowledge_id);
CREATE INDEX ix_cs_knowledge_vector_content_hash ON cs_knowledge_vector (content_hash);

CREATE TABLE cs_message (
	id BIGINT NOT NULL AUTO_INCREMENT,
	conversation_id BIGINT NOT NULL,
	sender_type VARCHAR(16) NOT NULL,
	sender_id BIGINT,
	sender_name VARCHAR(64),
	content TEXT NOT NULL,
	content_type VARCHAR(16) NOT NULL,
	extra JSON,
	created_at DATETIME NOT NULL,
	PRIMARY KEY (id),
	FOREIGN KEY(conversation_id) REFERENCES cs_conversation (id) ON DELETE CASCADE
);
CREATE INDEX ix_cs_message_conversation_id ON cs_message (conversation_id);
CREATE INDEX idx_cs_message_conversation_id_id ON cs_message (conversation_id, id);
CREATE INDEX ix_cs_message_created_at ON cs_message (created_at);
CREATE INDEX ix_cs_message_sender_type ON cs_message (sender_type);
