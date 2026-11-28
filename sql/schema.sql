-- mall-customer 客服系统扩展表（MySQL 8+，与 mall 库共用 database）
-- 仅包含 cs_* 业务表；ums_*/oms_* 由 mall_backend 维护，不在此创建。

CREATE TABLE cs_ai_run (
	id BIGINT NOT NULL AUTO_INCREMENT, 
	conversation_id BIGINT NOT NULL, 
	member_id BIGINT NOT NULL, 
	message_id BIGINT, 
	intent VARCHAR(32), 
	action VARCHAR(32), 
	confidence FLOAT, 
	reply TEXT, 
	tool_calls JSON, 
	latency_ms INTEGER, 
	success BOOL NOT NULL, 
	error VARCHAR(500), 
	created_at DATETIME NOT NULL, 
	PRIMARY KEY (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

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
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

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
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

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
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 索引
CREATE INDEX ix_cs_ai_run_conversation_id ON cs_ai_run (conversation_id);
CREATE INDEX ix_cs_ai_run_created_at ON cs_ai_run (created_at);
CREATE INDEX ix_cs_ai_run_member_id ON cs_ai_run (member_id);
CREATE INDEX idx_cs_conversation_member_status ON cs_conversation (member_id, status);
CREATE UNIQUE INDEX ix_cs_conversation_conversation_no ON cs_conversation (conversation_no);
CREATE INDEX ix_cs_conversation_member_id ON cs_conversation (member_id);
CREATE INDEX ix_cs_conversation_member_username ON cs_conversation (member_username);
CREATE INDEX ix_cs_conversation_status ON cs_conversation (status);
CREATE INDEX ix_cs_knowledge_category ON cs_knowledge (category);
CREATE INDEX ix_cs_knowledge_enabled ON cs_knowledge (enabled);
CREATE INDEX ix_cs_message_conversation_id ON cs_message (conversation_id);
CREATE INDEX ix_cs_message_created_at ON cs_message (created_at);
CREATE INDEX ix_cs_message_sender_type ON cs_message (sender_type);
