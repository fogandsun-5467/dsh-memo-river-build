//! 本仓私有的 DDL（不在上游 schema.rs 里）。
//!
//! 为什么单独一份：`schema.rs` 是上游原样移植件，保持逐字节可比，方便将来对账。
//! 本仓独有的表放这里，由 `open_and_init_store` 在 schema 初始化之后补建（幂等）。

/// `memo_supersessions`：G3「记忆取代关系」——某篇日记的结论被哪篇取代。
/// 对应 TS 侧 `src/schema-local.ts` 的同名表定义。
pub(crate) const LOCAL_DDL: &[&str] = &[
    "CREATE TABLE IF NOT EXISTS memo_supersessions (
        old_file_id INTEGER PRIMARY KEY,
        new_file_id INTEGER,
        reason TEXT,
        marked_at INTEGER NOT NULL,
        marked_by TEXT
    );",
    "CREATE INDEX IF NOT EXISTS idx_memo_supersessions_new
        ON memo_supersessions(new_file_id);",
];
