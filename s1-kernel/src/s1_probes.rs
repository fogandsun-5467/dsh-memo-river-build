//! S1 放行探针：代际 CAS 负对照 + 损坏库 quarantine 自愈。
//!
//! 这两条是实施方案 A11 要求的判据，不是"能编译就算过"：
//! 1. `probe_generation_cas_* ` —— 用**过期代际**去校验必须被拒（负对照），当前代际必须通过（正对照）。
//! 2. `probe_quarantine_* ` —— 喂一份**垃圾字节冒充的库**，必须被隔离成 `.bak` 并重建出可用库。
//!
//! 两条都直接打到 `crate::storage` 的 pub(crate) 内部，所以只能用 crate 内单测（不能用 integration test）。

use crate::storage::{self, SqliteStorageEngine, StorageOptions, WriteReceipt};
use rusqlite::{Connection, OpenFlags};
use std::path::PathBuf;

/// 每次用独立临时目录：storage 有全局注册表（按规范化路径），同路径二次 open 会被拒。
fn tmp_dir(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut p = std::env::temp_dir();
    p.push(format!("s1-{tag}-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(&p).expect("create temp dir");
    p
}

fn open_ro(db: &std::path::Path) -> Connection {
    Connection::open_with_flags(db, OpenFlags::SQLITE_OPEN_READ_ONLY).expect("open ro")
}

#[test]
fn probe_store_opens_and_applies_upstream_schema() {
    let dir = tmp_dir("open");
    let db = dir.join("knowledge_base.sqlite");

    let (_engine, ready) = SqliteStorageEngine::open_and_init(&db, StorageOptions::default())
        .expect("open_and_init 应成功");

    assert_eq!(ready.schema_version, 2, "schema_version 应为 2");
    assert_eq!(ready.database_generation, 0, "新库代际应为 0");

    // 抽查上游 27 表中的代表性表：本地原来缺的那 12 张必须都在
    let conn = open_ro(&db);
    let required = [
        "files", "chunks", "tags", "file_tags", "kv_store",
        "kbm_runtime_meta", "kbm_artifact_dependencies", "kbm_operation_receipts",
        "kbm_index_states", "kbm_prepared_plans", "kbm_file_versions",
        "kbm_memo_changed_tags", "kbm_pending_diary_asset_cleanup",
        "tag_index_baselines", "tag_index_baseline_entries",
        "chunk_index_baselines", "chunk_index_baseline_entries",
        "global_chunk_index_baselines", "global_chunk_index_baseline_entries",
        "tagmemo_artifacts", "rivermemo_artifacts",
    ];
    for t in required {
        let n: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name=?1",
                [t],
                |r| r.get(0),
            )
            .expect("count table");
        assert_eq!(n, 1, "缺表：{t}（上游 schema 未完整落地）");
    }

    assert_eq!(storage::read_generation(&conn).expect("read gen"), 0);
}

#[test]
fn probe_generation_cas_advances_and_rejects_stale() {
    let dir = tmp_dir("cas");
    let db = dir.join("knowledge_base.sqlite");

    let (engine, ready) = SqliteStorageEngine::open_and_init(&db, StorageOptions::default())
        .expect("open_and_init");
    assert_eq!(ready.database_generation, 0);

    // 一次"事实变更"写入：代际必须 +1
    let receipt: WriteReceipt = engine
        .submit_write(|tx| {
            tx.execute(
                "INSERT OR REPLACE INTO kv_store(key, value) VALUES ('s1-probe', 'v1')",
                [],
            )
            .map_err(|e| format!("kv write failed: {e}"))?;
            Ok(WriteReceipt {
                operation: "s1-probe-write".into(),
                database_generation: 0, // 由写 actor 用 facts_changed 决定真实推进
                facts_changed: true,
            })
        })
        .expect("submit_write 应成功");

    assert!(receipt.facts_changed, "facts_changed 应为 true");
    assert_eq!(receipt.database_generation, 1, "写后代际应为 1");

    let conn = open_ro(&db);

    // ── 负对照：拿**过期**代际去校验，必须被拒 ──
    let stale = storage::ensure_generation(&conn, 0).expect_err("过期代际必须被拒");
    assert!(
        stale.contains("KNOWLEDGE_STORE_DERIVED_GENERATION_CONFLICT"),
        "错误码不符，实际：{stale}"
    );

    // ── 正对照：当前代际必须通过 ──
    storage::ensure_generation(&conn, 1).expect("当前代际应通过");

    // 数据确实落盘
    let v: String = conn
        .query_row("SELECT value FROM kv_store WHERE key='s1-probe'", [], |r| r.get(0))
        .expect("读回 kv");
    assert_eq!(v, "v1");
}

#[test]
fn probe_quarantine_recovers_from_malformed_database() {
    let dir = tmp_dir("corrupt");
    let db = dir.join("knowledge_base.sqlite");

    // 写一坨垃圾冒充 SQLite 库
    std::fs::write(&db, b"NOT A SQLITE FILE --- garbage bytes for quarantine probe").expect("write garbage");

    let (_engine, ready) = SqliteStorageEngine::open_and_init(&db, StorageOptions::default())
        .expect("损坏库必须被隔离并重建，而不是直接失败");

    assert_eq!(ready.database_generation, 0, "重建后应为新库");

    // 必须留下 quarantine 隔离件（db 本体 被改名）
    let mut bak: Option<String> = None;
    for entry in std::fs::read_dir(&dir).expect("read dir") {
        let name = entry.expect("entry").file_name().to_string_lossy().to_string();
        if name.contains("startup-corrupt") && name.ends_with(".bak") {
            bak = Some(name);
        }
    }
    let bak = bak.expect("未发现 quarantine 产生的 .bak 隔离文件");
    assert!(bak.contains("knowledge_base.sqlite"), "隔离件命名异常：{bak}");

    // 重建后的库可用且为空
    let conn = open_ro(&db);
    let files: i64 = conn.query_row("SELECT COUNT(*) FROM files", [], |r| r.get(0)).expect("count files");
    assert_eq!(files, 0, "重建库应为空");
    let tables: i64 = conn
        .query_row("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='kbm_runtime_meta'", [], |r| r.get(0))
        .expect("count meta");
    assert_eq!(tables, 1, "重建库应已应用 schema");
}
