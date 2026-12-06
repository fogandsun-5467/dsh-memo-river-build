//! S2a 放行探针：JS 写路径收口到 Rust 单写者后的行为验证。
//!
//! 证明三件事：
//! 1. 写路径真能落盘（files/chunks/file_tags/tags + 向量 BLOB），且代际推进；
//! 2. **未 open 直接写必须被拒**（负对照：证明写真的走注册表 + 单写者，不是绕过）；
//! 3. 改写会替换 chunk，并把本篇换掉且已零引用的 Tag 回收（对齐 store.ts 语义）。

use crate::storage;
use crate::write_api::{self, IngestionPlan, PlannedChunk, PlannedFile, PlannedTag};
use rusqlite::{Connection, OpenFlags};
use std::path::{Path, PathBuf};

fn tmp_dir(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut p = std::env::temp_dir();
    p.push(format!("s2-{tag}-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(&p).expect("create temp dir");
    p
}

fn open_ro(db: &Path) -> Connection {
    Connection::open_with_flags(db, OpenFlags::SQLITE_OPEN_READ_ONLY).expect("open ro")
}

fn plan(path: &str, content: &str, tags: &[&str]) -> IngestionPlan {
    IngestionPlan {
        operation_id: format!("op-{path}"),
        batch_id: "b1".to_string(),
        dimension: 8,
        files: vec![PlannedFile {
            path: path.to_string(),
            diary_name: "s2".to_string(),
            checksum: "abc".to_string(),
            mtime: 1,
            size: content.len() as i64,
            expected_version: None,
            chunk_start: 0,
            chunk_count: 1,
            tag_start: 0,
            tag_count: tags.len(),
        }],
        chunks: vec![PlannedChunk {
            content: content.to_string(),
            chunk_index: 0,
        }],
        tags: tags
            .iter()
            .enumerate()
            .map(|(i, name)| PlannedTag {
                name: name.to_string(),
                position: (i as i64) + 1,
            })
            .collect(),
    }
}

const VEC: [f32; 8] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];

#[test]
fn probe_write_path_lands_rows_and_advances_generation() {
    let dir = tmp_dir("write");
    let db = dir.join("knowledge_base.sqlite");
    let db_str = db.to_string_lossy().to_string();

    write_api::open_and_init_store(db_str.clone(), None).expect("openAndInitStore");

    let receipt = write_api::commit_ingestion_core(
        &db_str,
        plan("dailynote/s2/a.md", "# A\n正文", &["标签甲", "标签乙"]),
        &VEC,
        &VEC,
    )
    .expect("commitIngestionBatch");
    let parsed: serde_json::Value = serde_json::from_str(&receipt).expect("receipt json");
    assert_eq!(parsed["databaseGeneration"], 1, "写后代际应为 1，receipt={receipt}");

    let conn = open_ro(&db);
    let files: i64 = conn.query_row("SELECT COUNT(*) FROM files", [], |r| r.get(0)).unwrap();
    let chunks: i64 = conn.query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get(0)).unwrap();
    let tags: i64 = conn.query_row("SELECT COUNT(*) FROM tags", [], |r| r.get(0)).unwrap();
    let file_tags: i64 = conn.query_row("SELECT COUNT(*) FROM file_tags", [], |r| r.get(0)).unwrap();
    assert_eq!((files, chunks, tags, file_tags), (1, 1, 2, 2), "行数不符");

    // position 必须 1-based
    let min_pos: i64 = conn.query_row("SELECT MIN(position) FROM file_tags", [], |r| r.get(0)).unwrap();
    assert_eq!(min_pos, 1, "position 必须从 1 开始");

    // 向量 BLOB 落盘：8 个 f32 = 32 字节
    let vec_len: i64 = conn
        .query_row("SELECT LENGTH(vector) FROM chunks", [], |r| r.get(0))
        .unwrap();
    assert_eq!(vec_len, 32, "chunk 向量应为 32 字节");

    assert_eq!(storage::read_generation(&conn).unwrap(), 1);
}

#[test]
fn probe_write_before_open_is_rejected() {
    let dir = tmp_dir("notopen");
    let db = dir.join("knowledge_base.sqlite");
    let db_str = db.to_string_lossy().to_string();

    // 未 open（未注册）直接写：必须被单写者注册表挡下
    let err = write_api::commit_ingestion_core(
        &db_str,
        plan("dailynote/s2/b.md", "正文", &["标签丙"]),
        &VEC,
        &VEC,
    )
    .expect_err("未 open 就写必须失败");

    assert!(
        err.contains("KNOWLEDGE_STORE_NOT_REGISTERED"),
        "错误码不符，实际：{err}"
    );
    assert!(!db.exists(), "被拒的写不应创建库文件");
}

#[test]
fn probe_rewrite_replaces_chunk_and_gc_zero_ref_tag() {
    let dir = tmp_dir("rewrite");
    let db = dir.join("knowledge_base.sqlite");
    let db_str = db.to_string_lossy().to_string();
    write_api::open_and_init_store(db_str.clone(), None).expect("open");

    write_api::commit_ingestion_core(
        &db_str,
        plan("dailynote/s2/c.md", "第一版", &["旧标签A", "旧标签B"]),
        &VEC,
        &VEC,
    )
    .expect("first write");

    let conn = open_ro(&db);
    let first_chunk: i64 = conn.query_row("SELECT id FROM chunks", [], |r| r.get(0)).unwrap();
    drop(conn);

    // 改写：换掉全部 Tag
    write_api::commit_ingestion_core(
        &db_str,
        plan("dailynote/s2/c.md", "第二版", &["新标签X"]),
        &VEC,
        &VEC,
    )
    .expect("second write");

    let conn = open_ro(&db);
    let chunks: i64 = conn.query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get(0)).unwrap();
    assert_eq!(chunks, 1, "改写后仍应只有 1 个 chunk");
    let second_chunk: i64 = conn.query_row("SELECT id FROM chunks", [], |r| r.get(0)).unwrap();
    assert_ne!(first_chunk, second_chunk, "chunk 应被替换（新 id）");

    let content: String = conn.query_row("SELECT content FROM chunks", [], |r| r.get(0)).unwrap();
    assert_eq!(content, "第二版", "内容应更新");

    // 旧标签零引用必须被回收，新标签留存
    let tags: i64 = conn.query_row("SELECT COUNT(*) FROM tags", [], |r| r.get(0)).unwrap();
    assert_eq!(tags, 1, "旧 Tag 应被 GC，只剩新标签，实际 {tags}");
    let name: String = conn.query_row("SELECT name FROM tags", [], |r| r.get(0)).unwrap();
    assert_eq!(name, "新标签X");

    assert_eq!(storage::read_generation(&conn).unwrap(), 2, "两次写应推进到代际 2");
}
