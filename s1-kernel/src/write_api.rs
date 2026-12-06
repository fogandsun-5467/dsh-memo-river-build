//! S2a：把 JS 侧的业务写收口到 Rust 单写者。
//!
//! 设计取舍（记录在案）：
//! - 上游 `ingestion.rs` 2860 行，依赖 `index_handle`/`publication_gate`/
//!   `index_maintenance`/`index_lifecycle` 四个 reimpl 不具备的索引模块
//!   （上游索引基于 vcp-tdb-index，本仓基于 usearch，架构不同）。整体搬运会把 S2
//!   变成"再移植一套索引"。
//! - 因此这里只搬**"写收口"这一条不变量**：所有业务写经 `storage::with_registered_write`
//!   进唯一 writer actor，单事务落盘并推进代际。SQL 语义逐条对齐 `src/store.ts` 的
//!   `upsertTag` / `writeDiary`（position 1-based；GC 只回收本篇换掉的 Tag）。
//! - 已知偏离上游：不产出 index delta / publication gate 回执。属"索引换代"，S3/S4 随索引架构做。
//!
//! NAPI 命名沿用上游 camelCase（`openAndInitStore` 等），便于将来直接替换。

use crate::storage::{self, SqliteStorageEngine, StorageOptions, WriteReceipt};
use napi::bindgen_prelude::*;
use napi_derive::napi;
use rusqlite::{Connection, OpenFlags, OptionalExtension};
use serde::Deserialize;
use serde_json::json;

/// `openAndInitStore` 的返回（对齐上游 `NativeStoreState`）。
#[napi(object)]
pub struct NativeStoreState {
    pub db_path: String,
    pub schema_version: i64,
    pub database_generation: i64,
    pub accepting_writes: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct StoreOptionsInput {
    read_pool_size: Option<usize>,
    mmap_size: Option<i64>,
    busy_timeout_ms: Option<u64>,
    schema_version: Option<i64>,
}

#[derive(Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub(crate) struct PlannedFile {
    pub(crate) path: String,
    pub(crate) diary_name: String,
    pub(crate) checksum: String,
    pub(crate) mtime: i64,
    pub(crate) size: i64,
    #[serde(default)]
    pub(crate) expected_version: Option<i64>,
    #[serde(default)]
    pub(crate) chunk_start: usize,
    #[serde(default)]
    pub(crate) chunk_count: usize,
    #[serde(default)]
    pub(crate) tag_start: usize,
    #[serde(default)]
    pub(crate) tag_count: usize,
}

#[derive(Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub(crate) struct PlannedChunk {
    pub(crate) content: String,
    #[serde(default)]
    pub(crate) chunk_index: i64,
}

#[derive(Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub(crate) struct PlannedTag {
    pub(crate) name: String,
    #[serde(default)]
    pub(crate) position: i64,
}

#[derive(Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub(crate) struct IngestionPlan {
    #[serde(default)]
    pub(crate) operation_id: String,
    #[serde(default)]
    pub(crate) batch_id: String,
    #[serde(default)]
    pub(crate) dimension: i64,
    pub(crate) files: Vec<PlannedFile>,
    pub(crate) chunks: Vec<PlannedChunk>,
    pub(crate) tags: Vec<PlannedTag>,
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn open_ro(path: &str) -> Result<Connection> {
    let connection = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .map_err(|e| Error::from_reason(format!("open ro failed: {e}")))?;
    connection
        .busy_timeout(std::time::Duration::from_secs(30))
        .map_err(|e| Error::from_reason(format!("busy_timeout failed: {e}")))?;
    Ok(connection)
}

/// 打开并初始化中央存储根（等价上游 `openAndInitStore`）。
#[napi(js_name = "openAndInitStore")]
pub fn open_and_init_store(
    db_path: String,
    options_json: Option<String>,
) -> Result<NativeStoreState> {
    if db_path.trim().is_empty() {
        return Err(Error::from_reason("dbPath 不能为空"));
    }
    let parsed: Option<StoreOptionsInput> = match options_json {
        Some(raw) if !raw.trim().is_empty() => Some(
            serde_json::from_str(&raw)
                .map_err(|e| Error::from_reason(format!("optionsJson 解析失败: {e}")))?,
        ),
        _ => None,
    };
    let mut options = StorageOptions::default();
    if let Some(input) = parsed {
        if let Some(v) = input.read_pool_size {
            options.read_pool_size = v;
        }
        if let Some(v) = input.mmap_size {
            options.mmap_size = v;
        }
        if let Some(v) = input.busy_timeout_ms {
            options.busy_timeout_ms = v;
        }
        if let Some(v) = input.schema_version {
            options.schema_version = v;
        }
    }

    let (_engine, ready) = SqliteStorageEngine::open_and_init(&db_path, options)
        .map_err(|e| Error::from_reason(format!("openAndInitStore 失败: {e}")))?;

    // 补齐本仓私有表（上游 schema.rs 里没有；幂等，且同样走单写者事务）
    let local_db_path = db_path.clone();
    storage::with_registered_write(&local_db_path, |tx| {
        for ddl in crate::schema_local::LOCAL_DDL {
            tx.execute_batch(ddl)
                .map_err(|e| format!("本地 DDL 失败: {e}"))?;
        }
        Ok(WriteReceipt {
            operation: "local-ddl".to_string(),
            database_generation: 0,
            facts_changed: false, // 建表不算事实变更，不推进代际
        })
    })
    .map_err(|e| Error::from_reason(format!("本地 DDL 提交失败: {e}")))?;

    Ok(NativeStoreState {
        db_path: ready.db_path.clone(),
        schema_version: ready.schema_version,
        database_generation: ready.database_generation as i64,
        accepting_writes: true,
    })
}

/// 单事务写入：files + chunks + file_tags + tags（含本篇换掉 Tag 的零引用 GC）。
#[napi(js_name = "commitIngestionBatch")]
pub fn commit_ingestion_batch(
    db_path: String,
    plan_json: String,
    chunk_vectors: Float32Array,
    tag_vectors: Float32Array,
) -> Result<String> {
    let plan: IngestionPlan = serde_json::from_str(&plan_json)
        .map_err(|e| Error::from_reason(format!("planJson 解析失败: {e}")))?;
    let chunk_vec = chunk_vectors.to_vec();
    let tag_vec = tag_vectors.to_vec();
    commit_ingestion_core(&db_path, plan, &chunk_vec, &tag_vec)
        .map_err(Error::from_reason)
}

/// 核心实现（纯 Rust，便于 crate 内单测）：单事务写 files/chunks/file_tags/tags。
pub(crate) fn commit_ingestion_core(
    db_path: &str,
    plan: IngestionPlan,
    chunk_vec: &[f32],
    tag_vec: &[f32],
) -> std::result::Result<String, String> {
    let operation_id = plan.operation_id.clone();
    let batch_id = plan.batch_id.clone();
    let chunks: Vec<PlannedChunk> = plan.chunks.clone();
    let tags: Vec<PlannedTag> = plan.tags.clone();
    let files: Vec<PlannedFile> = plan.files.clone();
    let chunk_vec: Vec<f32> = chunk_vec.to_vec();
    let tag_vec: Vec<f32> = tag_vec.to_vec();
    if files.is_empty() {
        return Err("plan.files 为空".to_string());
    }

    // 回执累加器（move 闭包带不出局部变量）
    type Acc = (Vec<i64>, Vec<i64>, Vec<serde_json::Value>, Vec<String>, Vec<i64>, Vec<String>, Vec<String>);
    let acc = std::sync::Arc::new(std::sync::Mutex::new(Acc::default()));

    let receipt = {
        let acc = std::sync::Arc::clone(&acc);
        storage::with_registered_write(db_path, move |tx| {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as i64)
                .unwrap_or(0);

            for file in &files {
                // ── D-3 版本乐观锁 ──
                let current_version: i64 = tx
                    .query_row(
                        "SELECT version FROM kbm_file_versions WHERE path = ?1",
                        [&file.path],
                        |r| r.get(0),
                    )
                    .optional()
                    .map_err(|e| format!("读 file_version 失败: {e}"))?
                    .unwrap_or(0);
                if let Some(expected) = file.expected_version {
                    if expected != current_version {
                        let mut a = acc.lock().unwrap_or_else(|e| e.into_inner());
                        a.6.push(file.path.clone());
                        continue; // 版本冲突 → 记入 retryable，跳过
                    }
                }

                tx.execute(
                    "INSERT INTO files (path, diary_name, checksum, mtime, size, updated_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                     ON CONFLICT(path) DO UPDATE SET diary_name = excluded.diary_name,
                       checksum = excluded.checksum, mtime = excluded.mtime,
                       size = excluded.size, updated_at = excluded.updated_at",
                    rusqlite::params![file.path, file.diary_name, file.checksum, file.mtime, file.size, now],
                )
                .map_err(|e| format!("upsert files 失败: {e}"))?;

                let fid: i64 = tx
                    .query_row("SELECT id FROM files WHERE path = ?1", [&file.path], |r| r.get(0))
                    .map_err(|e| format!("读 file_id 失败: {e}"))?;

                // ── D-3 写入版本戳 ──
                tx.execute(
                    "INSERT INTO kbm_file_versions (path, version, exists_flag, checksum, mtime, size, updated_at)
                     VALUES (?1, ?2, 1, ?3, ?4, ?5, ?6)
                     ON CONFLICT(path) DO UPDATE SET version = excluded.version,
                       exists_flag = 1, checksum = excluded.checksum, mtime = excluded.mtime,
                       size = excluded.size, updated_at = excluded.updated_at",
                    rusqlite::params![file.path, current_version + 1, file.checksum, file.mtime, file.size, now],
                )
                .map_err(|e| format!("upsert kbm_file_versions 失败: {e}"))?;

                // 旧 chunk id 记入 removed（回执用）
                {
                    let mut stmt = tx
                        .prepare("SELECT id FROM chunks WHERE file_id = ?1")
                        .map_err(|e| format!("prepare 读旧 chunk 失败: {e}"))?;
                    let rows = stmt
                        .query_map([fid], |r| r.get::<_, i64>(0))
                        .map_err(|e| format!("query 旧 chunk 失败: {e}"))?;
                    for row in rows {
                        let id = row.map_err(|e| format!("读旧 chunk id 失败: {e}"))?;
                        acc.lock().unwrap_or_else(|e| e.into_inner()).1.push(id);
                    }
                }
                tx.execute("DELETE FROM chunks WHERE file_id = ?1", [fid])
                    .map_err(|e| format!("清旧 chunks 失败: {e}"))?;

                // ── D-1 批量：按 chunkStart/chunkCount 切片 ──
                let c_start = file.chunk_start.min(chunks.len());
                let c_end = (c_start + file.chunk_count.max(1)).min(chunks.len());
                for (k, chunk) in chunks[c_start..c_end].iter().enumerate() {
                    let global_i = c_start + k;
                    let blob: Option<Vec<u8>> = if !chunk_vec.is_empty() {
                        let per = chunk_vec.len() / chunks.len().max(1);
                        let lo = global_i * per;
                        let hi = ((global_i + 1) * per).min(chunk_vec.len());
                        Some(f32_bytes(&chunk_vec[lo..hi]))
                    } else {
                        None
                    };
                    tx.execute(
                        "INSERT INTO chunks (file_id, chunk_index, content, vector) VALUES (?1, ?2, ?3, ?4)",
                        rusqlite::params![fid, chunk.chunk_index, chunk.content, blob],
                    )
                    .map_err(|e| format!("insert chunk 失败: {e}"))?;
                    let cid = tx.last_insert_rowid();
                    let mut a = acc.lock().unwrap_or_else(|e| e.into_inner());
                    a.0.push(cid);
                    a.2.push(serde_json::json!({"chunkId": cid, "diaryName": file.diary_name, "vectorSlot": null}));
                }

                // 记下本篇换掉的 Tag（GC 用）
                let mut removed: Vec<i64> = Vec::new();
                {
                    let mut stmt = tx
                        .prepare("DELETE FROM file_tags WHERE file_id = ?1 RETURNING tag_id")
                        .map_err(|e| format!("prepare 回收 file_tags 失败: {e}"))?;
                    let rows = stmt
                        .query_map([fid], |r| r.get::<_, i64>(0))
                        .map_err(|e| format!("query 回收 file_tags 失败: {e}"))?;
                    for row in rows {
                        removed.push(row.map_err(|e| format!("read 回收 tag_id 失败: {e}"))?);
                    }
                }

                // ── D-1 批量：按 tagStart/tagCount 切片 ──
                let t_start = file.tag_start.min(tags.len());
                let t_end = (t_start + file.tag_count.max(0)).min(tags.len());
                for (i, tag) in tags[t_start..t_end].iter().enumerate() {
                    let existing: Option<i64> = tx
                        .query_row("SELECT id FROM tags WHERE name = ?1", [&tag.name], |r| r.get(0))
                        .optional()
                        .map_err(|e| format!("查 tag 失败: {e}"))?;
                    let tag_id = match existing {
                        Some(id) => id,
                        None => {
                            let blob: Option<Vec<u8>> = if !tag_vec.is_empty() {
                                let per = tag_vec.len() / tags.len().max(1);
                                let lo = (t_start + i) * per;
                                let hi = (((t_start + i) + 1) * per).min(tag_vec.len());
                                Some(f32_bytes(&tag_vec[lo..hi]))
                            } else {
                                None
                            };
                            tx.execute(
                                "INSERT INTO tags (name, vector) VALUES (?1, ?2)",
                                rusqlite::params![tag.name, blob],
                            )
                            .map_err(|e| format!("insert tag 失败: {e}"))?;
                            let nid = tx.last_insert_rowid();
                            let mut a = acc.lock().unwrap_or_else(|e| e.into_inner());
                            a.4.push(nid);
                            a.5.push(tag.name.clone());
                            nid
                        }
                    };
                    let position = if tag.position > 0 { tag.position } else { (i as i64) + 1 };
                    tx.execute(
                        "INSERT OR IGNORE INTO file_tags (file_id, tag_id, position) VALUES (?1, ?2, ?3)",
                        rusqlite::params![fid, tag_id, position],
                    )
                    .map_err(|e| format!("insert file_tags 失败: {e}"))?;
                }

                for tag_id in &removed {
                    tx.execute(
                        "DELETE FROM tags WHERE id = ?1 AND id NOT IN (SELECT tag_id FROM file_tags)",
                        [*tag_id],
                    )
                    .map_err(|e| format!("GC 零引用 tag 失败: {e}"))?;
                }

                let mut a = acc.lock().unwrap_or_else(|e| e.into_inner());
                a.3.push(file.diary_name.clone());
            }

            // 只有真的写入过才推进代际：版本冲突被全部跳过时不得虚增
            let wrote_anything = {
                let guard = acc.lock().unwrap_or_else(|e| e.into_inner());
                !guard.0.is_empty() || !guard.1.is_empty()
            };
            Ok(WriteReceipt {
                operation: "commitIngestionBatch".to_string(),
                database_generation: 0,
                facts_changed: wrote_anything,
            })
        })
        .map_err(|e| format!("commitIngestionBatch 失败: {e}"))?
    };

    // ── D-2 完整回执 ──
    let a = acc.lock().unwrap_or_else(|e| e.into_inner());
    let upserted_chunk_ids = a.0.clone();
    let removed_chunk_ids = a.1.clone();
    let upserted_chunks = a.2.clone();
    let mut affected_diaries: Vec<String> = a.3.clone();
    affected_diaries.dedup();
    let new_tag_ids = a.4.clone();
    let new_tag_names = a.5.clone();
    let retryable = a.6.clone();

    let out = serde_json::json!({
        "operationId": operation_id,
        "batchId": batch_id,
        "databaseGeneration": receipt.database_generation,
        "factsCommitted": receipt.facts_changed,
        "indexReady": true,
        "affectedDiaries": affected_diaries,
        "removedChunkIds": removed_chunk_ids,
        "upsertedChunkIds": upserted_chunk_ids,
        "upsertedChunks": upserted_chunks,
        "newTagIds": new_tag_ids,
        "newTagNames": new_tag_names,
        "retryableFiles": retryable,
    });
    serde_json::to_string(&out).map_err(|e| e.to_string())
}

/// 按 **tagId** 写一篇日记（对齐 store.ts#writeDiary 的入参契约）。
/// 返回 `{"fileId":n,"chunkId":n}`。
#[napi(js_name = "commitDiaryWithTagIds")]
pub fn commit_diary_with_tag_ids(
    db_path: String,
    plan_json: String,
    chunk_vector: Float32Array,
) -> Result<String> {
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct DiaryInput {
        path: String,
        diary_name: String,
        checksum: String,
        mtime: i64,
        size: i64,
        content: String,
        tag_ids: Vec<i64>,
    }
    let input: DiaryInput = serde_json::from_str(&plan_json)
        .map_err(|e| Error::from_reason(format!("diary plan 解析失败: {e}")))?;
    let chunk_vec = chunk_vector.to_vec();
    commit_diary_core(&db_path, input.path, input.diary_name, input.checksum, input.mtime, input.size, input.content, input.tag_ids, &chunk_vec)
        .map_err(Error::from_reason)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn commit_diary_core(
    db_path: &str,
    path: String,
    diary_name: String,
    checksum: String,
    mtime: i64,
    size: i64,
    content: String,
    tag_ids: Vec<i64>,
    chunk_vec: &[f32],
) -> std::result::Result<String, String> {
    let chunk_vec: Vec<f32> = chunk_vec.to_vec();
    // move 闭包带不出局部变量，用共享句柄回传
    let ids = std::sync::Arc::new(std::sync::Mutex::new((0i64, 0i64)));
    let ids_w = std::sync::Arc::clone(&ids);

    storage::with_registered_write(db_path, move |tx| {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0);

        tx.execute(
            "INSERT INTO files (path, diary_name, checksum, mtime, size, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(path) DO UPDATE SET diary_name = excluded.diary_name,
               checksum = excluded.checksum, mtime = excluded.mtime,
               size = excluded.size, updated_at = excluded.updated_at",
            rusqlite::params![path, diary_name, checksum, mtime, size, now],
        )
        .map_err(|e| format!("upsert files 失败: {e}"))?;

        let fid: i64 = tx
            .query_row("SELECT id FROM files WHERE path = ?1", [&path], |r| r.get(0))
            .map_err(|e| format!("读 file_id 失败: {e}"))?;
        *ids_w.lock().unwrap_or_else(|e| e.into_inner()) = (fid, 0);

        // F1（P1-1）：**原地 upsert**，保住 chunk 主键。
        // D 号 = chunk.id；若沿用「删了重插」，改写一次就换号，
        // 所有按 D 号引用的东西（supersede / 注入标注 / 用户对话）全部断链。
        // chunks 表没有 (file_id, chunk_index) 唯一约束，故用「先 UPDATE，未命中再 INSERT」。
        let blob: Option<Vec<u8>> = if chunk_vec.is_empty() { None } else { Some(f32_bytes(&chunk_vec)) };
        let updated = tx
            .execute(
                "UPDATE chunks SET content = ?2, vector = ?3 WHERE file_id = ?1 AND chunk_index = 0",
                rusqlite::params![fid, content, blob],
            )
            .map_err(|e| format!("update chunk 失败: {e}"))?;
        let cid = if updated > 0 {
            tx.query_row(
                "SELECT id FROM chunks WHERE file_id = ?1 AND chunk_index = 0 ORDER BY id LIMIT 1",
                [fid],
                |r| r.get::<_, i64>(0),
            )
            .map_err(|e| format!("读回 chunk id 失败: {e}"))?
        } else {
            // 首次写入，或历史多 chunk 文件：清掉 index<>0 的残留后插入
            tx.execute("DELETE FROM chunks WHERE file_id = ?1 AND chunk_index <> 0", [fid])
                .map_err(|e| format!("清多余 chunks 失败: {e}"))?;
            tx.execute(
                "INSERT INTO chunks (file_id, chunk_index, content, vector) VALUES (?1, 0, ?2, ?3)",
                rusqlite::params![fid, content, blob],
            )
            .map_err(|e| format!("insert chunk 失败: {e}"))?;
            tx.last_insert_rowid()
        };
        *ids_w.lock().unwrap_or_else(|e| e.into_inner()) = (fid, cid);

        let mut removed: Vec<i64> = Vec::new();
        {
            let mut stmt = tx
                .prepare("DELETE FROM file_tags WHERE file_id = ?1 RETURNING tag_id")
                .map_err(|e| format!("prepare 回收 file_tags 失败: {e}"))?;
            let rows = stmt
                .query_map([fid], |r| r.get::<_, i64>(0))
                .map_err(|e| format!("query 回收 file_tags 失败: {e}"))?;
            for row in rows {
                removed.push(row.map_err(|e| format!("read 回收 tag_id 失败: {e}"))?);
            }
        }

        for (i, tag_id) in tag_ids.iter().enumerate() {
            // position 1-based（VCP 约定）
            tx.execute(
                "INSERT OR IGNORE INTO file_tags (file_id, tag_id, position) VALUES (?1, ?2, ?3)",
                rusqlite::params![fid, tag_id, (i as i64) + 1],
            )
            .map_err(|e| format!("insert file_tags 失败: {e}"))?;
        }

        for tag_id in &removed {
            tx.execute(
                "DELETE FROM tags WHERE id = ?1 AND id NOT IN (SELECT tag_id FROM file_tags)",
                [*tag_id],
            )
            .map_err(|e| format!("GC 零引用 tag 失败: {e}"))?;
        }

        Ok(WriteReceipt {
            operation: "commitDiaryWithTagIds".to_string(),
            database_generation: 0,
            facts_changed: true,
        })
    })
    .map_err(|e| format!("commitDiaryWithTagIds 失败: {e}"))?;

    let (fid, cid) = *ids.lock().unwrap_or_else(|e| e.into_inner());
    Ok(serde_json::json!({ "fileId": fid, "chunkId": cid }).to_string())
}

/// 按名字 upsert 一个 Tag，返回 tag_id（对齐 store.ts#upsertTag）。
/// vector 传空数组 = 不写向量（与 store.ts 的 vector? 语义一致）。
#[napi(js_name = "upsertTag")]
pub fn upsert_tag(db_path: String, name: String, vector: Float32Array) -> Result<i64> {
    let blob: Option<Vec<u8>> = {
        let v = vector.to_vec();
        if v.is_empty() { None } else { Some(f32_bytes(&v)) }
    };
    let tag_id = upsert_tag_core(&db_path, name, blob)
        .map_err(Error::from_reason)?;
    Ok(tag_id)
}

pub(crate) fn upsert_tag_core(
    db_path: &str,
    name: String,
    blob: Option<Vec<u8>>,
) -> std::result::Result<i64, String> {
    let key = name.clone();
    // 闭包是 move 的：普通变量写进去出不来，必须用共享句柄带回结果
    let id_out = std::sync::Arc::new(std::sync::Mutex::new(0i64));
    let id_w = std::sync::Arc::clone(&id_out);
    storage::with_registered_write(db_path, move |tx| {
        let existing: Option<i64> = tx
            .query_row("SELECT id FROM tags WHERE name = ?1", [&key], |r| r.get(0))
            .optional()
            .map_err(|e| format!("查 tag 失败: {e}"))?;
        let id = match existing {
            Some(found) => {
                if let Some(bytes) = blob {
                    tx.execute(
                        "UPDATE tags SET vector = ?1 WHERE id = ?2",
                        rusqlite::params![bytes, found],
                    )
                    .map_err(|e| format!("更新 tag 向量失败: {e}"))?;
                }
                found
            }
            None => {
                tx.execute(
                    "INSERT INTO tags (name, vector) VALUES (?1, ?2)",
                    rusqlite::params![key, blob],
                )
                .map_err(|e| format!("insert tag 失败: {e}"))?;
                tx.last_insert_rowid()
            }
        };
        *id_w.lock().unwrap_or_else(|e| e.into_inner()) = id;
        Ok(WriteReceipt {
            operation: "upsertTag".into(),
            database_generation: 0,
            facts_changed: false, // 建 Tag 本身不推进代际（与写日记同事务时才由那次写推进）
        })
    })
    .map_err(|e| format!("upsertTag 失败: {e}"))?;
    let final_id = *id_out.lock().unwrap_or_else(|e| e.into_inner());
    Ok(final_id)
}

/// 删文件（tombstone + 清 chunks/file_tags + 删 files 行）。
#[napi(js_name = "commitDeleteBatch")]
pub fn commit_delete_batch(
    db_path: String,
    file_paths: Vec<String>,
    _ttl_ms: i64,
) -> Result<String> {
    if file_paths.is_empty() {
        return Ok(json!({ "removed": 0 }).to_string());
    }
    let total = file_paths.len();
    let paths = file_paths;
    let receipt = storage::with_registered_write(&db_path, move |tx| {
        let mut removed = 0i64;
        for path in &paths {
            let file_id: Option<i64> = tx
                .query_row("SELECT id FROM files WHERE path = ?1", [path], |r| r.get(0))
                .optional()
                .map_err(|e| format!("查 file_id 失败: {e}"))?;
            let Some(file_id) = file_id else { continue };
            // 墓碑字段（含 chunk 计数）必须在删 chunks **之前**读，否则 COUNT 恒为 0
            let (path_v, diary_v, chk_v, size_v, cc_v): (String, String, String, i64, i64) = tx
                .query_row("SELECT path, diary_name, checksum, size, (SELECT COUNT(*) FROM chunks WHERE file_id = ?1) FROM files WHERE id = ?1",
                    [file_id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)))
                .map_err(|e| format!("读墓碑字段失败: {e}"))?;
            tx.execute("DELETE FROM chunks WHERE file_id = ?1", [file_id])
                .map_err(|e| format!("删 chunks 失败: {e}"))?;
            tx.execute("DELETE FROM file_tags WHERE file_id = ?1", [file_id])
                .map_err(|e| format!("删 file_tags 失败: {e}"))?;
            // D-4：写墓碑（对齐上游 migration_deleted_files），供重灌判定
            let now_ms = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as i64).unwrap_or(0);
            tx.execute(
                "INSERT INTO migration_deleted_files (old_path, old_diary_name, checksum, size, chunk_count, deleted_at, expires_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                rusqlite::params![path_v, diary_v, chk_v, size_v, cc_v, now_ms, now_ms + 2_592_000_000i64],
            ).map_err(|e| format!("写墓碑失败: {e}"))?;
            tx.execute("DELETE FROM files WHERE id = ?1", [file_id])
                .map_err(|e| format!("删 files 失败: {e}"))?;
            removed += 1;
        }
        Ok(WriteReceipt {
            operation: "commitDeleteBatch".to_string(),
            database_generation: 0,
            facts_changed: removed > 0,
        })
    })
    .map_err(|e| Error::from_reason(format!("commitDeleteBatch 失败: {e}")))?;

    Ok(json!({
        "removed": total,
        "databaseGeneration": receipt.database_generation,
        "factsCommitted": receipt.facts_changed
    })
    .to_string())
}

/// 写 kv_store 向量。
#[napi(js_name = "setKvVector")]
pub fn set_kv_vector(db_path: String, key: String, vector: Float32Array) -> Result<String> {
    let blob = f32_bytes(&vector.to_vec());
    let receipt = storage::with_registered_write(&db_path, move |tx| {
        tx.execute(
            "INSERT INTO kv_store (key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            rusqlite::params![key, blob],
        )
        .map_err(|e| format!("kv 写入失败: {e}"))?;
        Ok(WriteReceipt {
            operation: "setKvVector".to_string(),
            database_generation: 0,
            facts_changed: true,
        })
    })
    .map_err(|e| Error::from_reason(format!("setKvVector 失败: {e}")))?;
    Ok(json!({ "databaseGeneration": receipt.database_generation }).to_string())
}

/// 读 kv_store 值（可能是向量 BLOB）。
#[napi(js_name = "getKvVector")]
pub fn get_kv_vector(db_path: String, key: String) -> Result<Option<Buffer>> {
    let connection = open_ro(&db_path)?;
    let value: Option<Vec<u8>> = connection
        .query_row("SELECT value FROM kv_store WHERE key = ?1", [&key], |r| r.get(0))
        .optional()
        .map_err(|e| Error::from_reason(format!("读 kv 失败: {e}")))?;
    Ok(value.map(Buffer::from))
}

/// 当前数据库代际。
#[napi(js_name = "databaseGeneration")]
pub fn database_generation(db_path: String) -> Result<i64> {
    let connection = open_ro(&db_path)?;
    let generation = storage::read_generation(&connection)
        .map_err(|e| Error::from_reason(format!("读代际失败: {e}")))?;
    Ok(generation as i64)
}

/// 关闭并注销该库的 storage 实例（释放 writer actor 与 read pool）。
#[napi(js_name = "shutdownStore")]
pub fn shutdown_store(db_path: String) -> Result<()> {
    storage::shutdown_registered(&db_path)
        .map_err(|e| Error::from_reason(format!("shutdownStore 失败: {e}")))
}
