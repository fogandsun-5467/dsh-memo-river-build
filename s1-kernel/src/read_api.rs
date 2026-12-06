//! S2b：读 API + 取代关系写 + 受控 raw 通道。
//!
//! 目的：让 `src/store.ts` 不再 import `node:sqlite`，全部读写经内核（唯一连接持有者）。
//! 公有方法签名保持不变，因此 16 个工具与 5 条流程零改动。
//!
//! SQL 逐条对齐 `src/store.ts` 现有实现（含 ORDER BY / JOIN 语义），不"优化"其行为。
//! 向量以 base64 传输，由 TS 侧还原 Float32Array。

use crate::storage::{self, WriteReceipt};
use base64::Engine as _;
use napi::bindgen_prelude::*;
use napi_derive::napi;
use rusqlite::types::ValueRef;
use rusqlite::{Connection, OpenFlags};
use serde_json::{json, Map, Value};

fn open_ro(path: &str) -> Result<Connection> {
    let c = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .map_err(|e| Error::from_reason(format!("open ro failed: {e}")))?;
    c.busy_timeout(std::time::Duration::from_secs(30))
        .map_err(|e| Error::from_reason(format!("busy_timeout failed: {e}")))?;
    Ok(c)
}

fn value_to_json(v: ValueRef<'_>) -> Value {
    match v {
        ValueRef::Null => Value::Null,
        ValueRef::Integer(i) => json!(i),
        ValueRef::Real(f) => json!(f),
        ValueRef::Text(t) => json!(String::from_utf8_lossy(t)),
        ValueRef::Blob(b) => json!(base64::engine::general_purpose::STANDARD.encode(b)),
    }
}

fn rows_to_json(stmt: &mut rusqlite::Statement<'_>, params: &[&dyn rusqlite::ToSql]) -> Result<String> {
    let cols: Vec<String> = stmt.column_names().iter().map(|s| s.to_string()).collect();
    let mut rows = stmt
        .query(params)
        .map_err(|e| Error::from_reason(format!("query failed: {e}")))?;
    let mut out: Vec<Value> = Vec::new();
    loop {
        let row = rows
            .next()
            .map_err(|e| Error::from_reason(format!("next failed: {e}")))?;
        let Some(row) = row else { break };
        let mut obj = Map::new();
        for (i, name) in cols.iter().enumerate() {
            let v: ValueRef<'_> = row
                .get_ref(i)
                .map_err(|e| Error::from_reason(format!("get_ref failed: {e}")))?;
            obj.insert(name.clone(), value_to_json(v));
        }
        out.push(Value::Object(obj));
    }
    serde_json::to_string(&out).map_err(|e| Error::from_reason(e.to_string()))
}

/// files 表（可按 diary_name 过滤），对齐 store.ts#files。
#[napi(js_name = "listFiles")]
pub fn list_files(db_path: String, diary_name: Option<String>) -> Result<String> {
    let c = open_ro(&db_path)?;
    let sql = match &diary_name {
        Some(_) => "SELECT id, path, diary_name, checksum, mtime, size, updated_at FROM files WHERE diary_name = ?1 ORDER BY id",
        None => "SELECT id, path, diary_name, checksum, mtime, size, updated_at FROM files ORDER BY id",
    };
    let mut stmt = c
        .prepare(sql)
        .map_err(|e| Error::from_reason(format!("prepare files failed: {e}")))?;
    match &diary_name {
        Some(d) => rows_to_json(&mut stmt, &[d]),
        None => rows_to_json(&mut stmt, &[]),
    }
}

/// chunks 表（vector 以 base64 返回），对齐 store.ts#chunks。
#[napi(js_name = "listChunks")]
pub fn list_chunks(db_path: String, diary_name: Option<String>) -> Result<String> {
    let c = open_ro(&db_path)?;
    let sql = match &diary_name {
        Some(_) => "SELECT c.id AS id, c.file_id AS file_id, c.chunk_index AS chunk_index, c.content AS content, c.vector AS vector FROM chunks c JOIN files f ON f.id = c.file_id WHERE f.diary_name = ?1 ORDER BY c.id",
        None => "SELECT id, file_id, chunk_index, content, vector FROM chunks ORDER BY id",
    };
    let mut stmt = c
        .prepare(sql)
        .map_err(|e| Error::from_reason(format!("prepare chunks failed: {e}")))?;
    match &diary_name {
        Some(d) => rows_to_json(&mut stmt, &[d]),
        None => rows_to_json(&mut stmt, &[]),
    }
}

/// tags 表（vector 以 base64 返回），对齐 store.ts#tags。
#[napi(js_name = "listTags")]
pub fn list_tags(db_path: String) -> Result<String> {
    let c = open_ro(&db_path)?;
    let mut stmt = c
        .prepare("SELECT id, name, vector FROM tags ORDER BY id")
        .map_err(|e| Error::from_reason(format!("prepare tags failed: {e}")))?;
    rows_to_json(&mut stmt, &[])
}

/// Tag 频次（跨篇数降序），对齐 store.ts#tagFrequency。
#[napi(js_name = "listTagFrequency")]
pub fn list_tag_frequency(db_path: String) -> Result<String> {
    let c = open_ro(&db_path)?;
    let mut stmt = c
        .prepare(
            "SELECT t.id AS id, t.name AS name, COUNT(DISTINCT ft.file_id) AS count
             FROM tags t LEFT JOIN file_tags ft ON ft.tag_id = t.id
             GROUP BY t.id ORDER BY count DESC, t.id ASC",
        )
        .map_err(|e| Error::from_reason(format!("prepare tagFrequency failed: {e}")))?;
    rows_to_json(&mut stmt, &[])
}

/// 某篇的 Tag 列表（按 position），对齐 store.ts#fileTags。
#[napi(js_name = "listFileTags")]
pub fn list_file_tags(db_path: String, file_id: i64) -> Result<String> {
    let c = open_ro(&db_path)?;
    let mut stmt = c
        .prepare(
            "SELECT ft.tag_id AS tag_id, t.name AS name, ft.position AS position
             FROM file_tags ft JOIN tags t ON t.id = ft.tag_id
             WHERE ft.file_id = ?1 ORDER BY ft.position",
        )
        .map_err(|e| Error::from_reason(format!("prepare fileTags failed: {e}")))?;
    rows_to_json(&mut stmt, &[&file_id])
}

/// chunk → 所属文件信息，对齐 store.ts#chunkOwners。
#[napi(js_name = "listChunkOwners")]
pub fn list_chunk_owners(db_path: String) -> Result<String> {
    let c = open_ro(&db_path)?;
    let mut stmt = c
        .prepare(
            "SELECT c.id AS cid, f.id AS fid, f.path AS path, f.diary_name AS diary, f.updated_at AS updated
             FROM chunks c JOIN files f ON f.id = c.file_id",
        )
        .map_err(|e| Error::from_reason(format!("prepare chunkOwners failed: {e}")))?;
    rows_to_json(&mut stmt, &[])
}

/// 取代关系（JOIN files 隐藏悬挂行），对齐 store.ts#supersessions。
#[napi(js_name = "listSupersessions")]
pub fn list_supersessions(db_path: String) -> Result<String> {
    let c = open_ro(&db_path)?;
    let mut stmt = c
        .prepare(
            "SELECT s.old_file_id AS o, s.new_file_id AS n, s.reason AS reason,
                    s.marked_at AS at, s.marked_by AS by
             FROM memo_supersessions s JOIN files f ON f.id = s.old_file_id",
        )
        .map_err(|e| Error::from_reason(format!("prepare supersessions failed: {e}")))?;
    rows_to_json(&mut stmt, &[])
}

/// 四项计数，对齐 store.ts#counts。
#[napi(js_name = "storeCounts")]
pub fn store_counts(db_path: String) -> Result<String> {
    let c = open_ro(&db_path)?;
    let one = |sql: &str| -> Result<i64> {
        c.query_row(sql, [], |r| r.get::<_, i64>(0))
            .map_err(|e| Error::from_reason(format!("count failed: {e}")))
    };
    let out = json!({
        "tags": one("SELECT COUNT(*) FROM tags")?,
        "files": one("SELECT COUNT(*) FROM files")?,
        "chunks": one("SELECT COUNT(*) FROM chunks")?,
        "fileTags": one("SELECT COUNT(*) FROM file_tags")?,
    });
    serde_json::to_string(&out).map_err(|e| Error::from_reason(e.to_string()))
}

/// 已入库文件路径列表，对齐 store.ts#filePaths。
#[napi(js_name = "listFilePaths")]
pub fn list_file_paths(db_path: String) -> Result<String> {
    let c = open_ro(&db_path)?;
    let mut stmt = c
        .prepare("SELECT path FROM files ORDER BY id")
        .map_err(|e| Error::from_reason(format!("prepare filePaths failed: {e}")))?;
    let rows = stmt
        .query_map([], |r| r.get::<_, String>(0))
        .map_err(|e| Error::from_reason(format!("query filePaths failed: {e}")))?;
    let mut out: Vec<String> = Vec::new();
    for r in rows {
        out.push(r.map_err(|e| Error::from_reason(format!("read path failed: {e}")))?);
    }
    serde_json::to_string(&out).map_err(|e| Error::from_reason(e.to_string()))
}

/// 读 kv_store 文本值。
#[napi(js_name = "getKvText")]
pub fn get_kv_text(db_path: String, key: String) -> Result<Option<String>> {
    let c = open_ro(&db_path)?;
    let v: Option<String> = c
        .query_row("SELECT value FROM kv_store WHERE key = ?1", [&key], |r| r.get(0))
        .ok();
    Ok(v)
}

/// 写 kv_store 文本值（走单写者）。
#[napi(js_name = "setKvText")]
pub fn set_kv_text(db_path: String, key: String, value: String) -> Result<()> {
    storage::with_registered_write(&db_path, move |tx| {
        tx.execute(
            "INSERT INTO kv_store (key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            rusqlite::params![key, value],
        )
        .map_err(|e| format!("kv 写入失败: {e}"))?;
        Ok(WriteReceipt {
            operation: "setKvText".into(),
            database_generation: 0,
            facts_changed: true,
        })
    })
    .map_err(|e| Error::from_reason(format!("setKvText 失败: {e}")))?;
    Ok(())
}

/// 标记取代关系（幂等 UPSERT），对齐 store.ts#markSuperseded。
#[napi(js_name = "markSuperseded")]
pub fn mark_superseded(
    db_path: String,
    old_file_id: i64,
    new_file_id: Option<i64>,
    reason: Option<String>,
    marked_by: String,
    marked_at: Option<i64>,
) -> Result<()> {
    let at = marked_at.unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0)
    });
    storage::with_registered_write(&db_path, move |tx| {
        tx.execute(
            "INSERT INTO memo_supersessions (old_file_id, new_file_id, reason, marked_at, marked_by)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(old_file_id) DO UPDATE SET
               new_file_id = excluded.new_file_id, reason = excluded.reason,
               marked_at = excluded.marked_at, marked_by = excluded.marked_by",
            rusqlite::params![old_file_id, new_file_id, reason, at, marked_by],
        )
        .map_err(|e| format!("markSuperseded 写入失败: {e}"))?;
        Ok(WriteReceipt {
            operation: "markSuperseded".into(),
            database_generation: 0,
            facts_changed: true,
        })
    })
    .map_err(|e| Error::from_reason(format!("markSuperseded 失败: {e}")))?;
    Ok(())
}

/// 解除取代标记，返回删除行数。
#[napi(js_name = "clearSupersession")]
pub fn clear_supersession(db_path: String, old_file_id: i64) -> Result<i64> {
    /* move 闭包带不出局部变量，用共享句柄回传（与 write_api 同法）——否则恒返 0，
     * 工具侧会报「本来就没有取代标记」，把成功删除说成无事可做。 */
    let changes = std::sync::Arc::new(std::sync::Mutex::new(0i64));
    let changes_w = std::sync::Arc::clone(&changes);
    storage::with_registered_write(&db_path, move |tx| {
        let n = tx
            .execute("DELETE FROM memo_supersessions WHERE old_file_id = ?1", [old_file_id])
            .map_err(|e| format!("clearSupersession 失败: {e}"))? as i64;
        *changes_w.lock().unwrap_or_else(|e| e.into_inner()) = n;
        Ok(WriteReceipt {
            operation: "clearSupersession".into(),
            database_generation: 0,
            facts_changed: n > 0,
        })
    })
    .map_err(|e| Error::from_reason(format!("clearSupersession 失败: {e}")))?;
    let out = *changes.lock().unwrap_or_else(|e| e.into_inner());
    Ok(out)
}

/// 清理源篇已不存在的悬挂行，返回清理条数。
#[napi(js_name = "pruneSupersessions")]
pub fn prune_supersessions(db_path: String) -> Result<i64> {
    /* 同 clearSupersession：move 闭包回传必须走共享句柄，否则恒返 0。 */
    let changes = std::sync::Arc::new(std::sync::Mutex::new(0i64));
    let changes_w = std::sync::Arc::clone(&changes);
    storage::with_registered_write(&db_path, move |tx| {
        let n = tx
            .execute(
                "DELETE FROM memo_supersessions WHERE old_file_id NOT IN (SELECT id FROM files)",
                [],
            )
            .map_err(|e| format!("pruneSupersessions 失败: {e}"))? as i64;
        *changes_w.lock().unwrap_or_else(|e| e.into_inner()) = n;
        Ok(WriteReceipt {
            operation: "pruneSupersessions".into(),
            database_generation: 0,
            facts_changed: n > 0,
        })
    })
    .map_err(|e| Error::from_reason(format!("pruneSupersessions 失败: {e}")))?;
    let out = *changes.lock().unwrap_or_else(|e| e.into_inner());
    Ok(out)
}

/// 强制 WAL checkpoint（对齐旧 store.ts#checkpoint 的用途）。
/// 注意：`PRAGMA wal_checkpoint` **不能在事务内执行**，所以这里不经 with_registered_write，
/// 而是另开一条同版本 rusqlite 连接（同进程同构建，锁表共享，安全）。
#[napi(js_name = "checkpointStore")]
pub fn checkpoint_store(db_path: String) -> Result<String> {
    let c = Connection::open(&db_path)
        .map_err(|e| Error::from_reason(format!("open for checkpoint failed: {e}")))?;
    c.busy_timeout(std::time::Duration::from_secs(30))
        .map_err(|e| Error::from_reason(format!("busy_timeout failed: {e}")))?;
    let (busy, log, ckpt): (i64, i64, i64) = c
        .query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })
        .map_err(|e| Error::from_reason(format!("wal_checkpoint failed: {e}")))?;
    Ok(format!("busy={busy} log={log} checkpointed={ckpt}"))
}

/// 受控 raw 读通道（给少数遗留调用点：sqlite_master 探查、体检 SQL）。
/// 只读连接，**不允许写**——写必须走具体 API 或 rawExec。
#[napi(js_name = "rawQueryJson")]
pub fn raw_query_json(db_path: String, sql: String, params_json: Option<String>) -> Result<String> {
    let params: Vec<Value> = match params_json {
        Some(raw) if !raw.trim().is_empty() => {
            serde_json::from_str(&raw).map_err(|e| Error::from_reason(format!("params 解析失败: {e}")))?
        }
        _ => Vec::new(),
    };
    let c = open_ro(&db_path)?;
    let mut stmt = c
        .prepare(&sql)
        .map_err(|e| Error::from_reason(format!("prepare rawQuery 失败: {e}")))?;
    let boxed: Vec<Box<dyn rusqlite::ToSql>> = params
        .iter()
        .map(|v| -> Box<dyn rusqlite::ToSql> {
            match v {
                Value::Null => Box::new(Option::<i64>::None),
                Value::Bool(b) => Box::new(*b as i64),
                Value::Number(n) => {
                    if let Some(i) = n.as_i64() {
                        Box::new(i)
                    } else {
                        Box::new(n.as_f64().unwrap_or(0.0))
                    }
                }
                Value::String(s) => Box::new(s.clone()),
                other => Box::new(other.to_string()),
            }
        })
        .collect();
    let refs: Vec<&dyn rusqlite::ToSql> = boxed.iter().map(|b| b.as_ref()).collect();
    rows_to_json(&mut stmt, &refs)
}

/// 受控 raw 写通道（走单写者）。返回受影响行数。
#[napi(js_name = "rawExec")]
pub fn raw_exec(db_path: String, sql: String, params_json: Option<String>) -> Result<i64> {
    let params: Vec<Value> = match params_json {
        Some(raw) if !raw.trim().is_empty() => {
            serde_json::from_str(&raw).map_err(|e| Error::from_reason(format!("params 解析失败: {e}")))?
        }
        _ => Vec::new(),
    };
    let changes = std::sync::Arc::new(std::sync::Mutex::new(0i64));
    let changes_w = std::sync::Arc::clone(&changes);
    storage::with_registered_write(&db_path, move |tx| {
        let boxed: Vec<Box<dyn rusqlite::ToSql>> = params
            .iter()
            .map(|v| -> Box<dyn rusqlite::ToSql> {
                match v {
                    Value::Null => Box::new(Option::<i64>::None),
                    Value::Bool(b) => Box::new(*b as i64),
                    Value::Number(n) => {
                        if let Some(i) = n.as_i64() {
                            Box::new(i)
                        } else {
                            Box::new(n.as_f64().unwrap_or(0.0))
                        }
                    }
                    Value::String(s) => Box::new(s.clone()),
                    other => Box::new(other.to_string()),
                }
            })
            .collect();
        let refs: Vec<&dyn rusqlite::ToSql> = boxed.iter().map(|b| b.as_ref()).collect();
        let n = if refs.is_empty() {
            // 无参数：可能是多语句 DDL，用 execute_batch（execute 不支持多语句）
            tx.execute_batch(&sql).map_err(|e| format!("rawExec 失败: {e}"))?;
            0i64
        } else {
            tx.execute(&sql, refs.as_slice())
                .map_err(|e| format!("rawExec 失败: {e}"))? as i64
        };
        *changes_w.lock().unwrap_or_else(|e| e.into_inner()) = n;
        Ok(WriteReceipt {
            operation: "rawExec".into(),
            database_generation: 0,
            facts_changed: n > 0,
        })
    })
    .map_err(|e| Error::from_reason(format!("rawExec 失败: {e}")))?;
    let out = *changes.lock().unwrap_or_else(|e| e.into_inner());
    Ok(out)
}
