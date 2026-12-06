/**
 * D 编号的唯一口径 = **chunk id**。
 *
 * 历史背景（D108 记过）：本插件对外有两套 D 号——
 *   · `memo_recall` / 被动注入 / `memo_read` 输出的是 **chunk id**；
 *   · `memo_stats` / `memo_merge` / `memo_patrol` 输出的是 **file id**。
 * 两者在干净库里恰好相等，于是长期没被发现。但 `files` 的自增号会被抽掉：
 * 失败的插入、删了重插、upsert 冲突都会让 `sqlite_sequence` 前进而 `files` 不留行；
 * `chunks` 因为「原地 UPDATE 保主键」（F1）不会。实测一个 4 篇的桶就出现
 * `files={1,4,7}` 对 `chunks={2,3,5}` 的错位。
 *
 * 后果不只是显示不一致：`memo_update id=N` 原先 **fileId 优先**，当 file id N 与
 * chunk id N 分属两篇时，会静默改到另一篇——这是会毁数据的静默错写。
 *
 * 因此：**对外只报 chunk id，解析一律 chunk 优先**。本 helper 提供 file id → chunk id
 * 的映射，供各处展示使用（映射不到时原样返回 file id，绝不抛错——展示层不该阻断主流程）。
 */

export type ChunkOwnerMap = Map<number, { fileId: number }>

/** 由 `store.chunkOwners()` 造一个 fileId → chunkId 的换算器。 */
export function makeDForm(owners: ChunkOwnerMap): (fileId: number) => number {
  const byFile = new Map<number, number>()
  for (const [chunkId, owner] of owners) {
    const prev = byFile.get(owner.fileId)
    /* 一个文件理论上只有 index=0 一个 chunk；历史多 chunk 文件取最小 chunk id（最老的那个）。 */
    if (prev === undefined || chunkId < prev) byFile.set(owner.fileId, chunkId)
  }
  return (fileId) => byFile.get(fileId) ?? fileId
}
