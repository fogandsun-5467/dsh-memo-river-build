//! WorkspaceSlot 的最小替身（S1 移植用）。
//!
//! 背景：上游 `storage.rs` 通过 `crate::memo_geometry::workspace::WorkspaceSlot`
//! 持有一个 mmap 工作区槽位，用于 `memo_artifact_builder` 的 handoff 优化。
//!
//! 本仓 `memo_geometry.rs` 头部已明确「workspace handoff 不随移植」——
//! reimpl 的 artifact_builder 为独立实现，没有接收端，故此处只提供
//! `storage.rs` 需要的两个符号（`Default` 与 `clear()`），不实现 lease/handoff。
//!
//! 若将来真要做 handoff，把上游 `src/memo_workspace.rs` 整体搬来替换本文件即可。

/// 占位槽位：无状态、无行为。
#[derive(Default)]
pub(crate) struct WorkspaceSlot {
    _private: (),
}

impl WorkspaceSlot {
    /// 上游语义：作废当前 epoch 并释放挂起的 workspace。
    /// reimpl 无挂起件，故为空实现（保留调用点语义，便于日后替换）。
    pub(crate) fn clear(&self) {}
}
