//! GC plan object and CAS operations
use core::time::Duration;
use std::collections::BTreeSet;

use fusio::{
    executor::Timer,
    fs::{CasCondition, FsCas},
    path::Path,
    Error as FsError,
};
use fusio_core::{MaybeSend, MaybeSendFuture, MaybeSync};
use serde::{Deserialize, Serialize};

use crate::{
    backoff::{classify_error, RetryClass},
    branch::{BranchRefData, TagRefData},
    checkpoint::CheckpointId,
    head::{HeadJson, PutCondition},
    types::Error,
    BackoffPolicy,
};

/// Minimal GC plan representation stored at `gc/GARBAGE` under a collection prefix.
///
/// This is a stub to guide implementation. Fields and names mirror the current design and are
/// intentionally backend-agnostic. Storage/CAS functions will live beside this type
/// behind feature gates for specific backends.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct GcPlan {
    /// ETag/tag of the HEAD manifest the plan was computed against.
    pub(crate) against_head_tag: Option<String>,
    /// Not-before timestamp for deletes.
    #[serde(with = "duration_millis")]
    pub(crate) not_before: Duration,
    /// Segment ranges to delete (inclusive).
    pub(crate) delete_segments: Vec<SegmentRange>,
    /// Checkpoint object keys to delete.
    pub(crate) delete_checkpoints: Vec<String>,
    /// Checkpoints to materialize before dropping segments (future use).
    pub(crate) make_checkpoints: Vec<CheckpointSpec>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct CheckpointSpec {
    pub(crate) name: String,
    pub(crate) upto_lsn: u64,
}

/// Aggregated active roots across HEAD, branches, tags, and read leases for multi-branch GC.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MultiRootGcRoots {
    pub head: Option<HeadJson>,
    pub branches: Vec<BranchRefData>,
    pub tags: Vec<TagRefData>,
    pub active_lease_min_seq: Option<u64>,
}

/// Computed retention set across all active branches, tags, HEAD, and active leases.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MultiRootRetention {
    pub protected_checkpoints: BTreeSet<CheckpointId>,
    pub min_retained_segment_seq: Option<u64>,
}

fn fold_min_seq(cur: &mut Option<u64>, candidate: Option<u64>) {
    if let Some(seq) = candidate {
        *cur = Some(match *cur {
            Some(prev) => prev.min(seq),
            None => seq,
        });
    }
}

/// Computes the union of protected checkpoints and the lowest retained segment sequence across
/// all active branches, immutable tags, main HEAD, and active snapshot leases.
pub fn compute_multi_root_retention(roots: &MultiRootGcRoots) -> MultiRootRetention {
    let mut protected_checkpoints = BTreeSet::new();
    let mut min_retained_segment_seq: Option<u64> = roots.active_lease_min_seq;

    if let Some(head) = &roots.head {
        if let Some(ckpt) = &head.checkpoint_id {
            protected_checkpoints.insert(ckpt.clone());
        }
        if let Some(parent_ckpt) = &head.parent_checkpoint {
            protected_checkpoints.insert(parent_ckpt.clone());
        }
        for ckpt in head.merge_tree.levels.iter().flatten() {
            protected_checkpoints.insert(ckpt.clone());
        }
        let head_floor = head
            .merge_tree
            .compacted_segment_seq
            .map(|s| s.saturating_add(1))
            .or(head.last_segment_seq);
        fold_min_seq(&mut min_retained_segment_seq, head_floor);
    }

    for branch in &roots.branches {
        if let Some(ckpt) = &branch.checkpoint_id {
            protected_checkpoints.insert(ckpt.clone());
        }
        fold_min_seq(&mut min_retained_segment_seq, branch.last_segment_seq);
    }

    for tag in &roots.tags {
        if let Some(ckpt) = &tag.checkpoint_id {
            protected_checkpoints.insert(ckpt.clone());
        }
        fold_min_seq(&mut min_retained_segment_seq, tag.last_segment_seq);
    }

    MultiRootRetention {
        protected_checkpoints,
        min_retained_segment_seq,
    }
}

/// Builds a multi-root mark-and-sweep [`GcPlan`] that never deletes any checkpoint or segment
/// still reachable from any active branch, tag, HEAD, or active lease.
pub fn build_multi_root_gc_plan(
    against_head_tag: Option<String>,
    not_before: Duration,
    all_segments: &[u64],
    all_checkpoints: &[(CheckpointId, String)],
    roots: &MultiRootGcRoots,
) -> GcPlan {
    let retention = compute_multi_root_retention(roots);

    let mut candidate_seqs: Vec<u64> = all_segments
        .iter()
        .copied()
        .filter(|&seq| match retention.min_retained_segment_seq {
            Some(min_seq) => seq < min_seq,
            None => false,
        })
        .collect();
    candidate_seqs.sort_unstable();
    candidate_seqs.dedup();

    let mut delete_segments: Vec<SegmentRange> = Vec::new();
    for seq in candidate_seqs {
        match delete_segments.last_mut() {
            Some(last) if last.end.saturating_add(1) == seq => last.end = seq,
            _ => delete_segments.push(SegmentRange::new(seq, seq)),
        }
    }

    let delete_checkpoints = all_checkpoints
        .iter()
        .filter(|(id, _)| !retention.protected_checkpoints.contains(id))
        .map(|(_, key)| key.clone())
        .collect();

    GcPlan {
        against_head_tag,
        not_before,
        delete_segments,
        delete_checkpoints,
        make_checkpoints: Vec::new(),
    }
}

impl GcPlan {
    #[allow(dead_code)] // staging: will be used by GC phases
    pub fn is_empty(&self) -> bool {
        self.delete_segments.is_empty()
            && self.delete_checkpoints.is_empty()
            && self.make_checkpoints.is_empty()
    }
}

/// Inclusive segment range slated for deletion.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SegmentRange {
    pub(crate) start: u64,
    pub(crate) end: u64,
}

impl SegmentRange {
    pub fn new(start: u64, end: u64) -> Self {
        if start <= end {
            Self { start, end }
        } else {
            Self {
                start: end,
                end: start,
            }
        }
    }
}

/// Opaque tag for conditional updates to the GC plan (e.g., S3 ETag or digest).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GcTag(pub String);

/// Backend abstraction for publishing and fetching the GC plan with conditional semantics.
#[allow(dead_code)] // staging: wired by GC coordinator in follow-ups
pub trait GcPlanStore: MaybeSend + MaybeSync {
    fn load(&self) -> impl MaybeSendFuture<Output = Result<Option<(GcPlan, GcTag)>, Error>> + '_;

    fn put(
        &self,
        plan: &GcPlan,
        cond: PutCondition,
    ) -> impl MaybeSendFuture<Output = Result<GcTag, Error>> + '_;
}

#[derive(Clone)]
pub struct FsGcPlanStore<C, T> {
    cas: C,
    key: String,
    backoff: BackoffPolicy,
    timer: T,
}

impl<C, T> FsGcPlanStore<C, T>
where
    T: Timer,
{
    pub fn new(cas: C, prefix: impl Into<String>, backoff: BackoffPolicy, timer: T) -> Self {
        let prefix = prefix.into().trim_end_matches('/').to_string();
        let key = if prefix.is_empty() {
            "gc/GARBAGE".to_string()
        } else {
            format!("{}/gc/GARBAGE", prefix)
        };
        Self {
            cas,
            key,
            backoff,
            timer,
        }
    }
}

impl<C, T> GcPlanStore for FsGcPlanStore<C, T>
where
    C: FsCas + Clone + MaybeSend + MaybeSync + 'static,
    T: Timer + Clone + 'static,
{
    fn load(&self) -> impl MaybeSendFuture<Output = Result<Option<(GcPlan, GcTag)>, Error>> + '_ {
        async move {
            let path = Path::parse(&self.key).map_err(Error::other)?;
            let mut backoff_iter = self.backoff.build_backoff();

            loop {
                match self.cas.load_with_tag(&path).await.map_err(map_fs_error) {
                    Ok(None) => return Ok(None),
                    Ok(Some((bytes, etag))) => {
                        let plan: GcPlan = serde_json::from_slice(&bytes)
                            .map_err(|e| Error::Corrupt(format!("invalid gc plan json: {e}")))?;
                        return Ok(Some((plan, GcTag(etag))));
                    }
                    Err(err) => match classify_error(&err) {
                        RetryClass::RetryTransient => {
                            if let Some(delay) = backoff_iter.next() {
                                self.timer.sleep(delay).await;
                                continue;
                            } else {
                                return Err(err);
                            }
                        }
                        _ => return Err(err),
                    },
                }
            }
        }
    }

    fn put(
        &self,
        plan: &GcPlan,
        cond: PutCondition,
    ) -> impl MaybeSendFuture<Output = Result<GcTag, Error>> + '_ {
        let body =
            serde_json::to_vec(plan).map_err(|e| Error::Corrupt(format!("serialize gc plan: {e}")));
        async move {
            let body = body?;
            let path = Path::parse(&self.key).map_err(Error::other)?;
            let mut backoff_iter = self.backoff.build_backoff();

            loop {
                let condition = match cond {
                    PutCondition::IfNotExists => CasCondition::IfNotExists,
                    PutCondition::IfMatch(ref tag) => CasCondition::IfMatch(tag.0.clone()),
                };
                match self
                    .cas
                    .put_conditional(&path, &body, Some("application/json"), None, condition)
                    .await
                    .map_err(map_fs_error)
                {
                    Ok(etag) => return Ok(GcTag(etag)),
                    Err(err) => match classify_error(&err) {
                        RetryClass::RetryTransient => {
                            if let Some(delay) = backoff_iter.next() {
                                self.timer.sleep(delay).await;
                                continue;
                            } else {
                                return Err(err);
                            }
                        }
                        _ => return Err(err),
                    },
                }
            }
        }
    }
}

fn map_fs_error(err: FsError) -> Error {
    match err {
        FsError::PreconditionFailed => Error::PreconditionFailed,
        other => Error::Io(other),
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use fusio::{executor::NoopExecutor, impls::mem::fs::InMemoryFs};

    use super::*;

    #[test]
    fn empty_by_default() {
        let p = GcPlan::default();
        assert!(p.is_empty());
        let j = serde_json::to_string(&p).unwrap();
        let _ = serde_json::from_str::<GcPlan>(&j).unwrap();
    }

    #[test]
    fn mem_gc_plan_store_semantics() {
        use futures_executor::block_on;
        let timer = NoopExecutor::default();
        let store = FsGcPlanStore::new(InMemoryFs::new(), "", BackoffPolicy::default(), timer);
        // load none
        assert!(block_on(store.load()).unwrap().is_none());
        // if-not-exists succeeds
        let tag1 = block_on(store.put(&GcPlan::default(), PutCondition::IfNotExists)).unwrap();
        let got = block_on(store.load()).unwrap().unwrap();
        assert_eq!(got.1, tag1);
        // if-not-exists fails when exists
        assert!(matches!(
            block_on(store.put(&GcPlan::default(), PutCondition::IfNotExists)),
            Err(Error::PreconditionFailed)
        ));
        // if-match with wrong tag fails
        assert!(matches!(
            block_on(store.put(
                &GcPlan {
                    not_before: Duration::from_millis(1),
                    ..Default::default()
                },
                PutCondition::IfMatch(crate::head::HeadTag("bad".into()))
            )),
            Err(Error::PreconditionFailed)
        ));
        // if-match with correct tag succeeds and rotates tag
        let tag2 = block_on(store.put(
            &GcPlan {
                not_before: Duration::from_millis(2),
                ..Default::default()
            },
            PutCondition::IfMatch(crate::head::HeadTag(tag1.0.clone())),
        ))
        .unwrap();
        let got2 = block_on(store.load()).unwrap().unwrap();
        assert_eq!(got2.1, tag2);
        assert_ne!(tag1, tag2);
    }

    #[test]
    fn multi_root_gc_preserves_active_branches_tags_and_leases() {
        let ckpt_main = CheckpointId::new(10);
        let ckpt_branch = CheckpointId::new(6);
        let ckpt_tag = CheckpointId::new(4);
        let ckpt_orphan = CheckpointId::new(2);

        let all_ckpts = vec![
            (ckpt_orphan.clone(), "ckpt/2".to_string()),
            (ckpt_tag.clone(), "ckpt/4".to_string()),
            (ckpt_branch.clone(), "ckpt/6".to_string()),
            (ckpt_main.clone(), "ckpt/10".to_string()),
        ];
        let all_segs = vec![1, 2, 3, 4, 5, 6, 8, 10, 12];

        let mut roots = MultiRootGcRoots {
            head: Some(HeadJson {
                version: 1,
                checkpoint_id: Some(ckpt_main.clone()),
                last_segment_seq: Some(12),
                last_txn_id: 12,
                ..Default::default()
            }),
            branches: vec![BranchRefData {
                branch_name: "feature/a".to_string(),
                branch_id: 1,
                checkpoint_id: Some(ckpt_branch.clone()),
                last_segment_seq: Some(6),
                ..Default::default()
            }],
            tags: vec![TagRefData {
                tag_name: "v1.0".to_string(),
                checkpoint_id: Some(ckpt_tag.clone()),
                last_segment_seq: Some(4),
                ..Default::default()
            }],
            active_lease_min_seq: Some(5),
        };

        let plan1 = build_multi_root_gc_plan(
            Some("etag-1".to_string()),
            Duration::from_secs(60),
            &all_segs,
            &all_ckpts,
            &roots,
        );
        // Lowest active seq is tag's 4, so segments < 4 ([1,2,3]) can be collected; 4..=12 retained.
        assert_eq!(plan1.delete_segments, vec![SegmentRange::new(1, 3)]);
        assert_eq!(plan1.delete_checkpoints, vec!["ckpt/2".to_string()]);

        // Drop feature/a -> ckpt_branch becomes orphaned; min_seq remains 4 from tag v1.0
        roots.branches.clear();
        let plan2 = build_multi_root_gc_plan(
            Some("etag-2".to_string()),
            Duration::from_secs(60),
            &all_segs,
            &all_ckpts,
            &roots,
        );
        assert_eq!(plan2.delete_segments, vec![SegmentRange::new(1, 3)]);
        assert_eq!(
            plan2.delete_checkpoints,
            vec!["ckpt/2".to_string(), "ckpt/6".to_string()]
        );
    }
}

mod duration_millis {
    use core::time::Duration;

    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S>(dur: &Duration, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let ms = dur.as_millis().min(u128::from(u64::MAX)) as u64;
        serializer.serialize_u64(ms)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Duration, D::Error>
    where
        D: Deserializer<'de>,
    {
        let ms = u64::deserialize(deserializer)?;
        Ok(Duration::from_millis(ms))
    }
}
