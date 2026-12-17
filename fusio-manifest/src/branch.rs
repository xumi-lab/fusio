//! Per-branch and per-tag CAS reference store with `writer_epoch` fencing.

use std::collections::BTreeMap;
use std::io::ErrorKind;

use fusio::{
    fs::{CasCondition, Fs, FsCas},
    path::Path,
    Error as FsError,
};
use fusio_core::{MaybeSend, MaybeSendFuture, MaybeSync};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};

use crate::{checkpoint::CheckpointId, head::HeadTag, types::Error};

/// Per-branch CAS metadata snapshot linking a logical branch to table manifest checkpoints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct BranchRefData {
    pub branch_name: String,
    pub branch_id: u32,
    #[serde(default)]
    pub writer_epoch: u64,
    pub head_sequence: u32,
    #[serde(default)]
    pub parent_branch_id: Option<u32>,
    #[serde(default)]
    pub parent_sequence: Option<u32>,
    #[serde(default)]
    pub catalog_id: u32,
    #[serde(default)]
    pub protected: bool,
    #[serde(default)]
    pub table_heads: BTreeMap<String, u64>,
    #[serde(default)]
    pub checkpoint_id: Option<CheckpointId>,
    #[serde(default)]
    pub last_segment_seq: Option<u64>,
    #[serde(default)]
    pub updated_at_ms: u64,
}

/// Immutable tag reference snapshot pinning a committed point-in-time across tables.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct TagRefData {
    pub tag_name: String,
    pub target_branch_id: u32,
    pub target_sequence: u32,
    #[serde(default)]
    pub catalog_id: u32,
    #[serde(default)]
    pub table_heads: BTreeMap<String, u64>,
    #[serde(default)]
    pub checkpoint_id: Option<CheckpointId>,
    #[serde(default)]
    pub last_segment_seq: Option<u64>,
    #[serde(default)]
    pub message: Option<String>,
    #[serde(default)]
    pub created_at_ms: u64,
}

/// Backend abstraction for per-branch and per-tag CAS metadata objects.
pub trait BranchRefStore: MaybeSend + MaybeSync {
    /// Loads a branch reference and its current CAS tag if present.
    fn load_branch(
        &self,
        name: &str,
    ) -> impl MaybeSendFuture<Output = Result<Option<(BranchRefData, HeadTag)>, Error>> + '_;

    /// Atomically creates a branch reference only if it does not already exist.
    fn create_branch_if_absent(
        &self,
        data: &BranchRefData,
    ) -> impl MaybeSendFuture<Output = Result<HeadTag, Error>> + '_;

    /// Claims active write ownership on `name` by atomically incrementing `writer_epoch`.
    fn claim_writer(
        &self,
        name: &str,
        now_ms: u64,
    ) -> impl MaybeSendFuture<Output = Result<(BranchRefData, HeadTag), Error>> + '_;

    /// Conditionally publishes `next` guarded by both `expected_tag` and `expected_epoch`.
    fn publish_fenced(
        &self,
        expected_epoch: u64,
        expected_tag: &HeadTag,
        next: &BranchRefData,
    ) -> impl MaybeSendFuture<Output = Result<HeadTag, Error>> + '_;

    /// Removes a branch reference object.
    fn delete_branch(&self, name: &str) -> impl MaybeSendFuture<Output = Result<(), Error>> + '_;

    /// Lists all active branch references sorted by branch name.
    fn list_branches(
        &self,
    ) -> impl MaybeSendFuture<Output = Result<Vec<(BranchRefData, HeadTag)>, Error>> + '_;

    /// Loads an immutable tag reference if present.
    fn load_tag(
        &self,
        name: &str,
    ) -> impl MaybeSendFuture<Output = Result<Option<TagRefData>, Error>> + '_;

    /// Atomically creates a tag reference only if it does not already exist.
    fn create_tag_if_absent(
        &self,
        data: &TagRefData,
    ) -> impl MaybeSendFuture<Output = Result<HeadTag, Error>> + '_;

    /// Removes a tag reference object.
    fn delete_tag(&self, name: &str) -> impl MaybeSendFuture<Output = Result<(), Error>> + '_;

    /// Lists all active tag references sorted by tag name.
    fn list_tags(&self) -> impl MaybeSendFuture<Output = Result<Vec<TagRefData>, Error>> + '_;
}

fn map_fs_error(err: FsError) -> Error {
    match err {
        FsError::PreconditionFailed => Error::PreconditionFailed,
        other => Error::Io(other),
    }
}

fn is_not_found_error(err: &FsError) -> bool {
    matches!(err, FsError::Io(io_err) if io_err.kind() == ErrorKind::NotFound)
}

/// Encodes an arbitrary ref name into a flat lowercase hex filename without path separators.
fn encode_ref_filename(name: &str) -> Result<String, Error> {
    if name.trim().is_empty() || name.contains('\0') {
        return Err(Error::Corrupt(format!("invalid ref name '{name}'")));
    }
    let mut encoded = String::with_capacity(name.len() * 2 + 5);
    for &b in name.as_bytes() {
        use core::fmt::Write as _;
        let _ = write!(encoded, "{b:02x}");
    }
    encoded.push_str(".json");
    Ok(encoded)
}

/// Filesystem/object-store implementation of [`BranchRefStore`] built on `Fs + FsCas`.
#[derive(Debug, Clone)]
pub struct FsBranchRefStore<F> {
    fs: F,
    prefix: String,
}

impl<F> FsBranchRefStore<F> {
    pub fn new(fs: F, prefix: impl Into<String>) -> Self {
        let prefix = prefix.into().trim_matches('/').to_string();
        Self { fs, prefix }
    }

    fn branches_dir(&self) -> String {
        if self.prefix.is_empty() {
            "refs/branches".to_string()
        } else {
            format!("{}/refs/branches", self.prefix)
        }
    }

    fn tags_dir(&self) -> String {
        if self.prefix.is_empty() {
            "refs/tags".to_string()
        } else {
            format!("{}/refs/tags", self.prefix)
        }
    }

    fn branch_key(&self, name: &str) -> Result<String, Error> {
        let file = encode_ref_filename(name)?;
        Ok(format!("{}/{file}", self.branches_dir()))
    }

    fn tag_key(&self, name: &str) -> Result<String, Error> {
        let file = encode_ref_filename(name)?;
        Ok(format!("{}/{file}", self.tags_dir()))
    }
}

impl<F> BranchRefStore for FsBranchRefStore<F>
where
    F: Fs + FsCas + Clone + MaybeSend + MaybeSync + 'static,
{
    fn load_branch(
        &self,
        name: &str,
    ) -> impl MaybeSendFuture<Output = Result<Option<(BranchRefData, HeadTag)>, Error>> + '_ {
        let name = name.to_string();
        async move {
            let key = self.branch_key(&name)?;
            let path = Path::parse(&key).map_err(Error::other)?;
            match self.fs.load_with_tag(&path).await.map_err(map_fs_error)? {
                None => Ok(None),
                Some((bytes, tag)) => {
                    let data: BranchRefData = serde_json::from_slice(&bytes)
                        .map_err(|e| Error::Corrupt(format!("invalid branch ref json: {e}")))?;
                    Ok(Some((data, HeadTag(tag))))
                }
            }
        }
    }

    fn create_branch_if_absent(
        &self,
        data: &BranchRefData,
    ) -> impl MaybeSendFuture<Output = Result<HeadTag, Error>> + '_ {
        let data = data.clone();
        async move {
            let key = self.branch_key(&data.branch_name)?;
            let path = Path::parse(&key).map_err(Error::other)?;
            let body = serde_json::to_vec(&data)
                .map_err(|e| Error::Corrupt(format!("serialize branch ref: {e}")))?;
            let tag = self
                .fs
                .put_conditional(
                    &path,
                    &body,
                    Some("application/json"),
                    None,
                    CasCondition::IfNotExists,
                )
                .await
                .map_err(map_fs_error)?;
            Ok(HeadTag(tag))
        }
    }

    fn claim_writer(
        &self,
        name: &str,
        now_ms: u64,
    ) -> impl MaybeSendFuture<Output = Result<(BranchRefData, HeadTag), Error>> + '_ {
        let name = name.to_string();
        async move {
            loop {
                let loaded = self.load_branch(&name).await?;
                let Some((mut data, tag)) = loaded else {
                    return Err(Error::Corrupt(format!(
                        "branch ref '{name}' does not exist"
                    )));
                };
                data.writer_epoch = data.writer_epoch.saturating_add(1).max(1);
                if now_ms > data.updated_at_ms {
                    data.updated_at_ms = now_ms;
                }
                let key = self.branch_key(&name)?;
                let path = Path::parse(&key).map_err(Error::other)?;
                let body = serde_json::to_vec(&data)
                    .map_err(|e| Error::Corrupt(format!("serialize branch ref: {e}")))?;
                match self
                    .fs
                    .put_conditional(
                        &path,
                        &body,
                        Some("application/json"),
                        None,
                        CasCondition::IfMatch(tag.0),
                    )
                    .await
                    .map_err(map_fs_error)
                {
                    Ok(new_tag) => return Ok((data, HeadTag(new_tag))),
                    Err(Error::PreconditionFailed) => continue,
                    Err(err) => return Err(err),
                }
            }
        }
    }

    fn publish_fenced(
        &self,
        expected_epoch: u64,
        expected_tag: &HeadTag,
        next: &BranchRefData,
    ) -> impl MaybeSendFuture<Output = Result<HeadTag, Error>> + '_ {
        let expected_tag = expected_tag.clone();
        let next = next.clone();
        async move {
            if next.writer_epoch != expected_epoch {
                return Err(Error::WriterFenced {
                    branch: next.branch_name.clone(),
                    expected_epoch,
                    actual_epoch: next.writer_epoch,
                });
            }
            if let Some((remote, _)) = self.load_branch(&next.branch_name).await? {
                if remote.writer_epoch > expected_epoch {
                    return Err(Error::WriterFenced {
                        branch: next.branch_name.clone(),
                        expected_epoch,
                        actual_epoch: remote.writer_epoch,
                    });
                }
            }
            let key = self.branch_key(&next.branch_name)?;
            let path = Path::parse(&key).map_err(Error::other)?;
            let body = serde_json::to_vec(&next)
                .map_err(|e| Error::Corrupt(format!("serialize branch ref: {e}")))?;
            match self
                .fs
                .put_conditional(
                    &path,
                    &body,
                    Some("application/json"),
                    None,
                    CasCondition::IfMatch(expected_tag.0),
                )
                .await
                .map_err(map_fs_error)
            {
                Ok(tag) => Ok(HeadTag(tag)),
                Err(Error::PreconditionFailed) => {
                    if let Some((remote, _)) = self.load_branch(&next.branch_name).await? {
                        if remote.writer_epoch > expected_epoch {
                            return Err(Error::WriterFenced {
                                branch: next.branch_name,
                                expected_epoch,
                                actual_epoch: remote.writer_epoch,
                            });
                        }
                    }
                    Err(Error::PreconditionFailed)
                }
                Err(err) => Err(err),
            }
        }
    }

    fn delete_branch(&self, name: &str) -> impl MaybeSendFuture<Output = Result<(), Error>> + '_ {
        let name = name.to_string();
        async move {
            let key = self.branch_key(&name)?;
            let path = Path::parse(&key).map_err(Error::other)?;
            match self.fs.remove(&path).await {
                Ok(()) => Ok(()),
                Err(err) if is_not_found_error(&err) => Ok(()),
                Err(err) => Err(map_fs_error(err)),
            }
        }
    }

    fn list_branches(
        &self,
    ) -> impl MaybeSendFuture<Output = Result<Vec<(BranchRefData, HeadTag)>, Error>> + '_ {
        async move {
            let dir = self.branches_dir();
            let dir_path = Path::parse(&dir).map_err(Error::other)?;
            let stream = match self.fs.list(&dir_path).await {
                Ok(s) => s,
                Err(err) if is_not_found_error(&err) => return Ok(Vec::new()),
                Err(err) => return Err(map_fs_error(err)),
            };
            futures_util::pin_mut!(stream);
            let mut out = Vec::new();
            while let Some(item) = stream.next().await {
                let meta = match item {
                    Ok(m) => m,
                    Err(err) if is_not_found_error(&err) => continue,
                    Err(err) => return Err(map_fs_error(err)),
                };
                if !meta.path.as_ref().ends_with(".json") {
                    continue;
                }
                match self.fs.load_with_tag(&meta.path).await {
                    Ok(Some((bytes, tag))) => {
                        let data: BranchRefData = serde_json::from_slice(&bytes)
                            .map_err(|e| Error::Corrupt(format!("invalid branch ref json: {e}")))?;
                        out.push((data, HeadTag(tag)));
                    }
                    Ok(None) => {}
                    Err(err) if is_not_found_error(&err) => {}
                    Err(err) => return Err(map_fs_error(err)),
                }
            }
            out.sort_by(|a, b| a.0.branch_name.cmp(&b.0.branch_name));
            Ok(out)
        }
    }

    fn load_tag(
        &self,
        name: &str,
    ) -> impl MaybeSendFuture<Output = Result<Option<TagRefData>, Error>> + '_ {
        let name = name.to_string();
        async move {
            let key = self.tag_key(&name)?;
            let path = Path::parse(&key).map_err(Error::other)?;
            match self.fs.load_with_tag(&path).await.map_err(map_fs_error)? {
                None => Ok(None),
                Some((bytes, _)) => {
                    let data: TagRefData = serde_json::from_slice(&bytes)
                        .map_err(|e| Error::Corrupt(format!("invalid tag ref json: {e}")))?;
                    Ok(Some(data))
                }
            }
        }
    }

    fn create_tag_if_absent(
        &self,
        data: &TagRefData,
    ) -> impl MaybeSendFuture<Output = Result<HeadTag, Error>> + '_ {
        let data = data.clone();
        async move {
            let key = self.tag_key(&data.tag_name)?;
            let path = Path::parse(&key).map_err(Error::other)?;
            let body = serde_json::to_vec(&data)
                .map_err(|e| Error::Corrupt(format!("serialize tag ref: {e}")))?;
            let tag = self
                .fs
                .put_conditional(
                    &path,
                    &body,
                    Some("application/json"),
                    None,
                    CasCondition::IfNotExists,
                )
                .await
                .map_err(map_fs_error)?;
            Ok(HeadTag(tag))
        }
    }

    fn delete_tag(&self, name: &str) -> impl MaybeSendFuture<Output = Result<(), Error>> + '_ {
        let name = name.to_string();
        async move {
            let key = self.tag_key(&name)?;
            let path = Path::parse(&key).map_err(Error::other)?;
            match self.fs.remove(&path).await {
                Ok(()) => Ok(()),
                Err(err) if is_not_found_error(&err) => Ok(()),
                Err(err) => Err(map_fs_error(err)),
            }
        }
    }

    fn list_tags(&self) -> impl MaybeSendFuture<Output = Result<Vec<TagRefData>, Error>> + '_ {
        async move {
            let dir = self.tags_dir();
            let dir_path = Path::parse(&dir).map_err(Error::other)?;
            let stream = match self.fs.list(&dir_path).await {
                Ok(s) => s,
                Err(err) if is_not_found_error(&err) => return Ok(Vec::new()),
                Err(err) => return Err(map_fs_error(err)),
            };
            futures_util::pin_mut!(stream);
            let mut out = Vec::new();
            while let Some(item) = stream.next().await {
                let meta = match item {
                    Ok(m) => m,
                    Err(err) if is_not_found_error(&err) => continue,
                    Err(err) => return Err(map_fs_error(err)),
                };
                if !meta.path.as_ref().ends_with(".json") {
                    continue;
                }
                match self.fs.load_with_tag(&meta.path).await {
                    Ok(Some((bytes, _))) => {
                        let data: TagRefData = serde_json::from_slice(&bytes)
                            .map_err(|e| Error::Corrupt(format!("invalid tag ref json: {e}")))?;
                        out.push(data);
                    }
                    Ok(None) => {}
                    Err(err) if is_not_found_error(&err) => {}
                    Err(err) => return Err(map_fs_error(err)),
                }
            }
            out.sort_by(|a, b| a.tag_name.cmp(&b.tag_name));
            Ok(out)
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use fusio::impls::mem::fs::InMemoryFs;
    use futures_executor::block_on;

    use super::*;

    fn sample_branch(name: &str, branch_id: u32, epoch: u64, seq: u32) -> BranchRefData {
        let mut table_heads = BTreeMap::new();
        table_heads.insert("individuals".to_string(), u64::from(seq) * 10);
        BranchRefData {
            branch_name: name.to_string(),
            branch_id,
            writer_epoch: epoch,
            head_sequence: seq,
            parent_branch_id: Some(0),
            parent_sequence: Some(1),
            catalog_id: 1,
            protected: name == "main",
            table_heads,
            checkpoint_id: None,
            last_segment_seq: Some(u64::from(seq)),
            updated_at_ms: 1000,
        }
    }

    #[test]
    fn independent_branches_publish_without_contention() {
        block_on(async move {
            let store = FsBranchRefStore::new(InMemoryFs::new(), "db_sys");
            let a0 = sample_branch("feature/alice", 1, 1, 1);
            let b0 = sample_branch("feature/bob", 2, 1, 1);

            let tag_a1 = store.create_branch_if_absent(&a0).await.unwrap();
            let tag_b1 = store.create_branch_if_absent(&b0).await.unwrap();

            assert!(matches!(
                store.create_branch_if_absent(&a0).await,
                Err(Error::PreconditionFailed)
            ));

            let mut a1 = a0.clone();
            a1.head_sequence = 2;
            let tag_a2 = store.publish_fenced(1, &tag_a1, &a1).await.unwrap();
            assert_ne!(tag_a1, tag_a2);

            let mut b1 = b0.clone();
            b1.head_sequence = 3;
            let tag_b2 = store.publish_fenced(1, &tag_b1, &b1).await.unwrap();
            assert_ne!(tag_b1, tag_b2);

            let branches = store.list_branches().await.unwrap();
            assert_eq!(branches.len(), 2);
            assert_eq!(branches[0].0.branch_name, "feature/alice");
            assert_eq!(branches[0].0.head_sequence, 2);
            assert_eq!(branches[1].0.branch_name, "feature/bob");
            assert_eq!(branches[1].0.head_sequence, 3);
        });
    }

    #[test]
    fn claim_writer_fences_stale_epoch_and_detects_same_epoch_cas_conflict() {
        block_on(async move {
            let store = FsBranchRefStore::new(InMemoryFs::new(), "db_sys");
            let init = sample_branch("alice", 1, 1, 1);
            let init_tag = store.create_branch_if_absent(&init).await.unwrap();

            // Same epoch stale tag -> PreconditionFailed
            let mut bump_same_epoch = init.clone();
            bump_same_epoch.head_sequence = 2;
            let _tag2 = store
                .publish_fenced(1, &init_tag, &bump_same_epoch)
                .await
                .unwrap();
            assert!(matches!(
                store.publish_fenced(1, &init_tag, &bump_same_epoch).await,
                Err(Error::PreconditionFailed)
            ));

            // New writer claims epoch 2 -> old epoch 1 writer must receive WriterFenced
            let (claimed, tag_claimed) = store.claim_writer("alice", 2000).await.unwrap();
            assert_eq!(claimed.writer_epoch, 2);

            let fenced_err = store
                .publish_fenced(1, &tag_claimed, &bump_same_epoch)
                .await
                .unwrap_err();
            assert!(matches!(
                fenced_err,
                Error::WriterFenced {
                    expected_epoch: 1,
                    actual_epoch: 2,
                    ..
                }
            ));

            let mut next_ok = claimed.clone();
            next_ok.head_sequence = 5;
            store
                .publish_fenced(2, &tag_claimed, &next_ok)
                .await
                .unwrap();

            store.delete_branch("alice").await.unwrap();
            assert!(store.load_branch("alice").await.unwrap().is_none());
        });
    }

    #[test]
    fn tag_crud_is_immutable_until_deleted() {
        block_on(async move {
            let store = FsBranchRefStore::new(InMemoryFs::new(), "");
            let tag = TagRefData {
                tag_name: "v1.0/rc1".to_string(),
                target_branch_id: 0,
                target_sequence: 12,
                catalog_id: 1,
                table_heads: BTreeMap::new(),
                checkpoint_id: None,
                last_segment_seq: Some(12),
                message: Some("release".to_string()),
                created_at_ms: 1234,
            };
            store.create_tag_if_absent(&tag).await.unwrap();
            assert!(matches!(
                store.create_tag_if_absent(&tag).await,
                Err(Error::PreconditionFailed)
            ));
            let listed = store.list_tags().await.unwrap();
            assert_eq!(listed, vec![tag.clone()]);
            assert_eq!(store.load_tag("v1.0/rc1").await.unwrap(), Some(tag));

            store.delete_tag("v1.0/rc1").await.unwrap();
            assert!(store.load_tag("v1.0/rc1").await.unwrap().is_none());
        });
    }
}
