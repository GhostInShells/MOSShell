# Openbox resource manifest — canonical default resource storage.
#
# Shipped baseline: ResourceStorageMeta instances declaring addressable datasets.
# Matrix scans via isinstance(obj, ResourceStorageMeta), keyed by scheme.
#
# Project extends by:  from ghoshell_moss.matrix.openbox.resources import *
#
# --
# Openbox Resource 清单 — 开箱默认资源存储（canonical 基线）。
# 声明可寻址的资源数据集，Matrix 扫描自动发现。
#
# The old per-type defaults (LocalImageResourceMeta / AudioAssetResourceMeta in
# ghoshell_moss.resources.local_image / local_audio) are deprecated and no longer
# exported here; their source stays for older projects.

from ghoshell_moss.resources.assets import AssetsResourceMeta

__all__ = [
    'assets_storage_meta',
]

# generic file assets — the workspace's .moss/assets tree (sidecar metadata + sqlite cache)
assets_storage_meta = AssetsResourceMeta()
