"""模型与段目录（catalog）。

真实系统里对应模型仓库的清单服务：每个模型版本由若干**段**组成，
段按内容 id（sha）寻址。不同版本若包含同一个 sha，则在内存中只保留一份，
这就是"有的段在版本间共享"的建模方式。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Segment:
    """一个可独立装入的段。

    sid:    段内容 id（如 sha256 前缀），相同 sid 即相同字节，可共享
    size:   段字节数
    order:  在模型清单内的顺序，装载按 order 逐段推进
    """

    sid: str
    size: int
    order: int = 0

    def __post_init__(self) -> None:
        if self.size <= 0:
            raise ValueError(f"段大小必须为正: {self.size}")
        if not self.sid:
            raise ValueError("段 id 不能为空")


@dataclass(frozen=True)
class ModelManifest:
    """某个模型版本的清单：它由哪些段组成。"""

    model: str
    version: str
    segments: tuple[Segment, ...]
    aliases: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        orders = [s.order for s in self.segments]
        if sorted(orders) != list(range(len(self.segments))):
            raise ValueError("段 order 必须是从 0 开始的连续整数")
        if len({s.sid for s in self.segments}) != len(self.segments):
            raise ValueError("同一清单内段 id 不能重复")

    @property
    def total_size(self) -> int:
        return sum(s.size for s in self.segments)

    def segment(self, sid: str) -> Segment:
        for s in self.segments:
            if s.sid == sid:
                return s
        raise KeyError(sid)


class ModelCatalog:
    """只读的模型仓库目录：登记清单、解析别名。"""

    def __init__(self) -> None:
        self._manifests: dict[tuple[str, str], ModelManifest] = {}
        self._aliases: dict[str, str] = {}  # (model, alias) -> version

    def register(self, manifest: ModelManifest) -> None:
        key = (manifest.model, manifest.version)
        if key in self._manifests:
            raise ValueError(f"清单已存在: {key}")
        self._manifests[key] = manifest
        for alias in manifest.aliases:
            ak = (manifest.model, alias)
            if ak in self._aliases:
                raise ValueError(f"别名已被占用: {ak}")
            self._aliases[ak] = manifest.version

    def resolve(self, model: str, version_or_alias: str) -> str:
        """把版本号或别名解析成具体版本号。"""
        if (model, version_or_alias) in self._manifests:
            return version_or_alias
        return self._aliases[(model, version_or_alias)]

    def manifest(self, model: str, version: str) -> ModelManifest:
        return self._manifests[(model, version)]

    def has(self, model: str, version: str) -> bool:
        return (model, version) in self._manifests

    def known_versions(self, model: str) -> list[str]:
        return sorted(v for (m, v) in self._manifests if m == model)
