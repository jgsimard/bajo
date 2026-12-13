"""Text-only asset loading for OBJ records and referenced material libraries."""

from std.pathlib import Path


trait TextAssetLoader:
    """Resolve text assets without requiring mesh or image decoding methods."""

    def read_text(self, path: String) raises -> String:
        ...


@fieldwise_init
struct PathTextAssetLoader(Copyable, TextAssetLoader):
    def read_text(self, path: String) raises -> String:
        return Path(path).read_text()


@fieldwise_init
struct EmptyTextAssetLoader(Copyable, TextAssetLoader):
    """Raw text parsing has no external material-library assets."""

    def read_text(self, path: String) raises -> String:
        # Preserve parse_obj's missing-material-library diagnostic.
        raise Error("MemoryAssetLoader: file not found: " + path)
