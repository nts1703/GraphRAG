import yaml
import shutil
import importlib.metadata
from pathlib import Path
from datetime import datetime

from graphrag.config.models.graph_rag_config import GraphRagConfig
from graphrag.config.load_config import load_config

path = Path("settings.yaml")
if not path.exists():
    raise SystemExit("Khong tim thay settings.yaml")

version = importlib.metadata.version("graphrag")
fields = GraphRagConfig.model_fields

print("GraphRAG version:", version)

# Kiem tra schema truoc khi sua
if not {"models", "chunks", "vector_store"}.issubset(fields):
    raise SystemExit(
        "Schema khac GraphRAG 2.x. "
        "Chua sua file. Hay gui phien ban GraphRAG."
    )

with path.open("r", encoding="utf-8-sig") as f:
    cfg = yaml.safe_load(f) or {}

# Sao luu
backup = Path(
    "settings_backup_fix_" +
    datetime.now().strftime("%Y%m%d_%H%M%S") +
    ".yaml"
)
shutil.copy2(path, backup)

# 1. Models
models = cfg.setdefault("models", {})

chat = models.setdefault("default_chat_model", {})
chat.update({
    "type": "chat",
    "model_provider": "openai",
    "auth_type": "api_key",
    "api_key": "${GRAPHRAG_API_KEY}",
    "model": "qwen2.5:3b",
    "api_base": "http://localhost:11434/v1",
    "model_supports_json": True,
    "concurrent_requests": 1,
    "max_retries": 2
})

emb = models.setdefault("default_embedding_model", {})
emb.update({
    "type": "embedding",
    "model_provider": "openai",
    "auth_type": "api_key",
    "api_key": "${GRAPHRAG_API_KEY}",
    "model": "bge-m3",
    "api_base": "http://localhost:11434/v1",
    "concurrent_requests": 1,
    "max_retries": 2
})

# 2. Chunking cho GraphRAG 2.x
cfg.setdefault("chunks", {}).update({
    "size": 512,
    "overlap": 100
})

# 3. Vector store cho GraphRAG 2.x
old_vs = cfg.get("vector_store", {})
store = old_vs.get("default_vector_store", {})

if not isinstance(store, dict):
    store = {}

store.update({
    "type": "lancedb",
    "db_uri": "output/lancedb",
    "container_name": "default"
})

schemas = store.setdefault("embeddings_schema", {})

for name in [
    "entity.description",
    "text_unit.text",
    "community.full_content"
]:
    schemas.setdefault(name, {})["vector_size"] = 1024

cfg["vector_store"] = {
    "default_vector_store": store
}

# 4. Lien ket model va vector store
cfg.setdefault("embed_text", {}).update({
    "model_id": "default_embedding_model",
    "vector_store_id": "default_vector_store"
})

# Xoa cac truong da them nham cua schema moi
for key in [
    "completion_models",
    "embedding_models",
    "chunking"
]:
    cfg.pop(key, None)

# 5. Save
with path.open("w", encoding="utf-8") as f:
    yaml.safe_dump(
        cfg,
        f,
        allow_unicode=True,
        sort_keys=False
    )

# 6. Validate bang GraphRAG thuc te
try:
    actual = load_config(Path.cwd())
    assert actual.models["default_chat_model"].model == "qwen2.5:3b"
    assert actual.models["default_embedding_model"].model == "bge-m3"
    assert actual.chunks.size == 512
    assert actual.chunks.overlap == 100

    print("\n========== CONFIG VALIDATED ==========")
    print("GraphRAG:", version)
    print("LLM:", actual.models["default_chat_model"].model)
    print("Embedding:", actual.models["default_embedding_model"].model)
    print("Chunk size:", actual.chunks.size)
    print("Chunk overlap:", actual.chunks.overlap)
    print("Vector store: default_vector_store")
    print("Vector dimensions: 1024")
    print("Backup:", backup)
    print("STATUS: SUCCESS")

except Exception:
    shutil.copy2(backup, path)
    print("VALIDATION FAILED - DA KHOI PHUC FILE CU")
    raise

