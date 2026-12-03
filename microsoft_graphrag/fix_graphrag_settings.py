import yaml
import shutil
from pathlib import Path
from datetime import datetime

path = Path("settings.yaml")

if not path.exists():
    raise SystemExit("ERROR: Khong tim thay settings.yaml")

# Backup
backup = Path(
    "settings_backup_" +
    datetime.now().strftime("%Y%m%d_%H%M%S") +
    ".yaml"
)
shutil.copy2(path, backup)

# Read current settings
with path.open("r", encoding="utf-8-sig") as f:
    cfg = yaml.safe_load(f) or {}

# Qwen2.5-3B
llm = cfg.setdefault("completion_models", {}).setdefault(
    "default_completion_model", {}
)
llm.update({
    "type": "litellm",
    "model_provider": "openai",
    "model": "qwen2.5:3b",
    "auth_method": "api_key",
    "api_key": "${GRAPHRAG_API_KEY}",
    "api_base": "http://localhost:11434/v1",
})

# BGE-M3
emb = cfg.setdefault("embedding_models", {}).setdefault(
    "default_embedding_model", {}
)
emb.update({
    "type": "litellm",
    "model_provider": "openai",
    "model": "bge-m3",
    "auth_method": "api_key",
    "api_key": "${GRAPHRAG_API_KEY}",
    "api_base": "http://localhost:11434/v1",
})

# Chunking
cfg.setdefault("chunking", {}).update({
    "type": "tokens",
    "size": 512,
    "overlap": 100,
    "encoding_model": "o200k_base",
})

# Vector store
vector = cfg.setdefault("vector_store", {})
vector["type"] = "lancedb"
vector["db_uri"] = "output/lancedb"

schema = vector.setdefault("index_schema", {})
for name in [
    "entity_description",
    "text_unit_text",
    "community_full_content",
]:
    schema.setdefault(name, {})["vector_size"] = 1024

# Save YAML
with path.open("w", encoding="utf-8") as f:
    yaml.safe_dump(
        cfg, f,
        allow_unicode=True,
        sort_keys=False
    )

# Update .env
env = Path(".env")
lines = (
    env.read_text(encoding="utf-8-sig").splitlines()
    if env.exists() else []
)
lines = [
    x for x in lines
    if not x.strip().startswith("GRAPHRAG_API_KEY=")
]
lines.append("GRAPHRAG_API_KEY=ollama")
env.write_text("\n".join(lines) + "\n", encoding="utf-8")

# Verify
with path.open("r", encoding="utf-8") as f:
    check = yaml.safe_load(f)

assert check["completion_models"]["default_completion_model"]["model"] == "qwen2.5:3b"
assert check["embedding_models"]["default_embedding_model"]["model"] == "bge-m3"
assert check["chunking"]["size"] == 512
assert check["chunking"]["overlap"] == 100

print("\n========== CONFIG UPDATED ==========")
print("LLM: qwen2.5:3b")
print("Embedding: bge-m3")
print("Chunk size: 512")
print("Chunk overlap: 100")
print("Vector dimensions: 1024")
print("API: http://localhost:11434/v1")
print("Backup:", backup)
print("STATUS: SUCCESS")
