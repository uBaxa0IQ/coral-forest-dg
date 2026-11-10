from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import numpy as np


def now():
    return datetime.now(timezone.utc).isoformat()


def digest_file(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    default=lambda v: v.item() if isinstance(v, np.generic) else str(v)), encoding="utf-8")
    temporary.replace(path)
