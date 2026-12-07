"""로컬 원본 경로 설정. 배포 명세와 컴퓨터별 파일 경로를 분리합니다."""

import json
from pathlib import Path


def resolve_sources(args, required, images=True):
    config = getattr(args, "source_map", None)
    if config:
        config = Path(config).resolve()
        data = json.loads(config.read_text(encoding="utf-8"))
        base = config.parent
    else:
        data = {
            name: {
                kind: getattr(args, name + "_" + kind, None)
                for kind in ("images", "labels")
            }
            for name in ("crosswalk", "pilot")
        }
        base = Path.cwd()
    result = {}
    for name in sorted(required):
        if name not in data:
            raise ValueError("Missing source category: " + name)
        found = {}
        for kind in ("images", "labels") if images else ("labels",):
            value = data[name].get(kind)
            if not value:
                raise ValueError(f"Missing {kind} path for {name}")
            path = Path(value)
            if not path.is_absolute():
                path = base / path
            if not path.is_file():
                raise FileNotFoundError(path)
            found[kind] = path
        result[name] = (found["images"], found["labels"]) if images else found["labels"]
    return result
