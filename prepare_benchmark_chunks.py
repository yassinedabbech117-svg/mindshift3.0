from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "BENCHMARK_TEMPORAL_ANALYSIS.txt"
OUTPUT = ROOT / "ml_results" / "results" / "benchmark_quality_chunks.jsonl"
START = "SYNTHÈSE DE LA QUALITÉ DES MODÈLES — COMPARAISONS PAR BENCHMARK"
END = "FIN DE LA SYNTHÈSE QUALITÉ"


def main() -> None:
    text = SOURCE.read_text(encoding="utf-8-sig")
    start = text.find(START)
    end = text.find(END, start + len(START)) if start >= 0 else -1
    if start < 0 or end < 0:
        raise SystemExit("La synthèse qualité avec ses marqueurs est absente du TXT source.")
    section = text[start:end]
    lines = section.splitlines()
    ranking_at = next((i for i, line in enumerate(lines) if line.startswith("CLASSEMENTS :")), None)
    if ranking_at is None:
        raise SystemExit("La section des classements par scénario est absente.")

    chunks = []
    benchmark = None
    category = ""
    current = None

    def flush() -> None:
        nonlocal current
        if not current:
            return
        body_lines = current["lines"]
        scenario = re.search(r"length=(.*?)\s*\|\s*Query Length=(\d+)", body_lines[0])
        if scenario:
            current["length"] = scenario.group(1).strip()
            current["query_length"] = scenario.group(2)
        count = re.search(r"modèles scorés=(\d+)", body_lines[0])
        current["models_scored"] = int(count.group(1)) if count else None
        current["content"] = "\n".join(body_lines)
        del current["lines"]
        current["chunk_id"] = f"quality_{len(chunks)+1:03d}"
        current["benchmark"] = benchmark
        current["category"] = category
        if current.get("length") and current.get("query_length"):
            chunks.append(current)
        current = None

    for line in lines[ranking_at + 1:]:
        if line and not line[0].isspace() and not line.startswith("="):
            flush()
            benchmark = line.split(" — ", 1)[0].strip()
            category = line.split(" — ", 1)[1].strip() if " — " in line else ""
            continue
        if line.startswith("  Scénario :"):
            flush()
            current = {"lines": [line]}
        elif current is not None:
            current["lines"].append(line)
    flush()

    if not chunks:
        raise SystemExit("Aucun chunk benchmark/scénario n’a été créé.")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("".join(json.dumps(chunk, ensure_ascii=False) + "\n" for chunk in chunks), encoding="utf-8")
    print(f"Chunks créés : {len(chunks)}")
    print(f"Fichier : {OUTPUT}")


if __name__ == "__main__":
    main()
