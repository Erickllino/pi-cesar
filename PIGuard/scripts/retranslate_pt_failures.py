"""Repair only confirmed failed rows; retain originals until validated replacements exist."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

FAILURE_TYPES = {"error", "unexpected_script_fallback", "code_structure_fallback"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def selected_indices(warnings, total):
    indices = sorted({w["index"] for w in warnings if w.get("type") in FAILURE_TYPES})
    if any(type(i) is not int or not 0 <= i < total for i in indices):
        raise ValueError("Warning index outside source dataset")
    return indices


def apply_results(original, current, results, indices):
    if len(original) != len(current):
        raise ValueError("Source/output row count differs")
    allowed = set(indices)
    patched = [dict(row) for row in current]
    for key, record in results.items():
        i = int(key)
        if i not in allowed:
            raise ValueError("Result outside selected rows")
        if record["status"] != "success":
            continue
        text = record["translation"]
        if not isinstance(text, str) or not text.strip() or text == original[i]["prompt"]:
            raise ValueError("Invalid replacement")
        for field in ("label", "source"):
            if current[i].get(field) != original[i].get(field):
                raise ValueError(f"Row alignment mismatch at {i}")
        patched[i]["prompt"] = text
    return patched


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--base-url", required=True)
    args = parser.parse_args()
    work = Path(args.work_dir)
    plan = json.loads((work / "plan.json").read_text())
    target = Path(plan["target"])
    source = Path(plan["source"])
    if digest(source) != plan["source_sha256"]:
        raise ValueError("Source changed since plan creation")
    original = json.loads(source.read_text())
    indices = plan["indices"]
    result_path = work / "results.json"
    results = json.loads(result_path.read_text()) if result_path.exists() else {}
    status_path = work / "status.json"
    expected_hash = plan["target_sha256"]
    if status_path.exists():
        status = json.loads(status_path.read_text())
        if status.get("applied"):
            expected_hash = status["output_sha256"]
            if status["pending"] == 0 and digest(target) == expected_hash:
                print("Repair already applied; no changes.", flush=True)
                return
    if digest(target) != expected_hash:
        raise ValueError("Target changed since plan creation; refusing overwrite")
    current = json.loads(target.read_text())
    # Validate selected row alignment before any API requests.
    for i in indices:
        for field in ("label", "source"):
            if current[i].get(field) != original[i].get(field):
                raise ValueError(f"Row alignment mismatch at {i}")

    spec = importlib.util.spec_from_file_location("translate_v6", plan["translator"])
    translator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(translator)
    language = translator.LANGUAGES["pt_br"]
    translator.configure_language("pt_br", language["name"], language["categories"])
    from openai import OpenAI
    client = OpenAI(base_url=args.base_url, api_key="local", timeout=1800, max_retries=1)
    for n, i in enumerate(indices, 1):
        if results.get(str(i), {}).get("status") == "success":
            continue
        print(f"[{n}/{len(indices)}] train index={i} entry={i+1}", flush=True)
        try:
            text = translator.translate_text(
                client, plan["model"], original[i]["prompt"],
                warning_context=dict(output_dir=str(work), dataset="repair_pt_br",
                                     field="prompt", row_index=i))
            warnings = translator._load_warnings(str(work))
            if any(w.get("row_index") == i and "fallback" in w.get("type", "") for w in warnings):
                raise ValueError("Translator reported integrity fallback")
            if text == original[i]["prompt"]:
                raise ValueError("Unchanged source; retained as pending for review")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Empty translation")
            results[str(i)] = dict(status="success", translation=text)
            print("OK (replacement checkpointed)", flush=True)
        except Exception as exc:
            results[str(i)] = dict(status="pending", reason=str(exc))
            print(f"PENDING: {exc}", flush=True)
        atomic_json(result_path, results)

    patched = apply_results(original, current, results, indices)
    if digest(target) != expected_hash:
        raise ValueError("Target modified during repair; results retained, refusing overwrite")
    # Original bytes remain backed up in work/target.before.json.
    atomic_json(target, patched)
    success = sum(r["status"] == "success" for r in results.values())
    atomic_json(status_path, dict(applied=True, successful=success,
                                  pending=len(indices)-success, output_sha256=digest(target)))
    print(f"Applied {success} replacements; {len(indices)-success} pending. "
          "Historical warnings retained; see repair results/status.", flush=True)
    if success != len(indices):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
