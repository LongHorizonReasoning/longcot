#!/usr/bin/env python3
"""Standalone stdlib verifier for LongCoT-Math dataset JSON files.

Checks JSON schema compliance, raw control-char escape integrity, sequential
node parsing, dag_first `[varK]` placeholder binding integrity, non-circular
dependency ordering, prime-factor constraint syntax, and twin synchronization.

Usage:
  python3 verify_longcot_math.py --data_dir src/data/math
  python3 verify_longcot_math.py src/data/math/easy.json src/data/math/medium.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections import deque
import json
import pathlib
import re
import sys
from typing import Any


_CONTROL_ESCAPE_RE = re.compile(r"[\r\x07\x08\x09\x0b\x0c]|\nrac\{")
_POSTAMBLE_RE = re.compile(
    r"(\n+)(What are the answers to problem [^\n?]+\?.*)$",
    re.DOTALL,
)
_NODE_HEADER_RE = re.compile(r"(?:^|(\n+))Problem (node_\d+):([^\S\n]*)")
_DAG_FIRST_VARS_RE = re.compile(r"^(node_\d+):.*?\bVariables:\s*(.*)$")
_VAR_ASSIGN_RE = re.compile(r"\b(var\d+)\s*=\s*")
_PF_BRACKET_RE = re.compile(
    r"\[(?:For this value use|use)[^\]]*sum of the prime factors[^\]]*\]",
    re.IGNORECASE,
)
_DEP_REF_RE = re.compile(r"\b(node_\d+)\b")
_VAR_TOKEN_RE = re.compile(r"\[(var\d+)\]")
_BAD_VAR_BRACKET_RE = re.compile(
    r"\\\[(var\d+)\]|(?<!\[)\[(var\d+)\]\]|from the interval \$\[(var\d+)\]\."
)


def _parse_var_defs(preamble: str) -> dict[str, dict[str, str]]:
  var_map: dict[str, dict[str, str]] = defaultdict(dict)
  for line in preamble.splitlines():
    m_line = _DAG_FIRST_VARS_RE.match(line.strip())
    if not m_line:
      continue
    nid, rest = m_line.group(1), m_line.group(2)
    assigns = list(_VAR_ASSIGN_RE.finditer(rest))
    for i, m_assign in enumerate(assigns):
      vname = m_assign.group(1)
      val_start = m_assign.end()
      val_end = assigns[i + 1].start() if i + 1 < len(assigns) else len(rest)
      raw_val = re.sub(r",\s*$", "", rest[val_start:val_end].strip()).strip()
      if raw_val.startswith("[") and raw_val.endswith("]"):
        raw_val = raw_val[1:-1]
      elif raw_val.startswith("["):
        raw_val = raw_val[1:]
      var_map[nid][vname] = raw_val
  return dict(var_map)


def _normalize_for_twin(raw_text: str, var_defs: dict[str, str]) -> str:
  text = raw_text
  for var_name, expr in var_defs.items():
    text = text.replace(f"[{var_name}]", f"[{expr}]")
  text = re.sub(r"\s+", " ", text).strip()
  return re.sub(r"\d+(?:\.\d+)?", "<VAL>", text)


def verify_entry(entry: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
  """Validate one LongCoT-Math entry and return `(errors, twin_metadata)`."""
  errors: list[str] = []
  qid = str(entry.get("question_id", ""))
  prompt = entry.get("prompt")
  answer = entry.get("answer")
  problem = entry.get("problem")

  if not qid:
    errors.append("<missing question_id>: empty question_id")
  if not isinstance(prompt, str) or not prompt.strip():
    errors.append(f"{qid}: prompt must be a non-empty string")
    return errors, {}
  if not isinstance(problem, dict) or not isinstance(problem.get("template"), str):
    errors.append(f"{qid}: problem.template must be a string")
  if not isinstance(answer, list) or not answer or not all(isinstance(a, str) for a in answer):
    errors.append(f"{qid}: answer must be a non-empty list of strings")

  if _CONTROL_ESCAPE_RE.search(prompt):
    errors.append(f"{qid}: contains CR/CRLF, unescaped ASCII control char, or \\nrac")

  m_post = _POSTAMBLE_RE.search(prompt)
  if m_post:
    body_full = prompt[: m_post.start()]
    first_post_line = m_post.group(2).splitlines()[0]
    asked_nodes = _DEP_REF_RE.findall(first_post_line)
  else:
    body_full = prompt
    asked_nodes = []

  matches = list(_NODE_HEADER_RE.finditer(body_full))
  if not matches:
    errors.append(f"{qid}: no Problem node_k blocks parsed")
    return errors, {}

  preamble = body_full[: matches[0].start()]
  template = problem.get("template", "") if isinstance(problem, dict) else ""
  header_vars = _parse_var_defs(preamble) if template == "dag_first" else {}
  nodes: list[tuple[str, str]] = []
  for i, m_hdr in enumerate(matches):
    nid = m_hdr.group(2)
    text_start = m_hdr.end()
    text_end = matches[i + 1].start() if i + 1 < len(matches) else len(body_full)
    nodes.append((nid, body_full[text_start:text_end]))

  expected_ids = {f"node_{i}" for i in range(len(nodes))}
  actual_ids = [nid for nid, _ in nodes]
  if len(actual_ids) != len(set(actual_ids)) or set(actual_ids) != expected_ids:
    errors.append(f"{qid}: invalid or duplicate node IDs {actual_ids[:5]}...")

  if isinstance(answer, list) and asked_nodes and len(asked_nodes) != len(answer):
    errors.append(f"{qid}: asked_nodes ({len(asked_nodes)}) != answer ({len(answer)})")

  sigs: set[str] = set()
  node_set = set(actual_ids)
  adj: dict[str, list[str]] = {nid: [] for nid in actual_ids}
  indegree: dict[str, int] = {nid: 0 for nid in actual_ids}
  for _, (nid, text) in enumerate(nodes):
    vdefs = header_vars.get(nid, {})
    sigs.add(_normalize_for_twin(text, vdefs))
    if _BAD_VAR_BRACKET_RE.search(text):
      errors.append(f"{qid}:{nid}: malformed [varK] bracket")
    referenced_vars = set(_VAR_TOKEN_RE.findall(text))
    missing_vars = sorted(referenced_vars - set(vdefs.keys()))
    if missing_vars:
      errors.append(f"{qid}:{nid}: undefined var placeholders {missing_vars}")
    stripped = _PF_BRACKET_RE.sub("", text)
    v_joined = " ".join(_PF_BRACKET_RE.sub("", f"[{val}]") for val in vdefs.values())
    refs = list(dict.fromkeys(_DEP_REF_RE.findall(stripped + " " + v_joined)))
    for ref in refs:
      if ref == nid:
        errors.append(f"{qid}:{nid}: self-loop reference to {ref}")
      elif ref not in node_set:
        errors.append(f"{qid}:{nid}: missing dependency reference {ref}")
      else:
        adj[ref].append(nid)
        indegree[nid] += 1

  q: deque[str] = deque(nid for nid, deg in indegree.items() if deg == 0)
  visited = 0
  while q:
    cur = q.popleft()
    visited += 1
    for nxt in adj[cur]:
      indegree[nxt] -= 1
      if indegree[nxt] == 0:
        q.append(nxt)
  if visited != len(nodes):
    errors.append(f"{qid}: dependency cycle detected (visited {visited}/{len(nodes)})")

  return errors, {
      "question_id": qid,
      "template": template,
      "answers": tuple(answer) if isinstance(answer, list) else (),
      "asked_nodes": tuple(asked_nodes),
      "sigs": sigs,
      "node_count": len(nodes),
  }


def verify_file(path: pathlib.Path) -> list[str]:
  """Verify one JSON dataset file and enforce twin synchronization."""
  data = json.loads(path.read_text(encoding="utf-8"))
  questions = data.get("questions") if isinstance(data, dict) else None
  if not isinstance(questions, list):
    return [f"{path}: expected top-level object with 'questions' list"]

  all_errors: list[str] = []
  meta: list[dict[str, Any]] = []
  for entry in questions:
    errs, info = verify_entry(entry)
    all_errors.extend(errs)
    if info:
      meta.append(info)

  by_answers: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
  for info in meta:
    by_answers[info["answers"]].append(info)

  for answers, group in by_answers.items():
    if len(group) < 2:
      continue
    for i in range(len(group)):
      for j in range(i + 1, len(group)):
        a, b = group[i], group[j]
        overlap = len(a["sigs"] & b["sigs"])
        if overlap >= 0.5 * min(len(a["sigs"]), len(b["sigs"])):
          if a["node_count"] != b["node_count"]:
            all_errors.append(
                f"{path.name}: twin node_count mismatch {a['question_id']} vs {b['question_id']}"
            )
          if a["asked_nodes"] != b["asked_nodes"]:
            all_errors.append(
                f"{path.name}: twin asked_nodes mismatch {a['question_id']} vs {b['question_id']}"
            )
  return all_errors


def main() -> int:
  parser = argparse.ArgumentParser(description="Verify LongCoT-Math dataset JSON files.")
  parser.add_argument("files", nargs="*", help="JSON files to verify.")
  parser.add_argument("--data_dir", default="", help="Directory containing easy/medium/hard.json.")
  args = parser.parse_args()

  targets: list[pathlib.Path] = [pathlib.Path(p) for p in args.files]
  if args.data_dir:
    dd = pathlib.Path(args.data_dir)
    for split in ("easy", "medium", "hard"):
      targets.append(dd / f"{split}.json")
  if not targets:
    parser.error("Provide positional JSON files or --data_dir.")

  failed = False
  for path in targets:
    errs = verify_file(path)
    if errs:
      failed = True
      print(f"FAIL {path}: {len(errs)} error(s)", file=sys.stderr)
      for err in errs[:20]:
        print(f"  - {err}", file=sys.stderr)
    else:
      data = json.loads(path.read_text(encoding="utf-8"))
      print(f"PASS {path}: {len(data['questions'])} questions verified")
  return 1 if failed else 0


if __name__ == "__main__":
  raise SystemExit(main())
