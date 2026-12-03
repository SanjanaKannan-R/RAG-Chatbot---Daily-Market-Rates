"""Chunking utilities for n8n workflow JSON files, generic JSON, and India market reports."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class DocumentChunk:
    """A single text chunk with deterministic ID and metadata for RAG indexing."""

    chunk_id: str
    source_type: str  # "workflow_json" | "generic_json" | "market_report"
    source_name: str
    category: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def split_text(text: str, chunk_size: int = 1200, chunk_overlap: int = 150) -> list[str]:
    """Split text cleanly along line/word boundaries with bounded overlap."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step_floor = max(1, chunk_size - chunk_overlap)
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        if end < len(cleaned):
            newline_pos = cleaned.rfind("\n", start + step_floor // 2, end)
            if newline_pos > start:
                end = newline_pos
            else:
                space_pos = cleaned.rfind(" ", start + step_floor // 2, end)
                if space_pos > start:
                    end = space_pos
        part = cleaned[start:end].strip()
        if part:
            chunks.append(part)
        if end >= len(cleaned):
            break
        start = max(start + 1, end - chunk_overlap)
    return chunks


def _is_n8n_workflow(data: Any) -> bool:
    return (
        isinstance(data, dict)
        and isinstance(data.get("nodes"), list)
        and isinstance(data.get("connections"), dict)
    )


def _format_connections_for_workflow(connections: dict[str, Any]) -> tuple[list[str], dict[str, list[str]], dict[str, list[str]]]:
    edges: list[str] = []
    outgoing: dict[str, list[str]] = {}
    incoming: dict[str, list[str]] = {}

    for src_name, port_map in connections.items():
        if not isinstance(port_map, dict):
            continue
        for port_type, groups in port_map.items():
            if not isinstance(groups, list):
                continue
            for idx, group in enumerate(groups):
                if not isinstance(group, list):
                    continue
                for target in group:
                    if not isinstance(target, dict):
                        continue
                    dst_name = str(target.get("node", ""))
                    dst_idx = target.get("index", 0)
                    desc = f"{src_name} --[{port_type}:{idx} -> {dst_idx}]--> {dst_name}"
                    edges.append(desc)
                    outgoing.setdefault(src_name, []).append(f"{dst_name} ({port_type})")
                    incoming.setdefault(dst_name, []).append(f"{src_name} ({port_type})")
    return edges, outgoing, incoming


def chunk_n8n_workflow(data: dict[str, Any], source_name: str) -> list[DocumentChunk]:
    """Convert an n8n workflow JSON object into rich semantic RAG chunks."""
    chunks: list[DocumentChunk] = []
    wf_name = str(data.get("name") or source_name)
    wf_id = str(data.get("id") or "unknown")
    nodes: list[dict[str, Any]] = data.get("nodes", [])
    connections: dict[str, Any] = data.get("connections", {})

    edges, outgoing, incoming = _format_connections_for_workflow(connections)

    node_summaries = [
        f"- {n.get('name')} (type: {n.get('type')}, v{n.get('typeVersion')}, id: {n.get('id')})"
        for n in nodes
    ]
    overview_lines = [
        f"N8N WORKFLOW OVERVIEW: {wf_name}",
        f"Source File: {source_name}",
        f"Workflow ID: {wf_id}",
        f"Active: {data.get('active', False)}",
        f"Settings: {json.dumps(data.get('settings', {}))}",
        f"Total Nodes: {len(nodes)}",
        "",
        "Nodes in Workflow:",
        *node_summaries,
        "",
        "Workflow Connections Graph:",
        *(edges if edges else ["(No connections defined)"]),
    ]
    for idx, part in enumerate(split_text("\n".join(overview_lines), chunk_size=1400, chunk_overlap=150), start=1):
        chunks.append(
            DocumentChunk(
                chunk_id=f"workflow:{source_name}:overview:{idx}",
                source_type="workflow_json",
                source_name=source_name,
                category="workflow_overview",
                text=part,
                metadata={"workflow_name": wf_name, "workflow_id": wf_id, "part": idx},
            )
        )

    endpoints: list[str] = []
    credentials_summary: list[str] = []

    for node in nodes:
        node_name = str(node.get("name") or "Unnamed")
        node_id = str(node.get("id") or node_name)
        node_type = str(node.get("type") or "unknown")
        params = dict(node.get("parameters") or {})
        js_code = params.pop("jsCode", None)

        if "url" in params:
            endpoints.append(f"- Node '{node_name}' ({node_type}): {params['url']}")

        creds = node.get("credentials") or {}
        if isinstance(creds, dict) and creds:
            for cred_type, cred_info in creds.items():
                if isinstance(cred_info, dict):
                    credentials_summary.append(
                        f"- Node '{node_name}': {cred_type} (name: {cred_info.get('name')}, id: {cred_info.get('id')})"
                    )

        node_lines = [
            f"N8N NODE DETAILS: {node_name}",
            f"Workflow: {wf_name} ({source_name})",
            f"Node ID: {node_id}",
            f"Node Type: {node_type} (typeVersion: {node.get('typeVersion')})",
            f"Canvas Position: {node.get('position')}",
            f"Incoming Connections: {', '.join(incoming.get(node_name, [])) or 'None (Trigger or standalone)'}",
            f"Outgoing Connections: {', '.join(outgoing.get(node_name, [])) or 'None (Sink/Terminal)'}",
            f"Parameters: {json.dumps(params, indent=2, ensure_ascii=False)}",
        ]
        if creds:
            node_lines.append(f"Credentials Configured: {json.dumps(creds, ensure_ascii=False)}")

        for idx, part in enumerate(split_text("\n".join(node_lines), chunk_size=1200, chunk_overlap=150), start=1):
            chunks.append(
                DocumentChunk(
                    chunk_id=f"workflow:{source_name}:node:{node_id}:{idx}",
                    source_type="workflow_json",
                    source_name=source_name,
                    category="workflow_node",
                    text=part,
                    metadata={"workflow_name": wf_name, "node_name": node_name, "node_type": node_type},
                )
            )

        if isinstance(js_code, str) and js_code.strip():
            code_header = (
                f"JAVASCRIPT CODE IN N8N NODE '{node_name}' (Workflow: {wf_name}, File: {source_name}):\n"
            )
            for idx, part in enumerate(split_text(js_code, chunk_size=1000, chunk_overlap=150), start=1):
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"workflow:{source_name}:code:{node_id}:{idx}",
                        source_type="workflow_json",
                        source_name=source_name,
                        category="workflow_code",
                        text=code_header + part,
                        metadata={"workflow_name": wf_name, "node_name": node_name, "part": idx},
                    )
                )

    integration_lines = [
        f"N8N WORKFLOW INTEGRATIONS, ENDPOINTS & CREDENTIALS ({wf_name})",
        f"Source File: {source_name}",
        "",
        "HTTP Endpoints:",
        *(endpoints if endpoints else ["- None"]),
        "",
        "Credentials Referenced:",
        *(credentials_summary if credentials_summary else ["- None"]),
    ]
    chunks.append(
        DocumentChunk(
            chunk_id=f"workflow:{source_name}:integrations:1",
            source_type="workflow_json",
            source_name=source_name,
            category="workflow_integrations",
            text="\n".join(integration_lines),
            metadata={"workflow_name": wf_name},
        )
    )
    return chunks


def _flatten_json_lines(value: Any, prefix: str = "root") -> list[str]:
    if isinstance(value, dict):
        if not value:
            return [f"{prefix}: {{}}"]
        lines: list[str] = []
        for k, v in value.items():
            lines.extend(_flatten_json_lines(v, f"{prefix}.{k}"))
        return lines
    if isinstance(value, list):
        if not value:
            return [f"{prefix}: []"]
        lines = []
        for idx, item in enumerate(value):
            lines.extend(_flatten_json_lines(item, f"{prefix}[{idx}]"))
        return lines
    return [f"{prefix}: {json.dumps(value, ensure_ascii=False)}"]


def chunk_generic_json(data: Any, source_name: str) -> list[DocumentChunk]:
    """Convert any arbitrary JSON structure into path-annotated RAG chunks."""
    lines = _flatten_json_lines(data)
    text_body = f"JSON FILE CONTENT ({source_name}):\n" + "\n".join(lines)
    chunks: list[DocumentChunk] = []
    for idx, part in enumerate(split_text(text_body, chunk_size=1100, chunk_overlap=150), start=1):
        chunks.append(
            DocumentChunk(
                chunk_id=f"json:{source_name}:part:{idx}",
                source_type="generic_json",
                source_name=source_name,
                category="generic_json",
                text=part,
                metadata={"source_file": source_name, "part": idx},
            )
        )
    return chunks


def chunk_json_file(file_path: str | Path) -> list[DocumentChunk]:
    """Load and chunk a JSON file (using n8n-aware chunking when applicable)."""
    path = Path(file_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    return chunk_json_data(data, source_name=path.name)


def chunk_json_data(data: Any, source_name: str) -> list[DocumentChunk]:
    """Chunk parsed JSON data using n8n-aware or generic JSON chunking."""
    if _is_n8n_workflow(data):
        return chunk_n8n_workflow(data, source_name=source_name)
    return chunk_generic_json(data, source_name=source_name)
