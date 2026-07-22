from __future__ import annotations

import re
from pathlib import Path
from typing import List, Dict, Optional


def _parse_markdown_table(markdown: str) -> List[Dict[str, str]]:
    """
    Parse a simple markdown table into a list of dictionaries.
    Assumes the table has a header row and a separator row (with |---|).
    """
    lines = [line.strip() for line in markdown.splitlines() if line.strip()]
    if not lines:
        return []
    # Find header line and separator
    header_idx = -1
    for i, line in enumerate(lines):
        if line.startswith('|') and '|' in line:
            header_idx = i
            break
    if header_idx == -1:
        return []
    header_line = lines[header_idx]
    # Separator line is the next line that starts with '|' and contains '-'
    sep_idx = -1
    for i in range(header_idx + 1, len(lines)):
        if lines[i].startswith('|') and '-' in lines[i]:
            sep_idx = i
            break
    if sep_idx == -1:
        # No separator, assume no data rows
        return []
    # Extract headers
    headers = [h.strip() for h in header_line.strip('|').split('|')]
    # Data rows are after the separator
    data_lines = lines[sep_idx + 1:]
    rows: List[Dict[str, str]] = []
    for line in data_lines:
        if not line.startswith('|'):
            continue
        values = [v.strip() for v in line.strip('|').split('|')]
        if len(values) != len(headers):
            # Skip malformed rows
            continue
        row = {headers[i]: values[i] for i in range(len(headers))}
        rows.append(row)
    return rows


def load_dataset_index(path: str | Path | None = None) -> List[Dict[str, str]]:
    """
    Load the dataset index from docs/DATASETS.md.
    Returns a list of dictionaries with keys: Dataset, Description, License, Download Link.
    """
    if path is None:
        # Default to the file in the same repository
        path = Path(__file__).parent.parent.parent.parent / "docs" / "DATASETS.md"
    else:
        path = Path(path)
    if not path.is_file():
        return []
    markdown = path.read_text(encoding="utf-8")
    return _parse_markdown_table(markdown)


def get_dataset_count() -> int:
    """Return the number of datasets in the index."""
    return len(load_dataset_index())


def get_dataset_names() -> List[str]:
    """Return a list of dataset names."""
    return [ds.get("Dataset", "") for ds in load_dataset_index() if ds.get("Dataset")]


if __name__ == "__main__":
    # Simple test when run directly
    data = load_dataset_index()
    print(f"Loaded {len(data)} datasets:")
    for d in data:
        print(f"  {d.get('Dataset', 'Unknown')}: {d.get('License', 'No license')}")
