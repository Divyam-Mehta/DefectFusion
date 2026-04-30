from __future__ import annotations
import argparse
from pathlib import Path
def parse_args():
    parser = argparse.ArgumentParser(description="Create a small README-ready gallery markdown snippet.")
    parser.add_argument("--results-dir", type=str, required=True)
    parser.add_argument("--max-items", type=int, default=6)
    return parser.parse_args()
def main():
    args = parse_args()
    results_dir = Path(args.results_dir)
    heatmap_dir = results_dir / "sample_heatmaps"
    paths = sorted(heatmap_dir.glob("*.png"))[: args.max_items]
    md_lines = ["## Sample heatmaps", ""]
    for path in paths:
        rel = path.as_posix()
        md_lines.append(f"![{path.stem}]({rel})")
        md_lines.append("")
    out_path = results_dir / "github_gallery.md"
    out_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Saved gallery markdown to {out_path}")
if __name__ == "__main__":
    main()