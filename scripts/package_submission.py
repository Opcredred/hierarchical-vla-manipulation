#!/usr/bin/env python3
"""
scripts/package_submission.py
Packages all camera-ready LaTeX manuscript files and 300 DPI publication figures
into a clean, self-contained zip archive for submission to Overleaf, arXiv, or conference portals.
"""

import os
import zipfile
from pathlib import Path


def package_submission():
    repo_root = Path(__file__).resolve().parent.parent
    docs_dir = repo_root / "docs"
    
    bundle_files = [
        docs_dir / "paper.tex",
        docs_dir / "paper_tables.tex",
        docs_dir / "fig1_rlbench_performance.png",
        docs_dir / "fig2_calvin_p2_chaining.png",
        docs_dir / "fig3_alfred_parity_curves.png",
    ]
    
    # Verify all files exist
    missing = [f for f in bundle_files if not f.exists()]
    if missing:
        print(f"[-] ERROR: Missing required submission files: {missing}")
        return False
        
    zip_path = docs_dir / "vla_hierarchical_paper_bundle.zip"
    
    readme_text = """VLA Hierarchical Planner-Executor Architecture: Camera-Ready Submission Bundle
========================================================================================

Contents:
  1. paper.tex                      - Main camera-ready LaTeX manuscript (twocolumn article)
  2. paper_tables.tex               - Standalone LaTeX tables 1-5 with full audited metrics
  3. fig1_rlbench_performance.png   - Figure 1: RLBench PerAct-18 Recipe r4 evaluation (300 DPI)
  4. fig2_calvin_p2_chaining.png    - Figure 2: CALVIN Split ABC Protocol P2 chaining curves (300 DPI)
  5. fig3_alfred_parity_curves.png  - Figure 3: ALFRED offline policy action accuracy curves (300 DPI)

Compilation Instructions:
  pdflatex paper.tex
  pdflatex paper.tex

Notes:
  - All bibliography references are embedded directly in paper.tex (no external .bib needed).
  - All tables are embedded directly in paper.tex.
  - Standard LaTeX packages used: geometry, times, amsmath, graphicx, booktabs, microtype, hyperref, subcaption, xcolor, multirow, cite.
"""

    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for f in bundle_files:
            zf.write(f, arcname=f.name)
            print(f"  + Added {f.name} ({f.stat().st_size / 1024:.1f} KB)")
        zf.writestr("README.txt", readme_text)
        print("  + Added README.txt")
        
    print(f"\n[+] Successfully created submission bundle at: {zip_path}")
    print(f"    Total archive size: {zip_path.stat().st_size / 1024:.1f} KB")
    return True


if __name__ == '__main__':
    package_submission()
