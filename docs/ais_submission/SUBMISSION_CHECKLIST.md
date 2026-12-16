# Step-by-Step Submission Checklist — *Autonomous Intelligent Systems* (Springer Nature)

## Step 1: Push Your Clean Git Repository to GitHub (5 Minutes)
Your local repository in `d:\VLA-` is already initialized, cleaned (`.gitignore` excludes `.venv`, huge `.pt` weights, raw datasets, private drafts, and secrets), and contains **100% of the source code + all 35.1 MB of audited raw rollout JSONL data + <2 MB of training metric logs**.

1. Go to https://github.com/new and create a **public** repository (e.g., `hierarchical-vla-manipulation`). Leave "Add a README" and ".gitignore" **unchecked**.
2. Replace `Dhruvin Bhandari` / `https://github.com/Opcredred/hierarchical-vla-manipulation` in `LICENSE`, `CITATION.cff`, `README.md`, and `docs/ais_submission/*` (or send me your name, school, email, and GitHub URL and I will update every file automatically!).
3. Push from PowerShell inside `d:\VLA-`:
   ```powershell
   git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
   git push -u origin main
   ```
4. *(Recommended for a permanent academic DOI)* Connect your GitHub repo to **Zenodo** (https://zenodo.org → GitHub integration → Create GitHub Release `v1.0.0`). You get a free permanent DOI (`10.5281/zenodo.xxxxxxx`) within 2 minutes to cite in Data & Code Availability!

---

## Step 2: Compile & Visually Inspect the PDF on Overleaf (5 Minutes)
Because `pdflatex` is not installed locally on this Windows machine, use Overleaf (free) to compile and verify zero LaTeX warnings:

1. Upload `docs/ais_submission/ais_vla_submission_bundle.zip` directly to **Overleaf** (`New Project -> Upload Project`).
2. Set the compiler to **`pdfLaTeX`** and main document to **`ais_manuscript.tex`**.
3. Click **Recompile** and verify:
   - [ ] Title, author name, school affiliation, Ahmedabad/Gujarat/India address, and email render cleanly.
   - [ ] Abstract is a single paragraph under 250 words (currently ~235 words).
   - [ ] All 4 figures (`fig1_architecture.pdf`, `fig2_rlbench_performance.png`, `fig3_calvin_p2_chaining.png`, `fig4_alfred_parity_curves.png`) render sharply without margin overflow.
   - [ ] All 5 tables + Algorithm 1 fit cleanly within page width with no overfull box clipping.
   - [ ] All 37 numbered references render cleanly in Springer `sn-mathphys-num` format with zero `[?]` citations.
   - [ ] `Declarations` section lists all mandatory Springer headings cleanly before References.
4. Download the compiled **PDF** AND the generated **`ais_manuscript.bbl`** (Springer SNAPP accepts either `.bib` + `sn-mathphys-num.bst` or the compiled `.bbl` alongside `ais_manuscript.tex`).

---

## Step 3: Submit on Springer Nature SNAPP Portal (10 Minutes)
1. Go to https://link.springer.com/journal/43684 → click **Submit manuscript** (routes to Springer Nature SNAPP).
2. Create an account (with your real email; link a free ORCID iD from https://orcid.org if you have one).
3. Upload:
   - **Manuscript PDF** (compiled from Overleaf) + **Editable Source Files** (`ais_manuscript.tex`, `sn-bibliography.bib`, `sn-jnl.cls`, `sn-mathphys-num.bst`, and the 4 figure files individually or via the zip).
   - **Cover Letter:** Paste/upload `COVER_LETTER.md` (after filling in `Dhruvin`, `Bhandari`, `Independent Researcher`, `bhandaridhruvin7@gmail.com`, and `https://github.com/Opcredred/hierarchical-vla-manipulation`).
   - **Title Page / Metadata:** Copy from `TITLE_PAGE.md`.
   - **Suggested Reviewers:** Enter 3–5 reviewers from `SUGGESTED_REVIEWERS.md`.
4. Confirm **Open Access / APC**: *Autonomous Intelligent Systems* is Diamond Open Access (APC covered by Tongji University sponsorship — verify **\$0** author charge before final click!).
5. Submit and save your **Manuscript ID** (`AISY-D-26-XXXXX`).

---

## Placeholders Still Needing Your Personal Details
Search for these exact tags across `docs/ais_submission/`, `LICENSE`, `CITATION.cff`, and `README.md` before final submission:
- `Dhruvin` / `Bhandari` / `Dhruvin Bhandari` / `D.B.`
- `Independent Researcher`
- `380001`
- `bhandaridhruvin7@gmail.com`
- `https://github.com/Opcredred/hierarchical-vla-manipulation`
