import json

with open(r'G:\My Drive\VLA-project\repo\colab\VLA_colab.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

for i, c in enumerate(nb.get('cells', [])):
    src = ''.join(c.get('source', []))
    fl = src.splitlines()[0] if src else ''
    outs = []
    for o in c.get('outputs', []):
        if 'text' in o:
            outs.extend(o['text'])
    last = ''.join(outs[-3:]).strip() if outs else '(empty)'
    print(f"Cell {i} [{c.get('cell_type')}] {fl[:40]} | Out: {last[-80:]}")
