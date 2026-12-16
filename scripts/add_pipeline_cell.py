import json

p = r"G:\My Drive\VLA-project\repo\colab\VLA_colab.ipynb"
with open(p, "r", encoding="utf-8") as f:
    nb = json.load(f)

pipeline_cell = {
    "cell_type": "code",
    "metadata": {"id": "kVf17ivg0CdV"},
    "execution_count": None,
    "outputs": [],
    "source": [
        "# [cell:run_pipeline]\n",
        "import os, time, subprocess\n",
        "\n",
        "# Check GPU\n",
        'gpu_info = subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()\n',
        'print(f"Connected GPU: {gpu_info}")\n',
        'assert "L4" in gpu_info or "GPU" in gpu_info, "Warning: Not connected to an L4 GPU runtime! Please switch runtime to L4 GPU."\n',
        "\n",
        "# Load notebook helpers\n",
        'exec(open("/content/drive/MyDrive/VLA-project/repo/colab/nb.py").read())\n',
        "\n",
        "# Start setup if not already done\n",
        "if not setup_done():\n",
        '    print("Starting environment setup...")\n',
        "    setup_start()\n",
        '    print("Waiting for setup to complete...")\n',
        "    while not setup_done():\n",
        "        setup_status(wait_s=30)\n",
        "        time.sleep(10)\n",
        "\n",
        'print("\\n=== SETUP VERIFIED / COMPLETE ===")\n',
        'print("Starting / resuming orchestrator for Tier-2 jobs...")\n',
        "orch_start()\n",
        "time.sleep(5)\n",
        "\n",
        "# FOREGROUND KEEP-ALIVE & MONITOR LOOP:\n",
        "# Keeps this cell actively executing with stdout ticks every 60s so Colab\n",
        "# NEVER disconnects with an idle timeout error.\n",
        'print("\\n>>> Orchestrator active! Keeping foreground session alive and streaming progress every 60s...")\n',
        'print(">>> Leave this cell running; it will auto-release the runtime when all Tier-2 jobs finish.")\n',
        "tick = 0\n",
        "while orch_pids():\n",
        "    time.sleep(60)\n",
        "    tick += 1\n",
        '    print(f"\\n--- [Tick #{tick}] Status Check ---")\n',
        "    status(auto_release=True)\n",
        "\n",
        'print("\\n=== ALL TIER-2 JOBS COMPLETED! ===")\n',
        "status(auto_release=True)\n",
    ],
}

idx = 2
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] == "code" and any("# [cell:mount]" in s for s in c.get("source", [])):
        idx = i + 1
        break

if not any(any("# [cell:run_pipeline]" in s for s in c.get("source", [])) for c in nb["cells"]):
    nb["cells"].insert(idx, pipeline_cell)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print("pipeline_cell inserted successfully at index", idx)
else:
    print("pipeline_cell already present")
