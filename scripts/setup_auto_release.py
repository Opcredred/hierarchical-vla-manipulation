import subprocess

cmd = r'''cat > /content/auto_release.sh <<'EOF'
#!/bin/bash
while [ ! -f /content/.evals_done ]; do
    sleep 30
done
echo "All evals done at $(date); releasing Colab runtime now" >> /content/auto_release.log
python3 -c "from google.colab import runtime; runtime.unassign()" >> /content/auto_release.log 2>&1
EOF
chmod +x /content/auto_release.sh
setsid nohup /content/auto_release.sh > /dev/null 2>&1 < /dev/null &
sleep 1
ps aux | grep auto_release | grep -v grep
'''
print(subprocess.getoutput(cmd))
