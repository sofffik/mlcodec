#!/usr/bin/env bash
# Starts the checkpoint-coder test on GitHub's free public runners (4-core Intel/AMD + 4-core ARM).
# What becomes public: a repository "bench-runner" holding one workflow file and one ENCRYPTED file. No source code, no results in the logs.
set -e
cd /c/tmp/ckpt-pub
[ -s key.txt ] || openssl rand -hex 32 > key.txt
tar -czf - -C payload . | KEY=$(cat key.txt) openssl enc -aes-256-cbc -pbkdf2 -pass env:KEY -out repo/payload.enc
export GH_TOKEN=$(printf 'protocol=https\nhost=github.com\n\n' | git credential fill | sed -n 's/^password=//p')
gh repo create sofffik/bench-runner --public || true
gh secret set KEY --repo sofffik/bench-runner < key.txt
cd repo; [ -d .git ] || git init -q -b main
git config user.name sofffik; git config user.email sofffik@users.noreply.github.com
git add -A; git commit -q -m "bench" || true
git remote add origin https://github.com/sofffik/bench-runner.git 2>/dev/null || true
git push -u origin main
echo "STARTED. Tell Claude: started"
