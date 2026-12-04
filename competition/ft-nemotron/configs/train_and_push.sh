#!/usr/bin/env bash
# Train, then push the final merged checkpoint to a private Hub model repo.
set -euo pipefail
df -h /tmp | tail -1
halo launch sft /configs/lightning-autoontology-lora.yaml --nproc 8
CK=$(ls -d /tmp/lightning-autoontology-lora/checkpoint-* | sort -V | tail -1)
echo "pushing $CK"; ls -la "$CK"
python -c "
import sys
from huggingface_hub import HfApi
api = HfApi()
repo = 'rajaraodv100/nemotron-3.5-lightning-autoontology-sft'
api.create_repo(repo, private=True, exist_ok=True)
api.upload_large_folder(repo_id=repo, folder_path=sys.argv[1], repo_type='model')
print('PUSHED', repo)
" "$CK"
