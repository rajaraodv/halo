"""Drop SFT rows that would exceed the 16,384-token training max_length.

This is the filter that produced train_16k.jsonl (run inline as `python3 -I -c ...`).
It uses a character-length proxy, not a tokenizer: a row is kept when
len(json.dumps(prompt)) + len(json.dumps(tools)) < 62000. On our data that drops
exactly one row (birdtrain-100004, 17,886 tokens under the Nemotron 3.5 Lightning
chat template); the longest kept row is 14,704 tokens.

Usage: python filter_16k.py IN.jsonl OUT.jsonl
"""

import json
import sys

rows = [json.loads(l) for l in open(sys.argv[1])]
keep = [r for r in rows if len(json.dumps(r["prompt"])) + len(json.dumps(r["tools"])) < 62000]
open(sys.argv[2], "w").write("".join(json.dumps(r) + "\n" for r in keep))
print(len(rows), len(keep))
