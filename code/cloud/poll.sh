#!/bin/bash
# ./poll.sh NAME ZONE [HW]  -> one compact line per finished measurement of the full run
HERE=$(cd "$(dirname "$0")" && pwd)
"$HERE/gce.sh" log "$1" "$2" 400 2>&1 | python3 -c "
import sys, json
hw = sys.argv[1] if len(sys.argv) > 1 else None
keys = ['cache','level','rep','warmup_s','calls','calls_per_s','prompt_tok_per_s','ttft_p50_ms','ttft_p95_ms','tpot_p50_ms','e2e_p95_ms','hit_rate','retention','evicted_share','kv_usage_max','errors']
print(' '.join(keys))
other = []
for l in sys.stdin:
    l = l.rstrip()
    if l.startswith('RESULT '):
        try:
            r = json.loads(l[7:])
        except Exception:
            print('(truncated row)'); continue
        if hw and r.get('hw') != hw: continue
        print(' '.join(str(r.get(k)) for k in keys))
    elif l.startswith(('STAGE','READY','FAILED','DONE','SMOKE','ERROR','HARDWARE')):
        other.append(l[:160])
print('--'); print('\n'.join(other[-5:]))
" "${3:-}"
