import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0,str(_Path(__file__).resolve().parents[1]/"src"))
#!/usr/bin/env python3
"""Compatibility entrypoint; implementation lives in benchmark_eval.client."""
from benchmark_eval.client.relative_grounding_policy_client import main

if __name__ == '__main__':
    main()
