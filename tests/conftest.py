"""Keep standalone test programs out of pytest's import-based collection."""

# These scripts either run and exit at import time or only run under __main__.
# See tests/README.md for their entry points. New pytest modules are auto-discovered.
collect_ignore = [
    "test_auto_profile.py",
    "test_coded_ref.py",
    "test_distributed_resharded.py",
    "test_gguf_fuzz.py",
    "test_gguf_law.py",
    "test_gguf_repo.py",
    "test_ggufq_c.py",
    "test_hooks.py",
    "test_integrations.py",
    "test_rules.py",
    "test_rules_c.py",
]
