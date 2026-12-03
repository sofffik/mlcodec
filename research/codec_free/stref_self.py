"""stref_job with the repository's OWN safetensors allowed as the reference (ccore ships its fine-tune's weights)."""
import os, sys
os.environ["ST_SELF"] = "1"
import stref_job
stref_job.main(int(sys.argv[1]))
