import os
for f in ("/content/jobs/done.txt", "/content/jobs/failed.txt"):
    if os.path.exists(f): os.remove(f)
print("cleared")
