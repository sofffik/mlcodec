import os
for f in ("/content/card_results.txt", "/content/card.log"):
    if os.path.exists(f): print("==", f); print(open(f).read()[-6000:])
