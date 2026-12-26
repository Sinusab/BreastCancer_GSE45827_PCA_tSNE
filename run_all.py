import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))
import classify, differential, dimred

for step in (dimred, classify, differential):
    print("==", step.__name__)
    step.main()
