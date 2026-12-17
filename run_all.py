"""
Run steps 2-4 in order.   (Step 1, the NASA download, is run separately because it needs internet.)

    python run_all.py              real data  (data/input + data/processed/weather_disco_monthly.csv)
    python run_all.py --demo       demo data  (after `python make_demo_data.py`) - code testing only
    add --quick                    tiny tuning budget, just to check everything runs
"""
import runpy
import sys

for step in ("02_build_features.py", "03_train_evaluate.py", "04_explain.py"):
    print(f"\n######## {step} {' '.join(sys.argv[1:])} ########")
    runpy.run_path(step, run_name="__main__")
