import os
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STEPS = ["step1.py", "step2.py", "step3.py", "step4.py", "step5.py", "step6.py"]


def main():
    for script in STEPS:
        path = os.path.join(BASE_DIR, script)
        print(f"\n=== Running {script} ===")
        res = subprocess.run([sys.executable, path], cwd=BASE_DIR)
        if res.returncode != 0:
            raise RuntimeError(f"{script} failed")
    print("\nAll steps 1-6 finished!")


if __name__ == "__main__":
    main()