"""Run every step in order. Stops if one fails."""
import subprocess
import sys
from pathlib import Path

for name in ["step1_people", "step2_rest", "step3_ica", "step4_bands", "step5_binary",
             "step6_memories", "step7_weights"]:
    print(f"\n=== {name} ===", flush=True)
    subprocess.run([sys.executable, str(Path(__file__).with_name(name + ".py"))], check=True)
