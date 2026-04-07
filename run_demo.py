import subprocess
import time
import os

print("🧹 Cleaning up...")
subprocess.run(["python3", "-m", "distcomp.api.executor", "--cleanup"])

env = os.environ.copy()
env["WORLD_SIZE"] = "4"
env["PYTHONPATH"] = "/Users/pranaavrajv/Desktop/DC"

procs = []
for i in [0, 1, 3]:
    env["RANK"] = str(i)
    p = subprocess.Popen(
        ["python3", "-u", "-m", "distcomp.api.executor"], 
        env=env, 
        stdout=open(f"/tmp/p{i}.log", "w"),
        stderr=subprocess.STDOUT
    )
    procs.append((i, p))

print("🚀 Starting Ranks 0, 1, 3...")
time.sleep(1)

print("🚀 Starting Rank 2...")
env["RANK"] = "2"
p2 = subprocess.Popen(
    ["python3", "-u", "-m", "distcomp.api.executor"], 
    env=env,
    stdout=open("/tmp/p2.log", "w"),
    stderr=subprocess.STDOUT
)

print("⏳ Allowing training to run for 12 seconds...")
time.sleep(12)

print("💥 KILLING RANK 2 NOW... (Simulating mid-training hardware fault)")
p2.kill()
p2.wait()

print("⏳ Waiting 10 seconds for Failure Detector to notice and coordinate checkpoint...")
time.sleep(10)

print("================= RANK 0 SURVIVAL STATE ================")
with open("/tmp/p0.log", "r") as f:
    print(f.read())
print("========================================================")

print("🔄 RESPAWNING RANK 2...")
p2_new = subprocess.Popen(
    ["python3", "-u", "-m", "distcomp.api.executor"], 
    env=env,
    stdout=open("/tmp/p2.log", "a"),
    stderr=subprocess.STDOUT
)

print("⏳ Waiting 12 seconds for the replacement node to download checkpoint and rejoin...")
time.sleep(12)

print("================= RANK 0 RECOVERY STATE ================")
with open("/tmp/p0.log", "r") as f:
    print(f.read())
print("========================================================")

for _, p in procs:
    p.kill()
p2_new.kill()

print("✅ Demo finished. All simulated nodes terminated.")
