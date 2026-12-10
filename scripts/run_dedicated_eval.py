"""
Spin up Together dedicated endpoint, sanity-test, run 8-job parallel eval, delete.

Safe by design:
  - inactive_timeout=10  -> endpoint auto-stops if anything hangs
  - try/finally          -> endpoint is deleted even on crash
  - sanity test          -> abort cheap (~$0.10) if endpoint misbehaves
  - MODEL_OUTPUT_NAME    -> output files use a stable name, not the endpoint hash

Usage:
  python scripts/run_dedicated_eval.py BASE_MODEL HARDWARE OUTPUT_NAME

Example:
  python scripts/run_dedicated_eval.py Qwen/Qwen3.5-27B 2x_nvidia_h100_80gb_sxm Qwen3.5-27B
"""
import os, sys, time, subprocess, traceback
from together import Together
import openai

if len(sys.argv) != 4:
    print(__doc__); sys.exit(1)
BASE_MODEL, HARDWARE, OUTPUT_NAME = sys.argv[1:]
DATASETS = ["HotelBookings", "LendingClub", "WikipediaToxicity", "MovieLens"]
N = int(os.environ.get("N", "250"))
WORKERS = int(os.environ.get("WORKERS", "10"))
PY = "/Users/mdisorbo/madm/.venv/bin/python"

c = Together()
print(f"=== creating endpoint for {BASE_MODEL} on {HARDWARE} ===", flush=True)
ep = c.endpoints.create(
    model=BASE_MODEL,
    hardware=HARDWARE,
    autoscaling={"min_replicas": 1, "max_replicas": 1},
    inactive_timeout=10,
    display_name=f"eval-{OUTPUT_NAME}",
    state="STARTED",
)
ep_id = ep.id
print(f"endpoint {ep_id}", flush=True)

try:
    # Poll until ready
    for i in range(60):
        time.sleep(10)
        info = c.endpoints.retrieve(ep_id)
        print(f"  [{(i+1)*10}s] state={info.state}", flush=True)
        if info.state == "STARTED":
            endpoint_name = info.name
            break
    else:
        print("endpoint never started; aborting", flush=True); sys.exit(1)
    print(f"endpoint name: {endpoint_name}", flush=True)

    # Sanity test: mirror what study3.py actually does
    client = openai.OpenAI(api_key=os.environ["TOGETHER_API_KEY"], base_url="https://api.together.xyz/v1")
    print("=== sanity test (3 calls, real prompt) ===", flush=True)
    sanity_prompt = ("You are helping predict Person 1's hotel booking decision. "
                     "Person 1 has booked with 2 special requests. "
                     "TASK: Predict if the booking is kept. Explain in 1 sentence, "
                     "then conclude with exactly 'PREDICTION: 1' or 'PREDICTION: 0'.")
    ok = 0
    for i in range(3):
        try:
            r = client.chat.completions.create(
                model=endpoint_name,
                messages=[{"role": "user", "content": sanity_prompt}],
                max_tokens=512,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            content = (r.choices[0].message.content or "").strip()
            has_pred = "PREDICTION" in content
            print(f"  call {i+1}: len={len(content)}  PRED={has_pred}  preview={content[:80]!r}", flush=True)
            if has_pred: ok += 1
        except Exception as e:
            print(f"  call {i+1}: {type(e).__name__}: {str(e)[:200]}", flush=True)
    print(f"sanity: {ok}/3 OK", flush=True)
    if ok < 2:
        print("sanity test failed; aborting", flush=True); sys.exit(2)

    # Spawn 8 parallel study3.py jobs (4 datasets x {hint, nohint})
    print(f"\n=== running eval | model={endpoint_name} | output_name={OUTPUT_NAME} | N={N} | WORKERS={WORKERS} ===", flush=True)
    os.makedirs("logs", exist_ok=True)
    procs = []
    for ds in DATASETS:
        for hint in ["hint", "nohint"]:
            nh = "1" if hint == "nohint" else ""
            log = f"logs/dedicated_{OUTPUT_NAME}_{ds}_{hint}.log"
            env = {**os.environ,
                   "PROVIDER": "together",
                   "MODEL": endpoint_name,
                   "MODEL_OUTPUT_NAME": OUTPUT_NAME,
                   "THINKING": "0",
                   "NOHINT": nh,
                   "N_PER_CONDITION": str(N),
                   "WORKERS": str(WORKERS),
                   "DATASET": ds}
            p = subprocess.Popen([PY, "scripts/study3.py"], env=env,
                                 stdout=open(log, "w"), stderr=subprocess.STDOUT)
            procs.append((p, f"{ds}/{hint}"))
            print(f"  launched {ds}/{hint} pid={p.pid} -> {log}", flush=True)

    print(f"=== waiting on {len(procs)} jobs ===", flush=True)
    failed = 0
    for p, label in procs:
        rc = p.wait()
        print(f"  {label}: exit {rc}", flush=True)
        if rc != 0: failed += 1
    print(f"=== eval done | {failed} non-zero ===", flush=True)
finally:
    print(f"\n=== deleting endpoint {ep_id} ===", flush=True)
    try:
        c.endpoints.delete(ep_id)
        print("deleted", flush=True)
    except Exception as e:
        print(f"DELETE FAILED: {e}", flush=True)
        print("** MANUALLY DELETE THE ENDPOINT TO STOP BILLING **", flush=True)
