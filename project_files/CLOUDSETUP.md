# CLOUDSETUP.md - run the pipeline on Nautilus

This guide runs the full pipeline on the NRP Nautilus cluster as Kubernetes
Jobs. Every stage runs in its own pod from one custom image, and all data,
models and results live on a Persistent Volume Claim (PVC).

```
 git push ──> GitLab CI (Kaniko) ──> Container Registry image
                                            │
            ┌───────────────────────────────┴──────────────────────────────┐
            ▼                                                              ▼
 helper pod: copy CSV onto PVC      Jobs (all mount the PVC at /data):
                                    1 preprocess -> 2 train (4 pods in parallel)
                                    -> 3 compare -> 4 LOSO CV
                                    5 benchmark x4 (1/2/4/8 CPUs) -> 6 figures
```

| Item | Value |
|---|---|
| Namespace | `gp-engine-mizzou-dsa-cloud` |
| GitLab project | https://gitlab.nrp-nautilus.io/mshb6/county-obesity (Public) |
| Image | `gitlab-registry.nrp-nautilus.io/mshb6/county-obesity:latest` |
| PVC | `mshb6-pv`, mounted at `/data`; project folder `/data/obesity` |
| GPU | not needed (CPU only) |

All commands below run in a terminal that has `kubectl` set up for the
namespace (for example the GP-Engine JupyterHub terminal). To save typing:

```bash
NS=gp-engine-mizzou-dsa-cloud
```

---

## Step 0 - Check access and the PVC

```bash
kubectl -n $NS get pvc
```

The PVC must show `Bound`. If its name is not `mshb6-pv`, put your name in
every YAML file:

```bash
cd project_files/k8s
sed -i 's/claimName: mshb6-pv/claimName: <your-pvc-name>/' *.yaml
```

## Step 1 - Build the image (GitLab CI/CD)

Push the repository to Nautilus GitLab. `.gitlab-ci.yml` (repository root)
builds `project_files/Dockerfile` with Kaniko and pushes two tags: the short
commit SHA and `latest`.

```bash
git push nautilus main
```

In GitLab, open **Build -> Pipelines** and wait for **passed** (about 3-5
minutes), then check **Deploy -> Container Registry**. The pipeline only runs
when the Dockerfile, `requirements.txt`, `src/` or the CI file change.

## Step 2 - Put the data on the PVC

```bash
cd project_files/k8s
kubectl -n $NS apply -f 00-pvc-helper-pod.yaml
kubectl -n $NS get pod mshb6-obesity-helper          # wait for Running

kubectl -n $NS exec mshb6-obesity-helper -- mkdir -p /data/obesity/raw
kubectl -n $NS cp ../data/raw/US_County.csv mshb6-obesity-helper:/data/obesity/raw/US_County.csv
kubectl -n $NS exec mshb6-obesity-helper -- ls -l /data/obesity/raw
```

Keep the helper pod; Step 9 uses it to copy results back.

## Step 3 - Stage 1: preprocess (about 1 minute)

```bash
kubectl -n $NS apply -f 01-job-preprocess.yaml
kubectl -n $NS get jobs                               # wait for COMPLETIONS 1/1
kubectl -n $NS logs job/mshb6-obesity-preprocess
```

## Step 4 - Stage 2: tune four models in parallel (about 5-10 minutes)

This is an **Indexed Job**: four pods start at once, and each pod's
`JOB_COMPLETION_INDEX` (0-3) picks its model: linear, elastic net, random
forest, XGBoost.

```bash
kubectl -n $NS apply -f 02-job-train.yaml
kubectl -n $NS get pods -l job-name=mshb6-obesity-train -o wide   # 4 pods, maybe on different nodes
kubectl -n $NS get jobs                                           # wait for 4/4
kubectl -n $NS logs -l job-name=mshb6-obesity-train --prefix --tail=-1
```

## Step 5 - Stage 3: stacked ensemble and comparison (about 2-4 minutes)

Start this only after Stage 2 shows `4/4`.

```bash
kubectl -n $NS apply -f 03-job-compare.yaml
kubectl -n $NS logs -f job/mshb6-obesity-compare
```

## Step 6 - Stage 4: leave-one-state-out CV (about 1-3 minutes)

```bash
kubectl -n $NS apply -f 04-job-loso.yaml
kubectl -n $NS logs -f job/mshb6-obesity-loso
```

## Step 7 - Stage 5: CPU benchmarks (1, 2, 4, 8 CPUs; a few minutes each)

They only need Stage 1, so they can run at any time after it. Running them
one after another keeps them from competing for the same node:

```bash
for c in 1 2 4 8; do
  kubectl -n $NS apply -f 05-job-benchmark-cpu$c.yaml
  kubectl -n $NS wait --for=condition=complete job/mshb6-obesity-bench-cpu$c --timeout=60m
done
kubectl -n $NS get pods -l app=county-obesity -o wide     # NODE column: where each ran
```

Each result file records the node name and CPU model, because Nautilus
nodes have different processors.

## Step 8 - Stage 6: figures and summary (under 1 minute)

```bash
kubectl -n $NS apply -f 06-job-figures.yaml
kubectl -n $NS logs -f job/mshb6-obesity-figures
```

## Step 9 - Save the evidence into the repository

```bash
cd ..        # project_files/
for j in preprocess compare loso figures bench-cpu1 bench-cpu2 bench-cpu4 bench-cpu8; do
  kubectl -n $NS logs job/mshb6-obesity-$j > evidence/logs/$j.log
done
kubectl -n $NS logs -l job-name=mshb6-obesity-train --prefix --tail=-1 > evidence/logs/train.log
kubectl -n $NS get jobs,pods -l app=county-obesity -o wide > evidence/logs/jobs_and_pods.txt

kubectl -n $NS cp mshb6-obesity-helper:/data/obesity/results evidence/results
kubectl -n $NS cp mshb6-obesity-helper:/data/obesity/figures evidence/figures
```

Add your screenshots to `evidence/screenshots/`, then commit and push:

```bash
git add evidence
git commit -m "Add execution evidence from Nautilus run"
git push nautilus main
```

## Step 10 - Clean up

```bash
kubectl -n $NS delete jobs -l app=county-obesity
kubectl -n $NS delete pod mshb6-obesity-helper
```

The PVC keeps all data, models and results.

## Re-running a stage

A Job name can only be used once. Delete the old Job, then apply again:

```bash
kubectl -n $NS delete job mshb6-obesity-train
kubectl -n $NS apply -f 02-job-train.yaml
```

If you changed code in `src/`, push it first and wait for the pipeline to
pass. The Jobs use `imagePullPolicy: Always`, so they pull the new `latest`
image.

## Troubleshooting

| Problem | What to check |
|---|---|
| Pod `Pending` for a long time | `kubectl -n $NS describe pod <pod>`: not enough free CPU/memory on the cluster, or the PVC is not `Bound` |
| `ErrImagePull` / `ImagePullBackOff` | The GitLab project must be **Public**, and the pipeline must have passed |
| `FileNotFoundError ... US_County.csv` | Step 2 was skipped; check `ls /data/obesity/raw` in the helper pod |
| `run preprocess.py first` | Stage 1 has not finished |
| `train.py has not finished for: [...]` | Stage 3 started before Stage 2 reached 4/4 |
| `AlreadyExists` when applying | Delete the old Job first (see "Re-running a stage") |
| Job shows `OOMKilled` | Raise `memory` (requests and limits) in that YAML file |

## Resources used

| Stage | Pods | CPU / pod | Memory / pod |
|---|---|---|---|
| 1 preprocess | 1 | 1 | 2 Gi |
| 2 train | 4 (parallel) | 4 | 4 Gi |
| 3 compare | 1 | 4 | 4 Gi |
| 4 LOSO | 1 | 4 | 4 Gi |
| 5 benchmark | 4 (one per CPU count) | 1 / 2 / 4 / 8 | 4 Gi |
| 6 figures | 1 | 1 | 2 Gi |

Requests equal limits for every pod, so each pod gets exactly the CPU it
asks for, and the benchmark CPU counts are reliable.
