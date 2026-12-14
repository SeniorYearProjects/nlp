# Test-day checklist

Everything runs on Kaggle (account `karimfaridzakzouk`, two free T4 GPUs). Nothing needs a local GPU.

**Status on Dec 14:** the submit kernel `franco-submit` last finished COMPLETE on the held-out split and the probe, and
both fine-tuning kernels it reads the weights from (`franco-ft-b`, `franco-ft-c`) are COMPLETE with their outputs in
place. The held-out run took 54 minutes for 1,835 records with the final system.

## Steps

1. **Download the test CSV** from the competition page and look at its header and row count.
   It must have an ID column named `id`/`ID` and a text column named `franco`/`Franco` (any case). If not, rename the
   columns to `ID,Franco` before uploading.
2. **Add it to the inputs dataset:**
   ```bash
   cp ~/Downloads/<test>.csv runs/ds_subin/test.csv
   kaggle datasets version -p runs/ds_subin -m "test set"
   ```
   Wait until `kaggle datasets status karimfaridzakzouk/franco-sub-inputs` says `ready`.
3. **Point the kernel at it:** in `kaggle/submit/run.py` set `INPUTS = ["test.csv"]` (only the test file, so the
   GPUs spend no time on the held-out set).
4. **Run it:**
   ```bash
   kaggle kernels push -p kaggle/submit
   kaggle kernels status karimfaridzakzouk/franco-submit   # repeat until COMPLETE
   ```
   GPU 0 runs the final system (`ens_ft4_w2211`), GPU 1 the fallback (`ens_ft3_w311`) at the same time.
   Expect about 1.8 seconds per record on one T4 (54 min per 1,835 records); the session limit is 12 hours.
5. **Download:**
   ```bash
   kaggle kernels output karimfaridzakzouk/franco-submit -p runs/submit_test_day
   ```
6. **Check the file before submitting** (`runs/submit_test_day/submissions/test/ens_ft4_w2211/ens_ft4_w2211.csv`):
   - header is exactly `ID,Egyptian`;
   - same number of rows as the test CSV, same IDs, same order;
   - no empty outputs and no Latin letters in the output.
7. **Submit `ens_ft4_w2211.csv`.** Keep `ens_ft3_w311.csv` as the backup: it scored within 0.01 CER points.
   Do not submit the `_indic_digits` or `_plain_alef` variants: both were worse on dev and held-out.

## If something goes wrong

| Problem | Fix |
|---|---|
| Kernel fails with `FileNotFoundError` for a checkpoint | one of the fine-tuning kernel outputs was not attached; check `kernel_sources` in `kaggle/submit/kernel-metadata.json` |
| The run is too slow for the deadline | submit the fallback (`ens_ft3_w311`, 27% faster), or set `GPU_JOBS = {0: "ens_ft4_w2211"}` and split the CSV in two halves across two pushes |
| Kaggle GPU quota is used up | check the remaining hours on the Kaggle settings page before test day; a full held-out-size run uses about 1 h of the weekly 30 h |
| Column names differ | rename to `ID,Franco`, or pass `--id-col` / `--text-col` in `run.py` |
