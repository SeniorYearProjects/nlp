# Test-day checklist

Everything runs on Kaggle (account `karimfaridzakzouk`, two free T4 GPUs). Nothing needs a local GPU.

**Final system:** two Conformers, beam 4 + MBR (`conformer2_beam4_mbr`, 6.00% held-out CER). **Fallback:** one
Conformer, beam 4 (`conformer_v2_beam4`, 6.07%). The submit kernel `franco-submit` runs both at the same time, one
per GPU. Its weights are the float16 copies in the output of the `franco-conformers` kernel, which is attached as an
input; that kernel only needs to run again if a checkpoint changes.

**Status on Dec 15:** `franco-conformers` is COMPLETE (both float16 checkpoints in its output, dev CER in the log
matches the originals: 3.553% and 3.580%). The first T4 run of the new submit kernel waited over 30 minutes in
Kaggle's GPU queue before starting, so push early on test day.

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
3. **Point the kernel at it:** in `kaggle/submit/run.py` set `INPUTS = ["test.csv"]`.
4. **Run it:**
   ```bash
   kaggle kernels push -p kaggle/submit
   kaggle kernels status karimfaridzakzouk/franco-submit   # repeat until COMPLETE
   ```
   The session limit is 12 hours.
5. **Download:**
   ```bash
   kaggle kernels output karimfaridzakzouk/franco-submit -p runs/submit_test_day
   ```
6. **Check the file before submitting** (`runs/submit_test_day/submissions/test/conformer2_beam4_mbr/conformer2_beam4_mbr.csv`):
   - header is exactly `ID,Egyptian`;
   - same number of rows as the test CSV, same IDs, same order;
   - no empty outputs and no Latin letters in the output.
7. **Submit `conformer2_beam4_mbr.csv`.** Keep `conformer_v2_beam4.csv` as the backup.

## If something goes wrong

| Problem | Fix |
|---|---|
| Kernel fails with `FileNotFoundError` for `conformer_v2.pt` / `conformer_seed2.pt` | the `franco-conformers` output was not attached; check `kernel_sources` in `kaggle/submit/kernel-metadata.json` |
| `FileNotFoundError` for `conformer_vocab.json` | it is in the `franco-sub-inputs` dataset; make sure the new version with `test.csv` still has it (`kaggle datasets files karimfaridzakzouk/franco-sub-inputs`) |
| The run is too slow for the deadline | submit the fallback, or set `GPU_JOBS = {0: "conformer2_greedy"}` (6.05% held-out, several times faster) |
| Kaggle GPU quota is used up | check the remaining hours on the Kaggle settings page before test day |
| Column names differ | rename to `ID,Franco` |
| Need the previous system | `"ens_ft4_w2211"` is still in `SYSTEMS` in `kaggle/submit/run.py` (6.40%, 54 minutes per 1,835 records) |
