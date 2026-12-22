# Logs

These files are the logs of the runs that the tables and the statements of the paper use. The folder `circle_lean_build` also has the scripts of the build of the Lean files.

The files are copies of the logs of the research project. In the copies, the name of each local folder was replaced by a token. Nothing else was changed.

| Token | Meaning | Files with the token |
|---|---|---|
| `D` | The folder for the files of the leaves (option `--leaves-dir`). Section 6.6 of the paper uses the same name. | The five files of `sphere_three_point` |
| `REPO` | The top folder of the research project. Its folder `src` had the programs. | `circle_endpoint/log_followup_n12.txt` and the four files `circle_endpoint/program_sha256_*.txt` |
| `LEAN_BUILD_DIR` | The folder of the build of the Lean files. | In `circle_lean_build`: `env.sh`, the three scripts `phase*.sh`, `phase1.log` and `phase3.log` |

Four files of `circle_lean_build` contain the name `/Users`: the sandbox profile `offline.sb`, the scripts `phase2_build.sh` and `phase3_controls.sh`, and the log `phase2.log`. This is the folder of all home folders of macOS. The profile closes it. It is not the name of a folder of the author, and it was not replaced.

The times in the logs are those of one machine (Apple M1 Max, macOS).

## `sphere_three_point`: Theorem 4.6 (Table 3 of the paper)

Program: `src/fable_sphere_threepoint.py`.

| File | Command | Content |
|---|---|---|
| `repair_certify_d3_8_controls.log` | `certify --dims 3 4 5 6 7 8 --controls --leaves-dir D` | The rows `d` = 3, ..., 8 of Table 3, and the controls of Section 4.6. 264.0 s. |
| `repair_certify_d9_12.log` | `certify --dims 9 10 11 12 --leaves-dir D` | The rows `d` = 9, ..., 12 of Table 3. 108.9 s. |
| `repair_certify_d13_20.log` | `certify --dims 13 14 15 16 17 18 19 20 --leaves-dir D` | The rows `d` = 13, ..., 20 of Table 3. 336.6 s. |
| `repair_audit_files_d3_12.log` | `audit --leaves-file D/leaves_d3.txt ... D/leaves_d12.txt` | The audit of the cover from the files of the leaves, in a new process. 17.3 s. |
| `repair_audit_files_d13_20.log` | `audit --leaves-file D/leaves_d13.txt ... D/leaves_d20.txt` | The same audit for `d` = 13, ..., 20. 14.9 s. |

The word `repair` in the names means: these are the runs of the program after the repairs that followed the referee pass (Section 6.2 of the paper).

The 18 files of the leaves are not in this repository. Each `certify` run with the option `--leaves-dir` writes them again. The logs have the sha256 value of each file.

## `circle_certified`: Theorem 5.5 (Table 4 of the paper)

Program: `src/fable_circle_certified.py`.

| File | Command | Content |
|---|---|---|
| `verify_formula.log` | `verify` | The engine `formula`: 11 rows certified, 25028 box tests, 16511 negative leaves. 6.0 s with 3 worker processes. |
| `verify_definition.log` | `verify --engine definition` | The engine `definition`: 11 rows certified, 35346 box tests, 23403 negative leaves. 36.5 s with 3 worker processes. |

The program uses the sign convention of the sources for the circle. Thus `beta` in these logs is `-beta` of the paper. Example: the range `(-2/3, -63/100]` of row 1 is `63/100 <= beta < 2/3` in the paper.

## `circle_endpoint`: the end point on the circle (Section 5.5 and Appendix A)

Program: `src/fable_circle_endpoint.py`. In these logs also, `beta` is `-beta` of the paper.

| File | Command | Content |
|---|---|---|
| `log_symbolic.txt` | `symbolic` | The identities of Appendix A: 60 of 60 checks pass. |
| `log_control.txt` | `control` | Numerical observation: initial conditions with a mirror symmetry go to the triangle. |
| `log_global.txt` | `global` | Numerical observation: random initial conditions for `n` = 3, 6, 9, 12 and three values of `beta`. |
| `log_local_m23_n3_n6.txt`, `log_local_m23_n9_n12.txt` | `local --beta m23 --n 3,6` and `local --beta m23 --n 9,12` | Numerical observation: 22000 initial conditions near a triangle state at the end point. |
| `log_local_m23_n6_h025.txt` | `local --beta m23 --n 6 --eps 0.1,0.01 --h 0.25` | The same observation for `n = 6` with the step 0.25. |
| `log_local_m70_m63.txt` | `local --beta m70,m63` | The same observation for the values 0.70 and 0.63 of `beta` of the paper. |
| `followup_n12.py`, `log_followup_n12.txt` | `python3 followup_n12.py REPO/src/fable_circle_endpoint.py` | The longer run for the one initial condition (`n = 12`) that was near the triangle at the last time of `log_local_m23_n9_n12.txt`. The script uses the functions of the program and changes only the list of the times. |
| `program_sha256_before_A.txt`, `program_sha256_after_A.txt`, `program_sha256_before_B.txt`, `program_sha256_after_B.txt` | `shasum -a 256` | The sha256 value of the program before and after two groups of these runs. The four values are equal to the value in Section 6.6 of the paper. |
| `norm_sketch_check.py` | `python3 norm_sketch_check.py` | The computation with sympy for the sketch on the normalized model (Section 6.4 of the paper, item (e)). It is not a part of the program. There is no log of its run. |

The numerical observations are not proofs. The proof of Theorem 5.9 does not use them.

## `circle_lean_build`: the build of the Lean files of the repository of A. Dunkley

Source: <https://github.com/adriandunkley/Attention-Sync-Threshold-Lean>, commit `cfbe87dba9d58a4f1f4459661b4b0d5d80962c56`. The last paragraph of Section 5.3 of the paper gives the result and the limits of this build.

| File | Content |
|---|---|
| `env.sh` | The environment of the build: its own folder for the toolchain, an empty home folder, and its own cache folder. |
| `offline.sb` | The sandbox profile of phases 2 and 3: no network, no access to `/Users`. |
| `sources.sha256` | The sha256 values of the nine files of that repository that the build uses. |
| `phase1_fetch.sh`, `phase1.log` | Phase 1, with network: the toolchain and the cache of the library Mathlib. |
| `phase2_build.sh`, `phase2.log` | Phase 2, in the sandbox: the build of the Lean files. The build passes. |
| `Check.lean` | A file of this work. It prints the statements and the axioms of the main theorems. |
| `phase3_controls.sh`, `phase3.log` | Phase 3, in the sandbox: the output of `Check.lean`, two controls that must fail, and a last build after the two files were restored. |

The scripts are records of the build. They need the folder structure of `LEAN_BUILD_DIR`: the folder `repo` with the files of that repository, the folder `scripts` with these scripts, and the folder `logs`. The last line of `phase3_controls.sh` reads the file `logs/b.txt`. This file is the sorted list of the nine sha256 values of `sources.sha256`. To run the scripts, put the name of a folder in the place of `LEAN_BUILD_DIR`.
