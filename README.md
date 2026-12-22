# Collapse of repulsive self-attention dynamics on spheres

Paper, programs and logs for:

> **Collapse of repulsive self-attention dynamics on spheres up to the simplex threshold, with the end point on the circle**
> Christoph Menge (2026)

**AI authorship disclosure:** An AI system, Claude Fable 5.2 (Anthropic), produced the mathematics, the programs and the text of this work. Other instances of the same model refereed the proofs, the programs and the text. No person has checked the proofs. See [AI authorship and verification disclosure](#ai-authorship-and-verification-disclosure).

- **Paper:** [`paper/main.pdf`](paper/main.pdf) ([LaTeX source](paper/main.tex)), 39 pages.
- **Programs:** [`src/`](src/). Two programs make the computations of the computer-assisted proofs. A third program checks the identities of the proof by hand at the end point on the circle.
- **Logs:** [`logs/`](logs/README.md). The logs of the runs that the tables and the statements of the paper use.
- **Repository:** <https://github.com/cmenge/repulsive-attention-collapse>
- **DOI:** [10.5281/zenodo.25528004](https://doi.org/10.5281/zenodo.25528004) (Zenodo record of version 0.1.0: the paper and an archive of this repository)

## The question

The model has `n` tokens `x_1, ..., x_n` on the unit sphere `S^(d-1)`. The value matrix is the identity, and the score is repulsive: token `i` moves towards a mean of all tokens with the weights `exp(-beta <x_i, x_j>)`, `beta >= 0`. Thus a token that is far has a large weight. The paper treats the normalized model (SA) and the unnormalized model (USA) of Geshkovski, Letrouit, Polyanskiy and Rigollet.

A state is *collapsed* if all tokens are at one point. The question is: for which `beta` does almost every initial condition collapse?

There is an obstruction. Let `beta_c(d) = d(d-1)/(d+1)`. If `d + 1` divides `n`, the regular simplex with `n/(d+1)` tokens at each vertex is an equilibrium. For `beta > beta_c(d)` it is asymptotically stable up to rotations (Theorem 2.2 of the [earlier paper](https://doi.org/10.5281/zenodo.25494461)). Then the initial conditions that do not collapse contain an open set.

For `d >= 3`, the theorem of Markdahl, Thunberg and Gonçalves gives the collapse for the model (USA) for `beta < beta_min(d) = (d - 2 + sqrt((d-2)^2 - 1))/2`, and for `beta <= 1/2` if `d = 3`.

On the circle (`d = 2`) the threshold is `beta_c(2) = 2/3`. Polyanskiy, Rigollet and Yao prove the collapse for `beta <= 0.16`. They also prove that the collapse of almost every initial condition is false for `beta > 2/3` if 3 divides `n`. A. Dunkley treats the interval between these two results with three-point certificates. See [Credit for the method on the circle](#credit-for-the-method-on-the-circle).

## Results

"Collapse" in the table means: almost every initial condition collapses. An equilibrium is *linearly unstable* if the Jacobian of the vector field at this point has a positive eigenvalue.

| Statement | Result | Status |
|---|---|---|
| Theorem 1.1 (Theorem 3.2 for weighted clusters) | Let `d >= 3` and `0 <= beta <= d - 2`. Each equilibrium of (SA) and (USA) that is not collapsed is linearly unstable. Collapse for (SA) and (USA). | Proof by hand. The collapse statement uses Proposition 2.4. This proposition uses two cited statements: the centre-stable manifold theorem and Lemma 2.1. |
| Theorem 4.6 | Let `d` be one of 3, ..., 20 and `d - 2 <= beta <= beta_c(d)`. An explicit function `P_d` of three variables is not positive on the set of the triples of inner products of three unit vectors. It is zero only at the triple of three equal points and, for `beta = beta_c(d)`, at the triples of the regular simplex. | Computer-assisted, one `d` at a time. Exact arithmetic for a list of identities. Arb ball arithmetic with a precision of 80 bits for a list of inequalities. Exact audit of the cover. |
| Theorem 1.2 (Theorem 4.7 for weighted clusters) | Let `d` be one of 3, ..., 20. For `0 <= beta < beta_c(d)`: each equilibrium that is not collapsed is linearly unstable, and collapse for (SA) and (USA). For `beta = beta_c(d)`: each equilibrium that is not collapsed is linearly unstable, with one exception, the regular simplex with `d + 1` clusters of the same size. For `beta = beta_c(d)` and a number `n` that is not a multiple of `d + 1`: collapse. | Computer-assisted: a proof by hand from Theorems 3.2 and 4.6. The collapse statements use Proposition 2.4. |
| Remark 4.8 | For `d` = 3, ..., 20 and a number `n` that is a multiple of `d + 1`, the number `beta_c(d)` is the exact threshold. | Theorem 1.2 and Theorem 2.2 of the earlier paper. |
| Conjecture 4.9 | Theorem 4.6 is true for each `d >= 3` with the same family of certificates. | Not proved. There is a numerical observation for `d` = 35, 50, 100, 200. |
| Theorem 5.5 | The circle. Each of the 11 three-point certificates of A. Dunkley is valid: for each row (a kernel and a range of `beta`), the gap function is negative at each point of the domain other than the point of three equal points. The union of the 11 ranges is `-4 <= beta < 2/3`. For the kernel of row 1 and `beta = 2/3`, the gap function is not positive, and it is zero at three points only. | Computer-assisted. Arb ball arithmetic with a precision of 96 bits, two engines, exact audit of the cover. The kernels and the scheme of the verification are those of Dunkley. |
| Theorem 1.3 | The circle, model (USA), `beta < 2/3`: collapse. | Theorem 5.5 and Proposition 5.3, with cited statements of Polyanskiy, Rigollet and Yao and of Łojasiewicz. The conditional form of this result is in the paper of Dunkley. |
| Theorem 5.9 | The circle, model (USA), `beta = 2/3`, `n = 3m`. A triangle state has three clusters of `m` tokens at the corners of an equal triangle. The initial conditions that converge to a triangle state are a set of measure zero. | Proof by hand (Appendix A). It uses no computation. A program checks the identities with sympy (60 checks). |
| Theorem 1.4 | The circle, model (USA), `beta = 2/3`, each `n >= 2`: collapse. | Conditional on Theorem 5.5 and on two cited theorems. Theorem 5.9 treats the triangle states. |
| Corollary 1.5 | The circle, model (USA), 3 divides `n`: almost every initial condition collapses exactly if `beta <= 2/3`. | Conditional, as Theorem 1.4. The part `beta > 2/3` is a cited result of Polyanskiy, Rigollet and Yao; Remark 5.10 has a direct proof by hand. The parts `beta < 2/3` and `beta > 2/3` are, in a conditional form, in the paper of Dunkley. |

Table 5 of the paper gives the status of each statement.

The main limits are:

- Theorem 1.2 is proved for `d` = 3, ..., 20 only, and its proof needs a computer. For `d >= 21` and `d - 2 < beta < beta_c(d)` the statement is a conjecture. This interval has the length `2/(d+1)`.
- For `beta = beta_c(d)` and a number `n` that is a multiple of `d + 1`, the regular simplex is a degenerate equilibrium. The question is open for `d >= 3`.
- The theorems on the circle are for the model (USA). For the model (SA) on the circle, the collapse for `beta < 2/3` is in Remark 5.7. The end point `beta = 2/3` is not proved for (SA).
- For a number `n` that 3 does not divide, the threshold on the circle is not known.
- An AI system made the proofs, the programs and the referee passes. No person has checked the proofs.

## How to run the programs

Tools: Python 3 with the packages of [`requirements.txt`](requirements.txt). The runs of the paper used Python 3.12.4. For the first two programs they used python-flint 0.9.0 (FLINT 3.6.0), mpmath 1.3.0, numpy 2.5.5, scipy 1.18.1 and sympy 1.14.0. For the third program they used numpy 2.2.5 and sympy 1.13.1. The command `symbolic` of the third program gave the same 60 results with the versions of `requirements.txt`.

Get the files:

```
git clone https://github.com/cmenge/repulsive-attention-collapse.git
cd repulsive-attention-collapse
python3 -m pip install -r requirements.txt
```

Run each command from the top folder of the repository. The programs are deterministic: each random choice has a fixed seed. Each program is one file and uses no other file of the repository. The times are those of one machine (Apple M1 Max, macOS).

### A quick check

```
python3 src/fable_sphere_threepoint.py symbolic           # about 4 s
python3 src/fable_sphere_threepoint.py certify --dims 3   # about 12 s
python3 src/fable_circle_certified.py symbolic            # about 1 s
python3 src/fable_circle_certified.py verify              # 6.0 s with 3 worker processes
python3 src/fable_circle_endpoint.py symbolic             # about 5 s
```

The results must be:

- `certify --dims 3`: the line `RESULT d=3: CERTIFIED`, with 15679 boxes and 7840 leaves (row `d = 3` of Table 3 of the paper);
- `fable_circle_certified.py symbolic`: `24 of 24 exact identities pass` and `RESULT: ALL IDENTITIES PASS`;
- `verify`: `RESULT: ALL SELECTED ROWS CERTIFIED`, with 25028 box tests and 16511 negative leaves (Table 4 of the paper);
- `fable_circle_endpoint.py symbolic`: `RESULT: 60 of 60 symbolic checks pass`.

A run of `verify` with the files of this repository gave the lines of `logs/circle_certified/verify_formula.log`. Only the times were different.

### Spheres: Theorem 4.6

```
python3 src/fable_sphere_threepoint.py certify --dims 3 4 5 6 7 8 --controls --leaves-dir OUT    # 264.0 s, with the controls
python3 src/fable_sphere_threepoint.py certify --dims 9 10 11 12 --leaves-dir OUT                # 108.9 s
python3 src/fable_sphere_threepoint.py certify --dims 13 14 15 16 17 18 19 20 --leaves-dir OUT   # 336.6 s
python3 src/fable_sphere_threepoint.py audit --leaves-file OUT/leaves_d*.txt                     # the audit again, from the 18 files
```

The program prints `RESULT d=...: CERTIFIED` for a dimension only if the exact identities, the local steps, the bulk search and the audit of the cover pass. It must print `CERTIFIED` for each `d` = 3, ..., 20. Table 3 of the paper has the numbers of boxes and leaves for each `d`.

The option `--leaves-dir` writes the list of the leaves of each `d` to a text file in the folder `OUT`. The program prints the sha256 value of each file. The logs have the 18 values of the runs of the paper. A run of `certify --dims 3` with the files of this repository gave the value of the log for `d = 3`.

The command `audit` makes the audit of the cover from these files in a new process. In the runs of the paper, the time of the audit was 17.3 s for the files of `d` = 3, ..., 12 and 14.9 s for the files of `d` = 13, ..., 20.

The option `--controls` runs the controls. A control is a wrong input that the verifier must not certify.

```
python3 src/fable_sphere_threepoint.py symbolic    # the algebra of Sections 3 and 4 (sympy)
python3 src/fable_sphere_threepoint.py check       # numerical tests of the formulas at equilibria
```

### Spheres: numerical observations (Section 4.8)

These runs are observations. They are not proofs. The paper gives no times for them.

```
python3 src/fable_sphere_threepoint.py larged
python3 src/fable_sphere_threepoint.py search --per-case 12 --kmax 10
python3 src/fable_sphere_threepoint.py search --dims 5 --per-case 6 --kmax 9
```

### The circle: Theorem 5.5

```
python3 src/fable_circle_certified.py verify                       # engine "formula": 6.0 s with 3 worker processes
python3 src/fable_circle_certified.py verify --engine definition   # engine "definition": 36.5 s with 3 worker processes
python3 src/fable_circle_certified.py controls
python3 src/fable_circle_certified.py crosscheck
python3 src/fable_circle_certified.py symbolic
```

Each `verify` run must print `CERTIFIED` for each of the 11 rows and `RESULT: ALL SELECTED ROWS CERTIFIED`. Table 4 of the paper has the numbers of tests and leaves for each row and each engine. The option `--workers` sets the number of worker processes. The command `controls` must print `RESULT: ALL CONTROLS FAIL AS REQUIRED`.

The program has a copy of the 11 kernels and ranges of the repository of Dunkley. The command `compare` compares this copy with the file `certificates/certificates.json` of that repository:

```
python3 -I src/fable_circle_certified.py compare <path>/certificates/certificates.json
```

Here `<path>` is a copy of that repository at the commit that is given below. The option `-I` is the isolated mode of Python. The sha256 value of the file is `6d63235d136f2581b7eb0cbfcf33c57354789258ced662dcf63469b31455e442`.

### The circle: the end point (Section 5.5 and Appendix A)

```
python3 src/fable_circle_endpoint.py symbolic                                          # the identities of Appendix A, about 5 s
python3 src/fable_circle_endpoint.py control                                           # 27 s
python3 src/fable_circle_endpoint.py global                                            # 8 minutes
python3 src/fable_circle_endpoint.py local --beta m23 --n 3,6                          # 3 minutes
python3 src/fable_circle_endpoint.py local --beta m23 --n 9,12                         # 5 minutes
python3 src/fable_circle_endpoint.py local --beta m70,m63                              # 3 minutes
python3 src/fable_circle_endpoint.py local --beta m23 --n 6 --eps 0.1,0.01 --h 0.25    # 24 s
```

The command `symbolic` checks identities. The commands `control`, `global` and `local` give numerical observations in double precision. They are not proofs. The proof of Theorem 5.9 does not use them.

### Notes on the output of the programs

- **Sign of `beta` on the circle.** The two circle programs use the sign convention of the sources for the circle: the weight is `exp(beta cos(x_i - x_j))`. Thus `beta` in their output is `-beta` of the paper. Example: the range `(-2/3, -63/100]` of row 1 in the output is `63/100 <= beta < 2/3` in the paper. The names `m70`, `m23` and `m63` are the values 0.70, 2/3 and 0.63 of the paper.
- **Names of the theorems.** The sphere program uses the names "Theorem A" and "Theorem B". These are Theorem 1.1 (with Theorem 3.2) and Theorem 4.6 of the paper. In its output, `c*` and `cw` are the weight `kappa` of the paper.
- **Reports.** The comments in the two circle programs name reports of the research project (files in a folder `results`). These reports are not in this repository. The paper was written from these reports.
- **No change of the programs.** The files in `src/` are the files of the runs of the paper. Section 6.6 of the paper has their sha256 values.

## Files

| File | Content |
|---|---|
| `paper/main.tex`, `paper/main.pdf` | The paper. Build: `latexmk -pdf main.tex` in the folder `paper`. |
| `src/fable_sphere_threepoint.py` | Spheres (Sections 3 and 4 of the paper): the commands `certify` and `audit` for Theorem 4.6, the controls, the algebra, and the numerical observations. The text at the top of the file describes each command. |
| `src/fable_circle_certified.py` | The circle (Section 5.3): the certified verification of the 11 certificates for Theorem 5.5, with two engines, controls and a cross-check. |
| `src/fable_circle_endpoint.py` | The end point on the circle (Section 5.5 and Appendix A): the identities of the proof of Theorem 5.9, and numerical observations. |
| `logs/` | The logs of the runs of the paper. [`logs/README.md`](logs/README.md) describes each file. |
| `requirements.txt` | The Python packages, with the versions of the runs of the paper. |

The programs are the research programs of the project. They have more commands than the paper uses.

## Trust base and limits

Theorems 4.6 and 5.5 are not formal proofs. They need these assumptions (Section 6.3 of the paper):

- The ball arithmetic is correct: each Arb function returns a ball that contains the exact result. The versions are FLINT 3.6.0 and python-flint 0.9.0, with Python 3.12.4. Nobody audited Arb for this work.
- The exact arithmetic is correct: Python integers and the module `fractions`, sympy, and 64-bit integers of numpy in one test of the audit.
- The programs are correct. They have about 1740 lines (spheres) and 1370 lines (circle). They are not formally verified. The controls, the two engines on the circle, the exact audits of the covers and the referee passes decrease this risk. They do not remove it.
- The proofs by hand that reduce the theorems to the lists of inequalities are correct.

All runs were made on one machine. A different library with certified enclosures or a proof assistant would give an independent confirmation. This was not done.

Two known limits of the sphere program (Section 6.3 of the paper). They do not change a result of the paper.

- The function `certify_dimension` accepts a range of `beta` that ends below `beta_c(d)`. For such a range the word `CERTIFIED` is not a proof, because the program tests the sign of the derivative in `beta` only on the given range. The command line has no option for the range. Each run of the paper used the range `[d - 2, beta_c(d)]`, and the logs show it. Do not call this function with a different range.
- The commands `certify` and `audit` end with the exit code 0 also if a test fails. The result of a run is the printed line (`CERTIFIED`, `cover proved: True`), and not the exit code.

Section 6.4 of the paper lists what is not proved. Section 6.5 gives the scope and the limits of the search for earlier proofs. The search is not a proof that the results are new.

## Credit for the method on the circle

The three-point certificates are the method of A. Dunkley:

> A. Dunkley, *Three-point certificates for self-attention dynamics on the circle: a Lean 4 formalization and computational study*.
> Paper and code in the repository <https://github.com/adriandunkley/Attention-Sync-Threshold-Lean>, commit `cfbe87dba9d58a4f1f4459661b4b0d5d80962c56` of 6 December 2026. Not peer reviewed.

On the circle, these parts are the work of Dunkley: the method, the 11 kernels and their ranges, the scheme of the verification, and the conditional form of the collapse result for `beta < 2/3`. His paper states this result as conditional on enclosures in floating-point arithmetic. It includes the statement that the threshold is 2/3 if 3 divides `n`. It says that the end point `beta = 2/3` is undecided.

The parts of this work on the circle are: the verification of his 11 inequalities with certified arithmetic (ball arithmetic), an exact domain and an exact audit of the cover; and the end point `beta = 2/3`.

On spheres, Section 4 of the paper uses his method with kernels that are functions of an inner product. Two parts go further than his method: the weight matrix in the trace, and the explicit family of certificates.

The program `src/fable_circle_certified.py` has a copy of the 11 kernels and ranges of the file `certificates/certificates.json` of that repository. That repository has the licence Apache-2.0. The programs of this repository do not import or run code of that repository.

The folder `logs/circle_lean_build` has the scripts and the logs of a build of the Lean 4 files of that repository in an isolated environment, with the pinned toolchain. The build passes, and its audit of the axioms passes for the 58 theorems. Two controls fail as they must. Limits: this was one build on one machine, and the files of the library Mathlib came from its official cache. The Lean files formalize the identity and the certificate principle on the circle. They do not contain the 11 inequalities.

## AI authorship and verification disclosure

Instances of the large language model Claude Fable 5.2 (Anthropic) made the proofs, the programs, the referee passes and the literature search of this work. The instances were coordinated in one session at the request of the author. An instance of the same model wrote the text of the paper from the reports of the other instances. The human author decided on the questions and directed the work. **No person has checked the proofs.**

The work had these checks:

- Four instances of the same model were referees: three for the three parts of the work, and one for the text of the paper. Each referee instance wrote its own code and did not use the programs that it checked. The referees found no error that makes a theorem false. Their findings on errors in the text, on gaps and on overstatements are repaired. The repairs after the last pass had no further referee pass.
- The programs have controls: wrong inputs that the verifiers must refuse. Each control is refused.
- The same model made the search for earlier proofs. The search is not a proof that the results are new.
- A second AI system, Gemini Neon (Google), examined the first public version of the paper and its programs on 22 December 2026. It gave a list of small points on the text and on the programs. The author instances have this list only; they have no report on the parts that Gemini Neon found correct. One instance of Claude Fable 5.2 examined each point. The points on the text were: a wrong character in the name of a program option; a missing proof that the simplex of Theorem 4.7 (c) is an exception (the statement was true); a case without a reason in the proof of Lemma A.2; a condition that Step E of Section 4.6.1 used and did not state; and inexact words for the sizes of the boxes in Section 5.3. Each of them is repaired. A proposed restriction in the proof of Lemma A.2 was not necessary. The points on the programs do not change a result of the paper, and the programs have no change. Two of these points are the known limits of the sphere program (see [Trust base and limits](#trust-base-and-limits)). The repairs for this list had no referee pass.

The referees and the authors of the proofs are instances of one model. Thus the referee passes are not independent in the sense of a review by a second person or by a different system. The list of Gemini Neon is from a different system, but it is a list of small points and not a report on the correctness of the proofs.

No proof of the paper has a formal verification by a proof assistant.

Corrections and pointers to related work are welcome. Use the [issues of the repository](https://github.com/cmenge/repulsive-attention-collapse/issues).

## Citation and licence

- **Citation:** see [`CITATION.cff`](CITATION.cff).
- **Licence:** the paper in `paper/` has the licence CC BY 4.0 ([`LICENSE-CC-BY-4.0`](LICENSE-CC-BY-4.0)). The programs and all other files have the MIT License ([`LICENSE-MIT`](LICENSE-MIT)). See [`LICENSE`](LICENSE).
- **Data of a third party:** the circle program has a copy of the 11 kernels of the repository of A. Dunkley (Apache-2.0). See [`NOTICE`](NOTICE).
