# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Treatment | Reason |
|---|---|---|
| Legal Q entries | Save | Each estimate depends on the sequence of sampled rewards and updates. |
| Visit count per legal pair | Save | Sets the learning rate on the next visit to that pair. |
| Stock and day within the episode | Save via the shop interface | Determine the next observation and when to reset the shop. |
| Demand and exploration generator states | Save separately | Demand and action selection consume independent streams, including buffered random bits. |
| Total days, fee, seed and learning settings | Save | Report progress, reconstruct the same shop and check resume arguments. |
| Legal mask and illegal Q entries | Rebuild from capacity | The same orders always fit at each stock level. Illegal entries become negative infinity again. |
| Greedy policy, scores, regret and Q digest | Compute on evaluation | All are functions of the restored table, the shop model and the fixed discount. |

Replaying from the seed would repeat every previous environment step and update at each restart. Its cost grows with the full training history. A change in random draw order would also change the reconstructed trajectory. Restoring the two streams and the current tables makes the work of resuming independent of the number of days already simulated.

## 2. Tools and storage

| Decision | Choice and alternative |
|---|---|
| Checkpoint | A versioned header and SHA-256 checksum wrap a JSON payload. JSON preserves the generator's large integers and round-trips finite Python floats. Only legal cells are stored. A NumPy archive would store arrays directly but still need a representation for the generator dictionaries. |
| Command line | argparse provides subcommands, numeric conversion, usage and exit codes. Click would add a runtime dependency for the same interface. |
| Tests | unittest provides assertions, temporary-directory fixtures through the standard library and subprocess tests. pytest offers concise parametrization but would require another install. |
| Dependencies | pip reads one exact NumPy pin. A uv lockfile could also resolve an environment, but this package only imports one external library. |
| CI | GitHub Actions runs the documented test command with Python 3.12 on each push. A local Git hook would depend on each contributor installing it. |

## 3. Failure behaviour

| Failure | Behaviour | Test |
|---|---|---|
| Missing file, truncation, unreadable header or unsupported version | Exit with an error on stderr before training or creating the output. | test_bad_checkpoints |
| Missing or out-of-range argument | Reject the command, preserving an existing output. | test_invalid_arguments_and_mismatches |
| Resume settings differ | Identify the conflicting setting and exit before replacing the checkpoint. | test_invalid_arguments_and_mismatches |

Saving writes a temporary file beside the destination, then replaces it atomically. Two independent processes can still resume the same file and overwrite each other's progress. Supporting concurrent writers would require a lock covering the whole read–train–replace operation, or a generation check before replacing the file.

## 4. AI-use declaration

OpenAI Codex implemented the learner functions, training state, checkpoint format and command-line interface from the assignment and supplied simulator. It wrote the tests, CI workflow, dependency pin, README, checkpoint ignore rule and these design notes, ran verification commands and prepared the Git commits. The simulator and comparison harness in `lab08_core.py` are the supplied course code.
