Inspect the contract rules below an existing or proposed manifest path, including
valid areas for which the validator reports no Issue. Use this to answer questions
about available parameters and their consequences, and before implementing an
explicit request to add or change a valid stage, job, systematic variation,
strategy, or parameter set. Inspection alone never authorizes an edit.

Call schema: `path` is one required, nonempty dotted manifest path. A page contains related rules, the contract
anchor, allowed children, and a JSON Pointer for reading the authored value.
Use the returned `next_offset` as `offset` to continue at the same path.
