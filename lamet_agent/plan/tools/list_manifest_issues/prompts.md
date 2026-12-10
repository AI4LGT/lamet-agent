Read current validation issues in order with their paths, messages and physical
meaning. Check each affected job before assuming repeated gaps share a value.

Call schema: optional `offset` starts at zero. Use `next_offset` to see more
issues. Use each issue's JSON Pointer with read_manifest to inspect the current
value or its parent, and its dotted path with inspect_manifest_contract for rules.
