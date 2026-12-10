Read a field in the current authored draft, or browse its structure to locate a job.

Call schema: `path` is a JSON Pointer. Omit it or use the empty string to list
root keys. Small subtrees return their exact value. Large objects and arrays
list child keys or indices, sizes, and job IDs where present. Append a child key
to the pointer (escape ~ as ~0 and / as ~1) to read its value. Long strings
return text chunks. Pass the returned `next_offset` as `offset` for another
page at the same path. A null next_offset marks the end.
