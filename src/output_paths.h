#ifndef HIT_OUTPUT_PATHS_H
#define HIT_OUTPUT_PATHS_H

#include <string>

// Resolve an output path beneath the configured run root. Absolute paths and
// the special disabled path "-" are returned unchanged.
std::string resolve_output_path(const char *root, const char *path);

// Create every missing parent directory for a file path.
void ensure_output_parent(const char *path);

#endif
