#include "turH.h"
#include "output_paths.h"

#include <errno.h>
#include <string.h>
#include <sys/stat.h>

static bool absolute_path(const std::string &path) {
    return !path.empty() &&
           (path[0] == '/' || path[0] == '\\' ||
            (path.size() > 1 && path[1] == ':'));
}

std::string resolve_output_path(const char *root_value, const char *path_value) {
    const std::string root = root_value ? root_value : "";
    const std::string path = path_value ? path_value : "";
    if (root.empty() || path.empty() || path == "-" || absolute_path(path)) return path;
    if (root.back() == '/' || root.back() == '\\') return root + path;
    return root + "/" + path;
}

void ensure_output_parent(const char *path_value) {
    if (!path_value || !path_value[0] || strcmp(path_value, "-") == 0) return;
    const std::string path(path_value);
    for (size_t i = 1; i < path.size(); ++i) {
        if (path[i] != '/' && path[i] != '\\') continue;
        // Do not treat the separator in a Windows drive prefix as a directory.
        if (i == 2 && path.size() > 1 && path[1] == ':') continue;
        const std::string directory = path.substr(0, i);
        if (!directory.empty() && mkdir(directory.c_str(), 0777) != 0 && errno != EEXIST) {
            fprintf(stderr, "Cannot create output directory '%s': %s\n",
                    directory.c_str(), strerror(errno));
            MPI_Abort(MPI_COMM_WORLD, 1);
            abort();
        }
    }
}
