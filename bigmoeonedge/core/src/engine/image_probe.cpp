#include "image_probe.h"

#include "mtmd-helper.h"

#include <climits>

namespace bmoe::detail {

bool image_dimensions(const unsigned char * bytes, size_t n, int & width, int & height) {
    if (bytes == nullptr || n == 0) return false;
    // The same options the decode uses (media_input.cpp), so both read a buffer the same way.
    mtmd_helper_media_meta meta{};
    if (mtmd_helper_get_media_meta(bytes, n, mtmd_helper_init_opt_default(), &meta) != 0) return false;
    if (meta.type != MTMD_HELPER_MEDIA_TYPE_IMAGE && meta.type != MTMD_HELPER_MEDIA_TYPE_VIDEO) return false;
    if (meta.width == 0 || meta.height == 0 || meta.width > (uint32_t) INT_MAX || meta.height > (uint32_t) INT_MAX)
        return false;
    width = (int) meta.width;
    height = (int) meta.height;
    return true;
}

} // namespace bmoe::detail
