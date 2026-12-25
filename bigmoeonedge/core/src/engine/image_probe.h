// The size an encoded image declares, read from its header alone: the check that refuses an image
// too large to decode runs before any pixel is allocated. It asks the projector library's own
// media reader (mtmd_helper_get_media_meta, public API), so the probe reads exactly the formats the
// library decodes, with no image reader of our own to keep in step with it.
#pragma once

#include <cstddef>

namespace bmoe::detail {

// True with the width and height when `bytes` has a header the library reads as an image or a
// video frame. False for anything else (audio, a format it does not know): a false here refuses
// nothing, the decode that follows decides.
bool image_dimensions(const unsigned char * bytes, size_t n, int & width, int & height);

} // namespace bmoe::detail
