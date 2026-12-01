#include "SAM3.h"

namespace track {

std::atomic_bool& SAM3::is_preview() {
    static std::atomic_bool preview{false};
    return preview;
}

}
