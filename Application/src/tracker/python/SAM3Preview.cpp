#include "SAM3Preview.h"

namespace track::detect::sam3 {

std::atomic_bool& is_preview() {
    static std::atomic_bool preview{false};
    return preview;
}

}
