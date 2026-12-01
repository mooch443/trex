#pragma once

#include <commons.pc.h>

namespace track::detect::sam3 {

/** Set by the settings pane while it owns the SAM3 detector. */
TREX_EXPORT std::atomic_bool& is_preview();

}
