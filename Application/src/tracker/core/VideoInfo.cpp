#include <commons.pc.h>
#include <core/VideoInfo.h>

namespace cmn {

std::string VideoInfo::toStr() const {
    return Meta::toStr(to_json());
}

glz::generic VideoInfo::to_json() const {
    glz::generic result;
    result["base"] = base.to_json();
    result["mp4_source"] = mp4_source.to_json();
    result["resolution"] = resolution.to_json();
    result["framerate"] = framerate;
    result["finite"] = finite;
    result["length"] = length.to_json();
    result["current_frame_index"] = current_frame_index.to_json();
    result["relative_to_recorded_project"] = relative_to_recorded_project ? relative_to_recorded_project->to_json() : glz::generic(nullptr);
    return result;
}

}
